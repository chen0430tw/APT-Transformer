# -*- coding: utf-8 -*-
"""
Virtual Blackwell — Linear 前向 GEMM 走真 FP8（v7.0，2026-12-04 重写）
=====================================================================

机制：
  * 把 nn.Linear 包成 VBOptimizedLinearV64，forward 的矩阵乘用 ``torch._scaled_mm``
    在 float8_e4m3fn 上执行（Hopper/Ada：sm89+，H100/H200 可用）。
  * 缩放：权重 scale 每次 forward 现算；激活 scale 为延迟缩放——每层只在“脉冲”步
    （global_step % pulse_interval == 该层相位）用当前激活重新统计 amax，其余步复用，
    超出部分在转换前截断到 ±448。这就是 pulse_interval 的含义。
  * backward 的两个 GEMM 默认也走 FP8（grad 用 e5m2，current scaling），为 backward 保存的激活
    是 FP8 的 xᵀ（1 字节/值）。与 LECaC 组合时 x 以 LECaC 压缩形式保存，grad_w 用原精度。
  * 转换（amax/scale/cast/转置）由 torch.compile 融合；M·K·N 小于 fp8_min_mnk 的调用走原精度。
  * 不支持 FP8 的 GPU（如 RTX 30 系，sm86）：启动时明确告警，退回原精度，不伪装加速。
  * K、N 不是 16 的倍数的层自动走原精度（统计里记为 fallback）。

v6.4 的问题（重写原因）：非脉冲步直接 F.linear，脉冲步统计 scale 后仍 F.linear
（或 fake INT8 量化-反量化后 F.linear），没有任何低精度计算，不可能加速。

接口保持不变（pretrain_quickcook 依赖）：VBConfigV64 全部字段照收、
apply_virtual_blackwell_v64 → (model, adapter)、vb_stats_summary、model._vb_replaced_linears；
包装层把原 Linear 存为 ``.base``，state_dict 键名（xxx.base.weight）不变。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from apt.vgpu.runtime.accel_linear import FP8State, accel_linear, fp8_eligible, fp8_supported

logger = logging.getLogger(__name__)


@dataclass
class VBConfigV64:
    pulse_interval: int = 20             # 激活 amax 重新统计的间隔（步）
    margin: float = 1.0                  # 激活 amax 的放大系数（>1 留余量，减少截断）
    enable_stats: bool = True
    fp8_backward: bool = True            # backward 的 grad_x / grad_w 两个 GEMM 也走 FP8（grad 用 e5m2）
    fp8_min_mnk: Optional[float] = None  # 单次 GEMM 的 M·K·N 低于此值走原精度；None = 按 dtype 默认（fp32 2^37，bf16 2^39）
    # ── v6.4 字段：照收以保持接口兼容，已无独立实现 ──
    q: float = 0.999
    update_threshold: float = 0.20
    ema_alpha: float = 0.10
    quant_samples: int = 50000
    cheap_samples: int = 2048
    use_fake_int8: bool = False
    enable_scale_cache: bool = True
    enable_meta_plan: bool = False
    meta_plan_apply: bool = False
    meta_plan_metric: str = "row_norm"
    meta_plan_interval: int = 200
    act_rms_threshold: float = 0.02
    min_act_samples: int = 3
    pulse_cooldown: int = 0
    gate_projected_mode: bool = False
    w3_act_rms_threshold: float = 0.02
    w3_min_update_interval: int = 0


class VBController:
    """全局步计数（CPU 上的 Python int，不引入 CUDA 同步）。

    刻意不是 nn.Module：挂到 model._vb_controller 上若是子模块，nn.Sequential
    这类容器会把它当一层去调用。
    """

    def __init__(self):
        self._global_step: int = 0

    def bump(self) -> None:
        self._global_step += 1

    @property
    def step(self) -> int:
        return self._global_step


class VirtualBlackwellAdapterV64:
    """保存各层 FP8 状态与统计。"""

    def __init__(self, margin: float = 1.0, enable_stats: bool = True, fp8_backward: bool = True,
                 fp8_min_mnk: Optional[float] = None):
        self.margin = margin
        self.enable_stats = enable_stats
        self.fp8_backward = fp8_backward
        self.fp8_min_mnk = fp8_min_mnk
        self.fp8_enabled = fp8_supported()
        self.states: Dict[str, FP8State] = {}
        self.layer_stats: Dict[str, Dict[str, int]] = {}

    def state(self, name: str) -> FP8State:
        st = self.states.get(name)
        if st is None:
            st = self.states[name] = FP8State(margin=self.margin, backward=self.fp8_backward,
                                                    min_mnk=self.fp8_min_mnk)
        return st

    def observe(self, name: str, *, refresh: bool, fp8: bool) -> None:
        d = self.layer_stats.setdefault(name, {"total": 0, "fp8": 0, "refresh": 0})
        d["total"] += 1
        d["fp8"] += int(fp8)
        d["refresh"] += int(refresh and fp8)

    def export_stats(self) -> Dict[str, Any]:
        tot = sum(d["total"] for d in self.layer_stats.values())
        f8 = sum(d["fp8"] for d in self.layer_stats.values())
        rf = sum(d["refresh"] for d in self.layer_stats.values())
        return {"fp8_enabled": self.fp8_enabled, "total_calls": tot, "fp8_calls": f8,
                "fallback_calls": tot - f8, "scale_refreshes": rf, "layers": self.layer_stats}


class VBOptimizedLinearV64(nn.Module):
    def __init__(self, base: nn.Module, adapter: VirtualBlackwellAdapterV64, controller: VBController,
                 name: str, layer_index: int, pulse_interval: int, **_legacy):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.controller = controller
        self.name = name
        self.layer_index = int(layer_index)
        self.pulse_interval = int(max(1, pulse_interval))
        self.phase = self.layer_index % self.pulse_interval
        self._fp8_ok = (adapter.fp8_enabled and base.in_features % 16 == 0
                        and base.out_features % 16 == 0)

    # nn.Linear 兼容接口（权重绑定、LECaC from_linear 等直接访问 .weight/.bias）
    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @torch._dynamo.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        step = self.controller.step
        refresh = (step % self.pulse_interval) == self.phase
        state = self.adapter.state(self.name) if self._fp8_ok else None
        # 与 accel_linear 内部用同一判定（含 M·K·N 门限），统计反映实际走 FP8 的调用
        use_fp8 = state is not None and fp8_eligible(x, self.base.weight, state)
        if self.adapter.enable_stats:
            self.adapter.observe(self.name, refresh=refresh, fp8=use_fp8)
        quant = self.base.quant_spec() if hasattr(self.base, "quant_spec") else None   # LECACLinear
        return accel_linear(x, self.base.weight, self.base.bias, quant=quant,
                            fp8=state if use_fp8 else None, fp8_refresh=refresh)

    def extra_repr(self) -> str:
        return f"fp8={self._fp8_ok}, pulse_interval={self.pulse_interval}, phase={self.phase}"


_warned_unsupported = False


def apply_virtual_blackwell_v64(model: nn.Module, config: Optional[VBConfigV64] = None,
                                skip_large_out_features: int = 20000
                                ) -> Tuple[nn.Module, VirtualBlackwellAdapterV64]:
    """原地把 nn.Linear（输出维 < skip_large_out_features，即通常跳过 lm_head）包装为 FP8 层。"""
    global _warned_unsupported
    config = config or VBConfigV64()
    if config.use_fake_int8:
        logger.warning("[Virtual Blackwell] use_fake_int8 已废弃并被忽略（现在走真 FP8 GEMM）。")
    adapter = VirtualBlackwellAdapterV64(margin=config.margin, enable_stats=config.enable_stats,
                                         fp8_backward=config.fp8_backward, fp8_min_mnk=config.fp8_min_mnk)
    if not adapter.fp8_enabled and not _warned_unsupported:
        logger.warning("[Virtual Blackwell] 当前 GPU/PyTorch 不支持 FP8 GEMM（需 sm89+，如 H100/H200），"
                       "包装层将按原精度计算，不会有加速。")
        _warned_unsupported = True

    controller = VBController()
    model._vb_controller = controller  # type: ignore[attr-defined]
    if hasattr(model, "_vb_pre_hook_handle"):
        try:
            model._vb_pre_hook_handle.remove()  # type: ignore[attr-defined]
        except Exception:
            pass
    model._vb_pre_hook_handle = model.register_forward_pre_hook(  # type: ignore[attr-defined]
        lambda _m, _i: controller.bump())

    replaced = 0

    def replace_in(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(parent.named_children()):
            full = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, VBOptimizedLinearV64):
                continue
            if isinstance(child, nn.Linear) or type(child).__name__ == "LECACLinear":
                if child.out_features >= skip_large_out_features:
                    continue
                setattr(parent, child_name, VBOptimizedLinearV64(
                    child, adapter, controller, full, replaced, config.pulse_interval))
                replaced += 1
            else:
                replace_in(child, full)

    replace_in(model)
    model._vb_replaced_linears = replaced  # type: ignore[attr-defined]
    model._vb_pulse_interval = config.pulse_interval  # type: ignore[attr-defined]
    return model, adapter


def enable_vb_optimization(model: nn.Module, config: Optional[VBConfigV64] = None) -> nn.Module:
    """便捷入口（推理/交互用）：包装模型并返回模型本身。"""
    model, adapter = apply_virtual_blackwell_v64(model, config)
    model._vb_adapter = adapter  # type: ignore[attr-defined]
    return model


def vb_stats_summary(adapter: VirtualBlackwellAdapterV64, top_k: int = 12) -> str:
    d = adapter.export_stats()
    lines = [
        f"FP8 GEMM: {'启用' if d['fp8_enabled'] else '不可用（退回原精度）'}",
        f"包装层调用: {d['total_calls']} | FP8: {d['fp8_calls']} | 原精度: {d['fallback_calls']}"
        f" | 激活 scale 刷新: {d['scale_refreshes']}",
    ]
    items = sorted(d["layers"].items(), key=lambda kv: kv[1]["total"], reverse=True)[:top_k]
    if items:
        lines.append(f"前 {len(items)} 层:")
        for name, st in items:
            lines.append(f"- {name}: total={st['total']}, fp8={st['fp8']}, refresh={st['refresh']}")
    return "\n".join(lines)


__all__ = ["VBConfigV64", "VBController", "VirtualBlackwellAdapterV64", "VBOptimizedLinearV64", "enable_vb_optimization",
           "apply_virtual_blackwell_v64", "vb_stats_summary"]
