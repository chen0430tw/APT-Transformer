# lecac.py
# -*- coding: utf-8 -*-
"""
LECAC — Linear 层激活压缩（输入按组量化保存，backward 反量化计算权重梯度）
===========================================================================

Forward : 输出用原始输入精确计算；为 backward 保存的输入 x 按组对称量化并按位打包。
Backward: grad_input = grad_out @ W（精确）；grad_weight = grad_out^T @ dequant(x)
          （可选 LECaC 补偿噪声：+ N(0,1)·error_std·alpha/log(K+e)）。

真实显存（保存的 x，含 per-group fp32 scale，group=64）：
    INT8 ≈ 0.27×fp32   INT4 ≈ 0.14×fp32   INT2 ≈ 0.08×fp32
实测权重梯度保真度（claude4 小模型激活，对比精确梯度的余弦）：
    INT8 ≈ 1.000       INT4 ≈ 0.99        INT2 ≈ 0.8–0.93  ← 训练会明显变慢，启用时会告警
补偿噪声（alpha>0）实测对保真度无改善，保留为可选项。

2026-12-04 重写：旧实现为整张量单 scale 的 INT2（实测 grad_weight 余弦 0.36）、INT2 值存于 int8
（实际只省 1/4 而非宣称的 1/16）、backward 统计从未计数。接口保持不变（pretrain_quickcook 依赖）。

用法：
    from apt.vgpu.runtime.lecac import replace_linear_with_lecac
    replace_linear_with_lecac(model, bits=4, skip_names=("lm_head",))
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from apt.vgpu.runtime.accel_linear import (
    ALPHA_4_OVER_E,
    QuantSpec,
    accel_linear,
    get_accel_perf_stats,
    reset_accel_perf_stats,
)

logger = logging.getLogger(__name__)

_ALPHA_4_OVER_E: float = ALPHA_4_OVER_E  # 兼容旧名
DEFAULT_GROUP_SIZE = 64
_int2_warned = False


# ============================================================================
# 性能统计（键名与旧版一致：fwd_n / fwd_ms / bwd_n / bwd_ms）
# ============================================================================

def get_lecac_perf_stats() -> Dict[str, float]:
    """fwd/bwd 为真实调用次数；*_ms 在 CUDA 上为 CUDA event 测得的 GPU 时间（此处同步结算）。"""
    return get_accel_perf_stats()


def reset_lecac_perf_stats() -> None:
    reset_accel_perf_stats()


def lecac_diag_report(steps: int = 1) -> str:
    s = get_accel_perf_stats()
    n_f, n_b = max(s["fwd_n"], 1), max(s["bwd_n"], 1)
    ratio = s["saved_bytes"] / s["saved_full_bytes"] if s["saved_full_bytes"] else 0.0
    return "\n".join([
        "=" * 60,
        f"[LECaC] 诊断  ({steps} 步, {int(s['fwd_n'])} fwd, {int(s['bwd_n'])} bwd)",
        "=" * 60,
        f"  forward 合计  : {s['fwd_ms']:9.2f}ms / {s['fwd_ms'] / n_f:.3f}ms 每次",
        f"    其中量化    : {s['quant_ms']:9.2f}ms",
        f"  backward 合计 : {s['bwd_ms']:9.2f}ms / {s['bwd_ms'] / n_b:.3f}ms 每次",
        f"    其中反量化  : {s['dequant_ms']:9.2f}ms",
        f"  保存激活      : {s['saved_bytes'] / 2**20:.1f}MB（未压缩 {s['saved_full_bytes'] / 2**20:.1f}MB，"
        f"{ratio:.2f}×）",
        "=" * 60,
    ])


# ============================================================================
# 旧版整张量量化原语（保留供旧测试使用；LECACLinear 不再使用它们）
# ============================================================================

def quantize_int2_symmetric(x: torch.Tensor):
    if x.numel() == 0:
        return x.to(torch.int8), torch.tensor(1.0, device=x.device, dtype=torch.float32)
    with torch.no_grad():
        scale = torch.clamp(x.abs().max(), min=1e-6)
        return (x / scale).round().clamp(-2, 1).to(torch.int8), scale


def dequantize_int2_symmetric(x_int2: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x_int2.float() * scale


def quantize_int4_symmetric(x: torch.Tensor):
    if x.numel() == 0:
        return x.to(torch.int8), torch.tensor(1.0, device=x.device, dtype=torch.float32)
    with torch.no_grad():
        scale = torch.clamp(x.abs().max() / 7.0, min=1e-6)
        return (x / scale).round().clamp(-8, 7).to(torch.int8), scale


def dequantize_int4_symmetric(x_int4: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x_int4.float() * scale


# ============================================================================
# nn.Module
# ============================================================================

@dataclass
class LECACConfig:
    """LECAC 超参数"""
    bits: int = 2                       # 8 / 4 / 2
    alpha: float = _ALPHA_4_OVER_E      # 补偿强度；0 = 不加补偿噪声
    orthogonal: bool = False            # 正交投影补偿
    group_size: int = DEFAULT_GROUP_SIZE


def _warn_bits(bits: int) -> None:
    global _int2_warned
    if bits == 2 and not _int2_warned:
        logger.warning("[LECAC] INT2 激活压缩：实测权重梯度余弦仅约 0.8–0.93（INT4≈0.99，INT8≈1.000），"
                       "收敛会明显变慢。显存允许时建议 --lecac-bits 4 或 8。")
        _int2_warned = True


class LECACLinear(nn.Module):
    """可直接替换 nn.Linear；参数名 weight/bias 与 nn.Linear 相同（state_dict 兼容）。

    ``alpha`` 是普通属性，可在训练中修改（lecac_warmup.update_lecac_alpha）。
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 bits: int = 2, alpha: float = _ALPHA_4_OVER_E, orthogonal: bool = False,
                 group_size: int = DEFAULT_GROUP_SIZE, device=None, dtype=None):
        super().__init__()
        if bits not in (2, 4, 8):
            raise ValueError(f"bits 必须是 2/4/8，收到 {bits}")
        _warn_bits(bits)
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.alpha = alpha
        self.orthogonal = orthogonal
        self.group_size = group_size
        factory = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory))
        self.bias = nn.Parameter(torch.empty(out_features, **factory)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 与 nn.Linear 相同的初始化
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.weight.shape[1]
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def quant_spec(self) -> QuantSpec:
        return QuantSpec(bits=self.bits, group_size=self.group_size,
                         alpha=float(self.alpha), orthogonal=self.orthogonal)

    @torch._dynamo.disable
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return accel_linear(input, self.weight, self.bias, quant=self.quant_spec())

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, bits={self.bits}, "
                f"group={self.group_size}, alpha={self.alpha:.4f}, orth={self.orthogonal}")

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int = 2, alpha: float = _ALPHA_4_OVER_E,
                    orthogonal: bool = False, group_size: int = DEFAULT_GROUP_SIZE) -> "LECACLinear":
        """从 nn.Linear 构造，共享原 Parameter 对象（不复制，优化器/权重绑定保持有效）。"""
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        _warn_bits(bits)
        if bits not in (2, 4, 8):
            raise ValueError(f"bits 必须是 2/4/8，收到 {bits}")
        layer.in_features = linear.in_features
        layer.out_features = linear.out_features
        layer.bits = bits
        layer.alpha = alpha
        layer.orthogonal = orthogonal
        layer.group_size = group_size
        layer.weight = linear.weight
        layer.bias = linear.bias
        return layer


def replace_linear_with_lecac(model: nn.Module, bits: int = 2, alpha: float = _ALPHA_4_OVER_E,
                              orthogonal: bool = False, skip_names: tuple = (),
                              group_size: int = DEFAULT_GROUP_SIZE) -> nn.Module:
    """递归把 nn.Linear 替换为 LECACLinear（原地）。

    skip_names: 子模块名前缀，如 ("lm_head",)。
    遇到 Virtual Blackwell 包装层时替换其内部 ``base``，两者组合生效（FP8 forward + 压缩保存）。
    """
    try:
        from apt.vgpu.runtime.vb_integration import VBOptimizedLinearV64 as _VBLinear
    except ImportError:
        _VBLinear = None  # type: ignore[assignment,misc]

    kw = dict(bits=bits, alpha=alpha, orthogonal=orthogonal, group_size=group_size)
    for name, module in list(model.named_children()):
        if any(name.startswith(s) for s in skip_names):
            continue
        if _VBLinear is not None and isinstance(module, _VBLinear):
            if isinstance(module.base, nn.Linear):
                module.base = LECACLinear.from_linear(module.base, **kw)
        elif isinstance(module, nn.Linear):
            setattr(model, name, LECACLinear.from_linear(module, **kw))
        else:
            replace_linear_with_lecac(module, skip_names=skip_names, **kw)
    return model


__all__ = [
    "quantize_int2_symmetric", "dequantize_int2_symmetric",
    "quantize_int4_symmetric", "dequantize_int4_symmetric",
    "LECACConfig", "LECACLinear", "replace_linear_with_lecac",
    "_ALPHA_4_OVER_E", "DEFAULT_GROUP_SIZE",
    "reset_lecac_perf_stats", "get_lecac_perf_stats", "lecac_diag_report",
]
