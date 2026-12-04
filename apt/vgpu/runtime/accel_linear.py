# -*- coding: utf-8 -*-
"""
accel_linear — LECaC 与 Virtual Blackwell 共用的 Linear 核心
=============================================================

一个 autograd Function 同时负责两件互相独立的事：

1. forward GEMM 用什么精度（``fp8=None`` → 原精度 F.linear；``fp8=FP8State`` → 真 FP8 GEMM，
   ``torch._scaled_mm``，需要 sm89+ 且 PyTorch 提供 float8_e4m3fn）。
2. 为 backward 保存的输入激活 x 用什么形式（``quant=None`` → 原样保存；
   ``quant=QuantSpec`` → 按组对称量化并真实按位打包：INT8 1 B/值，INT4 0.5 B/值，INT2 0.25 B/值）。

backward：
    grad_input  = grad_out @ W              —— 用原始权重，精确
    grad_weight = grad_out^T @ x_saved      —— x_saved 为精确值或反量化值（可选加 LECaC 补偿噪声）
    grad_bias   = Σ grad_out

保存的只有 x（或其压缩形式），权重通过 ctx 属性引用，不经过 saved_tensors_hooks，
因此与 Virtual VRAM（激活 offload）组合时权重不会被搬运。

性能统计（``get_accel_perf_stats``）：fwd/bwd 调用次数为真实计数；耗时在 CUDA 上用
CUDA event 测量真实 GPU 时间（读取统计时才同步），在 CPU 上用 perf_counter。
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# 自然均衡常数（LECaC 补偿强度默认值）
ALPHA_4_OVER_E: float = 4.0 / math.e


# ============================================================================
# 性能统计
# ============================================================================

_STAT_KEYS = ("fwd", "bwd", "quant", "dequant", "fp8_cast")
_perf: Dict[str, float] = {}
_pending: Dict[str, List[Tuple[torch.cuda.Event, torch.cuda.Event]]] = {k: [] for k in _STAT_KEYS}
_MAX_PENDING = 4096


def _reset_perf() -> None:
    _perf.clear()
    for k in _STAT_KEYS:
        _perf[f"{k}_n"] = 0.0
        _perf[f"{k}_ms"] = 0.0
        _pending[k].clear()
    _perf.update({"saved_bytes": 0.0, "saved_full_bytes": 0.0,
                  "fp8_calls": 0.0, "fp8_fallback_calls": 0.0})


_reset_perf()


def _drain(key: str, keep: int = 0) -> None:
    """把已记录的 CUDA event 对换算成毫秒（会等待这些 event 完成）。"""
    lst = _pending[key]
    while len(lst) > keep:
        start, end = lst.pop(0)
        end.synchronize()
        _perf[f"{key}_ms"] += start.elapsed_time(end)


class _Timer:
    """统计一个区段：CUDA 上记录 event 对（不同步），CPU 上直接计时。"""
    __slots__ = ("key", "cuda", "t0", "ev0")

    def __init__(self, key: str, cuda: bool):
        self.key = key
        self.cuda = cuda

    def __enter__(self):
        _perf[f"{self.key}_n"] += 1
        if self.cuda:
            self.ev0 = torch.cuda.Event(enable_timing=True)
            self.ev0.record()
        else:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            lst = _pending[self.key]
            lst.append((self.ev0, ev1))
            if len(lst) > _MAX_PENDING:
                _drain(self.key, keep=_MAX_PENDING // 2)
        else:
            _perf[f"{self.key}_ms"] += (time.perf_counter() - self.t0) * 1000.0
        return False


def _timer(key: str, t: torch.Tensor) -> _Timer:
    return _Timer(key, t.is_cuda)


def get_accel_perf_stats() -> Dict[str, float]:
    """返回统计快照。CUDA 耗时在此处同步结算。"""
    for k in _STAT_KEYS:
        _drain(k)
    return dict(_perf)


def reset_accel_perf_stats() -> None:
    _reset_perf()


# ============================================================================
# 按组对称量化 + 按位打包
# ============================================================================

@dataclass(frozen=True)
class QuantSpec:
    """保存给 backward 的输入激活的量化方式"""
    bits: int = 8                 # 8 / 4 / 2
    group_size: int = 64          # 每组元素数（沿最后一维）；K 不能整除时退化为整行一组
    alpha: float = 0.0            # LECaC 补偿强度；0 = 不加补偿噪声
    orthogonal: bool = False      # LECaC 正交投影补偿（沿用原实现的公式）

    def __post_init__(self):
        if self.bits not in (2, 4, 8):
            raise ValueError(f"bits 必须是 2/4/8，收到 {self.bits}")


@dataclass
class QuantizedTensor:
    data: torch.Tensor            # uint8/int8 打包数据
    scale: torch.Tensor           # [M, n_groups] float32
    shape: Tuple[int, int]        # 原 2D 形状 (M, K)
    group: int
    bits: int
    dtype: torch.dtype
    pad: int                      # 打包时补的元素数

    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size() + self.scale.numel() * 4


def _group_of(K: int, group_size: int) -> int:
    return group_size if (group_size > 0 and K % group_size == 0) else K


def quantize_groupwise(x2d: torch.Tensor, bits: int, group_size: int) -> QuantizedTensor:
    """x2d [M, K] → 按组对称量化 + 打包。

    INT8/INT4：mid-tread，取值 [-qmax-1, qmax]，scale = amax/qmax。
    INT2     ：mid-rise 4 电平 {-1.5,-0.5,0.5,1.5}·s，s = amax/2（4 个电平全部可用，
               比 {-1,0,1} 三电平误差更小）。
    """
    M, K = x2d.shape
    g = _group_of(K, group_size)
    xs = x2d.detach().float().reshape(M, K // g, g)
    amax = xs.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-8)
    if bits == 2:
        scale = amax / 2.0
        q = torch.floor(xs / scale + 2.0).clamp_(0, 3).to(torch.uint8)          # 0..3
    else:
        qmax = (1 << (bits - 1)) - 1
        scale = amax / qmax
        q = torch.round(xs / scale).clamp_(-qmax - 1, qmax)
        q = (q + (qmax + 1)).to(torch.uint8) if bits == 4 else q.to(torch.int8)  # INT4 → 0..15

    flat = q.reshape(-1)
    pad = 0
    if bits == 4:
        pad = flat.numel() % 2
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        flat = flat.view(-1, 2)
        packed = flat[:, 0] | (flat[:, 1] << 4)
    elif bits == 2:
        pad = (-flat.numel()) % 4
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        flat = flat.view(-1, 4)
        packed = flat[:, 0] | (flat[:, 1] << 2) | (flat[:, 2] << 4) | (flat[:, 3] << 6)
    else:
        packed = flat
    return QuantizedTensor(packed, scale.reshape(M, K // g), (M, K), g, bits, x2d.dtype, pad)


def dequantize_groupwise(qt: QuantizedTensor) -> torch.Tensor:
    M, K = qt.shape
    p = qt.data
    if qt.bits == 4:
        q = torch.stack([p & 0xF, p >> 4], dim=1).reshape(-1)
    elif qt.bits == 2:
        q = torch.stack([p & 0x3, (p >> 2) & 0x3, (p >> 4) & 0x3, p >> 6], dim=1).reshape(-1)
    else:
        q = p
    if qt.pad:
        q = q[: q.numel() - qt.pad]
    q = q.reshape(M, K // qt.group, qt.group).float()
    scale = qt.scale.unsqueeze(-1)
    if qt.bits == 2:
        x = (q - 1.5) * scale
    elif qt.bits == 4:
        x = (q - 8.0) * scale
    else:
        x = q * scale
    return x.reshape(M, K).to(qt.dtype)


# ============================================================================
# FP8 GEMM（真实低精度计算）
# ============================================================================

FP8_MAX = 448.0  # float8_e4m3fn 最大可表示值
_fp8_support: Optional[bool] = None
_fp8_warned = False


def fp8_supported() -> bool:
    """当前环境是否能跑真 FP8 GEMM：CUDA、sm89+、torch._scaled_mm、float8_e4m3fn。"""
    global _fp8_support
    if _fp8_support is None:
        ok = (torch.cuda.is_available() and hasattr(torch, "_scaled_mm")
              and hasattr(torch, "float8_e4m3fn"))
        if ok:
            ok = torch.cuda.get_device_capability() >= (8, 9)
        _fp8_support = bool(ok)
    return _fp8_support


class FP8State:
    """单层 FP8 延迟缩放状态。

    权重 scale 每次 forward 现算（权重每步都在变，一次 amax 规约，无主机同步）；
    激活 scale 采用延迟缩放：只在 pulse 步用当前激活重新统计 amax，
    其它步沿用上次的 amax（超出部分在转换前截断到 ±448，不产生 inf）。
    """
    __slots__ = ("x_amax", "margin")

    def __init__(self, margin: float = 1.0):
        self.x_amax: Optional[torch.Tensor] = None
        self.margin = margin


def _fp8_gemm_ok(x2d: torch.Tensor, w: torch.Tensor) -> bool:
    return (x2d.is_cuda and x2d.shape[1] % 16 == 0 and w.shape[0] % 16 == 0
            and x2d.dtype in (torch.float32, torch.bfloat16, torch.float16))


def _fp8_linear_2d(x2d: torch.Tensor, w: torch.Tensor, state: FP8State, refresh: bool) -> torch.Tensor:
    e4m3 = torch.float8_e4m3fn
    with _timer("fp8_cast", x2d):
        if refresh or state.x_amax is None:
            state.x_amax = x2d.detach().abs().amax().float().clamp(min=1e-8)
        x_scale = (FP8_MAX / (state.x_amax * state.margin)).reshape(())
        w_amax = w.detach().abs().amax().float().clamp(min=1e-8)
        w_scale = (FP8_MAX / w_amax).reshape(())
        x8 = (x2d.float() * x_scale).clamp_(-FP8_MAX, FP8_MAX).to(e4m3)
        w8 = (w.float() * w_scale).clamp_(-FP8_MAX, FP8_MAX).to(e4m3)
    out_dtype = x2d.dtype
    # _scaled_mm 计算 (a·scale_a) @ (b·scale_b)，scale 为反量化系数
    out = torch._scaled_mm(x8, w8.t(), scale_a=x_scale.reciprocal(), scale_b=w_scale.reciprocal(),
                           out_dtype=out_dtype)
    if isinstance(out, tuple):  # 旧版 PyTorch 返回 (out, amax)
        out = out[0]
    _perf["fp8_calls"] += 1
    return out


# ============================================================================
# 核心 autograd Function
# ============================================================================

class AccelLinearFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                quant: Optional[QuantSpec], fp8: Optional[FP8State], fp8_refresh: bool):
        with _timer("fwd", x):
            K = x.shape[-1]
            x2d = x.reshape(-1, K)

            # ── forward GEMM ──
            if fp8 is not None and x2d.numel() > 0 and _fp8_gemm_ok(x2d, weight):
                out2d = _fp8_linear_2d(x2d, weight, fp8, fp8_refresh)
                if bias is not None:
                    out2d = out2d + bias.to(out2d.dtype)
            else:
                if fp8 is not None:
                    _perf["fp8_fallback_calls"] += 1
                out2d = F.linear(x2d, weight, bias)
            out = out2d.reshape(*x.shape[:-1], weight.shape[0])

            # ── 为 backward 保存输入 ──
            ctx.quant = quant
            ctx.x_shape = x.shape
            ctx.error_std = None
            full_bytes = x2d.numel() * x2d.element_size()
            _perf["saved_full_bytes"] += full_bytes
            if quant is not None and x2d.numel() > 0:
                with _timer("quant", x2d):
                    qt = quantize_groupwise(x2d, quant.bits, quant.group_size)
                    if quant.alpha > 0:
                        ctx.error_std = (x2d.detach().float() - dequantize_groupwise(qt).float()).std()
                ctx.qt_meta = (qt.shape, qt.group, qt.bits, qt.dtype, qt.pad)
                ctx.save_for_backward(qt.data, qt.scale)
                _perf["saved_bytes"] += qt.nbytes()
            else:
                ctx.qt_meta = None
                ctx.save_for_backward(x2d)
                _perf["saved_bytes"] += full_bytes
            ctx._weight = weight            # 不经 saved_tensors_hooks：权重不被 offload
            ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        with _timer("bwd", grad_out):
            weight = ctx._weight
            g2d = grad_out.reshape(-1, grad_out.shape[-1])
            if ctx.qt_meta is not None:
                data, scale = ctx.saved_tensors
                shape, group, bits, dtype, pad = ctx.qt_meta
                with _timer("dequant", g2d):
                    x2d = dequantize_groupwise(QuantizedTensor(data, scale, shape, group, bits, dtype, pad))
                q = ctx.quant
                if q.alpha > 0 and ctx.error_std is not None:
                    # LECaC 补偿：x_recon + N(0,1)·error_std·alpha/log(K+e)（沿用原公式）
                    with torch.no_grad():
                        scale_factor = ctx.error_std * (q.alpha / math.log(x2d.numel() + math.e))
                        x2d = x2d + torch.randn_like(x2d) * scale_factor.to(x2d.dtype)
                        if q.orthogonal:
                            go = g2d.float()
                            norm = go.norm()
                            if norm > 1e-8:
                                # 原实现：对整块张量做“去掉沿 grad_out 方向分量”的投影后加回一半
                                d_hat = go / norm
                                xf = x2d.float()
                                if xf.shape == d_hat.shape:
                                    proj = (xf * d_hat).sum()
                                    x2d = (xf + 0.5 * (xf - proj * d_hat)).to(x2d.dtype)
            else:
                (x2d,) = ctx.saved_tensors

            grad_x = grad_w = grad_b = None
            if ctx.needs_input_grad[0]:
                grad_x = g2d.mm(weight.to(g2d.dtype)).reshape(ctx.x_shape)
            if ctx.needs_input_grad[1]:
                grad_w = g2d.t().mm(x2d.to(g2d.dtype)).to(weight.dtype)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_b = g2d.sum(0)
        return grad_x, grad_w, grad_b, None, None, None


def accel_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None,
                 quant: Optional[QuantSpec] = None, fp8: Optional[FP8State] = None,
                 fp8_refresh: bool = True) -> torch.Tensor:
    """统一入口。两项都不启用时直接走 F.linear（不经自定义 Function，零额外开销）。"""
    if quant is None and fp8 is None:
        return F.linear(x, weight, bias)
    global _fp8_warned
    if fp8 is not None and not fp8_supported():
        if not _fp8_warned:
            logger.warning("[FP8] 当前 GPU/PyTorch 不支持 FP8 GEMM（需 CUDA sm89+ 与 torch._scaled_mm），"
                           "Virtual Blackwell 退回原精度计算，不会有加速。")
            _fp8_warned = True
        fp8 = None
        if quant is None:
            _perf["fp8_fallback_calls"] += 1
            return F.linear(x, weight, bias)
    return AccelLinearFunction.apply(x, weight, bias, quant, fp8, fp8_refresh)


__all__ = [
    "ALPHA_4_OVER_E", "QuantSpec", "QuantizedTensor", "quantize_groupwise", "dequantize_groupwise",
    "FP8State", "FP8_MAX", "fp8_supported", "AccelLinearFunction", "accel_linear",
    "get_accel_perf_stats", "reset_accel_perf_stats",
]
