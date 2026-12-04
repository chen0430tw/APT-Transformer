# -*- coding: utf-8 -*-
"""
accel_linear — LECaC 与 Virtual Blackwell 共用的 Linear 核心
=============================================================

一个 autograd Function 同时负责两件互相独立的事：

1. GEMM 用什么精度（``fp8=None`` → 原精度；``fp8=FP8State`` → 真 FP8 GEMM，``torch._scaled_mm``，
   需要 sm89+。forward 与 backward 的三个 GEMM 都可走 FP8，见下方 FP8 一节）。
2. 为 backward 保存的输入激活 x 用什么形式（``quant=None`` → 原样保存；
   ``quant=QuantSpec`` → 按组对称量化并真实按位打包：INT8 1 B/值，INT4 0.5 B/值，INT2 0.25 B/值）。

backward（原精度路径）：
    grad_input  = grad_out @ W              —— 用原始权重，精确
    grad_weight = grad_out^T @ x_saved      —— x_saved 为精确值或反量化值（可选加 LECaC 补偿噪声）
    grad_bias   = Σ grad_out
FP8 路径下 grad_input / grad_weight 改为 e5m2 × e4m3 的 FP8 GEMM。

保存的只有 x（或其压缩形式），权重通过 ctx 属性引用，不经过 saved_tensors_hooks，
因此与 Virtual VRAM（激活 offload）组合时权重不会被搬运。

性能统计（``get_accel_perf_stats``）：fwd/bwd 调用次数为真实计数；耗时在 CUDA 上用
CUDA event 测量真实 GPU 时间（读取统计时才同步），在 CPU 上用 perf_counter。
"""
from __future__ import annotations

import logging
import math
import os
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
                  "fp8_calls": 0.0, "fp8_bwd_calls": 0.0, "fp8_fallback_calls": 0.0})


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
#
# 三个 GEMM 全部走 FP8（与 Transformer Engine / torchao 的 tensorwise 配方一致）：
#   forward   out    = x8 (e4m3) @ W8ᵀ (e4m3)
#   backward  grad_x = g8 (e5m2) @ W8  (e4m3)
#             grad_w = g8ᵀ(e5m2) @ x8  (e4m3)
# torch._scaled_mm 要求第一个矩阵行主序、第二个列主序，因此 forward 时就把 x8、W8 的转置副本
# 一起产出（转置在同一个融合 kernel 里完成）。为 backward 保存的激活是 x8ᵀ（1 字节/值）。
#
# 缩放：W 与 grad 每次现算 amax（current scaling）；x 用延迟缩放（只在 pulse 步刷新 amax）。
# 转换（amax / scale / clamp / cast / 转置）用 torch.compile 融合；编译不可用时退回逐算子实现并告警。

FP8_MAX = 448.0     # float8_e4m3fn 最大可表示值
E5M2_MAX = 57344.0  # float8_e5m2 最大可表示值
_fp8_support: Optional[bool] = None
_fp8_warned = False
_ALLOW_CPU_FP8 = False   # 仅供测试：允许在 CPU 上走 FP8 路径（torch._scaled_mm 有 CPU 实现）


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


# 默认门限：M·K·N 低于此值的 GEMM 走原精度。按 B200（NGC torch 2.14，TF32 开）实测的盈亏点设定：
#   fp32(TF32) 输入：全 FP8 前向+反向 2^36 → 0.86x，2^37 → 1.41x，2^39 → 2.08x，2^40 → 2.50x
#   bf16/fp16 输入：2^37 → 0.82x，2^39 → 1.03x，2^40 → 1.43x
# 小矩阵上每次调用约 0.2 ms 的 CPU 开销（编译转换函数的调用、autograd Function）远大于 GEMM 本身，
# 且 _scaled_mm 在小矩阵上也不比 F.linear 快，因此不走 FP8。
DEFAULT_FP8_MIN_MNK = int(2 ** 36.5)      # fp32 输入（盈亏点约 2^36.3）
DEFAULT_FP8_MIN_MNK_LOWP = 2 ** 39       # bf16 / fp16 输入


def _default_min_mnk(dtype: torch.dtype) -> float:
    return DEFAULT_FP8_MIN_MNK if dtype == torch.float32 else DEFAULT_FP8_MIN_MNK_LOWP


class FP8State:
    """单层 FP8 状态。

    x_amax   : 激活的延迟 amax（pulse 步刷新）
    w_cache  : (weight._version, data_ptr, w8, w8ᵀ, w_inv)，权重未被修改时复用其 FP8 副本
               （梯度累积、推理时同一权重会被多次 forward）
    backward : backward 两个 GEMM 是否也走 FP8
    min_mnk  : M·K·N 小于此值时整层本次调用走原精度；None = 按输入 dtype 取默认门限
    """
    __slots__ = ("x_amax", "margin", "w_cache", "backward", "min_mnk")

    def __init__(self, margin: float = 1.0, backward: bool = True,
                 min_mnk: Optional[float] = None):
        self.x_amax: Optional[torch.Tensor] = None
        self.margin = margin
        self.w_cache = None
        self.backward = backward
        self.min_mnk = min_mnk


# ── 融合转换 kernel ──────────────────────────────────────────────────────────

def _cast_impl(t: torch.Tensor, amax: Optional[torch.Tensor], margin: float, fmax: float,
               dtype: torch.dtype, want_n: bool, want_t: bool):
    """t → (t8 行主序 | None, t8ᵀ 行主序 | None, 反量化系数, amax)。amax 为 None 时现算。"""
    if amax is None:
        amax = t.detach().abs().amax().float().clamp(min=1e-12)
    scale = fmax / (amax * margin)
    t8 = (t.detach().float() * scale).clamp(-fmax, fmax).to(dtype)
    n = t8 if want_n else None
    tt = t8.t().contiguous() if want_t else None
    return n, tt, scale.reciprocal(), amax


# 每个调用点一个固定签名的入口（不同的 dtype / 是否转置 / 是否现算 amax 是常量），
# 这样每个入口最多因输入 dtype 不同编译 2~3 次，不会撞上 dynamo 的 recompile_limit。
_E4M3 = torch.float8_e4m3fn
_E5M2 = torch.float8_e5m2


def _cx_refresh_t(t, margin: float):
    return _cast_impl(t, None, margin, FP8_MAX, _E4M3, True, True)


def _cx_refresh(t, margin: float):
    return _cast_impl(t, None, margin, FP8_MAX, _E4M3, True, False)


def _cx_stale_t(t, amax, margin: float):
    return _cast_impl(t, amax, margin, FP8_MAX, _E4M3, True, True)


def _cx_stale(t, amax, margin: float):
    return _cast_impl(t, amax, margin, FP8_MAX, _E4M3, True, False)


def _cw_t(t):
    return _cast_impl(t, None, 1.0, FP8_MAX, _E4M3, True, True)


def _cw(t):
    return _cast_impl(t, None, 1.0, FP8_MAX, _E4M3, True, False)


def _cg_nt(t):
    return _cast_impl(t, None, 1.0, E5M2_MAX, _E5M2, True, True)


def _cg_n(t):
    return _cast_impl(t, None, 1.0, E5M2_MAX, _E5M2, True, False)


def _cg_t(t):
    return _cast_impl(t, None, 1.0, E5M2_MAX, _E5M2, False, True)


_compile_enabled = os.environ.get("APT_FP8_COMPILE", "1") != "0"
_compiled: Dict[object, object] = {}


def _run(fn, *args):
    """调用融合版本（torch.compile），失败时整体退回逐算子实现并告警一次。"""
    global _compile_enabled
    t = args[0]
    if _compile_enabled and t.is_cuda:
        try:
            c = _compiled.get(fn)
            if c is None:
                c = _compiled[fn] = torch.compile(fn, dynamic=True, fullgraph=True)
            return c(*args)
        except Exception as e:  # 没有 triton / 编译器等
            _compile_enabled = False
            logger.warning(f"[FP8] torch.compile 融合转换不可用（{type(e).__name__}: {e}），"
                           f"退回逐算子转换，FP8 开销会明显变大。")
    return fn(*args)


def _cast_x(x2d, amax, margin, want_t):
    x = x2d.detach()
    if amax is None:
        return _run(_cx_refresh_t if want_t else _cx_refresh, x, margin)
    return _run(_cx_stale_t if want_t else _cx_stale, x, amax, margin)


def _cast_w(w, want_t):
    return _run(_cw_t if want_t else _cw, w.detach())


def _cast_g(g2d, want_n, want_t):
    fn = _cg_nt if (want_n and want_t) else (_cg_n if want_n else _cg_t)
    return _run(fn, g2d.detach())


def _mm(a8, b8, a_inv, b_inv, out_dtype):
    out = torch._scaled_mm(a8, b8, scale_a=a_inv, scale_b=b_inv, out_dtype=out_dtype)
    return out[0] if isinstance(out, tuple) else out   # 旧版 PyTorch 返回 (out, amax)


def fp8_eligible(x: torch.Tensor, w: torch.Tensor, state: FP8State) -> bool:
    """这次调用是否走 FP8：设备/dtype/16 对齐，且 M·K·N 达到门限（x 可为任意前导维）。"""
    K = x.shape[-1]
    if K == 0 or not (x.is_cuda or _ALLOW_CPU_FP8):
        return False
    M = x.numel() // K
    N = w.shape[0]
    return (M > 0 and K % 16 == 0 and N % 16 == 0
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and float(M) * K * N >= (state.min_mnk if state.min_mnk is not None
                                     else _default_min_mnk(x.dtype)))


def _weight_fp8(w: torch.Tensor, state: FP8State, want_t: bool):
    key = (w._version, w.data_ptr(), w.shape, want_t)
    c = state.w_cache
    if c is not None and c[0] == key:
        return c[1], c[2], c[3]
    w8, w8t, w_inv, _ = _cast_w(w, want_t)
    state.w_cache = (key, w8, w8t, w_inv)
    return w8, w8t, w_inv


def _fp8_forward(x2d: torch.Tensor, w: torch.Tensor, state: FP8State, refresh: bool, want_xt: bool):
    """返回 (out, x8ᵀ|None, x_inv, w8ᵀ|None, w_inv)。"""
    amax = None if (refresh or state.x_amax is None) else state.x_amax
    x8, x8t, x_inv, amax = _cast_x(x2d, amax, state.margin, want_xt)
    state.x_amax = amax
    w8, w8t, w_inv = _weight_fp8(w, state, want_t=state.backward)
    out = _mm(x8, w8.t(), x_inv, w_inv, x2d.dtype)
    _perf["fp8_calls"] += 1
    return out, x8t, x_inv, w8t, w_inv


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
            M = x2d.shape[0]

            # ── forward GEMM ──
            use8 = fp8 is not None and M > 0 and fp8_eligible(x2d, weight, fp8)
            # backward 走 FP8 需要 M 也是 16 的倍数（grad_w 的内积维是 M）
            bwd8 = use8 and fp8.backward and M % 16 == 0
            x8t = x_inv = w8t = w_inv = None
            if use8:
                want_xt = bwd8 and quant is None and weight.requires_grad
                out2d, x8t, x_inv, w8t, w_inv = _fp8_forward(x2d, weight, fp8, fp8_refresh, want_xt)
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
            ctx.bwd8 = bwd8
            ctx.w8t, ctx.w_inv, ctx.x_inv = w8t, w_inv, x_inv
            full_bytes = x2d.numel() * x2d.element_size()
            _perf["saved_full_bytes"] += full_bytes
            if quant is not None and M > 0:
                with _timer("quant", x2d):
                    qt = quantize_groupwise(x2d, quant.bits, quant.group_size)
                    if quant.alpha > 0:
                        ctx.error_std = (x2d.detach().float() - dequantize_groupwise(qt).float()).std()
                ctx.saved_kind = "quant"
                ctx.qt_meta = (qt.shape, qt.group, qt.bits, qt.dtype, qt.pad)
                ctx.save_for_backward(qt.data, qt.scale)
                _perf["saved_bytes"] += qt.nbytes()
            elif x8t is not None:
                ctx.saved_kind = "fp8"          # x8ᵀ：FP8，1 字节/值
                ctx.save_for_backward(x8t)
                _perf["saved_bytes"] += x8t.numel()
            else:
                ctx.saved_kind = "full"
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
            need_x = ctx.needs_input_grad[0]
            need_w = ctx.needs_input_grad[1]
            grad_x = grad_w = grad_b = None

            x2d = x8t = None
            if ctx.saved_kind == "quant":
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
            elif ctx.saved_kind == "fp8":
                (x8t,) = ctx.saved_tensors
            else:
                (x2d,) = ctx.saved_tensors

            if ctx.bwd8 and (need_x or (need_w and x8t is not None)):
                # grad 用 e5m2（动态范围大），每次现算 amax
                g8, g8t, g_inv, _ = _cast_g(g2d, need_x, need_w and x8t is not None)
                _perf["fp8_bwd_calls"] += 1
                if need_x:
                    grad_x = _mm(g8, ctx.w8t.t(), g_inv, ctx.w_inv, g2d.dtype).reshape(ctx.x_shape)
                if need_w and x8t is not None:
                    wdt = weight.dtype if weight.dtype in (torch.float32, torch.bfloat16, torch.float16) \
                        else torch.float32
                    grad_w = _mm(g8t, x8t.t(), g_inv, ctx.x_inv, wdt).to(weight.dtype)

            if need_x and grad_x is None:
                grad_x = g2d.mm(weight.to(g2d.dtype)).reshape(ctx.x_shape)
            if need_w and grad_w is None:
                grad_w = g2d.t().mm(x2d.to(g2d.dtype)).to(weight.dtype)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_b = g2d.sum(0)
            ctx.w8t = ctx.w_inv = ctx.x_inv = None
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
    if fp8 is not None and not fp8_eligible(x, weight, fp8):
        # 未达门限 / 不对齐：不进自定义 Function，避免它的额外开销
        _perf["fp8_fallback_calls"] += 1
        fp8 = None
        if quant is None:
            return F.linear(x, weight, bias)
    return AccelLinearFunction.apply(x, weight, bias, quant, fp8, fp8_refresh)


__all__ = [
    "ALPHA_4_OVER_E", "QuantSpec", "QuantizedTensor", "quantize_groupwise", "dequantize_groupwise",
    "FP8State", "FP8_MAX", "E5M2_MAX", "DEFAULT_FP8_MIN_MNK", "DEFAULT_FP8_MIN_MNK_LOWP", "fp8_supported", "fp8_eligible", "AccelLinearFunction", "accel_linear",
    "get_accel_perf_stats", "reset_accel_perf_stats",
]
