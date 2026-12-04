# -*- coding: utf-8 -*-
"""
Virtual VRAM — 激活值无损 offload 到 CPU pinned 内存（v2.0，2026-12-04 重写）
==========================================================================

机制（torch.autograd.graph.saved_tensors_hooks）：
  * forward：autograd 每保存一个张量，pack_hook 在专用 D2H CUDA 流上把它异步拷到
    pinned 内存（record_stream 保证源显存不会被提前复用），GPU 上的激活随后可被释放。
  * backward：unpack_hook 取回张量；开启预取时，在专用 H2D 流上提前把接下来要用的
    （forward 中更早保存的）若干张量搬回 GPU，CUDA event 与计算流同步，全程无主机同步。
  * 只做无损搬运，不量化。

跳过（不 offload）：非 CUDA 张量、大小不在 [min_tensor_bytes, max_tensor_bytes] 内、
  nn.Parameter 以及 Parameter 的视图（如 W.t()）——参数常驻 GPU，搬运只会白白消耗带宽。

v1.x 的问题（重写原因）：跳过条件“grad_fn 上游有 AccumulateGrad”命中几乎所有激活
（Linear/LayerNorm 的输出都满足），实测一个张量都没 offload，只有开销。

接口保持不变（pretrain_quickcook / va100 依赖）：VirtualVRAMConfig 的全部字段照收；
块/分页/Arc/弱引用/嵌套/量化等旧字段已无独立实现，开启时只打一次提示。
本模块只依赖 torch（va100 通过文件路径直接加载它）。

用法：
    cfg = VirtualVRAMConfig(min_tensor_bytes=1 << 20, enable_prefetch=True)
    with virtual_vram(cfg):
        loss = model(x).loss
        loss.backward()
"""
from __future__ import annotations

import logging
import math
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

NATURAL_EQUILIBRIUM_CONSTANT: float = 4.0 / math.e

# ── 统计（键名与 v1.x 一致，pretrain_quickcook 的 [PerfTrack] 读取它们） ──
_vram_perf: Dict[str, float] = {}
_STAT_NAMES = ("pack_n", "pack_bytes", "pack_ms", "skip_n", "dedup_n", "unpack_n", "unpack_bytes",
               "prefetch_issued", "prefetch_hit", "prefetch_miss")


def reset_vram_perf_stats() -> None:
    for k in _STAT_NAMES:
        _vram_perf[k] = 0.0


reset_vram_perf_stats()


def get_vram_perf_stats() -> Dict[str, float]:
    """pack_* = 实际 D2H 的次数/字节/CPU 侧提交耗时；unpack_* = 取回次数/字节；
    prefetch_hit/miss = backward 取回时是否已被预取；dedup_n = 同一张量被多次保存时的去重次数。"""
    return dict(_vram_perf)


@dataclass
class VirtualVRAMConfig:
    enabled: bool = True
    min_tensor_bytes: int = 5 << 20        # 小于此大小不 offload
    max_tensor_bytes: int = 50 << 20       # 大于此大小不 offload；0 = 不限
    enable_prefetch: bool = False          # backward 中提前 H2D
    prefetch_cache_size: int = 5           # 提前搬回的张量个数
    verbose: bool = False
    debug: bool = False
    max_cache_entries: int = 200           # 去重表上限（兜底）

    # ── 以下为 v1.x 字段：照收以保持接口兼容，已无独立实现 ──
    enable_nested_v16: bool = False
    nested_block_size: int = 64
    nested_quantization_bits: int = 8
    enable_block_offload: bool = False
    block_size: int = 64
    enable_quantization: bool = False
    quantization_bits: int = 8
    enable_arc_memory: bool = False
    enable_weak_refs: bool = False
    gc_interval_ms: int = 1000
    arc_drop_threshold: int = 10
    enable_paged_memory: bool = False
    page_size: int = 2 << 20
    max_pages: int = 1000
    page_cache_size: int = 100
    min_storage_bytes: int = 0


_LEGACY_FLAGS = ("enable_block_offload", "enable_quantization", "enable_arc_memory",
                 "enable_weak_refs", "enable_paged_memory")
_legacy_warned = False


def _warn_legacy(cfg: VirtualVRAMConfig) -> None:
    global _legacy_warned
    on = [f for f in _LEGACY_FLAGS if getattr(cfg, f)]
    if on and not _legacy_warned:
        logger.warning("[VirtualVRAM] 以下 v1.x 选项已无独立实现，已忽略（统一走无损 offload）：%s", ", ".join(on))
        _legacy_warned = True


class _Packed:
    """一个被 offload 的张量。CPU 副本在对象存活期间一直保留（retain_graph 时可重复取回）。"""
    __slots__ = ("cpu", "device", "d2h_event", "gpu", "h2d_event", "pending", "idx", "nbytes",
                 "src_ref", "src_version", "__weakref__")

    def __init__(self, cpu: torch.Tensor, device: torch.device, d2h_event, idx: int, nbytes: int):
        self.cpu = cpu
        self.device = device
        self.d2h_event = d2h_event
        self.gpu: Optional[torch.Tensor] = None
        self.h2d_event = None
        self.pending = 1          # 还有几个 autograd 消费者要取回它
        self.idx = idx
        self.nbytes = nbytes
        self.src_ref = None
        self.src_version = -1


class _Streams:
    def __init__(self):
        self._d2h: Dict[int, torch.cuda.Stream] = {}
        self._h2d: Dict[int, torch.cuda.Stream] = {}

    def d2h(self, device: torch.device) -> torch.cuda.Stream:
        i = device.index if device.index is not None else torch.cuda.current_device()
        if i not in self._d2h:
            self._d2h[i] = torch.cuda.Stream(device=i)
        return self._d2h[i]

    def h2d(self, device: torch.device) -> torch.cuda.Stream:
        i = device.index if device.index is not None else torch.cuda.current_device()
        if i not in self._h2d:
            self._h2d[i] = torch.cuda.Stream(device=i)
        return self._h2d[i]


def _is_param_like(t: torch.Tensor) -> bool:
    """nn.Parameter / requires_grad 的叶子张量 / 它们的视图。"""
    if t.requires_grad and t.grad_fn is None:
        return True
    base = t._base
    return base is not None and base.requires_grad and base.grad_fn is None


@contextmanager
def virtual_vram(cfg: VirtualVRAMConfig):
    if not cfg.enabled or not torch.cuda.is_available():
        yield
        return
    _warn_legacy(cfg)

    min_b = int(cfg.min_tensor_bytes)
    max_b = int(cfg.max_tensor_bytes)
    prefetch_n = int(cfg.prefetch_cache_size) if cfg.enable_prefetch else 0
    streams = _Streams()
    order: Dict[int, "weakref.ReferenceType[_Packed]"] = {}   # pack 序号 → _Packed（弱引用）
    dedup: Dict[Tuple, "weakref.ReferenceType[_Packed]"] = {}
    counter = [0]
    log = logger.info if cfg.verbose else None

    def _key(t: torch.Tensor) -> Tuple:
        return (t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset())

    def _forget(idx: int, key: Tuple):
        def cb(_ref):
            order.pop(idx, None)
            r = dedup.get(key)
            if r is not None and r() is None:
                dedup.pop(key, None)
        return cb

    def _issue_prefetch(p: _Packed) -> None:
        h2d = streams.h2d(p.device)
        h2d.wait_event(p.d2h_event)
        with torch.cuda.stream(h2d):
            p.gpu = p.cpu.to(p.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(h2d)
        p.h2d_event = ev
        _vram_perf["prefetch_issued"] += 1

    def pack_hook(t: torch.Tensor) -> Any:
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return t
        nbytes = t.numel() * t.element_size()
        if nbytes < min_b or (max_b > 0 and nbytes > max_b) or _is_param_like(t):
            _vram_perf["skip_n"] += 1
            return t

        key = _key(t)
        ref = dedup.get(key)
        hit = ref() if ref is not None else None
        if hit is not None:
            src = hit.src_ref() if hit.src_ref is not None else None
            if src is t and t._version == hit.src_version:
                hit.pending += 1
                _vram_perf["dedup_n"] += 1
                return hit

        t0 = time.perf_counter()
        cur = torch.cuda.current_stream(t.device)
        d2h = streams.d2h(t.device)
        d2h.wait_stream(cur)
        cpu = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
        with torch.cuda.stream(d2h):
            cpu.copy_(t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(d2h)
        t.record_stream(d2h)   # 拷贝完成前，源显存不会被分配器复用

        idx = counter[0]
        counter[0] += 1
        p = _Packed(cpu, t.device, ev, idx, nbytes)
        try:
            p.src_ref = weakref.ref(t)
            p.src_version = t._version
            if len(dedup) < cfg.max_cache_entries:
                dedup[key] = weakref.ref(p)
        except TypeError:
            pass
        order[idx] = weakref.ref(p, _forget(idx, key))

        _vram_perf["pack_n"] += 1
        _vram_perf["pack_bytes"] += nbytes
        _vram_perf["pack_ms"] += (time.perf_counter() - t0) * 1000.0
        if cfg.debug:
            logger.info("[VirtualVRAM] pack #%d %s %s %.2fMB", idx, tuple(t.shape), t.dtype, nbytes / 2**20)
        return p

    def unpack_hook(p: Any) -> torch.Tensor:
        if not isinstance(p, _Packed):
            return p
        cur = torch.cuda.current_stream(p.device)
        if p.gpu is not None:
            cur.wait_event(p.h2d_event)
            out = p.gpu
            out.record_stream(cur)
            if prefetch_n:
                _vram_perf["prefetch_hit"] += 1
        else:
            cur.wait_event(p.d2h_event)
            out = p.cpu.to(p.device, non_blocking=True)
            if prefetch_n:
                _vram_perf["prefetch_miss"] += 1
        _vram_perf["unpack_n"] += 1
        _vram_perf["unpack_bytes"] += p.nbytes

        p.pending -= 1
        if p.pending <= 0:
            p.gpu = None          # 最后一个消费者取走后释放预取副本；CPU 副本保留以支持 retain_graph
            p.h2d_event = None

        # backward 基本按 pack 的逆序取回：为更早 pack 的若干张量提前发起 H2D
        if prefetch_n:
            issued, j, floor = 0, p.idx - 1, p.idx - 1 - prefetch_n * 8
            while issued < prefetch_n and j >= 0 and j > floor:
                r = order.get(j)
                q = r() if r is not None else None
                if q is not None and q.pending > 0:
                    if q.gpu is None:
                        _issue_prefetch(q)
                    issued += 1
                j -= 1
        if cfg.debug:
            logger.info("[VirtualVRAM] unpack #%d", p.idx)
        return out

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield
    if log:
        s = _vram_perf
        log("[VirtualVRAM] offload %d 个张量 %.1fMB，跳过 %d，取回 %d（预取命中 %d / 未命中 %d）",
            int(s["pack_n"]), s["pack_bytes"] / 2**20, int(s["skip_n"]), int(s["unpack_n"]),
            int(s["prefetch_hit"]), int(s["prefetch_miss"]))


__all__ = ["VirtualVRAMConfig", "virtual_vram", "get_vram_perf_stats", "reset_vram_perf_stats",
           "NATURAL_EQUILIBRIUM_CONSTANT"]
