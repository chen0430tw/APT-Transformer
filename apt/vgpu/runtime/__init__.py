# -*- coding: utf-8 -*-
"""
apt.vgpu.runtime — 训练加速（2026-12-04 重写，每个开关都对应真实机制）

* LECaC          （lecac.py）        Linear 输入按组量化并按位打包后保存给 backward：省激活显存
* Virtual VRAM   （virtual_vram.py） autograd 保存的激活异步无损 offload 到 CPU pinned 内存：省激活显存
* Virtual Blackwell（vb_integration.py）Linear 前向 GEMM 走真 FP8（sm89+，H100/H200）：提速
* 三者共用 accel_linear.py 的 autograd Function，可任意组合。

旧版实现（整张量 INT2、从不 offload 的 v1.x、无低精度计算的 VB v6.4）及 vgpu_stack / vb_global /
CompAct / real_blackwell 等模块已移至 archived/vgpu_legacy/。
"""
from apt.vgpu.runtime.accel_linear import (
    FP8State,
    QuantSpec,
    accel_linear,
    fp8_supported,
    get_accel_perf_stats,
    reset_accel_perf_stats,
)
from apt.vgpu.runtime.lecac import (
    LECACConfig,
    LECACLinear,
    get_lecac_perf_stats,
    lecac_diag_report,
    replace_linear_with_lecac,
    reset_lecac_perf_stats,
)
from apt.vgpu.runtime.lecac_warmup import LECACAlphaScheduler, update_lecac_alpha
from apt.vgpu.runtime.vb_integration import (
    VBConfigV64,
    VBOptimizedLinearV64,
    apply_virtual_blackwell_v64,
    enable_vb_optimization,
    vb_stats_summary,
)
from apt.vgpu.runtime.virtual_vram import (
    VirtualVRAMConfig,
    get_vram_perf_stats,
    reset_vram_perf_stats,
    virtual_vram,
)

__all__ = [
    "FP8State", "QuantSpec", "accel_linear", "fp8_supported",
    "get_accel_perf_stats", "reset_accel_perf_stats",
    "LECACConfig", "LECACLinear", "replace_linear_with_lecac",
    "get_lecac_perf_stats", "reset_lecac_perf_stats", "lecac_diag_report",
    "LECACAlphaScheduler", "update_lecac_alpha",
    "VBConfigV64", "VBOptimizedLinearV64", "apply_virtual_blackwell_v64",
    "enable_vb_optimization", "vb_stats_summary",
    "VirtualVRAMConfig", "virtual_vram", "get_vram_perf_stats", "reset_vram_perf_stats",
]
