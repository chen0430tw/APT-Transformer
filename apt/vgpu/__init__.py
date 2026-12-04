#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
APT vGPU Domain (Virtual Blackwell)

虚拟GPU栈：独立的GPU虚拟化和资源管理域

子模块：
- runtime: GPU运行时环境
- scheduler: GPU任务调度
- memory: GPU内存管理
- monitoring: GPU监控和性能分析

Virtual Blackwell特性：
- GPU虚拟化
- 资源隔离
- 动态调度
- 性能监控

使用示例：
    try:
        from apt.vgpu.runtime import VirtualGPU
    except (ImportError, OSError):
        VirtualGPU = None
    try:
        from apt.vgpu.scheduler import GPUScheduler
    except (ImportError, OSError):
        GPUScheduler = None
    try:
        from apt.vgpu.memory import GPUMemoryManager
    except (ImportError, OSError):
        GPUMemoryManager = None
"""

__version__ = '2.0.0-alpha'

# 主要模块导出（实现见 apt.vgpu.runtime：LECaC 激活压缩 / Virtual VRAM 激活 offload / Virtual Blackwell FP8 GEMM）
try:
    from apt.vgpu.runtime import (
        LECACConfig,
        LECACLinear,
        VBConfigV64,
        VirtualVRAMConfig,
        apply_virtual_blackwell_v64,
        enable_vb_optimization,
        fp8_supported,
        replace_linear_with_lecac,
        virtual_vram,
    )
except ImportError as _e:  # 通常是没装 torch；明确告警而不是静默
    import warnings as _w
    _w.warn(f"apt.vgpu.runtime 不可用（{_e}），加速功能全部禁用", RuntimeWarning)
    LECACConfig = None
    LECACLinear = None
    VBConfigV64 = None
    VirtualVRAMConfig = None
    apply_virtual_blackwell_v64 = None
    enable_vb_optimization = None
    fp8_supported = None
    replace_linear_with_lecac = None
    virtual_vram = None

try:
    from apt.vgpu.scheduler import (
        VGPUResourceEstimator,
        quick_estimate,
    )
except (ImportError, OSError):
    VGPUResourceEstimator = None
    quick_estimate = None

__all__ = [
    'LECACConfig', 'LECACLinear', 'replace_linear_with_lecac',
    'VirtualVRAMConfig', 'virtual_vram',
    'VBConfigV64', 'apply_virtual_blackwell_v64', 'enable_vb_optimization', 'fp8_supported',
    'VGPUResourceEstimator', 'quick_estimate',
]
