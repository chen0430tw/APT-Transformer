#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
APT Core Module (L0 Kernel Layer)

核心层 - 包含APT的三大创新算法：
- Autopoietic Transform (自生成变换)
- DBC-DAC 优化
- Left-Spin Smooth 平滑

以及基础的训练、生成、配置系统。

使用示例：
    >>> import apt
    >>> apt.enable('lite')  # 仅加载 L0 核心
    >>> from apt.core import APTModel, APTConfig
"""

# ═══════════════════════════════════════════════════════════
# Registry System (旧代码兼容)
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.core.registry import (
            Provider,
            Registry,
            registry,
            register_provider,
            get_provider
        )
    except ImportError:
        Provider = None
        Registry = None
        registry = None
        register_provider = None
        get_provider = None
except ImportError:
    Provider = None
    Registry = None
    registry = None
    register_provider = None
    get_provider = None

# ═══════════════════════════════════════════════════════════
# Configuration System
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.core.config import config as APTConfig
    except ImportError:
        APTConfig = None
except ImportError:
    try:
        try:
            from apt.core.config import APTConfig
        except ImportError:
            APTConfig = None
    except ImportError:
        APTConfig = None

try:
    try:
        from apt.core.config import multimodal_config as MultimodalConfig
    except ImportError:
        MultimodalConfig = None
except ImportError:
    try:
        try:
            from apt.core.config import MultimodalConfig
        except ImportError:
            MultimodalConfig = None
    except ImportError:
        MultimodalConfig = None

# ═══════════════════════════════════════════════════════════
# Core Models (从迁移的 modeling/ 导入)
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.model.architectures.apt_model import APTLargeModel as APTModel
    except ImportError:
        APTModel = None
except ImportError:
    APTModel = None

try:
    try:
        from apt.model.architectures.multimodal_model import MultimodalAPTModel
    except ImportError:
        MultimodalAPTModel = None
except ImportError:
    MultimodalAPTModel = None

try:
    try:
        from apt.apt_model.modeling.embeddings import APTEmbedding
    except ImportError:
        APTEmbedding = None
except ImportError:
    APTEmbedding = None

# ═══════════════════════════════════════════════════════════
# Training System
# ═══════════════════════════════════════════════════════════
# Note: Lazy import to avoid circular dependency
train_model = None

def _get_train_model():
    """Lazy import train_model to avoid circular dependency"""
    global train_model
    if train_model is None:
        try:
            from apt.trainops.engine.trainer import train_model as _train_model
        except ImportError:
            _train_model = None
    return train_model

# ═══════════════════════════════════════════════════════════
# Generation System
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.core.generation.generator import Generator
    except ImportError:
        Generator = None
except ImportError:
    Generator = None

try:
    try:
        from apt.core.generation.evaluator import Evaluator
    except ImportError:
        Evaluator = None
except ImportError:
    Evaluator = None

# ═══════════════════════════════════════════════════════════
# Exceptions
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.core.exceptions import (
            APTError,
            ConfigError,
            ModelError,
            TrainingError
        )
    except ImportError:
        APTError = None
        ConfigError = None
        ModelError = None
        TrainingError = None
except ImportError:
    APTError = None
    ConfigError = None
    ModelError = None
    TrainingError = None

# ═══════════════════════════════════════════════════════════
# System, Hardware, and Resources
# ═══════════════════════════════════════════════════════════
try:
    try:
        from apt.core.system import (
            get_device,
            get_device_info,
            set_device,
            set_seed,
            memory_cleanup,
            get_memory_info,
            SystemInitializer,
            _initialize_common,
            device,
        )
    except ImportError:
        get_device = None
        get_device_info = None
        set_device = None
        set_seed = None
        memory_cleanup = None
        get_memory_info = None
        SystemInitializer = None
        _initialize_common = None
        device = None
except ImportError:
    get_device = None
    get_device_info = None
    set_device = None
    set_seed = None
    memory_cleanup = None
    get_memory_info = None
    SystemInitializer = None
    _initialize_common = None
    device = None

try:
    try:
        from apt.core.hardware import (
            estimate_gpu_performance,
            get_gpu_properties,
            get_all_gpu_properties,
            HardwareProfiler,
            get_hardware_profile,
            estimate_model_memory,
            check_hardware_compatibility,
            get_recommended_batch_size,
        )
    except ImportError:
        estimate_gpu_performance = None
        get_gpu_properties = None
        get_all_gpu_properties = None
        HardwareProfiler = None
        get_hardware_profile = None
        estimate_model_memory = None
        check_hardware_compatibility = None
        get_recommended_batch_size = None
except ImportError:
    estimate_gpu_performance = None
    get_gpu_properties = None
    get_all_gpu_properties = None
    HardwareProfiler = None
    get_hardware_profile = None
    estimate_model_memory = None
    check_hardware_compatibility = None
    get_recommended_batch_size = None

try:
    try:
        from apt.core.resources import (
            ResourceMonitor,
            CacheManager,
        )
    except ImportError:
        ResourceMonitor = None
        CacheManager = None
except ImportError:
    ResourceMonitor = None
    CacheManager = None

# ═══════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════
__all__ = [
    # Registry (backward compatibility)
    'Provider',
    'Registry',
    'registry',
    'register_provider',
    'get_provider',

    # Configuration
    'APTConfig',
    'MultimodalConfig',

    # Core Models
    'APTModel',
    'MultimodalAPTModel',
    'APTEmbedding',

    # Training
    'train_model',

    # Generation
    'Generator',
    'Evaluator',

    # Exceptions
    'APTError',
    'ConfigError',
    'ModelError',
    'TrainingError',

    # System
    'get_device',
    'get_device_info',
    'set_device',
    'device',
    'set_seed',
    'memory_cleanup',
    'get_memory_info',
    'SystemInitializer',
    '_initialize_common',

    # Hardware
    'estimate_gpu_performance',
    'get_gpu_properties',
    'get_all_gpu_properties',
    'HardwareProfiler',
    'get_hardware_profile',
    'estimate_model_memory',
    'check_hardware_compatibility',
    'get_recommended_batch_size',

    # Resources
    'ResourceMonitor',
    'CacheManager',
]
