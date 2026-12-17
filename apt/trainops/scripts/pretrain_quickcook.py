#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
APT 速食预训练脚本 (QuickCook Pretraining)

将 C4(en) + Chinese-C4(zh) + FineWeb + HLBD 等数据集混合进行预训练。
可选启用 Wikipedia / arXiv / GitHub Code 数据集。
通过数据稀释 (data dilution) 的方式让模型同时学习英文、中文、代码和学术文本。

分词器采用参考 DeepSeek/Qwen 的 Byte-Level BPE 方案:
  - 使用 HuggingFace tokenizers 库从混合语料自动训练
  - 支持自动扩词: 先加载基础分词器, 再用新语料增量训练合并新词

分布式训练支持:
  - torchrun DDP (默认)
  - DeepSpeed ZeRO-2/3
  - PyTorch FSDP
  - SLURM 集群兼容

持续课程学习 (Curriculum Hot-Swap):
  训练中途可通过修改 datasets/ 目录下的 curriculum.json 热切换数据集,
  无需停机重启。训练器每 N 步自动检查该文件。

用法:
    # 单机 4 卡 DDP (指定模型架构)
    torchrun --nproc_per_node=4 -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/quickcook_output --model-arch apt --epochs 3

    # 使用 Claude4 架构 + 指定缓存到 work 目录
    torchrun --nproc_per_node=4 -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/output --model-arch claude4 --cache-dir $WORK/.cache

    # 多机 (SLURM) — 进度实时写到 progress.log
    srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 \\
        -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/output --epochs 3
    # 另一个终端看进度:
    #   tail -f $WORK/output/progress.log

    # DeepSpeed ZeRO-3
    deepspeed --num_gpus=8 -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/output --epochs 3 \\
        --distributed-backend deepspeed --zero-stage 3

    # 持续课程学习: 训练中途切换数据
    # 创建 curriculum.json 放到 --datasets-dir:
    #   {"weights": {"c4_en": 0.2, "chinese_c4": 0.3, "fineweb": 0.2, "hlbd": 0.1,
    #               "wiki": 0.1, "arxiv": 0.05, "code": 0.05}}
    # 训练器会在下一个检查间隔自动加载新权重。

    # 单机调试 (不启动分布式)
    python -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir ./quickcook_output --epochs 1 --no-distributed

    # 全数据源训练 (含 Wiki + arXiv + Code):
    torchrun --nproc_per_node=4 -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/output --epochs 3 \\
        --use-wiki --weight-wiki 0.10 \\
        --use-arxiv --weight-arxiv 0.08 \\
        --use-code --weight-code 0.05 --code-languages Python JavaScript Go

    # 启用虚拟 GPU 加速 (可选, 任意组合):
    torchrun --nproc_per_node=4 -m apt.trainops.scripts.pretrain_quickcook \\
        --output-dir $WORK/output --epochs 3 \\
        --use-virtual-vram \\
        --use-virtual-blackwell --vb-pulse-interval 20 \\
        --use-virtual-a100 --va100-vram-budget-gb 7.5 \\
        --use-lecac --lecac-bits 2

作者: chen0430tw
"""

import os
import re
import sys
import math
import json
import time
import logging
import argparse
import signal as _signal
from contextlib import nullcontext
from pathlib import Path
from typing import Optional, Dict, Any, List, Iterator, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist

logger = logging.getLogger(__name__)

# datasets>=4.0 移除了 trust_remote_code 参数（C4/mC4 已迁移 Parquet 格式，不再需要）
# 旧版本仍需要该参数，否则 C4/mC4 自定义脚本无法加载
def _datasets_supports_trust_remote_code() -> bool:
    try:
        import importlib.metadata
        ver = importlib.metadata.version("datasets")
        major = int(ver.split(".")[0])
        return major < 4
    except Exception:
        return False  # 无法判断时保守起见不传，新版本行为

_HF_LOAD_KWARGS: Dict[str, Any] = {}
if _datasets_supports_trust_remote_code():
    _HF_LOAD_KWARGS["trust_remote_code"] = True


# ============================================================================
# 硬件探测
# ============================================================================

def detect_hardware_profile() -> Dict[str, Any]:
    """
    探测当前 GPU 硬件，返回 profile dict。

    profile 取值:
      'blackwell' - B200 / GB200 / compute major >= 10
      'hopper'    - H100 / H200 / compute major 9
      'default'   - 其他（A100, V100, 无 GPU 等）
    """
    if not torch.cuda.is_available():
        return {"profile": "default", "gpu_name": "cpu", "vram_gb": 0.0, "compute_major": 0}

    props = torch.cuda.get_device_properties(0)
    name_upper = props.name.upper()
    vram_gb = props.total_memory / (1 << 30)
    major = props.major

    if major >= 10 or any(k in name_upper for k in ("B200", "GB200", "BLACKWELL")):
        profile = "blackwell"
    elif major >= 9 or any(k in name_upper for k in ("H100", "H200", "HOPPER")):
        profile = "hopper"
    else:
        profile = "default"

    return {
        "profile": profile,
        "gpu_name": props.name,
        "vram_gb": vram_gb,
        "compute_major": major,
    }


# ============================================================================
# 可选依赖: 虚拟 GPU 加速 (Virtual VRAM / Virtual Blackwell / Virtual A100)
# ============================================================================

# --- Virtual VRAM: 激活值 offload ---
_VIRTUAL_VRAM_AVAILABLE = False
try:
    from apt.vgpu.runtime.virtual_vram import (
        VirtualVRAMConfig, virtual_vram,
        get_vram_perf_stats, reset_vram_perf_stats,
    )
    _VIRTUAL_VRAM_AVAILABLE = True
except Exception:
    VirtualVRAMConfig = None  # type: ignore[assignment,misc]
    virtual_vram = None  # type: ignore[assignment]
    get_vram_perf_stats = None   # type: ignore[assignment]
    reset_vram_perf_stats = None  # type: ignore[assignment]

# --- Virtual Blackwell: 脉冲式量化感知 ---
_VIRTUAL_BLACKWELL_AVAILABLE = False
try:
    from apt.vgpu.runtime.vb_integration import (
        VBConfigV64,
        apply_virtual_blackwell_v64,
        vb_stats_summary,
    )
    _VIRTUAL_BLACKWELL_AVAILABLE = True
except Exception:
    VBConfigV64 = None  # type: ignore[assignment,misc]
    apply_virtual_blackwell_v64 = None  # type: ignore[assignment]
    vb_stats_summary = None  # type: ignore[assignment]

# --- Virtual A100: 三层虚拟显存 + OPU ---
_VIRTUAL_A100_AVAILABLE = False
try:
    import sys as _sys
    _va100_path = str(Path(__file__).resolve().parent.parent.parent.parent / "va100")
    if _va100_path not in _sys.path:
        _sys.path.insert(0, _va100_path)
    from virtual_a100 import (
        VirtualVRAMBackend,
        VA100SignalCollector,
    )
    _VIRTUAL_A100_AVAILABLE = True
except Exception:
    VirtualVRAMBackend = None  # type: ignore[assignment,misc]
    VA100SignalCollector = None  # type: ignore[assignment,misc]

# --- LECAC: 激活值量化存储 + 梯度补偿 ---
_LECAC_AVAILABLE = False
_LECAC_WARMUP_AVAILABLE = False
try:
    from apt.vgpu.runtime.lecac import (
        replace_linear_with_lecac,
        LECACConfig,
        get_lecac_perf_stats, reset_lecac_perf_stats,
    )
    _LECAC_AVAILABLE = True
    try:
        from apt.vgpu.runtime.lecac_warmup import (
            LECACAlphaScheduler,
            update_lecac_alpha,
        )
        _LECAC_WARMUP_AVAILABLE = True
    except Exception:
        LECACAlphaScheduler = None  # type: ignore[assignment,misc]
        update_lecac_alpha = None  # type: ignore[assignment]
except Exception:
    replace_linear_with_lecac = None  # type: ignore[assignment]
    LECACConfig = None  # type: ignore[assignment,misc]
    LECACAlphaScheduler = None  # type: ignore[assignment,misc]
    update_lecac_alpha = None  # type: ignore[assignment]
    get_lecac_perf_stats = None   # type: ignore[assignment]
    reset_lecac_perf_stats = None  # type: ignore[assignment]

# --- mosaicml-streaming: ProLong-TextFull MDS 格式读取 ---
_MOSAICML_STREAMING_AVAILABLE = False
try:
    from streaming import LocalDataset as _MDSLocalDataset
    _MOSAICML_STREAMING_AVAILABLE = True
except Exception:
    _MDSLocalDataset = None  # type: ignore[assignment,misc]


# ============================================================================
# 工具: HF / datasets 缓存路径设置
# ============================================================================

def setup_cache_dir(cache_dir: Optional[str] = None):
    """
    将 HuggingFace Hub / datasets 的缓存目录设置到指定路径。

    训练集群上计算节点和存储节点分离, home 目录通常是 NFS
    且配额小, 不适合放数据缓存。应当存放在 $WORK 下。

    优先级: --cache-dir > $WORK/.cache > $HF_HOME (不改)
    """
    if cache_dir:
        target = cache_dir
    elif "WORK" in os.environ:
        target = os.path.join(os.environ["WORK"], ".cache", "huggingface")
    else:
        # 不修改, 使用 HF 默认
        return

    os.makedirs(target, exist_ok=True)
    os.environ.setdefault("HF_HOME", target)
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(target, "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(target, "transformers"))
    logger.info(f"HF 缓存目录设置为: {target}")


# ============================================================================
# 工具: 模型架构注册表
# ============================================================================

# 支持的模型架构: 名称 -> (模块路径, 类名)
MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "apt":     ("apt.model.architectures.apt_model",      "APTModel"),
    "apt-lite":("apt.model.architectures.apt_model_lite",  "APTModel"),
    "gpt4o":   ("apt.model.architectures.gpt4o_model",    "GPT4oModel"),
    "gpt5":    ("apt.model.architectures.gpt5_model",     "GPT5Model"),
    "claude4": ("apt.model.architectures.claude4_model",   "Claude4Model"),
    "kimi25":  ("apt.model.architectures.kimi25_model",    "Kimi25Model"),
    "gpto3":      ("apt.model.architectures.gpto3_model",    "GPTo3Model"),
    "oscillator": ("oscillator.model",                        "Oscillator"),
    "transformer": ("transformer.model",                       "Transformer"),
    # 内置标准 Transformer，无外部依赖，任何环境可用
    "standard-transformer": (
        "apt.model.architectures.standard_transformer", "StandardTransformer"
    ),
    # APT 对照组: Harvard "The Annotated Transformer" (Vaswani 2017) 的 decoder-only 版
    "annotated-transformer": (
        "apt.model.architectures.annotated_transformer", "AnnotatedTransformerLM"
    ),
    # APT 对照组: GPT-2 结构 (pre-norm LayerNorm + GELU + 可学习位置嵌入)
    "gpt2": ("apt.model.architectures.gpt2_model", "GPT2LM"),
}


def create_model(arch: str, vocab_size: int, d_model: int, num_heads: int,
                 num_layers: int, max_seq_len: int, decoder_only_weights: bool = False,
                 norm_position: str = "post", token_mixer: str = "attention",
                 use_rope: bool = False) -> nn.Module:
    """
    根据架构名称创建模型。

    APT/APT-Lite 使用 APTModelConfiguration (config 对象);
    其他模型直接用关键字参数。
    decoder_only_weights: 仅 APT。True = 只建 decoder-only 前向用到的权重 (不建 encoder 层和 cross-attn,
        这些在 LM 训练里从不参与前向); 默认 False 是旧结构, 旧检查点按它保存。
    norm_position: 仅 APT。"post" = norm(x + f(x)) (原写法); "pre" = x + f(norm(x))。
    token_mixer: 仅 APT。"attention" = 自注意力; "fft" = 因果 FFT 长卷积 (apt/model/layers/fft_mixer.py)。
    use_rope: 仅 APT。自注意力加旋转位置编码 (token_mixer="fft" 时不起作用)。
    """
    if decoder_only_weights and arch != "apt":
        raise ValueError(f"decoder_only_weights 只支持 --model-arch apt, 当前 {arch}")
    if norm_position != "post" and arch != "apt":
        raise ValueError(f"norm_position={norm_position!r} 只支持 --model-arch apt, 当前 {arch}")
    if token_mixer != "attention" and arch != "apt":
        raise ValueError(f"token_mixer={token_mixer!r} 只支持 --model-arch apt, 当前 {arch}")
    if use_rope and arch != "apt":
        raise ValueError(f"use_rope 只支持 --model-arch apt, 当前 {arch}")
    if arch not in MODEL_REGISTRY:
        raise ValueError(
            f"未知模型架构: {arch}, 可选: {list(MODEL_REGISTRY.keys())}"
        )

    module_path, class_name = MODEL_REGISTRY[arch]
    import importlib
    mod = importlib.import_module(module_path)
    model_cls = getattr(mod, class_name)

    if arch in ("apt", "apt-lite"):
        # APTModel 需要 config 对象
        config_cls = getattr(mod, "APTModelConfiguration")
        config = config_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            max_seq_len=max_seq_len,
            **({"decoder_only_weights": True} if decoder_only_weights else {}),
            **({"norm_position": norm_position} if norm_position != "post" else {}),
            **({"token_mixer": token_mixer} if token_mixer != "attention" else {}),
            **({"use_rope": True} if use_rope else {}),
        )
        model = model_cls(config)
    elif arch == "gpt5":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=num_heads,
            n_layers=num_layers,
        )
    elif arch == "gpt4o":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 4,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    elif arch == "claude4":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 4,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    elif arch == "kimi25":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 4,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            kv_heads=max(1, num_heads // 8),
            kv_latent_rank=max(d_model // 8, d_model // 2),
            num_experts=max(16, min(384, d_model // 8)),
            top_k=min(8, max(1, num_heads // 2)),
            shared_experts=1,
            dense_layers=1,
        )
    elif arch == "gpto3":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 4,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    elif arch == "oscillator":
        import sys; sys.path.insert(0, "/work/twsuday816/Oscillator")
        from oscillator.model import Oscillator
        from oscillator.config import OscillatorConfig
        cfg = OscillatorConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=num_heads,
            n_layers=num_layers,
            d_ff=d_model * 4,
            dropout=0.1,
            n_otal_steps=3,
            lam=0.3,
            adj_mode="mixed_local",
            adj_mix_beta=0.30,
            phase_topk=max_seq_len // 4,
            adj_topk=max_seq_len // 4,
        )
        model = Oscillator(cfg)
    elif arch == "transformer":
        import sys; sys.path.insert(0, "/work/twsuday816/Oscillator")
        from transformer.model import Transformer, TransformerConfig
        import dataclasses
        cfg = TransformerConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            n_heads=num_heads,
            n_layers=num_layers,
            d_ff=d_model * 4,
            dropout=0.1,
        )
        model = Transformer(cfg)
    elif arch == "standard-transformer":
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    elif arch == "annotated-transformer":
        # 原文超参: d_ff = 4 * d_model (2048 @ 512), dropout 0.1, 嵌入与输出投影共享
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    elif arch == "gpt2":
        # GPT-2: d_ff = 4 * d_model, dropout 0.1, 位置嵌入长度 = max_seq_len, 嵌入与输出投影共享
        model = model_cls(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
        )
    else:
        raise ValueError(f"未知架构: {arch}")

    logger.info(f"创建模型: {arch} ({class_name}), "
                 f"d_model={d_model}, layers={num_layers}, heads={num_heads}")
    return model


def create_model_from_config(mc: dict) -> nn.Module:
    """按检查点里的 model_config 建模型 (含 decoder_only_weights; 协变结构另由 apply_structure 恢复)。

    读 quickcook 检查点的脚本都应该用它, 不要自己按位置参数调 create_model, 否则会漏掉结构开关。
    """
    return create_model(mc["arch"], mc["vocab_size"], mc["d_model"], mc["num_heads"], mc["num_layers"],
                        mc["max_seq_len"], decoder_only_weights=bool(mc.get("decoder_only_weights", False)),
                        norm_position=mc.get("norm_position", "post"),
                        token_mixer=mc.get("token_mixer", "attention"),
                        use_rope=bool(mc.get("use_rope", False)))


# ============================================================================
# 工具: 持续课程学习 (Curriculum Hot-Swap)
# ============================================================================


class CurriculumManager:
    """
    持续课程学习管理器。

    监视 datasets_dir/curriculum.json, 训练中途可以:
    1. 修改数据源权重 (如: 降低 C4 比例, 提高 chinese_c4 比例)
    2. 指定新的本地数据目录
    3. 关闭/开启某个数据源

    curriculum.json 格式:
    {
        "weights": {"c4_en": 0.2, "chinese_c4": 0.5, "fineweb": 0.2, "hlbd": 0.1},
        "hlbd_path": "/data/new_hlbd/",  // 可选
        "use_c4": true,                  // 可选
        "use_mc4_zh": true,              // 可选 (兼容旧名, 控制 chinese_c4)
        "use_fineweb": true              // 可选
    }
    """

    def __init__(self, datasets_dir: Optional[str] = None):
        self._config_path = None
        self._last_mtime = 0.0
        self._current_config: Optional[Dict] = None

        if datasets_dir:
            self._config_path = os.path.join(datasets_dir, "curriculum.json")

    def check_for_update(self) -> Optional[Dict]:
        """
        检查 curriculum.json 是否有更新。

        Returns:
            更新后的配置 dict, 如果没有更新则返回 None。
        """
        if not self._config_path or not os.path.exists(self._config_path):
            return None

        try:
            mtime = os.path.getmtime(self._config_path)
        except OSError:
            return None

        if mtime <= self._last_mtime:
            return None

        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                new_config = json.load(f)
            self._last_mtime = mtime
            self._current_config = new_config
            logger.info(f"检测到课程更新: {self._config_path}")
            logger.info(f"  新配置: {json.dumps(new_config, ensure_ascii=False)}")
            return new_config
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"读取 curriculum.json 失败: {e}")
            return None


# ============================================================================
# 工具: 进度追踪 (SLURM 友好)
# ============================================================================

class ProgressTracker:
    """
    进度追踪器, 在 SLURM 环境下也能看到训练进度。

    策略:
    1. 进度写入 output_dir/progress.log (可用 tail -f 实时查看)
    2. 如果 stderr 连接到 tty, 也用 tqdm 显示进度条
    3. 定期刷新, 包含 step/loss/lr/tokens_per_sec 等关键指标
    """

    def __init__(self, output_dir: str, total_steps: int, rank: int = 0,
                 log_interval: int = 10,
                 enable_forecast_trace: bool = False):
        self.rank = rank
        self.total_steps = total_steps
        self.log_interval = log_interval
        self._progress_file = None
        self._tqdm_bar = None
        self._start_time = time.time()
        self._tokens_processed = 0
        self.last_tokens_per_sec = 0.0
        self.last_loss = 0.0

        if rank == 0:
            # 进度日志文件 (可 tail -f)
            os.makedirs(output_dir, exist_ok=True)
            self._progress_file = open(
                os.path.join(output_dir, "progress.log"), "a", encoding="utf-8"
            )
            # # TENSOREARCH_FORECAST_LOG_v1 Tensorearch forecast-ready trace (one JSON per step).
            # # TENSOREARCH_FORECAST_LOG_v3 only open when toggled on
            self._trace_path = os.path.join(output_dir, "training_trace.jsonl")
            self._output_dir = output_dir
            if enable_forecast_trace:
                self._trace_file = open(self._trace_path, "a", encoding="utf-8")
            else:
                self._trace_file = None
            self._write_header()

            # 如果有 tqdm 且连接到终端/srun
            try:
                from tqdm import tqdm
                # SLURM 下 stderr 也是有效的
                self._tqdm_bar = tqdm(
                    total=total_steps,
                    desc="QuickCook",
                    unit="step",
                    dynamic_ncols=True,
                    file=sys.stderr,
                )
            except ImportError:
                pass

    def _write_header(self):
        if self._progress_file:
            header = (
                f"\n{'='*70}\n"
                f"QuickCook 训练开始: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"总步数: {self.total_steps}\n"
                f"{'='*70}\n"
            )
            self._progress_file.write(header)
            self._progress_file.flush()

    def update(self, step: int, display_loss: float, lr: float,
               tokens_in_batch: int = 0,
               grad_norm: float = 0.0,
               curvature: float = 0.0,
               direction_consistency: float = 0.0,
               val_metric: float = 0.0,
               *,
               raw_loss: float | None = None,
               post_clip_grad_norm: float = 0.0,
               gradient_clip: float = 0.0,
               grad_norm_kind: str = "pre_clip",
               val_metric_observed: bool = False):
        """更新进度

        display_loss: 用于 progress.log + tqdm postfix 的平滑显示值
        raw_loss: per-optimizer-step 的 micro-batch 原始 loss 均值, 用于
                  Tensorearch trace。如果未传则等于 display_loss (向后兼容,
                  但会触发 trace contract validator 的 sawtooth 警告)。

        # # TENSOREARCH_FORECAST_LOG_v4 contract: trace 必须用 raw_loss, val_metric 不再
        # fallback 到 loss; 新增 grad_norm_kind / gradient_clip / post_clip /
        # val_metric_observed 字段供 zombie / forecast 判定。
        """
        loss = display_loss  # backward compatibility: existing self.last_loss
        if self.rank != 0:
            return
        # Tensorearch-forecast trace row (one line per step).
        try:
            import json as _json, math as _math
            def _safe(x):
                v = float(x)
                if _math.isnan(v) or _math.isinf(v):
                    return v
                return v
            _trace_loss = float(raw_loss) if raw_loss is not None else float(display_loss)
            row = {
                "step": int(step),
                "train_loss": _safe(_trace_loss),
                "train_loss_kind": "raw_step_mean" if raw_loss is not None else "display_smoothed",
                "val_metric": _safe(val_metric),
                "val_metric_observed": bool(val_metric_observed),
                "grad_norm": _safe(grad_norm),
                "grad_norm_kind": grad_norm_kind,
                "post_clip_grad_norm": _safe(post_clip_grad_norm),
                "gradient_clip": _safe(gradient_clip),
                "curvature": _safe(curvature),
                "direction_consistency": _safe(direction_consistency),
            }
            if self._trace_file:
                self._trace_file.write(_json.dumps(row, allow_nan=True) + "\n")
                self._trace_file.flush()
        except Exception:
            pass

        self._tokens_processed += tokens_in_batch
        elapsed = time.time() - self._start_time
        tokens_per_sec = self._tokens_processed / elapsed if elapsed > 0 else 0
        self.last_tokens_per_sec = tokens_per_sec
        self.last_loss = loss
        pct = step / self.total_steps * 100 if self.total_steps > 0 else 0

        # ETA
        if step > 0:
            eta_sec = elapsed / step * (self.total_steps - step)
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_sec))
        else:
            eta_str = "N/A"

        if step % self.log_interval == 0:
            line = (
                f"[Step {step:>8d}/{self.total_steps} ({pct:5.1f}%)] "
                f"Loss: {loss:.4f} | LR: {lr:.2e} | "
                f"Tok/s: {tokens_per_sec:,.0f} | ETA: {eta_str}"
            )

            # 写入文件
            if self._progress_file:
                self._progress_file.write(line + "\n")
                self._progress_file.flush()

            # 写入 logger
            logger.info(line)

        # tqdm
        if self._tqdm_bar is not None:
            self._tqdm_bar.update(1)
            self._tqdm_bar.set_postfix(
                loss=f"{loss:.4f}", lr=f"{lr:.2e}",
                tok_s=f"{tokens_per_sec:,.0f}",
            )

    def close(self):
        if self._tqdm_bar is not None:
            self._tqdm_bar.close()
        if self._progress_file:
            self._progress_file.write(
                f"\n训练结束: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"总 token: {self._tokens_processed:,}\n"
            )
            self._progress_file.close()
        # Wrap per-step JSONL into a single TrainingTrace JSON so
        # `tensorearch forecast` can ingest it directly.
        if getattr(self, "_trace_file", None) is not None:
            try:
                self._trace_file.close()
                import json as _json, os as _os
                run_id = _os.path.basename(self._output_dir.rstrip("/")) or "quickcook"
                steps = []
                with open(self._trace_path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            steps.append(_json.loads(line))
                        except Exception:
                            continue
                trace = {
                    "run_id": run_id,
                    "checkpoint_path": "",
                    "target_metric": "train_loss_decrease",
                    "steps": steps,
                }
                out_json = _os.path.join(self._output_dir, "training_trace.json")
                with open(out_json, "w", encoding="utf-8") as fh:
                    _json.dump(trace, fh, ensure_ascii=False, indent=2, allow_nan=True)
            except Exception:
                pass




def _tensor_nbytes(obj: Any) -> int:
    """Estimate the byte size of tensors contained in an arbitrary output."""
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_nbytes(v) for v in obj)
    return 0


class SliceTraceProfiler:
    """
    Lightweight per-slice forward profiler for short profiling runs.

    It hooks a small set of architecture-specific modules and exports a
    Tensorearch-compatible trace JSON after training.
    """

    def __init__(
        self,
        model: nn.Module,
        model_config: Dict[str, Any],
        device: torch.device,
        output_dir: str,
        enabled: bool = False,
        warmup_steps: int = 5,
        active_steps: int = 20,
        output_name: str = "tensorearch_trace.json",
    ):
        self.enabled = enabled
        self.model = model
        self.model_config = model_config or {}
        self.device = device
        self.output_dir = output_dir
        self.warmup_steps = max(0, warmup_steps)
        self.active_steps = max(1, active_steps)
        self.output_name = output_name

        self._handles: list[Any] = []
        self._active = False
        self._profiled_steps = 0
        self._starts: dict[str, float] = {}
        self._stats: dict[str, dict[str, Any]] = {}

        if self.enabled:
            self._install_hooks()

    def _base_model(self) -> nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model

    def _sync(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _ensure_stat(self, slice_id: str, kind: str, op_type: str, layer_index: int):
        if slice_id not in self._stats:
            self._stats[slice_id] = {
                "slice_id": slice_id,
                "kind": kind,
                "op_type": op_type,
                "layer_index": layer_index,
                "calls": 0,
                "total_ms": 0.0,
                "max_ms": 0.0,
                "activation_bytes": 0,
            }
        return self._stats[slice_id]

    def _register_module(self, module: nn.Module, slice_id: str, kind: str, op_type: str, layer_index: int):
        stat = self._ensure_stat(slice_id, kind, op_type, layer_index)

        def _pre_hook(_module, _args):
            if not self._active:
                return
            self._sync()
            self._starts[slice_id] = time.perf_counter()

        def _post_hook(_module, _args, output):
            if not self._active:
                return
            start = self._starts.pop(slice_id, None)
            if start is None:
                return
            self._sync()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            stat["calls"] += 1
            stat["total_ms"] += elapsed_ms
            stat["max_ms"] = max(stat["max_ms"], elapsed_ms)
            stat["activation_bytes"] = max(stat["activation_bytes"], _tensor_nbytes(output))

        self._handles.append(module.register_forward_pre_hook(_pre_hook))
        self._handles.append(module.register_forward_hook(_post_hook))

    def _install_hooks(self):
        base_model = self._base_model()
        arch = self.model_config.get("arch", "")

        if arch == "transformer":
            for i, layer in enumerate(getattr(base_model, "layers", [])):
                self._register_module(layer.attn.W_Q, f"blk{i}.q", "attention", "attn_q", i)
                self._register_module(layer.attn.W_K, f"blk{i}.k", "attention", "attn_k", i)
                self._register_module(layer.attn.W_V, f"blk{i}.v", "attention", "attn_v", i)
                self._register_module(layer.attn.attn_dropout, f"blk{i}.score", "attention", "attn_score", i)
                self._register_module(layer.attn.W_O, f"blk{i}.attn_out", "attention", "attn_out", i)
                self._register_module(layer.ff, f"blk{i}.ffn", "ffn", "ffn", i)
        elif arch == "oscillator":
            for i, layer in enumerate(getattr(base_model, "layers", [])):
                self._register_module(layer.attn.phase_enc, f"blk{i}.phase", "phase", "attn_qkv", i)
                self._register_module(layer.attn.adj, f"blk{i}.adj", "attention", "attn_adj", i)
                self._register_module(layer.attn.propagate, f"blk{i}.prop", "propagation", "attn_score", i)
                self._register_module(layer.attn.drop, f"blk{i}.phase_attn", "attention", "attn_phase", i)
                self._register_module(layer.attn.W_V, f"blk{i}.value", "attention", "attn_v", i)
                self._register_module(layer.attn.W_O, f"blk{i}.attn_out", "attention", "attn_out", i)
                self._register_module(layer.ff, f"blk{i}.ffn", "ffn", "ffn", i)
        else:
            logger.warning(f"[SliceProfiler] Unsupported arch for profiling: {arch}")
            self.enabled = False

    def begin_step(self, global_step: int):
        if not self.enabled:
            return
        self._active = (
            global_step >= self.warmup_steps
            and self._profiled_steps < self.active_steps
        )

    def finish_step(self):
        if not self.enabled:
            return
        if self._active:
            self._profiled_steps += 1
        self._active = False

    def _default_slice_fields(self, item: dict[str, Any]) -> dict[str, Any]:
        d_model = int(self.model_config.get("d_model", 0))
        n_heads = int(self.model_config.get("num_heads", 0))
        batch_size = int(self.model_config.get("batch_size", 0))
        seq_len = int(self.model_config.get("max_seq_len", 0))
        tokens = batch_size * seq_len
        kind = item["kind"]
        kernel_ms = item["total_ms"] / max(item["calls"], 1)
        activation_bytes = float(item["activation_bytes"])

        if kind == "attention":
            flops = float(max(tokens * d_model * 4, 1))
            weight_bytes = float(d_model * d_model * 4)
            kv_bytes = float(tokens * max(d_model, 1) * 2)
            doi_alignment = 1.0
            write_magnitude = 1.0
            read_sensitivity = 1.0
        elif kind == "phase":
            flops = float(max(tokens * d_model * 3, 1))
            weight_bytes = float(d_model * d_model * 2)
            kv_bytes = float(tokens * max(d_model, 1) * 2)
            doi_alignment = 0.9
            write_magnitude = 1.1
            read_sensitivity = 1.0
        elif kind == "propagation":
            flops = float(max(tokens * max(n_heads, 1) * seq_len, 1))
            weight_bytes = 0.0
            kv_bytes = float(tokens * max(d_model, 1))
            doi_alignment = 0.88
            write_magnitude = 1.15
            read_sensitivity = 1.1
        else:
            flops = float(max(tokens * d_model * 8, 1))
            weight_bytes = float(d_model * max(int(self.model_config.get("d_model", 0)) * 4, 1))
            kv_bytes = 0.0
            doi_alignment = 0.95
            write_magnitude = 1.0
            read_sensitivity = 0.95

        return {
            "hidden_size": d_model,
            "intermediate_size": int(self.model_config.get("d_model", 0)) * 4,
            "num_heads": n_heads,
            "kv_heads": int(self.model_config.get("num_heads", 0)),
            "tokens_in": tokens,
            "tokens_out": tokens,
            "flops": flops,
            "activation_bytes": activation_bytes,
            "memory_bytes": activation_bytes,
            "weight_bytes": weight_bytes,
            "kv_bytes": kv_bytes,
            "comm_bytes": 0.0,
            "sync_cost": 0.0,
            "kernel_time_ms": kernel_ms,
            "stall_ms": 0.0,
            "measured_latency_ms": kernel_ms,
            "write_magnitude": write_magnitude,
            "read_sensitivity": read_sensitivity,
            "doi_alignment": doi_alignment,
            "local_vector_space": [],
            "metadata": {
                "profile_calls": item["calls"],
                "profile_max_ms": item["max_ms"],
            },
        }

    def export_tensorearch_trace(self, final_loss: float, tokens_per_sec: float) -> Optional[str]:
        if not self.enabled or not self._stats:
            return None

        arch = self.model_config.get("arch", "unknown")
        batch_size = int(self.model_config.get("batch_size", 0))
        seq_len = int(self.model_config.get("max_seq_len", 0))
        step_latency_ms = 0.0
        if tokens_per_sec > 0 and batch_size > 0 and seq_len > 0:
            step_latency_ms = (batch_size * seq_len) / tokens_per_sec * 1000.0

        payload: dict[str, Any] = {
            "system": {
                "name": f"quickcook-{arch}-profile",
                "model_arch": arch,
                "num_layers": int(self.model_config.get("num_layers", 0)),
                "hidden_size": int(self.model_config.get("d_model", 0)),
                "intermediate_size": int(self.model_config.get("d_model", 0)) * 4,
                "num_heads": int(self.model_config.get("num_heads", 0)),
                "kv_heads": int(self.model_config.get("num_heads", 0)),
                "batch_size": batch_size,
                "seq_len": seq_len,
                "dtype": "bf16",
                "measured_latency_ms": step_latency_ms,
                "measured_tokens_per_sec": tokens_per_sec,
                "device": str(self.device).replace("cuda", "H100"),
                "tp_degree": 1,
                "pp_degree": 1,
                "metadata": {
                    "final_loss": final_loss,
                    "profiled_steps": self._profiled_steps,
                    "profile_warmup_steps": self.warmup_steps,
                    "profile_active_steps": self.active_steps,
                },
            },
            "slices": [],
            "edges": [],
        }

        for slice_id, item in sorted(self._stats.items(), key=lambda kv: (kv[1]["layer_index"], kv[0])):
            row = {
                "slice_id": slice_id,
                "kind": item["kind"],
                "layer_index": item["layer_index"],
                "op_type": item["op_type"],
            }
            row.update(self._default_slice_fields(item))
            payload["slices"].append(row)

        num_layers = int(self.model_config.get("num_layers", 0))
        if arch == "transformer":
            for i in range(num_layers):
                payload["edges"].append({
                    "src": f"blk{i}.q",
                    "dst": f"blk{i}.score",
                    "weight": 0.34,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.k",
                    "dst": f"blk{i}.score",
                    "weight": 0.33,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.v",
                    "dst": f"blk{i}.attn_out",
                    "weight": 0.33,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.score",
                    "dst": f"blk{i}.attn_out",
                    "weight": 0.67,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.attn_out",
                    "dst": f"blk{i}.ffn",
                    "weight": 0.9,
                    "kind": "dataflow",
                    "edge_type": "residual",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                if i + 1 < num_layers:
                    payload["edges"].append({
                        "src": f"blk{i}.ffn",
                        "dst": f"blk{i+1}.q",
                        "weight": 0.72,
                        "kind": "dataflow",
                        "edge_type": "residual",
                        "edge_bytes": 0.0,
                        "transport_scale": 1.0,
                        "collective": "none",
                        "same_device": True,
                        "same_stage": True,
                    })
                    payload["edges"].append({
                        "src": f"blk{i}.attn_out",
                        "dst": f"blk{i+1}.q",
                        "weight": 0.28,
                        "kind": "dataflow",
                        "edge_type": "residual",
                        "edge_bytes": 0.0,
                        "transport_scale": 1.0,
                        "collective": "none",
                        "same_device": True,
                        "same_stage": True,
                    })
        elif arch == "oscillator":
            for i in range(num_layers):
                payload["edges"].append({
                    "src": f"blk{i}.phase",
                    "dst": f"blk{i}.adj",
                    "weight": 0.46,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.phase",
                    "dst": f"blk{i}.prop",
                    "weight": 0.54,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.adj",
                    "dst": f"blk{i}.prop",
                    "weight": 0.63,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.prop",
                    "dst": f"blk{i}.phase_attn",
                    "weight": 0.58,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.phase",
                    "dst": f"blk{i}.phase_attn",
                    "weight": 0.19,
                    "kind": "dataflow",
                    "edge_type": "residual",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.value",
                    "dst": f"blk{i}.attn_out",
                    "weight": 0.41,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.phase_attn",
                    "dst": f"blk{i}.attn_out",
                    "weight": 0.59,
                    "kind": "dataflow",
                    "edge_type": "attention",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                payload["edges"].append({
                    "src": f"blk{i}.attn_out",
                    "dst": f"blk{i}.ffn",
                    "weight": 0.75,
                    "kind": "dataflow",
                    "edge_type": "residual",
                    "edge_bytes": 0.0,
                    "transport_scale": 1.0,
                    "collective": "none",
                    "same_device": True,
                    "same_stage": True,
                })
                if i + 1 < num_layers:
                    payload["edges"].append({
                        "src": f"blk{i}.ffn",
                        "dst": f"blk{i+1}.phase",
                        "weight": 0.74,
                        "kind": "dataflow",
                        "edge_type": "residual",
                        "edge_bytes": 0.0,
                        "transport_scale": 1.0,
                        "collective": "none",
                        "same_device": True,
                        "same_stage": True,
                    })
                    payload["edges"].append({
                        "src": f"blk{i}.attn_out",
                        "dst": f"blk{i+1}.phase",
                        "weight": 0.26,
                        "kind": "dataflow",
                        "edge_type": "residual",
                        "edge_bytes": 0.0,
                        "transport_scale": 1.0,
                        "collective": "none",
                        "same_device": True,
                        "same_stage": True,
                    })

        out_path = os.path.join(self.output_dir, self.output_name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"[SliceProfiler] Tensorearch trace exported: {out_path}")
        return out_path


# codeparrot/github-code 的语言 → 扩展名 (与其原 github-code.py 脚本的 30 种语言一致)
# HuggingFaceTB/smollm-corpus 中带正文 "text" 字段的子集 (python-edu 只有 blob_id, 不在此列)
SMOLLM_TEXT_SUBSETS = ("cosmopedia-v2", "fineweb-edu-dedup")

# 百度百科正文里的引用角标: [1] [12] [2-3]
_BAIKE_CITE_RE = re.compile(r"\[\d+(?:-\d+)?\]")

# ----------------------------------------------------------------------------
# 保实体反序训练 (entity-preserving reverse training, Golovneva et al. 2024): 缓解反转诅咒。
# 百科只按 "词条 → 属性" 一个方向写事实 (「北京……是中华人民共和国的首都」), 模型学不会反问
# (「中国的首都是___」)。把句子按模型自己的 BPE 词元切开后整体倒序 (词条名作为一个整体不倒), 让另一方向的实体顺序
# 也出现在训练文本里:  北京是中华人民共和国的首都。 -> 反序: 首都的中华人民共和国是北京。
# HLBD 常识反训练上实测: 留出事实的反方向问答 0% -> 21.7% (tools/generate_hlbd_commonsense_reverse.py)。
# 倒序句加 "反序: " 前缀 (带前缀比不带效果更好, 也让正常生成不被倒序文本干扰)。
# 百科流上的实测 (B200, 从 qc_extra_zh 30k 续训 20000 步, 百科权重 0.25, --baike-reverse-prob 0.5):
#   常识反训练留出集的反方向问答: 无反序 0% / 只开百科反序 0% / 百科反序 + HLBD 反序 14.5% / 只有 HLBD 反序 21.7%。
#   这个规模下百科反序没有可测增益: 20000 步只抽到 58.8 万词条中的一小部分, 被测事实多半没被倒序过,
#   而 HLBD 上的增益来自 "同一条事实本身被倒序"。百科反序需要多轮遍历百科才可能起作用, 默认关闭。
# ----------------------------------------------------------------------------
REVERSE_TAG = "反序: "
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
_ENTITY_PLACEHOLDER = ""   # 私用区字符: 正文里不会出现, 切分时作为一个整体
_ASCII_ALNUM_RE = re.compile(r"[0-9A-Za-z.]")


def bpe_units(text: str, hf_tokenizer) -> List[str]:
    """用模型自己的 BPE 分词器 (HuggingFace tokenizers) 把 text 切成词元单元。
    字节级 BPE 的一个词元可能只是某个汉字的一部分字节; 按 encode 给出的字符偏移, 只在词元结束的
    字符边界上切开, 同一个字的多个字节词元自然并在一起, 不会切出半个字。不依赖任何外部分词库。"""
    cuts = sorted({e for _, e in hf_tokenizer.encode(text, add_special_tokens=False).offsets if 0 < e < len(text)})
    bounds = [0] + cuts + [len(text)]
    units: List[str] = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        piece = text[a:b]
        # 数字 / 拉丁字母被 BPE 切成几段时并回一个整体 ("1890" 不应倒成 "0981", "Einstein" 不应被拆开)
        if units and _ASCII_ALNUM_RE.match(piece) and _ASCII_ALNUM_RE.match(units[-1][-1]):
            units[-1] += piece
        else:
            units.append(piece)
    return units


def _bpe_units_with(hf_tokenizer, text: str) -> List[str]:
    return bpe_units(text, hf_tokenizer)


def reverse_preserve_entity(sentence: str, entity: str, split) -> str:
    """按词元倒序一个句子, entity (词条名) 保持完整; 句末标点留在句末。split(text) -> 单元列表"""
    body, end = (sentence[:-1], sentence[-1]) if sentence and sentence[-1] in "。！？；" else (sentence, "")
    if entity:
        body = body.replace(entity, _ENTITY_PLACEHOLDER)
    units = []
    for part in re.split(f"({_ENTITY_PLACEHOLDER})", body):    # 占位符单独成一个单元, 其余交给 BPE 切
        if part == _ENTITY_PLACEHOLDER:
            units.append(part)
        elif part:
            units.extend(u.strip() for u in split(part) if u.strip())
    out = "".join(reversed(units)) + end
    return out.replace(_ENTITY_PLACEHOLDER, entity) if entity else out


def baike_reverse_lines(content: str, title: str, split, max_sentences: int) -> List[str]:
    """取正文前 max_sentences 个句子 (导语部分事实密度最高), 每句生成一行 "反序: ..."。"""
    sents: List[str] = []
    for line in content.split("\n"):
        for sent in _SENT_SPLIT_RE.split(line.strip()):
            sent = sent.strip()
            if len(sent) >= 6 and sent != title:   # 太短的片段 (小标题等) / 只有词条名的行, 倒序没有信息量
                sents.append(sent)
            if len(sents) >= max_sentences:
                break
        if len(sents) >= max_sentences:
            break
    return [REVERSE_TAG + reverse_preserve_entity(x, title, split) for x in sents]

_CODE_LANG_EXTENSIONS: Dict[str, List[str]] = {
    "Assembly": [".asm"], "Batchfile": [".bat", ".cmd"], "C": [".c", ".h"], "C#": [".cs"],
    "C++": [".cpp", ".hpp", ".c++", ".h++", ".cc", ".hh", ".cxx", ".hxx"], "CMake": [".cmake"],
    "CSS": [".css"], "Dockerfile": [".dockerfile", "dockerfile"], "FORTRAN": [".f90", ".f", ".f03", ".f08", ".f77", ".f95", ".for", ".fpp"],
    "GO": [".go"], "Haskell": [".hs"], "HTML": [".html"], "Java": [".java"], "JavaScript": [".js"],
    "Julia": [".jl"], "Lua": [".lua"], "Makefile": [".mk", ".mak"], "Markdown": [".md"],
    "PHP": [".php", ".php3", ".php4", ".php5", ".phps", ".phpt"], "Perl": [".pl", ".pm", ".pod", ".perl"],
    "PowerShell": [".ps1", ".psd1", ".psm1"], "Python": [".py"], "Ruby": [".rb"], "Rust": [".rs"],
    "SQL": [".sql"], "Scala": [".scala"], "Shell": [".sh", ".bash", ".command", ".zsh"],
    "TypeScript": [".ts", ".tsx"], "TeX": [".tex"], "Visual Basic": [".vb"],
}
_CODE_EXT_TO_LANG: Dict[str, str] = {e: lang for lang, exts in _CODE_LANG_EXTENSIONS.items() for e in exts}


def _code_extensions(languages: List[str]) -> set:
    """语言名 (大小写不敏感, Go/GO 均可) → 扩展名集合; 未知语言直接报错, 避免过滤掉全部样本后空转"""
    by_lower = {k.lower(): v for k, v in _CODE_LANG_EXTENSIONS.items()}
    exts = set()
    for lang in languages:
        if lang.lower() not in by_lower:
            raise ValueError(f"github-code 不支持的语言: {lang} (可选: {', '.join(_CODE_LANG_EXTENSIONS)})")
        exts.update(by_lower[lang.lower()])
    return exts


def _data_shard(rank: int, world_size: int) -> Tuple[int, int]:
    """
    当前数据分片 (index, total) = (rank × DataLoader worker 数 + worker_id, world_size × worker 数)。
    在 DataLoader worker 子进程外调用时 worker 数视为 1。
    """
    info = torch.utils.data.get_worker_info()
    n_workers, worker_id = (info.num_workers, info.id) if info is not None else (1, 0)
    return rank * n_workers + worker_id, world_size * n_workers


def _spec_files(spec: str) -> List[Tuple[str, int]]:
    """解析 "a.json,b.jsonl*3" → [(path, 重复次数), ...]; 文件不存在时报错"""
    out = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        path, repeat = part, 1
        if "*" in part:
            path, rep = part.rsplit("*", 1)
            repeat = int(rep)
            if repeat < 1:
                raise ValueError(f"重复次数必须 ≥1: {part}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"数据文件不存在: {path}")
        out.append((path, repeat))
    return out


def _to_turns(rec: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    把一条 SFT 记录规整成 [(用户, 助手), ...] 多轮列表。支持:
      - {"prompt", "response"}                         (scripts/prepare_apt_datasets.py 输出)
      - {"instruction", "input", "output"}             (Alpaca / COIG-CQIA 原始格式)
      - {"conversations": [{"from": human|gpt, "value"}]}  (ShareGPT)
      - {"messages": [{"role": user|assistant, "content"}]} (OpenAI 风格)
    无法识别或没有助手回答的记录返回 []。
    """
    if "messages" in rec or "conversations" in rec:
        msgs = rec.get("messages") or rec.get("conversations") or []
        turns, pending = [], None
        for m in msgs:
            role = str(m.get("role") or m.get("from") or "").lower()
            text = str(m.get("content") if "content" in m else m.get("value", "")).strip()
            if role in ("user", "human"):
                pending = text
            elif role in ("assistant", "gpt", "bot") and pending is not None and text:
                turns.append((pending, text)); pending = None
        return turns
    if "prompt" in rec and "response" in rec:
        q, a = str(rec["prompt"]).strip(), str(rec["response"]).strip()
        return [(q, a)] if q and a else []
    if "output" in rec and ("instruction" in rec or "input" in rec):
        q = "\n".join(s for s in (str(rec.get("instruction") or "").strip(),
                                  str(rec.get("input") or "").strip()) if s)
        a = str(rec["output"]).strip()
        return [(q, a)] if q and a else []
    return []


def load_sft_conversations(spec: str) -> List[List[Tuple[str, str]]]:
    """加载 SFT 数据 (JSON 列表或 JSONL, 支持逗号多文件与 *N 上采样); 解析出 0 条时报错"""
    convs: List[List[Tuple[str, str]]] = []
    for path, repeat in _spec_files(spec):
        with open(path, "r", encoding="utf-8") as f:
            head = f.read(1)
            f.seek(0)
            if head == "[":
                records = json.load(f)
            else:
                records = [json.loads(line) for line in f if line.strip()]
        file_convs = [t for t in (_to_turns(r) for r in records if isinstance(r, dict)) if t]
        if not file_convs:
            raise ValueError(f"SFT 文件解析出 0 条对话 (格式不受支持?): {path}")
        skipped = len(records) - len(file_convs)
        logger.info(f"SFT 来源: {path}  {len(file_convs)} 条对话 × {repeat}"
                    + (f" (跳过 {skipped} 条无法识别/无回答的记录)" if skipped else ""))
        convs.extend(file_convs * repeat)
    return convs


TEXT_FILE_EXTS = (".txt", ".md", ".markdown", ".text", ".rst", ".tex")


def resolve_text_files(spec: str) -> List[Tuple[str, int]]:
    """
    解析 --text-path: 逗号分隔, 每项是文件 / 目录 / 通配符, 可带 "*N" 后缀表示重复 N 次 (上采样)。
    目录递归收集 TEXT_FILE_EXTS 扩展名的文件 (按路径排序); 显式给出的文件不限扩展名。
    任一项找不到文件、文件为空或不是 UTF-8 都会报错, 不静默跳过。
    """
    import glob as _glob
    out: List[Tuple[str, int]] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        path, repeat = part, 1
        if "*" in part and part.rsplit("*", 1)[1].isdigit():
            path, rep_s = part.rsplit("*", 1)
            repeat = int(rep_s)
            if repeat < 1:
                raise ValueError(f"--text-path 重复次数必须 ≥1: {part}")
        if os.path.isdir(path):
            files = sorted(
                os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs
                if os.path.splitext(f)[1].lower() in TEXT_FILE_EXTS
            )
            if not files:
                raise FileNotFoundError(f"--text-path 目录下没有文本文件 ({', '.join(TEXT_FILE_EXTS)}): {path}")
        elif os.path.isfile(path):
            files = [path]
        else:
            files = sorted(f for f in _glob.glob(path, recursive=True) if os.path.isfile(f))
            if not files:
                raise FileNotFoundError(f"--text-path 找不到文件: {path}")
        for f in files:
            if os.path.getsize(f) == 0:
                raise ValueError(f"--text-path 文件为空: {f}")
            with open(f, "rb") as fb:
                head = fb.read(1 << 16)
            try:
                head.decode("utf-8")
            except UnicodeDecodeError as e:
                # 可能只是 64KB 边界切断了一个多字节字符: 错误不在末尾 4 字节内才算非 UTF-8
                if e.start < len(head) - 4:
                    raise ValueError(f"--text-path 文件不是 UTF-8 编码: {f} ({e})") from e
            out.append((f, repeat))
    return out


def iter_text_documents(files: List[Tuple[str, int]], doc_chars: int,
                        shard_idx: int = 0, n_shards: int = 1) -> Iterator[str]:
    """
    把本地纯文本文件切成训练文档 (遍历一遍, 不循环)。

    按空行分段, 连续的段落合并到约 doc_chars 个字符为一篇文档 (不跨文件): 长书被切成多篇连续长文本,
    段落很短的文件也不会因为单段 <32 token 被丢弃。合并后超过 2×doc_chars 的文档 (超长单段) 按字符硬切。
    文件逐行流式读取, 大文件不会整个读进内存。文档按序号轮流分给各分片 (rank × DataLoader worker)。
    """
    k = 0

    def _emit(doc: str):
        nonlocal k
        for i in range(0, len(doc), doc_chars * 2):
            if k % n_shards == shard_idx:
                yield doc[i:i + doc_chars * 2]
            k += 1

    for path, repeat in files:
        for _ in range(repeat):
            buf: List[str] = []
            para: List[str] = []
            plen = n = 0
            with open(path, "r", encoding="utf-8-sig", errors="strict") as f:
                for line in f:
                    if line.strip():
                        para.append(line)
                        plen += len(line)
                        if plen < doc_chars * 2:
                            continue
                    # 空行 (段落结束) 或单段过长: 收段
                    t = "".join(para).strip("\n")
                    para.clear()
                    plen = 0
                    if t.strip():
                        buf.append(t)
                        n += len(t) + 2
                    if n >= doc_chars:
                        yield from _emit("\n\n".join(buf))
                        buf.clear()
                        n = 0
                t = "".join(para).strip("\n")
                if t.strip():
                    buf.append(t)
                if buf:
                    yield from _emit("\n\n".join(buf))


def load_hlbd_texts(spec: str, seed: Optional[int] = None,
                    dedup_repeats: bool = False) -> List[str]:
    """
    加载一个或多个 HLBD 文件为训练文本。

    spec: 逗号分隔的文件列表, 每项可带 "*N" 后缀表示重复 N 次 (上采样), 例如
          "data/HLBD_Full_V2.json,data/HLBD_Hardcore_Full_V2.json*4"
          支持 HLBD Full (samples 分层格式) 与 HLBD Hardcore (data 模块问答格式)。
    seed: 多文件 / 有重复时按此种子打乱, 让打包块内混合各来源; None 表示不打乱。
    dedup_repeats: 忽略 "*N" (分词器语料只需要每条一次)。

    任一文件不存在或解析出 0 条文本都会抛异常, 不静默跳过。
    """
    from apt.core.data.hlbd.hlbd_adapter import HLBDDataProcessor

    texts: List[str] = []
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for part in parts:
        path, repeat = part, 1
        if "*" in part:
            path, rep = part.rsplit("*", 1)
            repeat = int(rep)
            if repeat < 1:
                raise ValueError(f"HLBD 重复次数必须 ≥1: {part}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"HLBD 数据文件不存在: {path}")
        processor = HLBDDataProcessor(data_path=path)
        file_texts = processor.process_data(include_multilingual=True, include_separate_levels=True)
        if not file_texts:
            raise ValueError(f"HLBD 文件解析出 0 条训练文本 (格式不受支持?): {path}")
        n = 1 if dedup_repeats else repeat
        texts.extend(file_texts * n)
        logger.info(f"HLBD 来源: {path}  {len(file_texts)} 条 × {n}")

    if seed is not None and (len(parts) > 1 or any("*" in p for p in parts)):
        import random as _random
        _random.Random(seed).shuffle(texts)
    return texts


# ============================================================================
# 第一部分: 混合流式数据集 (C4 + mC4 + FineWeb + HLBD)
# ============================================================================

class InterleavedStreamDataset(torch.utils.data.IterableDataset):
    """
    交替采样的流式数据集。

    从多个 HuggingFace 流式数据集 + 本地 HLBD 数据中,
    按指定权重随机抽取样本, 实现数据稀释混合学习。

    支持的数据源:
      - C4: allenai/c4 (英文, ~365GB)
      - Chinese-C4: shjwudp/chinese-c4 (中文)
      - FineWeb: HuggingFaceFW/fineweb (英文, ~15T tokens)
      - BookCorpus: rojagtap/bookcorpus (~4.6GB, 7185 本英文书, MIT License)
      - Cosmopedia: HuggingFaceTB/cosmopedia (25B tokens, 合成教科书/故事, Apache 2.0)
      - ProLong-TextFull: orionweller/ProLong-TextFull (MDS 格式, arxiv+books+openwebmath,
                          需提前下载到本地并安装 mosaicml-streaming)
      - Wikipedia: omarkamali/wikipedia-monthly (多语言, 月更, 流式)
      - arXiv/数学: EleutherAI/proof-pile-2 (arXiv LaTeX 源 + 代数计算栈 + 数学网页, 55B tokens)
      - Code: codeparrot/github-code (115M 文件, 多语言代码)
      - HLBD: 本地分层语言启蒙数据集 (结构化课程数据)
      - 本地纯文本: --text-path 指定的书稿 / 语料 (.txt .md 等), 循环遍历 (继续预训练用)
    """

    def __init__(
        self,
        tokenizer,
        max_seq_len: int = 2048,
        # 数据集权重: 控制各数据源的采样比例
        weights: Optional[Dict[str, float]] = None,
        # 本地数据路径
        hlbd_path: Optional[str] = None,
        # 本地纯文本 (书稿 / 语料 .txt .md 等, 继续预训练用): 逗号分隔的文件 / 目录 / 通配符, 可带 *N
        text_path: Optional[str] = None,
        text_doc_chars: int = 6000,
        # 本地数据集目录 (用于持续课程学习)
        datasets_dir: Optional[str] = None,
        # HuggingFace 数据集开关
        use_c4: bool = True,
        use_mc4_zh: bool = True,
        use_fineweb: bool = True,
        use_bookcorpus: bool = False,
        use_cosmopedia: bool = False,
        cosmopedia_subset: str = "web_samples_v2",
        use_prolong: bool = False,
        prolong_path: Optional[str] = None,
        prolong_subsets: Optional[List[str]] = None,
        use_wiki: bool = False,
        use_arxiv: bool = False,
        use_finemath: bool = False,
        finemath_config: str = "finemath-4plus",
        use_code: bool = False,
        # SmolLM-Corpus (HuggingFaceTB/smollm-corpus): 额外训练 (extra training) 的知识补充源
        use_smollm: bool = False,
        smollm_subsets: Optional[List[str]] = None,
        # 中文知识补充: 百度百科 (mohamedah/baidu_baike) + 中文合成教科书 (opencsg/chinese-cosmopedia)
        use_zh_knowledge: bool = False,
        # 百科保实体反序训练: 每篇百科以此概率在正文后追加导语句的 "反序: ..." 版本 (0 = 关闭)
        baike_reverse_prob: float = 0.0,
        baike_reverse_sentences: int = 8,
        wiki_langs: Optional[List[str]] = None,  # Wikipedia 语言 (wikipedia-monthly latest.<lang>), 默认 ["en"]
        # 顺序遍历模式: 指定的数据源按顺序完整过一遍 (不随机跳跃)
        # "sequential" = 顺序遍历, "interleaved" = 随机采样 (默认)
        wiki_mode: str = "sequential",
        arxiv_mode: str = "sequential",
        code_mode: str = "sequential",
        # Code 数据集语言过滤
        code_languages: Optional[List[str]] = None,
        # 随机种子
        seed: int = 42,
        # 每次从流中预取的文档数
        buffer_size: int = 1000,
        # 分布式: 在多进程中按 rank 跳过
        rank: int = 0,
        world_size: int = 1,
        # 有配比的数据源连不上时: False (默认) = 报错停止; True = 跳过, 其余数据源按比例放大
        allow_missing_sources: bool = False,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.allow_missing_sources = bool(allow_missing_sources)
        self.buffer_size = buffer_size
        self.rank = rank
        self.world_size = world_size

        # 默认权重
        self.weights = weights or {
            "c4_en": 0.35,
            "chinese_c4": 0.20,
            "fineweb": 0.25,
            "hlbd": 0.10,
            "text": 0.00,
            "bookcorpus": 0.00,
            "cosmopedia": 0.00,
            "prolong": 0.00,
            "wiki": 0.00,
            "arxiv": 0.00,
            "finemath": 0.00,
            "code": 0.00,
            "smollm": 0.00,
            "baike": 0.00,
            "zh_cosmopedia": 0.00,
        }

        self.use_smollm = use_smollm
        self.use_zh_knowledge = use_zh_knowledge
        self.baike_reverse_prob = float(baike_reverse_prob)
        self.baike_reverse_sentences = int(baike_reverse_sentences)
        self._reverse_split = None
        self._reverse_rng = None
        if self.baike_reverse_prob > 0:
            # 倒序单元直接用模型自己的 BPE 词元 (与训练时看到的单元一致, 不引入外部分词库)
            hf = getattr(tokenizer, "_tokenizer", None)
            if hf is None or not hasattr(hf, "encode"):
                raise ValueError("--baike-reverse-prob > 0 需要 HuggingFace tokenizers 后端的 BPE 分词器 (AdaptiveBPETokenizer)")
            import functools
            self._reverse_split = functools.partial(_bpe_units_with, hf)   # 可 pickle, DataLoader spawn worker 也能用
        self.smollm_subsets = list(smollm_subsets) if smollm_subsets else list(SMOLLM_TEXT_SUBSETS)
        self.use_c4 = use_c4
        self.use_mc4_zh = use_mc4_zh
        self.use_fineweb = use_fineweb
        self.use_bookcorpus = use_bookcorpus
        self.use_cosmopedia = use_cosmopedia
        self.cosmopedia_subset = cosmopedia_subset
        self.use_prolong = use_prolong
        self.prolong_path = prolong_path
        self.prolong_subsets = prolong_subsets or ["books"]
        self.use_wiki = use_wiki
        self.use_arxiv = use_arxiv
        self.use_finemath = use_finemath
        self.finemath_config = finemath_config
        self.use_code = use_code
        self.wiki_mode = wiki_mode
        self.wiki_langs = list(wiki_langs) if wiki_langs else ["en"]
        self.arxiv_mode = arxiv_mode
        self.code_mode = code_mode
        self.code_languages = code_languages or ["Python", "JavaScript", "TypeScript",
                                                  "Java", "C", "C++", "Go", "Rust"]
        self.hlbd_path = hlbd_path
        self.datasets_dir = datasets_dir
        self.text_doc_chars = int(text_doc_chars)
        if self.text_doc_chars < 100:
            raise ValueError(f"text_doc_chars 太小: {self.text_doc_chars}")
        # 在主进程里就解析并校验文件 (路径写错时立刻报错, 而不是在 DataLoader worker 里才失败)
        self.text_files = resolve_text_files(text_path) if text_path else []
        for _f, _r in self.text_files:
            logger.info(f"本地文本来源: {_f}  ({os.path.getsize(_f) / 1e6:.2f} MB) × {_r}")

        # 持续课程学习管理器
        self._curriculum = CurriculumManager(datasets_dir)

        # HLBD 本地数据缓存 (小数据集, 直接全量加载)
        self._hlbd_texts: Optional[List[str]] = None

    def _load_hlbd(self) -> List[str]:
        """加载本地 HLBD 数据集"""
        if self._hlbd_texts is not None:
            return self._hlbd_texts

        if not self.hlbd_path:
            logger.warning("未指定 HLBD 数据路径, 跳过 HLBD")
            self._hlbd_texts = []
            return self._hlbd_texts

        import time as _time
        _max_retries = 3
        for _attempt in range(_max_retries):
            try:
                self._hlbd_texts = load_hlbd_texts(self.hlbd_path, seed=self.seed + self.rank)
                logger.info(f"HLBD 加载完成: {len(self._hlbd_texts)} 个样本")
                return self._hlbd_texts
            except Exception as e:
                if _attempt < _max_retries - 1:
                    _wait = 2 ** _attempt
                    logger.warning(
                        f"HLBD 加载失败 (尝试 {_attempt+1}/{_max_retries}): {e!r}, "
                        f"{_wait}s 后重试", exc_info=True
                    )
                    _time.sleep(_wait)
                else:
                    logger.error(
                        f"HLBD 加载失败 (已重试 {_max_retries} 次): {e!r}",
                        exc_info=True
                    )
                    self._hlbd_texts = []

        return self._hlbd_texts

    def _create_prolong_iter(self) -> Optional[Iterator[Dict[str, Any]]]:
        """
        创建 ProLong-TextFull MDS 格式数据迭代器。

        ProLong-TextFull (orionweller/ProLong-TextFull) 使用 MosaicML Streaming
        的 MDS 格式存储, 需要:
          1. 提前将数据集下载到本地:
               huggingface-cli download orionweller/ProLong-TextFull \\
                   --repo-type dataset --local-dir ./prolong_textfull
          2. 安装 mosaicml-streaming:
               pip install mosaicml-streaming

        目录结构示例:
          <prolong_path>/
              arxiv/
                  1-2/   <- 每个子目录是一个独立 MDS shard 组
                      index.json
                      shard.00000.mds.zstd
                  1-7/
                      ...
              books/
                  3-9/
                      ...
              openwebmath/
                  0-7/
                      ...

        Returns:
            产生 {"text": str} 的生成器, 或 None (路径不存在时)
        """
        if not self.prolong_path or not os.path.isdir(self.prolong_path):
            logger.warning(
                f"ProLong 路径未指定或不存在: {self.prolong_path}\n"
                "  请通过 --prolong-path 指定本地下载目录。"
            )
            return None

        if not _MOSAICML_STREAMING_AVAILABLE:
            raise ImportError(
                "ProLong-TextFull 需要 mosaicml-streaming:\n"
                "  pip install mosaicml-streaming\n"
                "安装后重启训练。"
            )

        prolong_path = self.prolong_path
        prolong_subsets = self.prolong_subsets

        def _mds_gen() -> Iterator[Dict[str, Any]]:
            for subset in prolong_subsets:
                subset_dir = os.path.join(prolong_path, subset)
                if not os.path.isdir(subset_dir):
                    logger.warning(f"ProLong 子集目录不存在, 跳过: {subset_dir}")
                    continue

                # 每个子目录 (如 1-2, 1-7) 是一个独立的 MDS shard 组
                shard_groups = sorted([
                    d for d in os.listdir(subset_dir)
                    if os.path.isdir(os.path.join(subset_dir, d))
                ])
                if not shard_groups:
                    logger.warning(f"ProLong {subset}: 未找到 shard 子目录")
                    continue

                for sg in shard_groups:
                    sg_path = os.path.join(subset_dir, sg)
                    try:
                        ds = _MDSLocalDataset(local=sg_path)
                        logger.info(
                            f"ProLong {subset}/{sg}: {len(ds)} 个样本"
                        )
                        for i in range(len(ds)):
                            sample = ds[i]
                            # MDS 样本字段名因 shard 可能不同, 依次尝试
                            text = (
                                sample.get("text")
                                or sample.get("content")
                                or sample.get("raw_content")
                                or ""
                            )
                            if text:
                                yield {"text": text}
                    except Exception as e:
                        logger.warning(f"ProLong MDS 读取失败 {sg_path}: {e}")

        return _mds_gen()

    def _create_hf_stream(self, dataset_name: str, subset: Optional[str] = None,
                          **extra_kwargs):
        """创建 HuggingFace 流式数据集迭代器"""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "需要安装 datasets 库: pip install datasets\n"
                "流式加载不需要下载完整数据集, 会按需从 HuggingFace Hub 拉取。"
            )

        filter_fn = extra_kwargs.pop("filter_fn", None)
        kwargs = {"streaming": True, "split": "train"}
        kwargs.update(_HF_LOAD_KWARGS)
        kwargs.update(extra_kwargs)
        if subset:
            ds = load_dataset(dataset_name, subset, **kwargs)
        else:
            ds = load_dataset(dataset_name, **kwargs)

        # 按 rank 做分片, 避免各进程读到相同数据
        # 按 (rank × DataLoader worker) 分片, 避免各进程 / 各 worker 读到相同数据
        shard_idx, n_shards = _data_shard(self.rank, self.world_size)

        # 文件分片太少 (如百度百科只有 1 个 parquet) 时, datasets 在 DataLoader worker 里会按文件再分一次,
        # 多出来的 worker 被直接停掉 ("Too many dataloader workers"), 该数据源实际只剩 1 个 worker 在读、
        # 采样比例远低于设定。这种情况下改为: 非流式下载到本地 Arrow 缓存, 再切成足够多的分片。
        _wi = torch.utils.data.get_worker_info()
        need = n_shards * (_wi.num_workers if _wi is not None else 1)  # 按节点分一次, worker 内再分一次
        if n_shards > 1 and getattr(ds, "num_shards", need) < need:
            local_kwargs = {k: v for k, v in kwargs.items() if k != "streaming"}
            logger.warning(f"{dataset_name} 只有 {ds.num_shards} 个文件分片 (需要 ≥{need}), "
                           f"改为下载到本地缓存后切成 {max(64, need)} 片读取")
            local = (load_dataset(dataset_name, subset, **local_kwargs) if subset
                     else load_dataset(dataset_name, **local_kwargs))
            ds = local.to_iterable_dataset(num_shards=max(64, need))
        if n_shards > 1:
            from datasets.distributed import split_dataset_by_node
            ds = split_dataset_by_node(ds, rank=shard_idx, world_size=n_shards)

        # 样本过滤 (如按编程语言); 放在 skip 之前, 使"已读条数"按过滤后计
        if filter_fn is not None:
            ds = ds.filter(filter_fn)

        # 重连时跳过已读过的样本 (由主循环在重连前设置)
        skip = getattr(self, "_pending_skip", 0)
        if skip:
            ds = ds.skip(skip)
            self._pending_skip = 0

        return iter(ds)

    def _extract_text(self, example: Dict[str, Any], source: str) -> Optional[str]:
        """从不同数据源的样本中提取文本"""
        # --- Code 数据集: codeparrot/github-code ---
        # 旧脚本输出 "code"+"language"; 直读 parquet 时是 "content", 语言由扩展名推断
        # --- 百度百科: 词条正文在 "content"; 正文不以词条名开头时补上标题, 让实体名和事实出现在同一段;
        #     去掉 "[1]" / "[2-3]" 这类引用角标 (对语言模型是噪声) ---
        if source == "baike":
            content = (example.get("content") or "").strip()
            if not content:
                return None
            content = _BAIKE_CITE_RE.sub("", content)
            title = (example.get("title") or "").strip()
            if title and not content.startswith(title):
                content = f"{title}\n{content}"
            if self.baike_reverse_prob > 0:
                if self._reverse_rng is None:   # 每个 DataLoader worker / rank 各自的随机流
                    import random as _random
                    wi = torch.utils.data.get_worker_info()
                    self._reverse_rng = _random.Random(self.seed * 1000 + self.rank * 64 + (wi.id if wi else 0))
                if self._reverse_rng.random() < self.baike_reverse_prob:
                    rev = baike_reverse_lines(content, title, self._reverse_split, self.baike_reverse_sentences)
                    if rev:
                        content = content + "\n" + "\n".join(rev)
            return content

        if source == "code":
            code = example.get("code") or example.get("content") or ""
            if code:
                # 可选: 加上文件路径作为上下文
                path = example.get("path", "")
                lang = example.get("language") or _CODE_EXT_TO_LANG.get(
                    os.path.splitext(str(path))[1].lower(), "")
                if path:
                    return f"# {path} ({lang})\n{code}"
                return code
            return None

        # --- Wiki 数据集: wikipedia-monthly 使用 "text" 字段 ---
        # --- arXiv 数据集: proof-pile-2 使用 "text" 字段 ---
        # --- FineMath: HuggingFaceTB/finemath 使用 "text" 字段 ---
        # --- C4 / Chinese-C4 / FineWeb 都使用 "text" 字段 ---
        if "text" in example:
            return example["text"]

        # mC4 兼容
        if "content" in example:
            return example["content"]

        return None

    def _tokenize_and_chunk(self, text: str) -> List[torch.Tensor]:
        """
        将文本分词并切分为固定长度的训练块。

        对长文档: 切成多个 max_seq_len 的 chunk (无重叠)。
        对短文档: 保留为一个较短的 chunk, 后续由 collate_fn padding。
        """
        ids = self.tokenizer.encode(text)

        # tokenizer.encode 可能返回 Tensor 或 list
        if isinstance(ids, torch.Tensor):
            ids = ids.squeeze(0) if ids.dim() > 1 else ids
        else:
            ids = torch.tensor(ids, dtype=torch.long)

        if len(ids) == 0:
            return []

        chunks = []
        for start in range(0, len(ids), self.max_seq_len):
            chunk = ids[start : start + self.max_seq_len]
            if len(chunk) >= 32:  # 太短的 chunk 丢弃
                chunks.append(chunk)

        return chunks

    def _init_source(self, name: str, connect_fn, weight: float,
                     target_dict: dict, names_list: list, weights_list: list,
                     label: str):
        """辅助: 尝试连接一个数据源并注册到目标 dict"""
        try:
            stream = connect_fn()
            target_dict[name] = stream
            names_list.append(name)
            weights_list.append(weight)
            # 记录连接函数: 流在读取中途抛异常 (如 HF 429 限流) 后生成器即失效,
            # 主循环据此重连, 而不是把该数据源误判为"已耗尽"
            self._stream_factories[name] = connect_fn
            logger.info(f"{label} 流式数据集已连接")
        except Exception as e:
            self._source_failed(label, weight, e)

    def _source_failed(self, label: str, weight: float, err: Exception) -> None:
        """有配比的数据源连接失败。静默跳过会让其余数据源按比例放大, 数据配比与预设不符
        (1B 那次缺 zstandard, Chinese-C4 全程没加载, 日志里只有一行警告), 所以默认报错。"""
        if self.allow_missing_sources:
            logger.warning(f"{label} 连接失败, 跳过 (配比 {weight} 由其余数据源按比例分摊): {err}")
            return
        raise RuntimeError(
            f"{label} 连接失败 (配比 {weight}): {err}。"
            f"跳过它会让其余数据源按比例放大; 确认要跳过就加 --allow-missing-sources"
        ) from err

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """
        混合采样迭代器。

        两种模式:
          - interleaved (随机交替): C4/Chinese-C4/FineWeb/HLBD 等大规模数据按权重随机采样
          - sequential (顺序遍历): Wiki/arXiv/Code 等知识密集型数据按顺序完整遍历

        顺序数据源会在每 seq_interval 个随机样本后插入一个顺序文档,
        确保整个数据集被完整学习一遍, 而不是随机跳跃式采样。
        """
        import random
        # 每个 (rank, worker) 用不同种子: 旧逻辑只用 rank, 同一进程内多个 DataLoader worker
        # 的抽样序列完全相同, 产出相同的 batch (Blackwell 默认 4 worker → 每个 batch 训 4 遍)
        shard_idx, n_shards = _data_shard(self.rank, self.world_size)
        rng = random.Random(self.seed * 1000 + shard_idx)
        self._stream_factories = {}  # name -> connect_fn (供读取异常后重连)

        # === 初始化: 分为 interleaved (随机) 和 sequential (顺序) 两组 ===
        interleaved_sources = {}
        interleaved_names = []
        interleaved_weights = []

        sequential_sources = {}   # name -> iterator
        sequential_names = []
        sequential_weights = {}   # name -> weight (用于计算插入频率)

        # --- 判断某个数据源该进哪组 ---
        mode_map = {
            "wiki": self.wiki_mode,
            "arxiv": self.arxiv_mode,
            "finemath": "interleaved",  # FineMath 始终 interleaved（数据量小，顺序遍历无意义）
            "code": self.code_mode,
        }

        def _register_source(src_name, connect, w, mode, label):
            """按 mode 把一个 HF 流注册为 interleaved 或 sequential 数据源, 并记录连接函数供重连"""
            mode_map[src_name] = mode
            if mode != "sequential":
                self._init_source(src_name, connect, w, interleaved_sources,
                                  interleaved_names, interleaved_weights, f"{label} [随机交替]")
                return
            try:
                sequential_sources[src_name] = connect()
                sequential_names.append(src_name)
                sequential_weights[src_name] = w
                self._stream_factories[src_name] = connect
                logger.info(f"{label} [顺序遍历] 已连接")
            except Exception as e:
                self._source_failed(label, w, e)

        # --- C4 (en): 始终 interleaved ---
        if self.use_c4 and self.weights.get("c4_en", 0) > 0:
            self._init_source(
                "c4_en",
                lambda: self._create_hf_stream("allenai/c4", "en"),
                self.weights["c4_en"],
                interleaved_sources, interleaved_names, interleaved_weights,
                "C4 (en)",
            )

        # --- Chinese-C4 (替代旧版 mC4): 始终 interleaved ---
        zh_weight = self.weights.get("chinese_c4", 0) or self.weights.get("mc4_zh", 0)
        if self.use_mc4_zh and zh_weight > 0:
            self._init_source(
                "chinese_c4",
                lambda: self._create_hf_stream("shjwudp/chinese-c4"),
                zh_weight,
                interleaved_sources, interleaved_names, interleaved_weights,
                "Chinese-C4 (shjwudp/chinese-c4)",
            )

        # --- FineWeb: 始终 interleaved ---
        if self.use_fineweb and self.weights.get("fineweb", 0) > 0:
            self._init_source(
                "fineweb",
                lambda: self._create_hf_stream("HuggingFaceFW/fineweb"),
                self.weights["fineweb"],
                interleaved_sources, interleaved_names, interleaved_weights,
                "FineWeb",
            )

        # --- BookCorpus (rojagtap/bookcorpus): 始终 interleaved ---
        if self.use_bookcorpus and self.weights.get("bookcorpus", 0) > 0:
            self._init_source(
                "bookcorpus",
                lambda: self._create_hf_stream("rojagtap/bookcorpus"),
                self.weights["bookcorpus"],
                interleaved_sources, interleaved_names, interleaved_weights,
                "BookCorpus (rojagtap/bookcorpus)",
            )

        # --- Cosmopedia (HuggingFaceTB/cosmopedia): 始终 interleaved ---
        # 默认子集 web_samples_v2 (~50% 数据量); 可通过 cosmopedia_subset 指定其他子集:
        # auto_math_text / khanacademy / openstax / stanford / stories / web_samples_v1 / wikihow
        if self.use_cosmopedia and self.weights.get("cosmopedia", 0) > 0:
            _cosmo_subset = self.cosmopedia_subset  # 捕获到局部变量, 避免闭包陷阱
            self._init_source(
                "cosmopedia",
                lambda: self._create_hf_stream(
                    "HuggingFaceTB/cosmopedia", _cosmo_subset
                ),
                self.weights["cosmopedia"],
                interleaved_sources, interleaved_names, interleaved_weights,
                f"Cosmopedia ({_cosmo_subset})",
            )

        # --- ProLong-TextFull (MDS 格式, 需本地路径): 始终 interleaved ---
        # 包含 arxiv / books / openwebmath 三个子集
        if self.use_prolong and self.weights.get("prolong", 0) > 0:
            try:
                prolong_iter = self._create_prolong_iter()
                if prolong_iter is not None:
                    interleaved_sources["prolong"] = prolong_iter
                    interleaved_names.append("prolong")
                    interleaved_weights.append(self.weights["prolong"])
                    logger.info(
                        f"ProLong-TextFull 已加载: subsets={self.prolong_subsets}"
                    )
            except ImportError as e:
                logger.warning(f"ProLong 加载失败, 跳过: {e}")

        # --- Wikipedia (omarkamali/wikipedia-monthly) ---
        # 多语言: wiki_langs=["en","zh"] → 数据源 "wiki" (en) + "wiki_zh", wiki 权重在各语言间平分
        if self.use_wiki and self.weights.get("wiki", 0) > 0:
            langs = self.wiki_langs or ["en"]
            w = self.weights["wiki"] / len(langs)
            for lang in langs:
                src_name = "wiki" if lang == "en" else f"wiki_{lang}"
                _cfg = f"latest.{lang}"  # 默认参数绑定, 避免循环闭包陷阱
                _register_source(
                    src_name,
                    lambda c=_cfg: self._create_hf_stream("omarkamali/wikipedia-monthly", c),
                    w, self.wiki_mode, f"Wikipedia ({lang}, wikipedia-monthly)",
                )

        # --- arXiv/数学 (EleutherAI/proof-pile-2: arXiv LaTeX源 + 代数计算栈 + 数学网页) ---
        # proof-pile-2 default 配置包含:
        #   arxiv LaTeX 源 (~29B tokens, 真实数学符号，非 PDF 解析)
        #   algebraic-stack (11B tokens, Lean/Coq/Isabelle/CAS 形式化代码)
        #   open-web-math (15B tokens)
        # 合计 ~55B tokens，Llemma 7B/34B 预训练验证配方
        # proof-pile-2 仓库只有旧式 dataset script (proof-pile-2.py), 新版 datasets 已不支持脚本;
        # 数据本身是 jsonl.zst 文件, 这里用通用 json 加载器直接读 hf:// 上的数据文件 (需 zstandard)。
        if self.use_arxiv and self.weights.get("arxiv", 0) > 0:
            _pp2 = "hf://datasets/EleutherAI/proof-pile-2"
            _pp2_files = [f"{_pp2}/{sub}/train/*.jsonl.zst"
                          for sub in ("arxiv", "open-web-math", "algebraic-stack")]
            _register_source(
                "arxiv",
                lambda: self._create_hf_stream("json", data_files={"train": _pp2_files}),
                self.weights["arxiv"], self.arxiv_mode,
                "arXiv/数学 (proof-pile-2: LaTeX源+数学网页+代数栈, 直读 jsonl.zst)",
            )

        # --- FineMath (HuggingFaceTB/finemath: 高质量数学解题内容) ---
        # LLaMA-3.1-70B 打分过滤的数学网页内容
        #   finemath-3plus: 34B tokens (3-5 分)
        #   finemath-4plus:  9.6B tokens (4-5 分, 质量更高)
        if self.use_finemath and self.weights.get("finemath", 0) > 0:
            # FineMath 始终 interleaved (见 mode_map), 走 _init_source 以支持读取异常后重连
            _fm_config = self.finemath_config
            self._init_source(
                "finemath",
                lambda: self._create_hf_stream("HuggingFaceTB/finemath", _fm_config),
                self.weights["finemath"],
                interleaved_sources, interleaved_names, interleaved_weights,
                f"FineMath ({_fm_config}: 高质量数学解题内容)",
            )

        # --- GitHub Code (codeparrot/github-code) ---
        # github-code 同样只有旧式脚本 (github-code.py); 数据是 data/train-*.parquet,
        # 用通用 parquet 加载器直读, 语言过滤在 filter 中做 (数据里 Go 写作 "GO", 故忽略大小写)。
        if self.use_code and self.weights.get("code", 0) > 0:
            # parquet 只有 repo_name/path/size/content/license, 没有 language 字段
            # (旧脚本按扩展名推断语言), 这里同样按 path 扩展名过滤
            _exts = _code_extensions(self.code_languages)
            _register_source(
                "code",
                lambda: self._create_hf_stream(
                    "parquet",
                    data_files={"train": "hf://datasets/codeparrot/github-code/data/train-*.parquet"},
                    filter_fn=lambda ex: os.path.splitext(str(ex.get("path", "")))[1].lower() in _exts,
                ),
                self.weights["code"], self.code_mode,
                f"GitHub Code ({', '.join(self.code_languages[:3])}..., 直读 parquet)",
            )

        # --- 中文知识补充 (额外训练): 始终 interleaved ---
        #   baike:          mohamedah/baidu_baike, 58.8 万条百度百科词条 (真实百科事实)
        #   zh_cosmopedia:  opencsg/chinese-cosmopedia, 1500 万篇合成教科书/故事, 约 70% 以百度百科为种子
        if self.use_zh_knowledge:
            for _src, _repo, _label in (
                ("baike", "mohamedah/baidu_baike", "百度百科 (mohamedah/baidu_baike)"),
                ("zh_cosmopedia", "opencsg/chinese-cosmopedia", "中文 Cosmopedia (opencsg/chinese-cosmopedia)"),
            ):
                if self.weights.get(_src, 0) > 0:
                    self._init_source(
                        _src,
                        lambda r=_repo: self._create_hf_stream(r),
                        self.weights[_src],
                        interleaved_sources, interleaved_names, interleaved_weights,
                        _label,
                    )

        # --- SmolLM-Corpus (HuggingFaceTB/smollm-corpus): 额外训练 (extra training) ---
        #   cosmopedia-v2:     3900 万篇合成教科书/博客/故事 (Mixtral 生成, 覆盖 3.4 万主题)
        #   fineweb-edu-dedup: 220B tokens 去重后的教育类网页
        # (python-edu 子集只有 blob_id, 正文需另从 S3 下载, 故不支持)
        # smollm 权重在各子集间平分, 数据源名为 smollm_<子集>; 始终 interleaved
        if self.use_smollm and self.weights.get("smollm", 0) > 0:
            w = self.weights["smollm"] / len(self.smollm_subsets)
            for sub in self.smollm_subsets:
                if sub not in SMOLLM_TEXT_SUBSETS:
                    raise ValueError(f"smollm-corpus 子集 {sub!r} 不含正文文本, 可用: {SMOLLM_TEXT_SUBSETS}")
                self._init_source(
                    f"smollm_{sub}",
                    lambda s=sub: self._create_hf_stream("HuggingFaceTB/smollm-corpus", s),
                    w,
                    interleaved_sources, interleaved_names, interleaved_weights,
                    f"SmolLM-Corpus ({sub})",
                )

        # --- 本地纯文本 (循环遍历): 始终 interleaved; 读完一遍从头再来 ---
        if self.text_files and self.weights.get("text", 0) > 0:
            _files, _dc = self.text_files, self.text_doc_chars

            def _text_stream():
                epoch = 0
                while True:
                    got = False
                    for doc in iter_text_documents(_files, _dc, shard_idx, n_shards):
                        got = True
                        yield {"text": doc}
                    if not got:   # 文档数少于分片数: 本分片轮不到, 不能空转
                        logger.warning(f"本地文本: 分片 {shard_idx}/{n_shards} 没有分到文档 "
                                       f"(文档数少于 rank × worker 数, 可调小 --text-doc-chars)")
                        return
                    epoch += 1
                    if shard_idx == 0:
                        logger.info(f"本地文本已遍历 {epoch} 遍, 从头继续")

            self._init_source(
                "text", _text_stream, self.weights["text"],
                interleaved_sources, interleaved_names, interleaved_weights,
                f"本地文本 ({len(self.text_files)} 个文件)",
            )

        # --- HLBD (本地, 循环采样): 始终 interleaved ---
        hlbd_texts = self._load_hlbd()
        # 各分片从 HLBD 列表的不同位置开始, 避免 worker 间打包出相同的块
        hlbd_idx = (len(hlbd_texts) * shard_idx // n_shards) if hlbd_texts else 0
        if hlbd_texts and self.weights.get("hlbd", 0) > 0:
            interleaved_names.append("hlbd")
            interleaved_weights.append(self.weights["hlbd"])
            logger.info(f"HLBD 本地数据已加载: {len(hlbd_texts)} 样本")

        if not interleaved_names and not sequential_names:
            raise RuntimeError("没有可用的数据源! 请检查网络连接、HLBD 数据路径或 --text-path / --weight-text。")

        # === 归一化 interleaved 权重 ===
        if interleaved_weights:
            total_w = sum(interleaved_weights)
            interleaved_weights = [w / total_w for w in interleaved_weights]

        # === 计算 sequential 插入频率 ===
        # seq_interval: 每产出 N 个 interleaved 样本后, 插入 1 个 sequential 文档
        # 越大的 weight → 插入越频繁 (interval 越小)
        # 公式: interval = round(1 / weight) ，weight=0.10 → 每 10 个随机样本插 1 个
        seq_intervals = {}
        for name in sequential_names:
            w = sequential_weights.get(name, 0.10)
            seq_intervals[name] = max(1, round(1.0 / w))

        if sequential_names:
            logger.info(
                f"顺序遍历数据源: "
                + ", ".join(f"{n} (每{seq_intervals[n]}步插入1篇)" for n in sequential_names)
            )

        # === 主循环 ===
        interleaved_exhausted = set()
        sequential_exhausted = set()
        consumed: Dict[str, int] = {}          # 每个流已读样本数 (重连时跳过)
        reconnect_errors: Dict[str, int] = {}  # 每个流连续读取错误次数
        sample_count = 0
        seq_round_robin = 0  # 轮询 sequential 数据源

        def _reconnect(name, sources: dict, err: Exception) -> bool:
            """
            流读取异常后的处理。HF 流式生成器抛异常 (如 429 限流、zstd/fsspec 错误) 后即失效,
            下次 next() 只会得到 StopIteration —— 旧逻辑会因此把数据源误判为"已耗尽/已遍历"。
            这里退避后重连并跳过已读样本。返回 False 表示放弃 (无连接函数或连续失败过多)。
            """
            factory = self._stream_factories.get(name)
            n_err = reconnect_errors.get(name, 0) + 1
            reconnect_errors[name] = n_err
            if factory is None or n_err > 8:
                logger.warning(f"{name} 读取异常且无法重连, 停用该数据源: {err!r}")
                return False
            wait = min(120, 5 * 2 ** (n_err - 1))
            logger.warning(f"{name} 读取异常 ({err!r}), {wait}s 后第 {n_err} 次重连 "
                           f"(跳过已读 {consumed.get(name, 0)} 条)")
            time.sleep(wait)
            try:
                self._pending_skip = consumed.get(name, 0)
                sources[name] = factory()
            except Exception as e2:
                self._pending_skip = 0
                logger.warning(f"{name} 重连失败: {e2!r}")
            return True

        # 辅助: 从一个数据源取下一篇文档并 yield 所有 chunk
        def _yield_from_source(name, stream):
            """从数据源取一篇文档, 返回 chunk 生成器"""
            try:
                example = next(stream)
                consumed[name] = consumed.get(name, 0) + 1
                reconnect_errors.pop(name, None)
            except StopIteration:
                return None  # 已耗尽
            except Exception as e:
                if not _reconnect(name, sequential_sources, e):
                    return None  # 放弃该源
                return []  # 已重连, 本轮视为空文档
            text = self._extract_text(example, name)
            if text is None or len(text.strip()) < 10:
                return []  # 空文档, 返回空 list (非 None, 表示未耗尽)
            return self._tokenize_and_chunk(text)

        while True:
            # 检查是否所有数据源都耗尽
            all_interleaved_done = (
                len(interleaved_exhausted) >= len(interleaved_names)
                if interleaved_names else True
            )
            all_sequential_done = (
                len(sequential_exhausted) >= len(sequential_names)
                if sequential_names else True
            )
            if all_interleaved_done and all_sequential_done:
                break

            sample_count += 1

            # === 持续课程学习: 每 1000 个样本检查 curriculum.json ===
            if sample_count % 1000 == 0:
                update = self._curriculum.check_for_update()
                if update:
                    new_weights = update.get("weights")
                    if new_weights:
                        for i, name in enumerate(interleaved_names):
                            if name in new_weights:
                                interleaved_weights[i] = new_weights[name]
                        w_sum = sum(interleaved_weights)
                        if w_sum > 0:
                            interleaved_weights = [w / w_sum for w in interleaved_weights]
                        logger.info(f"课程权重已更新: {dict(zip(interleaved_names, interleaved_weights))}")
                    new_hlbd = update.get("hlbd_path")
                    if new_hlbd and new_hlbd != self.hlbd_path:
                        self.hlbd_path = new_hlbd
                        self._hlbd_texts = None
                        hlbd_texts = self._load_hlbd()
                        logger.info(f"HLBD 数据路径已切换: {new_hlbd}")

            # === 顺序数据源: 按频率插入 ===
            if sequential_names and not all_sequential_done:
                # 从上次停止的位置开始轮询, 每步只推进一格确保公平
                start_idx = seq_round_robin % len(sequential_names)
                for offset in range(len(sequential_names)):
                    seq_name = sequential_names[(start_idx + offset) % len(sequential_names)]

                    if seq_name in sequential_exhausted:
                        continue

                    interval = seq_intervals[seq_name]
                    if sample_count % interval != 0:
                        continue

                    stream = sequential_sources.get(seq_name)
                    if stream is None:
                        sequential_exhausted.add(seq_name)
                        continue

                    chunks = _yield_from_source(seq_name, stream)
                    if chunks is None:
                        logger.info(f"顺序数据源 {seq_name} 已完整遍历")
                        sequential_exhausted.add(seq_name)
                        continue

                    for chunk in chunks:
                        yield {"input_ids": chunk[:-1], "labels": chunk[1:]}
                    break  # 每步最多插入一篇 sequential 文档
                seq_round_robin += 1  # 每个主循环步进一格, 而非每次检查都步进

            # === Interleaved 数据源: 加权随机采样 ===
            if interleaved_names and not all_interleaved_done:
                chosen = rng.choices(interleaved_names, weights=interleaved_weights, k=1)[0]

                if chosen in interleaved_exhausted:
                    continue

                text = None

                if chosen == "hlbd":
                    if not hlbd_texts:
                        interleaved_exhausted.add("hlbd")
                        continue
                    # HLBD 绝大多数是短映射 (如 "英文: X -> 中文: Y", 约 10~30 token),
                    # 单条走 _tokenize_and_chunk 会被 <32 token 的门限全部丢弃。
                    # 这里把连续多条 HLBD 文本以 <eos> 分隔打包成一个 ≤max_seq_len 的块。
                    packed: List[int] = []
                    eos = self.tokenizer.eos_token_id
                    for _ in range(len(hlbd_texts)):
                        ids = self.tokenizer.encode(hlbd_texts[hlbd_idx % len(hlbd_texts)])
                        if isinstance(ids, torch.Tensor):
                            ids = ids.reshape(-1).tolist()
                        ids = list(ids)[: self.max_seq_len - 1] + [eos]
                        if packed and len(packed) + len(ids) > self.max_seq_len:
                            break  # 本条留给下一个打包块
                        packed.extend(ids)
                        hlbd_idx += 1
                    if len(packed) >= 2:
                        chunk = torch.tensor(packed, dtype=torch.long)
                        yield {"input_ids": chunk[:-1], "labels": chunk[1:]}
                    continue
                else:
                    stream = interleaved_sources.get(chosen)
                    if stream is None:
                        interleaved_exhausted.add(chosen)
                        continue
                    try:
                        example = next(stream)
                        consumed[chosen] = consumed.get(chosen, 0) + 1
                        text = self._extract_text(example, chosen)
                    except StopIteration:
                        logger.info(f"数据源 {chosen} 已耗尽 (已读 {consumed.get(chosen, 0)} 条)")
                        interleaved_exhausted.add(chosen)
                        continue
                    except Exception as e:
                        if not _reconnect(chosen, interleaved_sources, e):
                            interleaved_exhausted.add(chosen)
                        continue
                    reconnect_errors.pop(chosen, None)  # 读取成功, 清零连续错误计数

                if text is None or len(text.strip()) < 10:
                    continue

                chunks = self._tokenize_and_chunk(text)
                for chunk in chunks:
                    yield {"input_ids": chunk[:-1], "labels": chunk[1:]}


class SFTPackedDataset(torch.utils.data.IterableDataset):
    """
    监督微调 (SFT) 数据集: 对话模板 + 只对助手回答计算 loss + 打包。

    模板 (与推理时一致):
        用户：{问1}\\n助手：{答1}<eos>\\n用户：{问2}\\n助手：{答2}<eos>
    "用户：…助手：" 部分的 label 为 -100 (不学怎么提问), 只学回答内容和结尾的 <eos>
    (学会说完就停)。各段分别编码再拼接, 保证与推理时 encode("用户：…\\n助手：") 的切分一致。

    多条对话以 ≤max_seq_len 的块打包; 超长对话截断, 截断后没有可训练 token 的丢弃。
    数据按 (rank × DataLoader worker) 分片, 每轮 (epoch) 用不同种子重新打乱, 无限循环。
    """

    def __init__(self, tokenizer, max_seq_len: int, sft_spec: str,
                 user_tag: str = "用户：", assistant_tag: str = "助手：",
                 seed: int = 42, rank: int = 0, world_size: int = 1):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.user_tag = user_tag
        self.assistant_tag = assistant_tag
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.examples = self._encode_all(load_sft_conversations(sft_spec))
        if not self.examples:
            raise ValueError("SFT 数据编码后为空 (全部超长或没有回答?)")
        n_tok = sum(len(t) for t, _ in self.examples)
        n_train = sum(sum(m) for _, m in self.examples)
        logger.info(f"SFT 数据: {len(self.examples)} 条对话, 平均 {n_tok / len(self.examples):.0f} token, "
                    f"可训练 (助手回答) 占 {n_train / max(n_tok, 1):.1%}")

    def _ids(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text)
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        return list(ids)

    def _encode_all(self, convs):
        eos = self.tokenizer.eos_token_id
        limit = self.max_seq_len + 1  # 块长 = 输入 max_seq_len + 1 个移位目标
        out, truncated = [], 0
        for turns in convs:
            toks: List[int] = []
            mask: List[bool] = []  # True = 该 token 作为预测目标参与 loss
            for i, (q, a) in enumerate(turns):
                prefix = ("\n" if i else "") + f"{self.user_tag}{q}\n{self.assistant_tag}"
                p_ids = self._ids(prefix)
                a_ids = self._ids(a) + [eos]
                toks += p_ids; mask += [False] * len(p_ids)
                toks += a_ids; mask += [True] * len(a_ids)
            if len(toks) > limit:
                toks, mask = toks[:limit], mask[:limit]
                truncated += 1
            if any(mask[1:]):  # 第 0 个 token 不会作为目标
                out.append((toks, mask))
        if truncated:
            logger.info(f"SFT: {truncated} 条对话超过 {limit} token 被截断")
        return out

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        import random
        shard_idx, n_shards = _data_shard(self.rank, self.world_size)
        limit = self.max_seq_len + 1
        epoch = 0
        while True:
            order = list(range(len(self.examples)))
            random.Random(self.seed * 1000 + epoch).shuffle(order)  # 各分片同序, 再按分片取子集
            mine = order[shard_idx::n_shards] or order  # 数据比分片还少时退化为全量
            toks: List[int] = []
            mask: List[bool] = []
            for j in mine:
                t, mk = self.examples[j]
                if toks and len(toks) + len(t) > limit:
                    yield self._make(toks, mask)
                    toks, mask = [], []
                toks = toks + t
                mask = mask + mk
            if len(toks) >= 2:
                yield self._make(toks, mask)
            epoch += 1

    @staticmethod
    def _make(toks: List[int], mask: List[bool]) -> Dict[str, torch.Tensor]:
        t = torch.tensor(toks, dtype=torch.long)
        m = torch.tensor(mask, dtype=torch.bool)
        labels = torch.where(m[1:], t[1:], torch.full_like(t[1:], -100))
        return {"input_ids": t[:-1], "labels": labels}


class SFTTextMixDataset(torch.utils.data.IterableDataset):
    """
    SFT 对话 + 本地纯文本混合 (--sft-data 与 --text-path 同时给出时使用)。

    每个训练块以概率 text_ratio 取自本地纯文本 (整块计算 loss, 继续预训练原文),
    否则取自 SFT 对话 (只对助手回答计算 loss, 作为回放保住对话能力)。
    两边产出的块格式相同 ({"input_ids", "labels"}, 长度 ≤ max_seq_len), 共用 quickcook_collate_fn。
    两个子数据集各自按 (rank × DataLoader worker) 分片、各自无限循环; 抽签的随机数按分片设种子。
    """

    def __init__(self, sft_dataset: "SFTPackedDataset", text_dataset: "InterleavedStreamDataset",
                 text_ratio: float, seed: int = 42, rank: int = 0, world_size: int = 1):
        super().__init__()
        if not 0.0 < text_ratio < 1.0:
            raise ValueError(f"SFT + 纯文本混合时 --weight-text 必须在 (0, 1) 之间: {text_ratio}")
        self.sft_dataset = sft_dataset
        self.text_dataset = text_dataset
        self.text_ratio = float(text_ratio)
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        import random
        shard_idx, n_shards = _data_shard(self.rank, self.world_size)
        rng = random.Random(self.seed * 7919 + shard_idx)
        sft_it, text_it = iter(self.sft_dataset), iter(self.text_dataset)
        while True:
            yield next(text_it) if rng.random() < self.text_ratio else next(sft_it)


def quickcook_collate_fn(
    batch: List[Dict[str, torch.Tensor]],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    动态 padding 的 collate 函数。

    将一个 batch 中长度不等的 input_ids/labels pad 到同一长度。
    """
    if not batch:
        # 空 batch 防护: DataLoader 在流式数据源耗尽时可能产生空 batch
        return {
            "input_ids": torch.zeros(0, 1, dtype=torch.long),
            "labels": torch.full((0, 1), -100, dtype=torch.long),
            "attention_mask": torch.zeros(0, 1, dtype=torch.long),
        }

    input_ids_list = [item["input_ids"] for item in batch]
    labels_list = [item["labels"] for item in batch]

    max_len = max(t.size(0) for t in input_ids_list)
    # 将 max_len 向上对齐到 16 的倍数。
    # 原因：SDPA memory-efficient / flash backend 要求 attn_mask 的 stride(1) 为 4 的倍数。
    # 4D mask [B,1,T,T] 的 stride(1)=T²；T²%4=0 当且仅当 T 为偶数。
    # 对齐到 16 可确保 T%16=0 → T²%256=0，覆盖所有 backend 的对齐要求。
    # 额外 padding 位置在 attention_mask 中标 0（pad token），不计入 loss（labels=-100）。
    _SDPA_ALIGN = 16
    max_len = (max_len + _SDPA_ALIGN - 1) // _SDPA_ALIGN * _SDPA_ALIGN

    padded_input_ids = []
    padded_labels = []
    attention_masks = []

    for inp, lab in zip(input_ids_list, labels_list):
        pad_len = max_len - inp.size(0)
        if pad_len > 0:
            padded_input_ids.append(
                torch.cat([inp, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            )
            # label 的 padding 位置用 -100 (PyTorch CE loss 忽略)
            padded_labels.append(
                torch.cat([lab, torch.full((pad_len,), -100, dtype=torch.long)])
            )
            attention_masks.append(
                torch.cat([torch.ones(inp.size(0), dtype=torch.long),
                           torch.zeros(pad_len, dtype=torch.long)])
            )
        else:
            padded_input_ids.append(inp)
            padded_labels.append(lab)
            attention_masks.append(torch.ones(inp.size(0), dtype=torch.long))

    return {
        "input_ids": torch.stack(padded_input_ids),
        "labels": torch.stack(padded_labels),
        "attention_mask": torch.stack(attention_masks),
    }


# ============================================================================
# 第二部分: 自适应 Byte-Level BPE 分词器
# ============================================================================

class AdaptiveBPETokenizer:
    """
    自适应 Byte-Level BPE 分词器。

    设计参考:
      - DeepSeek BBPE: 以 UTF-8 byte 为基础单元, 仅 256 个 base token,
        天然支持任何语言, 不会产生 UNK。
      - Qwen tiktoken: 15万+ 大词表, 对中文/代码效率高。
      - LLaMA3 byte-level BPE: 非 SentencePiece, 直接操作字节序列。

    本实现:
      1. 基础: 使用 HuggingFace tokenizers 库训练 Byte-Level BPE
      2. 扩词: 支持从新语料增量学习新 merge rule, 自动扩展词表
      3. 特殊 token: <pad>, <eos>, <bos>, <unk>, <sep> 等
      4. 序列化: 保存/加载为 JSON 格式, 兼容 transformers

    用法:
        # 从语料训练新分词器
        tokenizer = AdaptiveBPETokenizer.train_from_corpus(
            corpus_files=["en_corpus.txt", "zh_corpus.txt"],
            vocab_size=65536,
        )

        # 从已保存的分词器加载, 并用新语料扩词
        tokenizer = AdaptiveBPETokenizer.load("tokenizer.json")
        tokenizer.expand_vocab(new_corpus_files=["new_data.txt"], target_vocab_size=70000)
    """

    # 特殊 token 定义 (固定 ID)
    SPECIAL_TOKENS = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
        "<sep>": 4,
        "<mask>": 5,
    }

    def __init__(self, backend_tokenizer=None, vocab_size: int = 65536):
        """
        Args:
            backend_tokenizer: HuggingFace tokenizers.Tokenizer 实例
            vocab_size: 目标词表大小
        """
        self._tokenizer = backend_tokenizer
        self._vocab_size = vocab_size

        # 如果没有后端分词器, 创建一个空的
        if self._tokenizer is None:
            self._build_empty_tokenizer()

    def _build_empty_tokenizer(self):
        """创建空的 Byte-Level BPE 分词器 (仅有 256 byte tokens + special tokens)"""
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors
        except ImportError:
            raise ImportError(
                "需要安装 tokenizers 库: pip install tokenizers\n"
                "这是 HuggingFace 的高性能 Rust 分词器。"
            )

        self._tokenizer = Tokenizer(models.BPE())
        self._tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self._tokenizer.decoder = decoders.ByteLevel()
        self._tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

        # 添加特殊 token
        from tokenizers import AddedToken
        special_list = [
            AddedToken(tok, special=True) for tok in self.SPECIAL_TOKENS.keys()
        ]
        self._tokenizer.add_special_tokens(special_list)

    @classmethod
    def train_from_corpus(
        cls,
        corpus_files: List[str],
        vocab_size: int = 65536,
        min_frequency: int = 2,
        show_progress: bool = True,
    ) -> "AdaptiveBPETokenizer":
        """
        从语料文件训练 Byte-Level BPE 分词器。

        Args:
            corpus_files: 语料文件路径列表 (每行一句文本)
            vocab_size: 目标词表大小
            min_frequency: 最低 merge 频次阈值
            show_progress: 是否显示训练进度

        Returns:
            训练好的 AdaptiveBPETokenizer 实例
        """
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders
            from tokenizers import processors, trainers
        except ImportError:
            raise ImportError("需要安装 tokenizers: pip install tokenizers")

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

        # 自动检测: 非TTY环境 (Slurm/重定向) 下禁用进度条
        import sys as _sys
        if show_progress and not _sys.stdout.isatty():
            logger.info("检测到非 TTY 环境 (Slurm/重定向), 禁用分词器训练进度条")
            show_progress = False

        # 使用 ByteLevel 的 256 个字节作为初始字母表
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            show_progress=show_progress,
            special_tokens=list(cls.SPECIAL_TOKENS.keys()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        # 验证语料文件存在
        valid_files = [f for f in corpus_files if os.path.exists(f)]
        if not valid_files:
            raise FileNotFoundError(f"没有找到有效的语料文件: {corpus_files}")

        logger.info(f"开始训练 Byte-Level BPE 分词器, 目标词表: {vocab_size}")
        logger.info(f"使用语料文件: {valid_files}")

        tokenizer.train(valid_files, trainer)

        actual_vocab_size = tokenizer.get_vocab_size()
        logger.info(f"分词器训练完成, 实际词表大小: {actual_vocab_size}")

        return cls(backend_tokenizer=tokenizer, vocab_size=actual_vocab_size)

    @classmethod
    def train_from_iterator(
        cls,
        text_iterator,
        vocab_size: int = 65536,
        min_frequency: int = 2,
        show_progress: bool = True,
    ) -> "AdaptiveBPETokenizer":
        """
        从文本迭代器训练 (适用于流式数据或内存中的数据)。

        Args:
            text_iterator: 产生文本字符串的迭代器
            vocab_size: 目标词表大小
            min_frequency: 最低频次
            show_progress: 是否显示训练进度 (Slurm等非TTY环境需设为False)

        Returns:
            训练好的分词器
        """
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers, decoders
            from tokenizers import processors, trainers
        except ImportError:
            raise ImportError("需要安装 tokenizers: pip install tokenizers")

        # 自动检测: 非TTY环境 (Slurm/重定向) 下禁用进度条,
        # 否则 Rust pyo3 写 stdout 时 panic (PanicException: failed printing to stdout)
        import sys as _sys
        if show_progress and not _sys.stdout.isatty():
            logger.info("检测到非 TTY 环境 (Slurm/重定向), 禁用分词器训练进度条")
            show_progress = False

        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            show_progress=show_progress,
            special_tokens=list(cls.SPECIAL_TOKENS.keys()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tokenizer.train_from_iterator(text_iterator, trainer)

        actual_vocab_size = tokenizer.get_vocab_size()
        logger.info(f"分词器训练完成 (从迭代器), 词表大小: {actual_vocab_size}")

        return cls(backend_tokenizer=tokenizer, vocab_size=actual_vocab_size)

    def expand_vocab(
        self,
        new_corpus_files: Optional[List[str]] = None,
        new_texts: Optional[List[str]] = None,
        target_vocab_size: Optional[int] = None,
    ):
        """
        自动扩词: 用新语料增量扩展词表。

        原理: 在现有 merge table 基础上, 对新语料中的 token
        再跑一轮 BPE 训练, 把新发现的高频 merge 追加到词表中。

        Args:
            new_corpus_files: 新语料文件列表
            new_texts: 新语料文本列表 (与 new_corpus_files 二选一)
            target_vocab_size: 扩词后的目标词表大小
        """
        try:
            from tokenizers import trainers, pre_tokenizers
        except ImportError:
            raise ImportError("需要安装 tokenizers: pip install tokenizers")

        if target_vocab_size is None:
            target_vocab_size = self._vocab_size + 10000

        current_size = self.vocab_size

        if target_vocab_size <= current_size:
            logger.info(
                f"目标词表 ({target_vocab_size}) <= 当前词表 ({current_size}), 无需扩词"
            )
            return

        logger.info(
            f"开始扩词: {current_size} -> {target_vocab_size} "
            f"(+{target_vocab_size - current_size} tokens)"
        )

        # 非TTY环境禁用进度条 (防止 pyo3 PanicException)
        import sys as _sys
        _show = _sys.stdout.isatty()

        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab_size,
            min_frequency=2,
            show_progress=_show,
            special_tokens=list(self.SPECIAL_TOKENS.keys()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            continuing_subword_prefix="",
        )

        if new_corpus_files:
            valid_files = [f for f in new_corpus_files if os.path.exists(f)]
            if valid_files:
                self._tokenizer.train(valid_files, trainer)
        elif new_texts:
            self._tokenizer.train_from_iterator(iter(new_texts), trainer)
        else:
            logger.warning("未提供新语料, 扩词跳过")
            return

        new_size = self._tokenizer.get_vocab_size()
        self._vocab_size = new_size
        logger.info(f"扩词完成, 新词表大小: {new_size} (+{new_size - current_size})")

    # ---- 编码/解码 API ----

    def encode(self, text: str, return_tensors: Optional[str] = None,
               max_length: Optional[int] = None, truncation: bool = False) -> Any:
        """编码文本为 token ID 序列"""
        encoding = self._tokenizer.encode(text)
        ids = encoding.ids

        if max_length and truncation and len(ids) > max_length:
            ids = ids[:max_length]

        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        """解码 token ID 序列为文本"""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def batch_encode(self, texts: List[str], max_length: Optional[int] = None,
                     truncation: bool = False) -> List[List[int]]:
        """批量编码"""
        encodings = self._tokenizer.encode_batch(texts)
        result = []
        for enc in encodings:
            ids = enc.ids
            if max_length and truncation and len(ids) > max_length:
                ids = ids[:max_length]
            result.append(ids)
        return result

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<pad>"]

    @property
    def eos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<eos>"]

    @property
    def bos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<bos>"]

    def save(self, path: str):
        """保存分词器到文件"""
        self._tokenizer.save(path)
        logger.info(f"分词器已保存到: {path}")

    @classmethod
    def load(cls, path: str) -> "AdaptiveBPETokenizer":
        """从文件加载分词器"""
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise ImportError("需要安装 tokenizers: pip install tokenizers")

        tokenizer = Tokenizer.from_file(path)
        vocab_size = tokenizer.get_vocab_size()
        logger.info(f"分词器已加载: {path}, 词表大小: {vocab_size}")
        return cls(backend_tokenizer=tokenizer, vocab_size=vocab_size)


# ============================================================================
# 第三部分: 分布式训练引擎
# ============================================================================

class DistributedConfig:
    """分布式训练配置"""

    def __init__(
        self,
        backend: str = "ddp",         # ddp / deepspeed / fsdp
        zero_stage: int = 2,           # DeepSpeed ZeRO stage (1/2/3)
        gradient_accumulation_steps: int = 1,
        use_gradient_checkpointing: bool = False,
        use_mixed_precision: bool = True,
        mixed_precision_dtype: str = "bf16",  # bf16 / fp16
        find_unused_parameters: bool = False,
    ):
        self.backend = backend
        self.zero_stage = zero_stage
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_mixed_precision = use_mixed_precision
        self.mixed_precision_dtype = mixed_precision_dtype
        self.find_unused_parameters = find_unused_parameters


def setup_distributed(dist_config: DistributedConfig):
    """
    初始化分布式训练环境。

    兼容 torchrun (RANK/WORLD_SIZE/LOCAL_RANK) 和 SLURM。

    Returns:
        (rank, world_size, local_rank, device)
    """
    if dist_config.backend == "deepspeed":
        try:
            import deepspeed
            deepspeed.init_distributed()
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        except ImportError:
            raise ImportError("需要安装 deepspeed: pip install deepspeed")
    else:
        # torchrun / SLURM
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
        elif "SLURM_PROCID" in os.environ:
            rank = int(os.environ["SLURM_PROCID"])
            world_size = int(os.environ["SLURM_NTASKS"])
            local_rank = rank % torch.cuda.device_count()
        else:
            # 单机单卡 fallback
            rank, world_size, local_rank = 0, 1, 0

        if world_size > 1 and not dist.is_initialized():
            nccl_available = torch.cuda.is_available()
            dist.init_process_group(
                backend="nccl" if nccl_available else "gloo",
                init_method="env://",
            )

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return rank, world_size, local_rank, device


def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_distributed(model, device, dist_config: DistributedConfig,
                           rank: int = 0, world_size: int = 1):
    """
    按分布式策略包装模型。

    Args:
        model: nn.Module
        device: torch.device
        dist_config: 分布式配置
        rank: 当前进程 rank
        world_size: 总进程数

    Returns:
        包装后的模型 (DDP / FSDP / DeepSpeed engine)
    """
    model = model.to(device)

    if world_size <= 1:
        return model

    if dist_config.backend == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=dist_config.find_unused_parameters,
        )
        logger.info(f"[Rank {rank}] 模型已包装为 DDP")

    elif dist_config.backend == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        mp_policy = None
        if dist_config.use_mixed_precision:
            dtype = torch.bfloat16 if dist_config.mixed_precision_dtype == "bf16" else torch.float16
            mp_policy = MixedPrecision(
                param_dtype=dtype,
                reduce_dtype=dtype,
                buffer_dtype=dtype,
            )

        model = FSDP(model, mixed_precision=mp_policy)
        logger.info(f"[Rank {rank}] 模型已包装为 FSDP")

    elif dist_config.backend == "deepspeed":
        # DeepSpeed 在训练循环中通过 deepspeed.initialize() 处理
        logger.info(f"[Rank {rank}] DeepSpeed 模式, 模型将在 initialize() 时包装")

    return model


def get_deepspeed_config(dist_config: DistributedConfig, lr: float,
                         train_batch_size: int, grad_accum: int) -> Dict:
    """生成 DeepSpeed JSON 配置"""
    dtype_key = "bf16" if dist_config.mixed_precision_dtype == "bf16" else "fp16"

    config = {
        "train_batch_size": train_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": lr,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": 0.01,
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": lr,
                "warmup_num_steps": 1000,
                "total_num_steps": 100000,
            },
        },
        dtype_key: {"enabled": True},
        "zero_optimization": {
            "stage": dist_config.zero_stage,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_scatter": True,
        },
        "gradient_clipping": 1.0,
        "wall_clock_breakdown": False,
    }

    return config


# ============================================================================
# 第四部分: 训练循环
# ============================================================================

class QuickCookTrainer:
    """
    速食预训练器。

    整合数据、模型、分词器、分布式策略, 执行预训练循环。
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: AdaptiveBPETokenizer,
        train_dataset: InterleavedStreamDataset,
        output_dir: str,
        dist_config: DistributedConfig,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device = torch.device("cpu"),
        # 训练超参
        learning_rate: float = 3e-4,
        batch_size: int = 8,
        gradient_clip: float = 1.0,
        log_interval: int = 10,
        save_interval: int = 1000,
        max_steps: Optional[int] = None,
        epochs: int = 1,
        # --- 可选: 虚拟 GPU 加速 ---
        virtual_vram_config: Optional[Any] = None,        # VirtualVRAMConfig
        vb_adapter: Optional[Any] = None,                 # VirtualBlackwellAdapterV64
        va100_tier_manager: Optional[Any] = None,         # VirtualVRAMBackend
        va100_signal_collector: Optional[Any] = None,     # VA100SignalCollector
        # 模型配置 (保存到 checkpoint 以便恢复)
        model_config: Optional[Dict[str, Any]] = None,
        # LECaC Alpha Warmup (v2.0)
        lecac_alpha_warmup: bool = False,
        lecac_warmup_steps: Optional[int] = None,
        lecac_warmup_multiplier: float = 3.0,
        lecac_warmup_schedule: str = "cosine",
        # Slice profiling for Tensorearch
        profile_slices: bool = False,
        profile_warmup_steps: int = 5,
        profile_active_steps: int = 20,
        profile_output_name: str = "tensorearch_trace.json",
        # DataLoader 并行度
        dataloader_num_workers: int = 1,
        dataloader_prefetch_factor: int = 2,
        # Checkpoint 选项
        compress_checkpoints: bool = False,
        save_optimizer_state: bool = False,
        disable_anomaly_detection: bool = False,
        # # TENSOREARCH_FORECAST_LOG_v3 Tensorearch forecast trace toggle
        tensorearch_trace: bool = False,
        tensorearch_val_batches: int = 8,
        tensorearch_val_interval: int = 0,
        # 协变 (apt/model/layers/covariance.py): None = 关闭
        covariance_config=None,
    ):
        self.model = model
        self.covariance_config = covariance_config
        self.covariance = None
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.output_dir = output_dir
        self.dist_config = dist_config
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_clip = gradient_clip
        self.log_interval = log_interval
        # # TENSOREARCH_FORECAST_LOG_v3 forecast-trace toggle storage
        self.tensorearch_trace = tensorearch_trace
        self.tensorearch_val_batches = int(tensorearch_val_batches)
        self.tensorearch_val_interval = int(tensorearch_val_interval)
        self.save_interval = save_interval
        self.max_steps = max_steps
        self.epochs = epochs
        self.disable_anomaly_detection = disable_anomaly_detection
        self.model_config = model_config or {}
        if self.model_config:
            _required = {"arch", "vocab_size", "d_model", "num_heads", "num_layers", "max_seq_len"}
            _missing = _required - self.model_config.keys()
            if _missing:
                logger.warning(f"model_config 缺少字段: {_missing}, checkpoint 恢复时可能失败")

        # 可选虚拟 GPU 组件
        self._vram_config = virtual_vram_config
        self._vb_adapter = vb_adapter
        self._va100_tier = va100_tier_manager
        self._va100_signal = va100_signal_collector

        # LECaC Alpha Warmup (v2.0)
        self.lecac_alpha_warmup = lecac_alpha_warmup
        self.lecac_warmup_steps = lecac_warmup_steps
        self.lecac_warmup_multiplier = lecac_warmup_multiplier
        self.lecac_warmup_schedule = lecac_warmup_schedule
        self.slice_profiler = SliceTraceProfiler(
            model=self.model,
            model_config=self.model_config,
            device=self.device,
            output_dir=self.output_dir,
            enabled=profile_slices,
            warmup_steps=profile_warmup_steps,
            active_steps=profile_active_steps,
            output_name=profile_output_name,
        )

        self.global_step = 0
        self.best_loss = float("inf")
        self._resume_state: Optional[Dict[str, Any]] = None   # main() 在 --resume 时设置
        self._dataloader_num_workers = dataloader_num_workers
        self._dataloader_prefetch_factor = dataloader_prefetch_factor
        self._compress_checkpoints = compress_checkpoints
        self._save_optimizer_state = save_optimizer_state

        os.makedirs(output_dir, exist_ok=True)

    def _create_dataloader(self):
        """创建 DataLoader (流式数据集不需要 Sampler)"""
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            collate_fn=lambda batch: quickcook_collate_fn(
                batch, pad_token_id=self.tokenizer.pad_token_id
            ),
            num_workers=self._dataloader_num_workers,
            pin_memory=torch.cuda.is_available(),
            prefetch_factor=self._dataloader_prefetch_factor if self._dataloader_num_workers > 0 else None,
        )

    # 不做 weight decay 的参数名片段; 协变的连接系数初值为 1 (恒等), 不应被衰减向 0
    _NO_DECAY = ["bias", "LayerNorm.weight", "layer_norm.weight", "covariant_links"]

    def _create_optimizer_and_scheduler(self, total_steps: int):
        """创建优化器和学习率调度器"""
        # 分组: bias 和 LayerNorm 不做 weight decay
        no_decay = self._NO_DECAY
        base_model = self.model.module if hasattr(self.model, "module") else self.model

        param_groups = [
            {
                "params": [
                    p for n, p in base_model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.01,
            },
            {
                "params": [
                    p for n, p in base_model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(
            param_groups, lr=self.learning_rate, betas=(0.9, 0.95), eps=1e-8
        )

        # Cosine schedule with warmup (10% warmup)
        warmup_steps = max(int(total_steps * 0.1), 100)
        try:
            from transformers import get_cosine_schedule_with_warmup
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        except ImportError:
            # 没有 transformers 时用 LambdaLR 实现 linear warmup + cosine decay
            _warmup = warmup_steps
            _total = total_steps

            def _lr_lambda(current_step: int) -> float:
                if current_step < _warmup:
                    return float(current_step) / float(max(_warmup, 1))
                progress = float(current_step - _warmup) / float(max(_total - _warmup, 1))
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

        return optimizer, scheduler

    def _save_checkpoint(self, optimizer, scheduler, metrics: Dict,
                         keep_last: int = 1, save_optimizer_state: bool = False,
                         compress: bool = False):
        """保存检查点 (仅 rank 0)

        保守写法：
          1. 先写 .tmp 临时文件，写完再原子 rename
             → 避免写到一半崩溃留下损坏文件
          2. compress=True 时写 .pt.gz (gzip compresslevel=1, ~50% 体积)
             compress=False (默认) 时写 .pt，方便直接检查
          3. 默认不保存 optimizer state (Adam = 2× 模型体积)
             需要精确断点续训时传 save_optimizer_state=True
          4. 只保留最近 keep_last 个 checkpoint (默认 1)
          5. 写 latest.txt 指针
        """
        if self.rank != 0:
            return

        import glob as _glob

        base_model = self.model.module if hasattr(self.model, "module") else self.model

        ckpt: Dict[str, Any] = {
            "format": "quickcook",
            "global_step": self.global_step,
            "model_state_dict": base_model.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
            "tokenizer_vocab_size": self.tokenizer.vocab_size,
            "model_config": self.model_config,
            "has_optimizer_state": save_optimizer_state,
        }
        if save_optimizer_state:
            ckpt["optimizer_state_dict"] = optimizer.state_dict()

        ext = ".pt.gz" if compress else ".pt"
        ckpt_name = f"checkpoint_step_{self.global_step}{ext}"
        ckpt_path = os.path.join(self.output_dir, ckpt_name)
        tmp_path  = ckpt_path + ".tmp"

        # 1. 写临时文件
        try:
            if compress:
                import gzip as _gzip, io as _io
                buf = _io.BytesIO()
                torch.save(ckpt, buf)
                with _gzip.open(tmp_path, "wb", compresslevel=1) as gz_f:
                    gz_f.write(buf.getvalue())
            else:
                torch.save(ckpt, tmp_path)
        except Exception as e:
            logger.error(f"checkpoint 写入失败 (tmp): {e}")
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return

        # 2. 原子 rename
        os.replace(tmp_path, ckpt_path)
        size_mb = os.path.getsize(ckpt_path) / (1 << 20)
        logger.info(
            f"检查点已保存: {ckpt_path} ({size_mb:.0f}MB, "
            f"optimizer={'yes' if save_optimizer_state else 'no'}, "
            f"compressed={compress})"
        )

        # 3. 更新 latest.txt 指针
        latest_txt = os.path.join(self.output_dir, "latest.txt")
        with open(latest_txt, "w", encoding="utf-8") as _f:
            _f.write(ckpt_name + "\n")

        # 4. 清理旧 checkpoint，只保留最近 keep_last 个
        def _step_num(p: str) -> int:
            base = os.path.basename(p).replace("checkpoint_step_", "").replace(".pt.gz", "").replace(".pt", "")
            return int(base) if base.isdigit() else 0

        old_ckpts = sorted(
            _glob.glob(os.path.join(self.output_dir, "checkpoint_step_*.pt*")),
            key=_step_num,
        )
        for old in old_ckpts[:-keep_last]:
            try:
                os.remove(old)
                logger.debug(f"清理旧 checkpoint: {old}")
            except OSError:
                pass

        # 5. 同时保存分词器
        tok_path = os.path.join(self.output_dir, "tokenizer.json")
        self.tokenizer.save(tok_path)

    def _restore_train_state(self, optimizer, scheduler) -> None:
        """--resume 断点续训：恢复步数、学习率调度，检查点含 optimizer state 时恢复 AdamW 动量。

        数据流（流式数据集）无法定位到断点处，续训后从各数据源开头重新读取。
        """
        st = self._resume_state
        if not st:
            return
        self.global_step = st["global_step"]
        if st.get("scheduler_state_dict") is not None and scheduler is not None:
            scheduler.load_state_dict(st["scheduler_state_dict"])
        opt_sd = st.get("optimizer_state_dict")
        if opt_sd is not None:
            optimizer.load_state_dict(opt_sd)
        if self.rank == 0:
            lr = scheduler.get_last_lr()[0] if scheduler is not None else self.learning_rate
            logger.info(
                f"断点续训: 从 step {self.global_step} 继续 (lr={lr:.3e}), "
                f"optimizer state {'已恢复' if opt_sd is not None else '无（检查点未保存，AdamW 动量从零开始）'}"
            )
            if opt_sd is None:
                logger.warning("检查点不含 optimizer state，不是精确续训；保存时请加 --save-optimizer-state")
            if self.max_steps and self.global_step >= self.max_steps:
                logger.warning(f"检查点 step {self.global_step} 已达到 --max-steps {self.max_steps}，不会再训练")
        self._resume_state = None

    def train(self):
        """主训练循环"""
        dataloader = self._create_dataloader()

        # 估算总步数 (流式数据集无法精确知道总量, 按 max_steps 或 epoch 近似)
        if self.max_steps:
            total_steps = self.max_steps
        else:
            # 粗估: 每 epoch 约 100k 步 (可调)
            total_steps = 100000 * self.epochs

        # DeepSpeed 特殊处理
        if self.dist_config.backend == "deepspeed":
            return self._train_deepspeed(dataloader, total_steps)

        # 标准训练路径 (DDP / FSDP / 单机)
        optimizer, scheduler = self._create_optimizer_and_scheduler(total_steps)
        self._restore_train_state(optimizer, scheduler)

        if self.covariance_config is not None:
            from apt.model.layers.covariance import CovarianceController, get_structure
            _base = self.model.module if hasattr(self.model, "module") else self.model
            _base = getattr(_base, "_orig_mod", _base)

            def _on_structure(spec):
                self.model_config["covariance_structure"] = spec

            self.covariance = CovarianceController(
                _base, self.covariance_config, self.output_dir,
                group_for=lambda n: 1 if any(nd in n for nd in self._NO_DECAY) else 0,
                device=self.device, logger=logger, on_structure_change=_on_structure,
            )
            self.model_config["covariance_structure"] = get_structure(_base)
            logger.info(f"[协变] 已启用: {self.covariance_config}")

        # LECaC Alpha Warmup调度器 (v2.0)
        alpha_scheduler = None
        if self.lecac_alpha_warmup and _LECAC_WARMUP_AVAILABLE:
            # 默认warmup步数与学习率warmup对齐
            warmup_steps_lecac = self.lecac_warmup_steps
            if warmup_steps_lecac is None:
                # 自动对齐到学习率warmup步数 (10%)
                warmup_steps_lecac = max(int(total_steps * 0.1), 100)

            alpha_scheduler = LECACAlphaScheduler(
                warmup_steps=warmup_steps_lecac,
                warmup_multiplier=self.lecac_warmup_multiplier,
                schedule=self.lecac_warmup_schedule
            )

            # 🔑 关键：训练开始前就设置初始alpha（最高值）
            if update_lecac_alpha is not None:
                initial_alpha = alpha_scheduler.get_alpha(0)
                num_layers = update_lecac_alpha(self.model, initial_alpha)
                if self.rank == 0:
                    logger.info(
                        f"[LECAC Alpha Warmup] 已启用并初始化: "
                        f"warmup_steps={warmup_steps_lecac}, "
                        f"multiplier={self.lecac_warmup_multiplier:.1f}, "
                        f"schedule={self.lecac_warmup_schedule}, "
                        f"initial_alpha={initial_alpha:.4f}, "
                        f"updated_layers={num_layers}"
                    )
        elif self.lecac_alpha_warmup and not _LECAC_WARMUP_AVAILABLE:
            if self.rank == 0:
                logger.error(
                    "❌ [LECAC Alpha Warmup] 请求启用但模块不可用！\n"
                    "   请确认 apt/vgpu/runtime/lecac_warmup.py 存在并可导入。"
                )

        # 混合精度
        scaler = None
        autocast_ctx = None
        if self.dist_config.use_mixed_precision and torch.cuda.is_available():
            dtype = (
                torch.bfloat16
                if self.dist_config.mixed_precision_dtype == "bf16"
                else torch.float16
            )
            autocast_ctx = torch.amp.autocast("cuda", dtype=dtype)
            if dtype == torch.float16:
                scaler = torch.amp.GradScaler("cuda")

        grad_accum = self.dist_config.gradient_accumulation_steps
        running_loss = 0.0
        step_in_accum = 0
        # # TENSOREARCH_FORECAST_LOG_v4 raw step-loss accumulator (independent of display smoothing)
        _te_step_micro_sum = 0.0

        logger.info(f"[Rank {self.rank}] 开始训练, 总步数估计: {total_steps}")
        logger.info(
            f"  batch_size={self.batch_size}, grad_accum={grad_accum}, "
            f"lr={self.learning_rate}, mixed_precision={self.dist_config.use_mixed_precision}"
        )

        # 虚拟 GPU 组件日志
        if self.rank == 0:
            if self._vram_config is not None:
                logger.info("  [vGPU] Virtual VRAM 已启用 (激活值 offload)")
            if self._vb_adapter is not None:
                logger.info("  [vGPU] Virtual Blackwell 已启用 (脉冲式量化感知)")
            if self._va100_tier is not None:
                logger.info("  [vGPU] Virtual A100 三层显存管理已启用")

        # 进度追踪器 (写入 progress.log + tqdm)
        # # TENSOREARCH_FORECAST_LOG_v3 propagate forecast-trace toggle
        progress = ProgressTracker(
            self.output_dir, total_steps, self.rank, self.log_interval,
            enable_forecast_trace=self.tensorearch_trace,
        )
        if self.global_step > 0 and progress._tqdm_bar is not None:
            progress._tqdm_bar.update(self.global_step)   # 续训：进度条从断点处开始

        # ── GPU 内存泄漏监控（诊断用，识别跨步骤持续增长） ──
        # 每隔 log_interval 步打印 alloc/reserved/peak + delta。
        # warm-up（前 30 步 Adam 初始化）结束后锁定 baseline，超出 0.5GB 则 WARNING。
        _mem_prev_gb: float = 0.0
        _mem_baseline_gb: float = 0.0
        _mem_baseline_set: bool = False
        _MEM_WARMUP_STEP: int = 30          # Adam 状态初始化完成
        _MEM_WARN_THRESH_GB: float = 0.5    # 超出 baseline 多少 GB 触发警告
        if torch.cuda.is_available() and self.rank == 0:
            torch.cuda.reset_peak_memory_stats()
            _mem_prev_gb = torch.cuda.memory_allocated() / 1e9
            logger.info(
                f"[MemTrack] 训练开始 GPU alloc={_mem_prev_gb:.2f}GB  "
                f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB"
            )

        # virtual_vram 包裹整个训练循环（而非每步创建/销毁）：
        # 每步重建会反复执行 saved_tensors_hooks 安装/卸载、OrderedDict/HeatPriorityQueue
        # 创建、全局 _heat_pq 重置等冗余开销。移到循环外后只初始化一次。
        # optimizer.step、checkpoint 保存在 with 块内运行无影响——hooks 只拦截 save_for_backward。
        _vram_ctx = (virtual_vram(self._vram_config)
                     if self._vram_config is not None and virtual_vram is not None
                     else nullcontext())

        # # TENSOREARCH_FORECAST_LOG_v2 true held-out validation
        # # TENSOREARCH_FORECAST_LOG_v3 both knobs configurable
        _te_val_batches: list = []
        _TE_VAL_BATCH_COUNT = self.tensorearch_val_batches if self.tensorearch_trace else 0
        _TE_VAL_INTERVAL = (
            self.tensorearch_val_interval
            if (self.tensorearch_trace and self.tensorearch_val_interval > 0)
            else max(self.log_interval * 5, 50)
        )
        _te_last_val_metric: float = 0.0

        def _te_run_validation() -> float:
            """Forward-only over cached val batches; return exp(-mean_loss) in [0,1]."""
            if not _te_val_batches:
                return 0.0
            try:
                import math as _math
                base_model = self.model.module if hasattr(self.model, "module") else self.model
                was_training = base_model.training
                base_model.eval()
                losses = []
                with torch.no_grad():
                    _vctx = autocast_ctx if autocast_ctx is not None else nullcontext()
                    with _vctx:
                        for vb in _te_val_batches:
                            v_input = vb["input_ids"].to(self.device)
                            v_labels = vb["labels"].to(self.device)
                            v_out = base_model(v_input, labels=v_labels)
                            v_loss = v_out.loss if hasattr(v_out, "loss") else v_out[0]
                            if v_loss is not None and torch.isfinite(v_loss):
                                losses.append(float(v_loss.item()))
                if was_training:
                    base_model.train()
                if not losses:
                    return 0.0
                mean_loss = sum(losses) / len(losses)
                metric = _math.exp(-mean_loss)
                return max(0.0, min(1.0, metric))
            except Exception:
                return 0.0

        # # TENSOREARCH_FORECAST_LOG_v5 training-time broadcast: read latest trace,
        # run zombie + forecast, write training_forecast.json, return log line
        _te_broadcast_warn_once = [False]
        def _te_broadcast_forecast():
            if not self.tensorearch_trace:
                return None
            try:
                from tensorearch.io import load_training_trace_from_dict
                from tensorearch.forecast import forecast_trace
                from tensorearch.zombie import assess_zombie
                from dataclasses import asdict as _asdict
            except Exception as _e:
                if not _te_broadcast_warn_once[0]:
                    logger.warning(f"[Tensorearch] 广播 disabled: tensorearch not importable ({_e!r}); 训练不受影响")
                    _te_broadcast_warn_once[0] = True
                return None
            import json as _json
            trace_jsonl_path = os.path.join(self.output_dir, "training_trace.jsonl")
            if not os.path.exists(trace_jsonl_path):
                return None
            steps = []
            try:
                with open(trace_jsonl_path, "r", encoding="utf-8") as _fh:
                    for line in _fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            steps.append(_json.loads(line))
                        except Exception:
                            continue
            except Exception:
                return None
            if not steps:
                return None
            payload = {
                "run_id": os.path.basename(self.output_dir.rstrip("/")) or "quickcook",
                "checkpoint_path": "",
                "target_metric": "train_loss_decrease",
                "steps": steps,
            }
            try:
                trace = load_training_trace_from_dict(payload)
                zombie = assess_zombie(trace)
                forecast = forecast_trace(trace)
            except Exception as _e:
                return f"[Tensorearch] broadcast error: {_e!r}"
            if zombie.severity in ("INFECTED", "ZOMBIE"):
                status = "zombie"
            elif (not forecast.continue_training_recommended) and forecast.recommended_stop_step > 0:
                status = "stop"
            else:
                status = "hold"
            log_line = (
                f"[Tensorearch] status={status} "
                f"predicted={forecast.predicted_final_score:.3f} "
                f"conf={forecast.confidence:.3f} "
            )
            if status == "stop":
                log_line += f"recommended_stop={forecast.recommended_stop_step}"
            elif status == "zombie":
                log_line += f"class={zombie.zombie_class} step={zombie.infection_step}"
            elif forecast.decision_window_start > 0:
                log_line += f"stop_window=[{forecast.decision_window_start},{forecast.decision_window_end}]"
            else:
                log_line += "stop_window=[]"
            try:
                out = {
                    "status": status,
                    "predicted_final_score": float(forecast.predicted_final_score),
                    "uncertainty": float(forecast.uncertainty),
                    "confidence": float(forecast.confidence),
                    "earliest_decision_step": int(forecast.earliest_decision_step),
                    "decision_window_start": int(forecast.decision_window_start),
                    "decision_window_end": int(forecast.decision_window_end),
                    "recommended_stop_step": int(forecast.recommended_stop_step),
                    "zombie": _asdict(zombie),
                    "trace_contract": forecast.metadata.get("contract", {}),
                }
                with open(os.path.join(self.output_dir, "training_forecast.json"), "w", encoding="utf-8") as _fh:
                    _json.dump(out, _fh, ensure_ascii=False, indent=2, allow_nan=True, default=str)
            except Exception:
                pass
            return log_line

        with _vram_ctx:
            for epoch in range(self.epochs):
                if self.rank == 0:
                    logger.info(f"===== Epoch {epoch + 1}/{self.epochs} =====")

                for batch in dataloader:
                    # # TENSOREARCH_FORECAST_LOG_v2 divert first N batches to held-out val cache
                    # # TENSOREARCH_FORECAST_LOG_v3 gated by toggle
                    if self.tensorearch_trace and len(_te_val_batches) < _TE_VAL_BATCH_COUNT:
                        try:
                            _te_val_batches.append({
                                "input_ids": batch["input_ids"].detach().cpu().clone(),
                                "labels":    batch["labels"].detach().cpu().clone(),
                            })
                        except Exception:
                            pass
                        continue
                    # 协变的探针批次: 训练流开头的若干批, 只用于反思 / 复评, 不参与训练
                    if self.covariance is not None and self.covariance.want_probe():
                        self.covariance.add_probe(batch)
                        continue
                    # 移到设备
                    input_ids = batch["input_ids"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    # LECaC Alpha Warmup 更新 (v2.0) - 必须在forward之前！
                    if alpha_scheduler is not None and update_lecac_alpha is not None:
                        current_alpha = alpha_scheduler.get_alpha(self.global_step)
                        num_updated = update_lecac_alpha(self.model, current_alpha)

                        # 🔍 前10步详细日志（每步都输出，不等梯度累积）
                        if self.rank == 0 and self.global_step < 10:
                            current_lr = scheduler.get_last_lr()[0] if scheduler else 0.0
                            logger.info(
                                f"[DEBUG Step {self.global_step}] Alpha={current_alpha:.4f}, "
                                f"LR={current_lr:.2e}, Updated={num_updated} layers"
                            )
                        # 每100步输出一次调试信息
                        elif self.rank == 0 and self.global_step % 100 == 0:
                            logger.info(
                                f"[LECAC Alpha Warmup] Step {self.global_step}: "
                                f"Alpha={current_alpha:.4f}, Updated {num_updated} layers"
                            )

                    # ── forward + backward ──
                    if step_in_accum == 0:
                        self.slice_profiler.begin_step(self.global_step)
                        _te_step_micro_sum = 0.0  # # TENSOREARCH_FORECAST_LOG_v4 reset per opt-step window
                    _te_running_before = running_loss
                    loss, running_loss = self._forward_backward_step(
                        input_ids, labels, autocast_ctx, scaler,
                        grad_accum, running_loss,
                    )
                    # # TENSOREARCH_FORECAST_LOG_v4 capture this micro-batch's raw contribution
                    _te_step_micro_sum += float(running_loss - _te_running_before)

                    # 🔍 前10步输出实时loss（检测NaN）
                    if self.rank == 0 and self.global_step < 10 and alpha_scheduler is not None:
                        loss_val = loss.item() if not torch.isnan(loss) else float('nan')
                        if torch.isnan(loss):
                            logger.error(f"[DEBUG Step {self.global_step}] ❌ Loss=NaN detected!")
                        else:
                            logger.info(f"[DEBUG Step {self.global_step}] Loss={loss_val:.4f}")

                    step_in_accum += 1

                    # 累积够了再更新
                    if step_in_accum >= grad_accum:
                        # # TENSOREARCH_FORECAST_LOG_v1 capture grad-norm for forecast trace.
                        if scaler is not None:
                            scaler.unscale_(optimizer)
                            _tensorearch_grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), self.gradient_clip
                                )
                            )
                            _tensorearch_post_clip_grad_norm = self._compute_post_clip_grad_norm()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            _tensorearch_grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), self.gradient_clip
                                )
                            )
                            _tensorearch_post_clip_grad_norm = self._compute_post_clip_grad_norm()
                            # 梯度含 NaN/Inf 时跳过这一步, 否则裁剪会把所有参数都变成 NaN (GradScaler 路径自带此检查)
                            if math.isfinite(_tensorearch_grad_norm):
                                optimizer.step()
                            else:
                                logger.warning(
                                    f"[Step {self.global_step}] 梯度范数为 {_tensorearch_grad_norm}, 跳过本步参数更新"
                                )

                        scheduler.step()
                        optimizer.zero_grad()

                        self.global_step += 1
                        step_in_accum = 0
                        self.slice_profiler.finish_step()

                        # 协变: 反思 → 协变 → 复评 (结构改动后同步优化器的参数集合)
                        if self.covariance is not None:
                            self.covariance.on_step(self.global_step, optimizer)
                            if self.covariance.alarm is not None and self.covariance.cfg.vanish_stop:
                                self._save_checkpoint(
                                    optimizer, scheduler,
                                    {"loss": running_loss, "step": self.global_step, "alarm": self.covariance.alarm["kind"]},
                                    compress=self._compress_checkpoints,
                                    save_optimizer_state=self._save_optimizer_state,
                                )
                                raise RuntimeError(
                                    f"[协变] 第 {self.global_step} 步梯度消失报警, 已保存检查点并停止训练 "
                                    f"(详见 covariance_log.jsonl 的 alarm 记录; 只报警不停加 --cov-vanish-warn-only)")

                        # VA100 信号采集 (每步记录 loss 和显存)
                        if self._va100_signal is not None:
                            self._va100_signal_tick(loss.item() * grad_accum)

                        # 进度追踪 (替代原来的日志)
                        cur_loss = running_loss / min(self.global_step, self.log_interval)
                        cur_lr = scheduler.get_last_lr()[0]
                        tokens_in_batch = input_ids.numel()

                        # # TENSOREARCH_FORECAST_LOG_v4 raw per-optimizer-step loss (mean of grad_accum micro-batches)
                        _te_raw_step_loss = _te_step_micro_sum / max(grad_accum, 1)

                        # # TENSOREARCH_FORECAST_LOG_v1 compute cheap proxies for forecast.
                        # # TENSOREARCH_FORECAST_LOG_v4 moved onto _te_raw_step_loss to avoid display-smoothing sawtooth
                        if not hasattr(self, "_te_loss_window"):
                            self._te_loss_window = []
                            self._te_prev_loss = None
                        self._te_loss_window.append(float(_te_raw_step_loss))
                        if len(self._te_loss_window) > 3:
                            self._te_loss_window.pop(0)
                        if len(self._te_loss_window) >= 3:
                            a, b, c = self._te_loss_window[-3:]
                            _te_curvature = abs(a - 2.0 * b + c)
                        else:
                            _te_curvature = 0.0
                        if self._te_prev_loss is None:
                            _te_dir = 1.0
                        else:
                            _te_dir = 1.0 if _te_raw_step_loss <= self._te_prev_loss else 0.0
                        self._te_prev_loss = float(_te_raw_step_loss)
                        # # TENSOREARCH_FORECAST_LOG_v2 refresh val_metric every VAL_INTERVAL steps
                        # # TENSOREARCH_FORECAST_LOG_v3 gated by toggle
                        # # TENSOREARCH_FORECAST_LOG_v4 track whether this step actually had a fresh val eval
                        _te_val_observed_this_step = False
                        if (
                            self.tensorearch_trace
                            and _TE_VAL_INTERVAL > 0
                            and self.global_step > 0
                            and self.global_step % _TE_VAL_INTERVAL == 0
                            and len(_te_val_batches) > 0
                        ):
                            _te_last_val_metric = _te_run_validation()
                            _te_val_observed_this_step = True
                        progress.update(
                            self.global_step, cur_loss, cur_lr,
                            tokens_in_batch=tokens_in_batch,
                            grad_norm=_tensorearch_grad_norm,
                            curvature=_te_curvature,
                            direction_consistency=_te_dir,
                            val_metric=_te_last_val_metric,
                            raw_loss=_te_raw_step_loss,
                            post_clip_grad_norm=_tensorearch_post_clip_grad_norm,
                            gradient_clip=float(self.gradient_clip),
                            grad_norm_kind="pre_clip",
                            val_metric_observed=(_te_val_observed_this_step or _te_last_val_metric > 0.0),
                        )
                        # # TENSOREARCH_FORECAST_LOG_v5 training-time broadcast every val interval
                        if (
                            self.tensorearch_trace
                            and _TE_VAL_INTERVAL > 0
                            and self.global_step > 0
                            and self.global_step % _TE_VAL_INTERVAL == 0
                        ):
                            _bc_log = _te_broadcast_forecast()
                            if _bc_log:
                                logger.info(_bc_log)

                        if self.global_step % self.log_interval == 0:
                            running_loss = 0.0

                            # GPU 内存泄漏诊断：每个 log_interval 打印一次
                            if torch.cuda.is_available() and self.rank == 0:
                                alloc_gb    = torch.cuda.memory_allocated() / 1e9
                                reserved_gb = torch.cuda.memory_reserved()  / 1e9
                                peak_gb     = torch.cuda.max_memory_allocated() / 1e9
                                delta_gb    = alloc_gb - _mem_prev_gb
                                logger.info(
                                    f"[MemTrack] step={self.global_step:5d}  "
                                    f"alloc={alloc_gb:.2f}GB  "
                                    f"reserved={reserved_gb:.2f}GB  "
                                    f"peak={peak_gb:.2f}GB  "
                                    f"Δ={delta_gb:+.3f}GB"
                                )
                                # warm-up 完成后锁定 baseline，之后持续超出则报警
                                if not _mem_baseline_set and self.global_step >= _MEM_WARMUP_STEP:
                                    _mem_baseline_gb = alloc_gb
                                    _mem_baseline_set = True
                                    logger.info(
                                        f"[MemTrack] ✅ Baseline 锁定 @ step {self.global_step}: "
                                        f"{_mem_baseline_gb:.2f}GB（后续超出 {_MEM_WARN_THRESH_GB}GB 则报警）"
                                    )
                                elif _mem_baseline_set:
                                    growth_gb = alloc_gb - _mem_baseline_gb
                                    if growth_gb > _MEM_WARN_THRESH_GB:
                                        logger.warning(
                                            f"[MemTrack] ⚠️  LEAK SUSPECTED: "
                                            f"alloc 超出 baseline {growth_gb:.3f}GB "
                                            f"(baseline={_mem_baseline_gb:.2f}GB, now={alloc_gb:.2f}GB)"
                                        )
                                torch.cuda.reset_peak_memory_stats()
                                _mem_prev_gb = alloc_gb

                            # [PerfTrack] VirtualVRAM D2H/H2D + LECaC fwd/bwd 性能分解
                            # 目的：定位 LV 模式相比 Pure 慢 ~79% 的根本原因
                            if self.rank == 0 and (
                                get_vram_perf_stats is not None
                                or get_lecac_perf_stats is not None
                            ):
                                vp = get_vram_perf_stats() if get_vram_perf_stats is not None else {}
                                lp = get_lecac_perf_stats() if get_lecac_perf_stats is not None else {}

                                pack_n     = int(vp.get("pack_n", 0))
                                pack_ms    = vp.get("pack_ms", 0.0)
                                skip_n     = int(vp.get("skip_n", 0))
                                pack_mb    = vp.get("pack_bytes", 0.0) / 1024 / 1024
                                unpack_n   = int(vp.get("unpack_n", 0))
                                unpack_mb  = vp.get("unpack_bytes", 0.0) / 1024 / 1024
                                fwd_n      = int(lp.get("fwd_n", 0))
                                fwd_ms     = lp.get("fwd_ms", 0.0)
                                bwd_n      = int(lp.get("bwd_n", 0))
                                bwd_ms     = lp.get("bwd_ms", 0.0)
                                pf_hit     = int(vp.get("prefetch_hit", 0))
                                pf_miss    = int(vp.get("prefetch_miss", 0))
                                pf_str     = (f" | Prefetch: hit={pf_hit} miss={pf_miss} "
                                              f"({pf_hit / (pf_hit + pf_miss):.0%})"
                                              if (pf_hit + pf_miss) > 0 else "")

                                logger.info(
                                    f"[PerfTrack] step={self.global_step:5d} "
                                    f"| D2H: n={pack_n} skip={skip_n} "
                                    f"{pack_mb:.1f}MB {pack_ms:.1f}ms "
                                    f"({pack_ms/max(pack_n,1):.3f}ms/op) "
                                    f"| H2D: n={unpack_n} {unpack_mb:.1f}MB(submit)"
                                    f"{pf_str} "
                                    f"| LECaC fwd: n={fwd_n} {fwd_ms:.1f}ms "
                                    f"({fwd_ms/max(fwd_n,1):.3f}ms/op) "
                                    f"| LECaC bwd: n={bwd_n} {bwd_ms:.1f}ms "
                                    f"({bwd_ms/max(bwd_n,1):.3f}ms/op)"
                                )

                                if get_vram_perf_stats is not None:
                                    reset_vram_perf_stats()
                                if get_lecac_perf_stats is not None:
                                    reset_lecac_perf_stats()

                        # 定期打印虚拟 GPU 统计 (每 save_interval 步)
                        if (self.global_step % self.save_interval == 0
                                and self.rank == 0):
                            self._log_vgpu_stats()

                        # 保存
                        if self.global_step % self.save_interval == 0:
                            self._save_checkpoint(
                                optimizer, scheduler,
                                {"loss": running_loss, "step": self.global_step},
                                compress=self._compress_checkpoints,
                                save_optimizer_state=self._save_optimizer_state,
                            )
                            if self.world_size > 1:
                                dist.barrier()

                        # 到达最大步数
                        if self.max_steps and self.global_step >= self.max_steps:
                            break

                if self.max_steps and self.global_step >= self.max_steps:
                    break

        # 最终保存
        self._save_checkpoint(
            optimizer, scheduler,
            {"loss": running_loss, "step": self.global_step, "final": True},
            compress=self._compress_checkpoints,
            save_optimizer_state=self._save_optimizer_state,
        )
        self.slice_profiler.export_tensorearch_trace(
            final_loss=progress.last_loss,
            tokens_per_sec=progress.last_tokens_per_sec,
        )
        progress.close()

        # 最终虚拟 GPU 统计
        if self.rank == 0:
            self._log_vgpu_stats()
            logger.info(f"训练完成! 总步数: {self.global_step}")

    def _forward_backward_step(self, input_ids, labels, autocast_ctx, scaler,
                               grad_accum, running_loss):
        """一个 micro-batch 的 forward + backward (抽取以便 virtual_vram 包裹)"""
        if autocast_ctx is not None:
            with autocast_ctx:
                outputs = self._forward(input_ids, labels)
                loss = outputs["loss"] / grad_accum
        else:
            outputs = self._forward(input_ids, labels)
            loss = outputs["loss"] / grad_accum

        # 🔍 前10步启用 anomaly detection 来捕获 NaN 来源，允许显式关闭
        use_anomaly_detection = (self.global_step < 10) and not getattr(self, "disable_anomaly_detection", False)
        if use_anomaly_detection:
            with torch.autograd.detect_anomaly():
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
        else:
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        running_loss += loss.item() * grad_accum
        return loss, running_loss

    def _va100_signal_tick(self, loss_val: float):
        """VA100 三层显存: 每步记录统计"""
        if self._va100_tier is None:
            return
        try:
            # 记录一个训练步骤
            self._va100_tier.stats.record_step()
        except Exception:
            pass  # 信号采集不影响训练主路径

    def _compute_post_clip_grad_norm(self) -> float:
        """Return the actual total L2 grad norm after clip_grad_norm_ has run.

        Mirrors how torch.nn.utils.clip_grad_norm_ computes the norm internally:
        per-parameter L2 norms stacked then L2-normed. Uses float32 accumulation
        so bf16/fp16 grads on a 100M+ param model do not overflow during sum.
        """
        with torch.no_grad():
            norms = [
                torch.linalg.vector_norm(p.grad.detach().float())
                for p in self.model.parameters()
                if p.grad is not None
            ]
            if not norms:
                return 0.0
            return float(torch.linalg.vector_norm(torch.stack(norms)).item())

    def _log_vgpu_stats(self):
        """打印虚拟 GPU 组件的统计摘要"""
        if self._vb_adapter is not None and vb_stats_summary is not None:
            try:
                summary = vb_stats_summary(self._vb_adapter)
                logger.info(f"[Virtual Blackwell 统计]\n{summary}")
            except Exception as e:
                logger.debug(f"VB 统计输出失败: {e}")

        if self._va100_tier is not None:
            try:
                vram_stats = self._va100_tier.stats
                logger.info(
                    f"[Virtual A100 三层显存] "
                    f"hot: {vram_stats.hot.count} tiles ({vram_stats.hot.bytes_total/1e6:.1f}MB), "
                    f"warm: {vram_stats.warm.count} tiles ({vram_stats.warm.bytes_total/1e6:.1f}MB), "
                    f"cold: {vram_stats.cold.count} tiles ({vram_stats.cold.bytes_total/1e6:.1f}MB), "
                    f"搬运时间={vram_stats.total_transfer_time_s:.3f}s, "
                    f"μ(摩擦)={vram_stats.friction_mu:.4f}, "
                    f"τ(重建税)={vram_stats.rebuild_tax_tau:.4f}"
                )
            except Exception as e:
                logger.debug(f"VA100 统计输出失败: {e}")

    def _train_deepspeed(self, dataloader, total_steps: int):
        """DeepSpeed 训练路径"""
        try:
            import deepspeed
        except ImportError:
            raise ImportError("DeepSpeed 后端需要安装: pip install deepspeed")

        ds_config = get_deepspeed_config(
            self.dist_config,
            lr=self.learning_rate,
            train_batch_size=self.batch_size * self.world_size,
            grad_accum=self.dist_config.gradient_accumulation_steps,
        )

        # 更新 scheduler 的总步数
        ds_config["scheduler"]["params"]["total_num_steps"] = total_steps

        model_engine, optimizer, _, scheduler = deepspeed.initialize(
            model=self.model,
            config=ds_config,
        )

        running_loss = 0.0

        for epoch in range(self.epochs):
            if self.rank == 0:
                logger.info(f"===== Epoch {epoch + 1}/{self.epochs} (DeepSpeed) =====")

            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                self.slice_profiler.begin_step(self.global_step)
                outputs = self._forward_engine(model_engine, input_ids, labels)
                loss = outputs["loss"]

                model_engine.backward(loss)
                model_engine.step()

                self.global_step += 1
                self.slice_profiler.finish_step()
                running_loss += loss.item()

                if self.global_step % self.log_interval == 0 and self.rank == 0:
                    avg_loss = running_loss / self.log_interval
                    logger.info(f"  Step {self.global_step} | Loss: {avg_loss:.4f}")
                    running_loss = 0.0

                if self.global_step % self.save_interval == 0:
                    if self.rank == 0:
                        ckpt_dir = os.path.join(
                            self.output_dir, f"ds_checkpoint_{self.global_step}"
                        )
                        model_engine.save_checkpoint(ckpt_dir)
                        self.tokenizer.save(
                            os.path.join(self.output_dir, "tokenizer.json")
                        )

                if self.max_steps and self.global_step >= self.max_steps:
                    break

            if self.max_steps and self.global_step >= self.max_steps:
                break

        if self.rank == 0:
            self.slice_profiler.export_tensorearch_trace(
                final_loss=running_loss / max(self.log_interval, 1),
                tokens_per_sec=0.0,
            )
            logger.info(f"DeepSpeed 训练完成! 总步数: {self.global_step}")

    # arch -> forward 签名分组（按 MODEL_REGISTRY key，不依赖类名）
    # torch.compile 会改变 type().__name__，所以必须用 model_config["arch"] 分流
    _ARCH_TEXT_IDS  = {"gpt4o", "gpto3"}
    _ARCH_INPUT_IDS = {"gpt5", "claude4", "kimi25", "standard-transformer", "annotated-transformer", "gpt2"}
    _ARCH_POSITIONAL = {"oscillator", "transformer"}
    # 其余（apt, apt-lite）走 src_tokens/tgt_tokens

    def _forward(self, input_ids, labels):
        """
        标准前向传播 (适配不同模型接口)。

        分流依据 self.model_config["arch"]（训练开始前写入，compile 不影响），
        不再依赖 type(base_model).__name__（torch.compile 后类名变为 OptimizedModule）。

          arch gpt4o / gpto3           → base_model(text_ids=input_ids)
          arch gpt5 / claude4 /
               standard-transformer /
               annotated-transformer /
               gpt2                   → base_model(input_ids=input_ids)
          arch oscillator              → base_model(input_ids)          positional
          arch transformer             → base_model(input_ids, causal=True)
          arch apt / apt-lite          → base_model(src_tokens=, tgt_tokens=)
        """
        arch = self.model_config.get("arch", "apt")
        base_model = self.model.module if hasattr(self.model, "module") else self.model

        if arch in self._ARCH_TEXT_IDS:
            logits = base_model(text_ids=input_ids)
        elif arch in self._ARCH_INPUT_IDS:
            logits = base_model(input_ids=input_ids)
        elif arch == "oscillator":
            output = base_model(input_ids)
            logits = output["logits"] if isinstance(output, dict) else output
        elif arch == "transformer":
            output = base_model(input_ids, causal=True)
            logits = output["logits"] if isinstance(output, dict) else output
        else:
            # apt / apt-lite: (src_tokens, tgt_tokens)
            output = base_model(src_tokens=input_ids, tgt_tokens=labels)
            if isinstance(output, dict) and "loss" in output:
                return output
            logits = output

        # 如果是 tuple (有些模型返回 (logits, info_dict))
        if isinstance(logits, tuple):
            logits = logits[0]

        # 从 logits 计算交叉熵损失
        # logits: [B, T, V], labels: [B, T]
        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        # APT 的 MoE FFN (包括协变拆出的专家) 的路由辅助损失 (负载均衡 + z-loss, 已乘 moe_aux_weight);
        # 全 dense 时 last_aux_loss 是不带梯度的 0, 不加
        if arch in ("apt", "apt-lite"):
            aux = getattr(base_model, "last_aux_loss", None)
            if isinstance(aux, torch.Tensor) and aux.requires_grad:
                loss = loss + aux.to(loss.dtype)
        return {"loss": loss, "logits": logits}

    def _forward_engine(self, engine, input_ids, labels):
        """DeepSpeed engine 前向传播 (适配不同模型接口)"""
        arch = self.model_config.get("arch", "apt")

        if arch in self._ARCH_TEXT_IDS:
            logits = engine(text_ids=input_ids)
        elif arch in self._ARCH_INPUT_IDS:
            logits = engine(input_ids=input_ids)
        elif arch == "oscillator":
            output = engine(input_ids)
            logits = output["logits"] if isinstance(output, dict) else output
        elif arch == "transformer":
            output = engine(input_ids, causal=True)
            logits = output["logits"] if isinstance(output, dict) else output
        else:
            output = engine(src_tokens=input_ids, tgt_tokens=labels)
            if isinstance(output, dict) and "loss" in output:
                return output
            logits = output

        if isinstance(logits, tuple):
            logits = logits[0]

        loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
        return {"loss": loss, "logits": logits}


# ============================================================================
# 第五部分: 分词器预训练采样器
# ============================================================================

def collect_tokenizer_corpus(
    hlbd_path: Optional[str] = None,
    text_path: Optional[str] = None,
    sample_size: int = 100000,
    output_path: Optional[str] = None,
) -> List[str]:
    """
    从各数据源收集用于训练分词器的语料样本。

    分词器训练不需要全量数据, 只需要有代表性的子集。
    这里从 C4/Chinese-C4/FineWeb 各采 sample_size/3 条,
    加上 HLBD 全量, 作为分词器的训练语料。

    Args:
        hlbd_path: HLBD 文件路径
        sample_size: 总采样数
        output_path: (可选) 保存采样结果到文件

    Returns:
        采样文本列表
    """
    texts = []
    per_source = sample_size // 3

    # C4 en
    try:
        from datasets import load_dataset
        logger.info(f"从 C4 (en) 采样 {per_source} 条...")
        ds = load_dataset("allenai/c4", "en", streaming=True, split="train",
                          **_HF_LOAD_KWARGS)
        count = 0
        for example in ds:
            if "text" in example and len(example["text"].strip()) > 50:
                texts.append(example["text"][:2000])  # 截断长文档
                count += 1
                if count >= per_source:
                    break
        logger.info(f"  C4 采样完成: {count} 条")
    except Exception as e:
        logger.warning(f"C4 采样失败: {e}")

    # Chinese-C4 (shjwudp/chinese-c4，替代已废弃的旧版 mc4 脚本加载方式)
    try:
        from datasets import load_dataset
        logger.info(f"从 Chinese-C4 (shjwudp/chinese-c4) 采样 {per_source} 条...")
        ds = load_dataset("shjwudp/chinese-c4", streaming=True, split="train")
        count = 0
        for example in ds:
            text = example.get("text") or example.get("content", "")
            if text and len(text.strip()) > 50:
                texts.append(text[:2000])
                count += 1
                if count >= per_source:
                    break
        logger.info(f"  Chinese-C4 采样完成: {count} 条")
    except Exception as e:
        logger.warning(f"Chinese-C4 采样失败: {e}")

    # FineWeb
    try:
        from datasets import load_dataset
        logger.info(f"从 FineWeb 采样 {per_source} 条...")
        logger.info(f"  正在尝试查找 FineWeb 配置文件（若出现404为正常，将使用默认配置）...")
        ds = load_dataset("HuggingFaceFW/fineweb", streaming=True, split="train",
                          trust_remote_code=True)
        logger.info(f"  FineWeb 配置加载完成（使用默认或远程配置）")
        count = 0
        for example in ds:
            if "text" in example and len(example["text"].strip()) > 50:
                texts.append(example["text"][:2000])
                count += 1
                if count >= per_source:
                    break
        logger.info(f"  FineWeb 采样完成: {count} 条")
    except Exception as e:
        logger.warning(f"FineWeb 采样失败: {e}")

    # HLBD (全量)
    if hlbd_path:
        try:
            hlbd_texts = load_hlbd_texts(hlbd_path, seed=None, dedup_repeats=True)
            texts.extend(hlbd_texts)
            logger.info(f"  HLBD 加载完成: {len(hlbd_texts)} 条")
        except Exception as e:
            logger.warning(f"HLBD 加载失败: {e}")

    # 本地纯文本 (每个文件一遍, 约 2000 字一段, 与上面的截断长度一致)
    if text_path:
        n0 = len(texts)
        texts.extend(iter_text_documents([(f, 1) for f, _ in resolve_text_files(text_path)], 2000))
        logger.info(f"  本地文本加载完成: {len(texts) - n0} 段")

    logger.info(f"分词器语料总计: {len(texts)} 条")

    # 可选: 保存到文件（支持 .gz 自动压缩）
    if output_path:
        import gzip as _gzip
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if output_path.endswith(".gz"):
            with _gzip.open(output_path, "wt", encoding="utf-8", compresslevel=1) as f:
                for text in texts:
                    f.write(text.replace("\n", " ").strip() + "\n")
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                for text in texts:
                    f.write(text.replace("\n", " ").strip() + "\n")
        logger.info(f"分词器语料已保存到: {output_path}")

    return texts


# ============================================================================
# 第六部分: CLI 入口
# ============================================================================

# ---------------------------------------------------------------------------
# 训练阶段预设 (APT 训练主线, 设计与验收标准见 docs/APT_TRAINING_STAGES.md)
#   1 -> 2 -> 3 -> extra -> extra_zh -> think -> sft
#   stage1~3 / extra / extra_zh 的配置与当初 B200 上的实际运行一致 (cook2 / qc_stage2 / qc_stage3 /
#   qc_extra / qc_extra_zh); 当初的 HLBD 用的是剔除留出的 stage2/HLBD_train.json 与 stage3/HC_train.json,
#   这两份不在仓库里, 预设改用仓库里的完整版 HLBD_Full_V2 / HLBD_Hardcore_Full_V2。
# ---------------------------------------------------------------------------
_REPO_DATA = Path(__file__).resolve().parents[3] / "data"

# 各阶段 HLBD 文件与上采样倍数 (常识反训练 / 频移 / 联想的倍数沿用 rev5~rev8 实验, 见 data/README.md)
_HLBD_MAP = (("HLBD_Full_V2.json", 1),)
_HLBD_HC = _HLBD_MAP + (("HLBD_Hardcore_Full_V2.json", 3),)
_HLBD_ZH = _HLBD_HC + (("HLBD_Commonsense_Reverse.txt", 15),)
_HLBD_THINK = _HLBD_ZH + (("HLBD_FreqShift.txt", 6), ("HLBD_Association.txt", 10))

_CONT = dict(resume_weights_only=True)   # stage2 之后都从上一阶段权重续训, 优化器与调度从头开始

STAGE_PRESETS = {
    # stage1 语言底座 (= cook2): 从零, 默认 Web 混合 + HLBD 映射
    "1": dict(max_steps=100000, lr=6e-4, hlbd_path=_HLBD_MAP,
              weight_c4=0.35, weight_mc4=0.20, weight_fineweb=0.25, weight_hlbd=0.10),
    # stage2 中文加重 (= qc_stage2): Chinese-C4 提到 0.40
    "2": dict(max_steps=20000, lr=2e-4, hlbd_path=_HLBD_MAP, **_CONT,
              weight_c4=0.25, weight_mc4=0.40, weight_fineweb=0.25, weight_hlbd=0.10),
    # stage3 结构映射 + 知识数据源 (= qc_stage3): 加 Hardcore ×3, 开中英文维基 / FineMath / Cosmopedia / arXiv / 代码
    "3": dict(max_steps=30000, lr=2e-4, hlbd_path=_HLBD_HC, **_CONT,
              weight_c4=0.12, weight_mc4=0.24, weight_fineweb=0.08, weight_hlbd=0.25,
              use_wiki=True, wiki_langs=["en", "zh"], wiki_mode="interleaved", weight_wiki=0.12,
              use_finemath=True, weight_finemath=0.06, use_cosmopedia=True, weight_cosmopedia=0.08,
              use_arxiv=True, arxiv_mode="interleaved", weight_arxiv=0.02,
              use_code=True, code_mode="interleaved", weight_code=0.03),
    # 额外训练·英文知识 (= qc_extra): SmolLM-Corpus (cosmopedia-v2 + fineweb-edu) 为主
    "extra": dict(max_steps=30000, lr=2e-4, hlbd_path=_HLBD_HC, **_CONT,
                  no_c4=True, no_fineweb=True, use_smollm=True, weight_smollm=0.55, weight_mc4=0.15,
                  use_wiki=True, wiki_langs=["zh"], wiki_mode="interleaved", weight_wiki=0.08,
                  use_finemath=True, weight_finemath=0.05, weight_hlbd=0.12),
    # 额外训练·中文知识 (= qc_extra_zh) + 常识反训练: 中文事实第一次大量出现时就带正反两个方向
    "extra_zh": dict(max_steps=30000, lr=2e-4, hlbd_path=_HLBD_ZH, **_CONT,
                     no_c4=True, no_fineweb=True, use_zh_knowledge=True, baike_reverse_prob=0.0,
                     weight_baike=0.30, weight_zh_cosmopedia=0.18,
                     use_wiki=True, wiki_langs=["zh"], wiki_mode="interleaved", weight_wiki=0.08,
                     use_smollm=True, weight_smollm=0.15, weight_mc4=0.05,
                     use_finemath=True, weight_finemath=0.03, weight_hlbd=0.12),
    # 思维训练 (= rev8 配置): 加频移 ×6 / 联想 ×10, HLBD 0.58 让已有数据每行曝光量不被稀释
    "think": dict(max_steps=30000, lr=1e-4, hlbd_path=_HLBD_THINK, **_CONT,
                  no_c4=True, no_fineweb=True, use_zh_knowledge=True, baike_reverse_prob=0.0,
                  weight_baike=0.40, weight_zh_cosmopedia=0.10,
                  use_wiki=True, wiki_langs=["zh"], wiki_mode="interleaved", weight_wiki=0.05,
                  use_smollm=True, weight_smollm=0.10, weight_mc4=0.05,
                  use_finemath=True, weight_finemath=0.02, weight_hlbd=0.58),
    # 对话 SFT: 只用 --sft-data, 只对助手回答计算 loss。
    # --sft-data 里要混入 HLBD 问答回放 (tools/hlbd_to_sft.py 生成, '*4'), 否则 think 学到的能力会被洗掉;
    # lr 5e-5 (2026-12 实验: 各项都比当初 qc_sft 的 1e-4 好)
    "sft": dict(max_steps=6000, lr=5e-5, **_CONT),
    # 数学推理强化 (旧 --stage 2, 不在主线上)
    "math": dict(use_arxiv=True, use_finemath=True, finemath_config="finemath-4plus",
                 use_cosmopedia=True, cosmopedia_subset="auto_math_text", use_code=True,
                 weight_c4=0.10, weight_mc4=0.08, weight_fineweb=0.10, weight_code=0.12,
                 weight_arxiv=0.15, weight_finemath=0.10, weight_cosmopedia=0.05),
}
_STAGE_NEEDS_RESUME = ("2", "3", "extra", "extra_zh", "think", "sft")


def apply_stage_preset(args):
    """把 STAGE_PRESETS[args.stage] 写进 args; 命令行显式给出的参数 (args._explicit) 保持不动。
    返回实际应用的 "名字=值" 列表, 用于日志。"""
    explicit = getattr(args, "_explicit", set())
    applied = []
    for name, val in STAGE_PRESETS[args.stage].items():
        if name in explicit:
            continue
        if name == "hlbd_path":
            missing = [f for f, _ in val if not (_REPO_DATA / f).exists()]
            if missing:
                raise FileNotFoundError(
                    f"--stage {args.stage} 需要的 HLBD 文件不存在: {missing} (目录 {_REPO_DATA})")
            applied.append("hlbd_path=" + "+".join(f + (f"*{n}" if n > 1 else "") for f, n in val))
            val = ",".join(str(_REPO_DATA / f) + (f"*{n}" if n > 1 else "") for f, n in val)
        else:
            applied.append(f"{name}={val}")
        setattr(args, name, val)
    return applied


def parse_args():
    parser = argparse.ArgumentParser(
        description="APT 速食预训练 (QuickCook): C4 + Chinese-C4 + FineWeb + HLBD 混合预训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- 输出 ---
    parser.add_argument("--output-dir", type=str, required=True, help="输出目录")

    # --- 数据 ---
    parser.add_argument("--hlbd-path", type=str, default=None,
                        help="HLBD 数据集路径 (可选)。可逗号分隔多个文件, '*N' 后缀表示上采样 N 倍, "
                             "支持 Full 与 Hardcore 格式, 例: "
                             "data/HLBD_Full_V2.json,data/HLBD_Hardcore_Full_V2.json*4")
    parser.add_argument("--text-path", type=str, default=None,
                        help="本地纯文本数据 (继续预训练用, 如书稿 / 语料): 逗号分隔的文件、目录或通配符, "
                             "'*N' 后缀表示上采样 N 倍; 目录会递归收集 .txt/.md/.markdown/.text/.rst/.tex。"
                             "例: data/book.md*4,corpus/novels/ 。读完一遍从头循环, 按 --weight-text 与其他数据源混合")
    parser.add_argument("--weight-text", type=float, default=0.50,
                        help="本地纯文本采样权重 (默认 0.50, 需 --text-path; 关掉其他数据源时它就是唯一来源)。"
                             "与 --sft-data 同时使用时表示纯文本块所占比例, 其余为 SFT 对话回放")
    parser.add_argument("--text-doc-chars", type=int, default=6000,
                        help="本地纯文本按空行分段后合并成约多少字符一篇文档 (默认 6000); "
                             "文档内连续切成 max_seq_len 的训练块")
    parser.add_argument("--datasets-dir", type=str, default=None,
                        help="数据集总目录 (放 curriculum.json 用于持续课程学习)")
    parser.add_argument("--no-c4", action="store_true", help="不使用 C4 (en)")
    parser.add_argument("--no-mc4", action="store_true",
                        help="不使用 Chinese-C4 (中文, 替代旧版 mC4)")
    parser.add_argument("--no-fineweb", action="store_true", help="不使用 FineWeb")
    parser.add_argument("--allow-missing-sources", action="store_true",
                        help="有配比的数据源连接失败时跳过 (其余数据源按比例放大); 默认报错停止")
    parser.add_argument("--use-wiki", action="store_true",
                        help="启用 Wikipedia 数据集 (omarkamali/wikipedia-monthly)")
    parser.add_argument("--use-arxiv", action="store_true",
                        help="启用 arXiv/数学数据集 (EleutherAI/proof-pile-2: "
                             "arXiv LaTeX源+代数计算栈+数学网页, 55B tokens)")
    parser.add_argument("--use-code", action="store_true",
                        help="启用 GitHub Code 数据集 (codeparrot/github-code)")
    parser.add_argument("--code-languages", type=str, nargs="+",
                        default=["Python", "JavaScript", "TypeScript",
                                 "Java", "C", "C++", "Go", "Rust"],
                        help="Code 数据集语言过滤 (默认: Python JS TS Java C C++ Go Rust)")
    parser.add_argument("--weight-c4", type=float, default=0.35,
                        help="C4 (en) 采样权重 (默认 0.35)")
    parser.add_argument("--weight-mc4", type=float, default=0.20,
                        help="Chinese-C4 采样权重 (默认 0.20)")
    parser.add_argument("--weight-fineweb", type=float, default=0.25,
                        help="FineWeb 采样权重 (默认 0.25)")
    parser.add_argument("--weight-hlbd", type=float, default=0.10,
                        help="HLBD 采样权重 (默认 0.10)")
    parser.add_argument("--weight-wiki", type=float, default=0.10,
                        help="Wikipedia 采样权重 (默认 0.10, 需 --use-wiki)")
    parser.add_argument("--weight-arxiv", type=float, default=0.08,
                        help="arXiv/proof-pile-2 采样权重 (默认 0.08, 需 --use-arxiv)")
    parser.add_argument("--use-finemath", action="store_true",
                        help="启用 FineMath 数据集 (HuggingFaceTB/finemath, "
                             "LLaMA-3.1-70B 打分高质量数学内容)")
    parser.add_argument("--finemath-config", type=str, default="finemath-4plus",
                        choices=["finemath-3plus", "finemath-4plus"],
                        help="FineMath 子集 (默认 finemath-4plus: 9.6B tokens 高质量; "
                             "finemath-3plus: 34B tokens 更大规模)")
    parser.add_argument("--weight-finemath", type=float, default=0.10,
                        help="FineMath 采样权重 (默认 0.10, 需 --use-finemath)")
    parser.add_argument("--weight-code", type=float, default=0.05,
                        help="GitHub Code 采样权重 (默认 0.05, 需 --use-code)")
    # 顺序遍历 vs 随机交替
    # --- SFT (监督微调) ---
    parser.add_argument("--sft-data", type=str, default=None,
                        help="SFT 对话数据 (JSON 列表或 JSONL; 逗号分隔多文件, '*N' 上采样)。"
                             "指定后进入 SFT 模式: 只用这些对话, 只对助手回答计算 loss。"
                             "支持 prompt/response、instruction/input/output、ShareGPT conversations、"
                             "OpenAI messages 格式。通常配合 --resume 从预训练检查点开始。"
                             "同时给 --text-path 时与本地纯文本混合 (按 --weight-text 比例)")
    parser.add_argument("--sft-user-tag", type=str, default="用户：", help="SFT 模板的用户前缀")
    parser.add_argument("--sft-assistant-tag", type=str, default="助手：", help="SFT 模板的助手前缀")
    parser.add_argument("--wiki-langs", type=str, nargs="+", default=["en"],
                        help="Wikipedia 语言 (wikipedia-monthly 的 latest.<lang>), 如 --wiki-langs en zh; "
                             "--weight-wiki 在各语言间平分")
    parser.add_argument("--wiki-mode", type=str, default="sequential",
                        choices=["sequential", "interleaved"],
                        help="Wiki 数据加载模式: sequential=顺序完整遍历, "
                             "interleaved=随机交替采样 (默认 sequential)")
    parser.add_argument("--arxiv-mode", type=str, default="sequential",
                        choices=["sequential", "interleaved"],
                        help="arXiv 数据加载模式 (默认 sequential)")
    parser.add_argument("--code-mode", type=str, default="sequential",
                        choices=["sequential", "interleaved"],
                        help="Code 数据加载模式 (默认 sequential)")

    # --- 新增数据源 (Stage 2 底噪) ---
    parser.add_argument("--use-bookcorpus", action="store_true",
                        help="启用 BookCorpus (rojagtap/bookcorpus, ~4.6GB, MIT)")
    parser.add_argument("--weight-bookcorpus", type=float, default=0.05,
                        help="BookCorpus 采样权重 (默认 0.05, 需 --use-bookcorpus)")

    parser.add_argument("--use-cosmopedia", action="store_true",
                        help="启用 Cosmopedia 合成数据集 (HuggingFaceTB/cosmopedia, 25B tokens, Apache 2.0)")
    parser.add_argument("--cosmopedia-subset", type=str, default="web_samples_v2",
                        choices=["web_samples_v1", "web_samples_v2", "auto_math_text",
                                 "khanacademy", "openstax", "stanford", "stories", "wikihow"],
                        help="Cosmopedia 子集 (默认 web_samples_v2, 数据量最大)")
    parser.add_argument("--weight-cosmopedia", type=float, default=0.10,
                        help="Cosmopedia 采样权重 (默认 0.10, 需 --use-cosmopedia)")

    # --- 额外训练 (extra training): SmolLM-Corpus 知识补充 ---
    parser.add_argument("--use-smollm", action="store_true",
                        help="启用 SmolLM-Corpus (HuggingFaceTB/smollm-corpus, ODC-BY): "
                             "额外训练 (extra training) 用的高质量知识文本")
    parser.add_argument("--smollm-subsets", type=str, nargs="+", default=list(SMOLLM_TEXT_SUBSETS),
                        choices=list(SMOLLM_TEXT_SUBSETS),
                        help="SmolLM-Corpus 子集 (默认 cosmopedia-v2 fineweb-edu-dedup, 权重平分)")
    parser.add_argument("--use-zh-knowledge", action="store_true",
                        help="启用中文知识补充: 百度百科 (mohamedah/baidu_baike, 58.8 万词条) + "
                             "中文 Cosmopedia (opencsg/chinese-cosmopedia, 合成教科书, 约 70%% 以百科为种子)")
    parser.add_argument("--weight-baike", type=float, default=0.30,
                        help="百度百科采样权重 (默认 0.30, 需 --use-zh-knowledge)")
    parser.add_argument("--weight-zh-cosmopedia", type=float, default=0.25,
                        help="中文 Cosmopedia 采样权重 (默认 0.25, 需 --use-zh-knowledge)")
    parser.add_argument("--baike-reverse-prob", type=float, default=0.0,
                        help="百科保实体反序训练: 每篇百科以此概率在正文后追加导语句的倒序版本 "
                             "(\"反序: 首都的中华人民共和国是北京。\", 词条名不倒, 按模型 BPE 词元倒序), 缓解反转诅咒; 0 = 关闭")
    parser.add_argument("--baike-reverse-sentences", type=int, default=8,
                        help="百科反序: 每篇最多倒序正文前几句 (导语事实密度最高, 默认 8)")
    parser.add_argument("--weight-smollm", type=float, default=0.50,
                        help="SmolLM-Corpus 总采样权重 (默认 0.50, 需 --use-smollm)")

    parser.add_argument("--use-prolong", action="store_true",
                        help="启用 ProLong-TextFull MDS 数据 (orionweller/ProLong-TextFull, "
                             "需提前下载到本地 + pip install mosaicml-streaming)")
    parser.add_argument("--prolong-path", type=str, default=None,
                        help="ProLong-TextFull 本地目录路径 "
                             "(huggingface-cli download orionweller/ProLong-TextFull "
                             "--repo-type dataset --local-dir <path>)")
    parser.add_argument("--prolong-subsets", type=str, nargs="+",
                        default=["books"],
                        help="ProLong 子集列表 (默认: books; arxiv/openwebmath 由 proof-pile-2 替代)")
    parser.add_argument("--weight-prolong", type=float, default=0.10,
                        help="ProLong 采样权重 (默认 0.10, 需 --use-prolong)")

    # --- 分词器 ---
    parser.add_argument("--tokenizer-path", type=str, default=None,
                        help="已有分词器路径 (JSON). 不指定则从语料训练新的。")
    parser.add_argument("--tokenizer-cache-dir", type=str, default=None,
                        help="分词器跨 run 共享缓存目录 (默认: output_dir 的父目录下的 "
                             ".tokenizer_cache). 训练完成后自动写入, 下次新 output_dir "
                             "也能复用, 避免重复训练 tokenizer 导致 crash。")
    parser.add_argument("--vocab-size", type=int, default=65536,
                        help="分词器词表大小 (默认 65536)")
    parser.add_argument("--tokenizer-sample-size", type=int, default=100000,
                        help="分词器训练时采样文档数 (默认 100000)")

    # --- 模型 ---
    parser.add_argument("--model-arch", type=str, default="apt",
                        choices=list(MODEL_REGISTRY.keys()),
                        help="模型架构 (默认 apt). "
                             "可选: apt, apt-lite, gpt4o, gpt5, claude4, gpto3, standard-transformer, "
                             "annotated-transformer / gpt2 (APT 对照组)")
    parser.add_argument("--d-model", type=int, default=768, help="模型维度")
    parser.add_argument("--num-heads", type=int, default=12, help="注意力头数")
    parser.add_argument("--num-layers", type=int, default=12, help="层数")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="最大序列长度")
    parser.add_argument("--resume", type=str, default=None,
                        help="从检查点恢复 (检查点 .pt 文件路径)")
    parser.add_argument("--apt-legacy-weights", action="store_true",
                        help="APT 新模型仍按旧结构建 (含 encoder 层和每层 cross-attn, LM 训练里从不参与前向)。"
                             "默认只建 decoder-only 用到的权重; --resume 时一律按检查点的结构, 此选项无效")
    parser.add_argument("--norm-position", choices=["post", "pre"], default="post",
                        help="APT 层内归一化位置: post = norm(x + f(x)) (原写法); pre = x + f(norm(x)), 深层 (如 24 层 1B) 更稳。"
                             "--resume 时一律按检查点, 此选项无效")
    parser.add_argument("--token-mixer", choices=["attention", "fft"], default="attention",
                        help="APT 的 token 混合层: attention = 自注意力 (原写法); fft = 因果 FFT 长卷积, "
                             "O(T log T), 序列 >= 2K 时比注意力快。--resume 时一律按检查点, 此选项无效")
    parser.add_argument("--rope", action="store_true",
                        help="APT 自注意力加旋转位置编码 (RoPE)。8 层实测: 与 --norm-position pre 一起用, "
                             "注意力才能正常学会按位置取信息。--resume 时一律按检查点, 此选项无效")

    # --- 训练超参 ---
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--max-steps", type=int, default=None, help="最大训练步数")
    parser.add_argument("--batch-size", type=int, default=8, help="每 GPU 批次大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--gradient-clip", type=float, default=1.0, help="梯度裁剪")
    parser.add_argument("--gradient-accumulation", type=int, default=1,
                        help="梯度累积步数")
    parser.add_argument("--log-interval", type=int, default=10, help="日志间隔 (步)")
    parser.add_argument("--save-interval", type=int, default=1000,
                        help="保存间隔 (步)")
    parser.add_argument("--dataloader-num-workers", type=int, default=0,
                        help="DataLoader worker 进程数 (默认 0=主进程, 避免登录节点 /dev/shm 满). "
                             "Blackwell 自动覆盖为 4.")

    # --- 分布式 ---
    parser.add_argument("--distributed-backend", type=str, default="ddp",
                        choices=["ddp", "deepspeed", "fsdp"],
                        help="分布式后端 (默认 ddp)")
    parser.add_argument("--zero-stage", type=int, default=2, choices=[1, 2, 3],
                        help="DeepSpeed ZeRO 阶段 (默认 2)")
    parser.add_argument("--no-distributed", action="store_true",
                        help="禁用分布式 (单机调试)")
    parser.add_argument("--no-mixed-precision", action="store_true",
                        help="禁用混合精度")
    parser.add_argument("--mixed-precision-dtype", type=str, default="bf16",
                        choices=["bf16", "fp16"], help="混合精度类型")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="启用梯度检查点 (省显存)")

    # --- 训练阶段速记 (主线 1 -> 2 -> 3 -> extra -> extra_zh -> think -> sft, 见 docs/APT_TRAINING_STAGES.md) ---
    # --stage 给出数据源、权重、HLBD 文件、步数、学习率的推荐值; 命令行显式给出的参数优先, 不会被覆盖。
    parser.add_argument(
        "--stage", type=str, default=None, choices=sorted(STAGE_PRESETS),
        help="训练阶段速记: "
             "1=语言底座 (从零, Web 混合 + HLBD 映射, 即 cook2); "
             "2=中文加重 (Chinese-C4 0.40); "
             "3=结构映射 + 知识数据源 (Hardcore ×3, 维基/FineMath/Cosmopedia/arXiv/代码); "
             "extra=额外训练·英文知识 (SmolLM-Corpus); "
             "extra_zh=额外训练·中文知识 (百科/中文 Cosmopedia/中文维基 + 常识反训练); "
             "think=思维训练 (频移 + 联想); "
             "sft=对话 SFT (需 --sft-data); "
             "math=数学推理强化 (旧 --stage 2, 不在主线上). "
             "除 1 和 math 外都需要 --resume 指向上一阶段的检查点, 并自动启用 --resume-weights-only",
    )

    # --- 缓存 & 杂项 ---
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="HF 缓存目录 (默认: $WORK/.cache/huggingface). "
                             "训练集群上应指向 work 目录而非 home。")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--verbose", action="store_true", help="详细日志")
    parser.add_argument("--torch-compile", action="store_true",
                        help="启用 torch.compile 加速 (Blackwell 硬件自动开启)")
    parser.add_argument("--disable-anomaly-detection", action="store_true",
                        help="Disable the first-10-step autograd anomaly detection debug path")
    parser.add_argument("--compress-checkpoints", action="store_true",
                        help="checkpoint 保存为 gzip 压缩格式 (.pt.gz, ~50%% 体积). "
                             "磁盘紧张时启用，调试时建议关闭（默认关闭）")
    parser.add_argument("--save-optimizer-state", action="store_true",
                        help="checkpoint 中保存 optimizer state (Adam=2x模型体积). "
                             "需要精确断点续训时启用，默认关闭")
    cov = parser.add_argument_group("协变 (反思驱动的可重组模块化, apt/model/layers/covariance.py; 仅 APT 单卡)")
    cov.add_argument("--covariance", action="store_true",
                     help="启用协变: 定期在探针批次上反思, 调整层间连接 / 拆分合并 FFN 专家 / 关闭无用的自生成分支, 并复评回退")
    cov.add_argument("--cov-interval", type=int, default=1000, help="每多少步反思一次")
    cov.add_argument("--cov-warmup", type=int, default=1000, help="前多少步只反思不改结构")
    cov.add_argument("--cov-probe-batches", type=int, default=4, help="探针批次数 (从数据流开头取出, 不参与训练)")
    cov.add_argument("--cov-probe-micro-batch", type=int, default=0,
                     help="反思 / 探针损失每次前向的序列数, 0 = 整批。大模型上反思的 eager 前向 + 反向很占显存时调小 (如 8)")
    cov.add_argument("--cov-review-steps", type=int, default=1000, help="结构改动后多少步做延迟复评")
    cov.add_argument("--cov-max-experts", type=int, default=8, help="单层专家上限")
    cov.add_argument("--cov-max-total-experts", type=int, default=16, help="全模型专家总数上限 (dense 层按 1 计)")
    cov.add_argument("--cov-cost-coef", type=float, default=0.02,
                     help="增加计算量的改动每 +100%% 计算量要求的额外损失下降 (nats)")
    cov.add_argument("--cov-no-upcycle", action="store_true", help="不把 dense FFN 拆成专家")
    cov.add_argument("--cov-vanish-alarm", type=float, default=1e-6,
                     help="梯度消失报警阈值: 连续 2 次反思各层输入的对角 |∂L/∂c| 中位数低于它就报警 (0 = 不检查)")
    cov.add_argument("--cov-vanish-warn-only", action="store_true",
                     help="梯度消失报警后只记录不停止 (默认存检查点并停止)")
    parser.add_argument("--resume-weights-only", action="store_true",
                        help="--resume 时只加载模型权重，优化器 / 学习率调度 / 步数全部从头开始 "
                             "(用于换数据的下一阶段课程训练)。默认: 断点续训，恢复步数与学习率调度，"
                             "检查点含 optimizer state 时一并恢复")
    parser.add_argument("--profile-slices", action="store_true",
                        help="导出轻量切片 profiling，并在输出目录写出 Tensorearch trace JSON")
    parser.add_argument("--profile-warmup-steps", type=int, default=5,
                        help="切片 profiling warmup 步数 (默认 5)")
    parser.add_argument("--profile-active-steps", type=int, default=20,
                        help="切片 profiling 采样步数 (默认 20)")
    parser.add_argument("--profile-output-name", type=str, default="tensorearch_trace.json",
                        help="切片 profiling 导出的 Tensorearch trace 文件名")

    # # TENSOREARCH_FORECAST_LOG_v3 Tensorearch forecast trace toggle
    parser.add_argument("--tensorearch-trace", action="store_true",
                        help="开启 Tensorearch forecast 训练轨迹日志: 输出 training_trace.json + 真 held-out val_metric")
    parser.add_argument("--tensorearch-val-batches", type=int, default=8,
                        help="--tensorearch-trace 启用时, 用前 N 个 batch 当 held-out 验证集 (默认 8)")
    parser.add_argument("--tensorearch-val-interval", type=int, default=0,
                        help="--tensorearch-trace 启用时, 每 N 步评估一次 val_metric; 0 = 自动 = max(log_interval*5, 50)")

    # --- 虚拟 GPU 加速 (可选) ---
    vgpu_group = parser.add_argument_group("虚拟 GPU 加速 (可选)")

    # Virtual VRAM: 激活值 offload 到 CPU, 降低显存峰值
    vgpu_group.add_argument("--use-virtual-vram", action="store_true",
                            help="启用 Virtual VRAM (激活值自动 offload 到 CPU, 降低显存峰值)")
    vgpu_group.add_argument("--vram-min-tensor-bytes", type=int, default=20 << 20,
                            help="Virtual VRAM: 仅 offload >= 此大小的张量 (默认 20MB)")
    vgpu_group.add_argument("--vram-verbose", action="store_true",
                            help="Virtual VRAM: 打印每次 offload/restore 的详细日志")
    vgpu_group.add_argument("--vram-max-tensor-bytes", type=int, default=50 << 20,
                            help="Virtual VRAM v1.2: 仅 offload <= 此大小的张量 (默认 50MB)")
    vgpu_group.add_argument("--vram-enable-block-offload", action="store_true",
                            help="Virtual VRAM v1.3: 启用分块 offload (沿第一维切分)")
    vgpu_group.add_argument("--vram-block-size", type=int, default=64,
                            help="Virtual VRAM v1.3: 分块大小 (默认 64)")
    vgpu_group.add_argument("--vram-enable-prefetch", action="store_true",
                            help="Virtual VRAM v1.6.2: 启用 backward 倒序异步预取（专用 CUDA 流）")
    vgpu_group.add_argument("--vram-prefetch-cache-size", type=int, default=5,
                            help="Virtual VRAM v1.6.2: 预取深度 = 同时驻留 GPU 的预取 tensor 上限")
    vgpu_group.add_argument("--vram-enable-quantization", action="store_true",
                            help="Virtual VRAM v1.2: 启用 LECaC 量化")
    vgpu_group.add_argument("--vram-quantization-bits", type=int, default=8,
                            help="Virtual VRAM v1.2: 量化位数")
    vgpu_group.add_argument("--vram-enable-paged-memory", action="store_true",
                            help="Virtual VRAM v1.4: 启用分页内存管理（PagedAttention 风格）")
    vgpu_group.add_argument("--vram-page-size", type=int, default=2 << 20,
                            help="Virtual VRAM v1.4: 页大小（默认 2MB）")
    vgpu_group.add_argument("--vram-max-pages", type=int, default=1000,
                            help="Virtual VRAM v1.4: 最大页数（默认 1000）")
    vgpu_group.add_argument("--vram-enable-arc-memory", action="store_true",
                            help="Virtual VRAM v1.5: 启用 Rust 风格 Arc 引用计数")
    vgpu_group.add_argument("--vram-enable-weak-refs", action="store_true",
                            help="Virtual VRAM v1.5: 启用弱引用（允许 GC 回收）")
    vgpu_group.add_argument("--vram-enable-nested-v16", action="store_true",
                            help="Virtual VRAM v1.6: 启用线性缩放嵌套架构 (LECaC→Page→Block→Arc)")
    vgpu_group.add_argument("--vram-nested-block-size", type=int, default=64,
                            help="Virtual VRAM v1.6: 嵌套块大小（默认 64）")
    vgpu_group.add_argument("--vram-nested-quantization-bits", type=int, default=8,
                            help="Virtual VRAM v1.6: 嵌套量化位数（默认 8）")

    # Virtual Blackwell: 对 nn.Linear 做脉冲式量化感知优化
    vgpu_group.add_argument("--use-virtual-blackwell", action="store_true",
                            help="启用 Virtual Blackwell (脉冲式 INT8 量化感知 + scale cache)")
    vgpu_group.add_argument("--vb-pulse-interval", type=int, default=20,
                            help="Virtual Blackwell: 脉冲间隔 (默认 20 步)")
    vgpu_group.add_argument("--vb-use-fake-int8", action="store_true",
                            help="Virtual Blackwell: 启用 fake INT8 量化 (默认关闭, 影响速度)")
    vgpu_group.add_argument("--vb-gate-projected-mode", action="store_true",
                            help="Virtual Blackwell: 门投影模式, 非脉冲步零开销")

    # Virtual A100: 三层虚拟显存 + OPU 冷热分层管理
    vgpu_group.add_argument("--use-virtual-a100", action="store_true",
                            help="启用 Virtual A100 (三层虚拟显存 + OPU 自适应冷热分层)")
    vgpu_group.add_argument("--va100-vram-budget-gb", type=float, default=7.5,
                            help="Virtual A100: GPU 热层预算 (GB, 默认 7.5)")
    vgpu_group.add_argument("--va100-cpu-budget-gb", type=float, default=16.0,
                            help="Virtual A100: CPU 温层预算 (GB, 默认 16.0)")
    vgpu_group.add_argument("--va100-prefetch-window", type=int, default=2,
                            help="Virtual A100: 预取窗口 (提前搬运几层, 默认 2)")

    # LECAC: 激活值量化存储 + 梯度补偿
    vgpu_group.add_argument("--use-lecac", action="store_true",
                            help="启用 LECAC (INT2/INT4 激活值量化 + 低熵梯度补偿, 降低训练显存)")
    vgpu_group.add_argument("--lecac-bits", type=int, default=2, choices=[2, 4],
                            help="LECAC 量化精度: 2=INT2 (默认, 最省显存) 或 4=INT4 (更高精度)")
    vgpu_group.add_argument("--lecac-alpha", type=float, default=None,
                            help="LECAC 补偿强度 (默认 4/e ≈ 1.4715, 即自然均衡常数)")
    vgpu_group.add_argument("--lecac-orthogonal", action="store_true",
                            help="LECAC: 启用正交投影补偿 (减少梯度方向漂移, 默认关闭)")
    vgpu_group.add_argument("--lecac-skip-names", type=str, nargs="+", default=[],
                            help="LECAC: 跳过的子模块名称前缀 (如 lm_head embed, 默认空)")

    # LECAC Alpha Warmup: 解决低学习率不稳定问题
    vgpu_group.add_argument("--lecac-alpha-warmup", action="store_true",
                            help="启用 LECAC Alpha Warmup (解决低学习率warmup期间Loss=NaN, 默认关闭)")
    vgpu_group.add_argument("--lecac-warmup-steps", type=int, default=None,
                            help="LECAC Alpha Warmup步数 (默认与学习率warmup对齐)")
    vgpu_group.add_argument("--lecac-warmup-multiplier", type=float, default=3.0,
                            help="LECAC Alpha Warmup倍数 (默认3.0, 推荐范围2-4)")
    vgpu_group.add_argument("--lecac-warmup-schedule", type=str, default="cosine",
                            choices=["linear", "cosine", "exponential"],
                            help="LECAC Alpha Warmup调度类型 (默认cosine)")

    # DeepSpeed 会注入自己的 argparse 参数
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="(DeepSpeed 自动注入)")

    args = parser.parse_args()
    # 记录命令行里显式给出的参数, --stage 预设不覆盖它们
    argv_opts = {a.split("=", 1)[0] for a in sys.argv[1:] if a.startswith("--")}
    args._explicit = {act.dest for act in parser._actions
                      if any(o in argv_opts for o in act.option_strings)}
    if args.stage in _STAGE_NEEDS_RESUME and not args.resume:
        parser.error(f"--stage {args.stage} 需要 --resume 指向上一阶段的检查点")
    if args.stage == "sft" and not args.sft_data:
        parser.error("--stage sft 需要 --sft-data")
    return args


def main():
    args = parse_args()

    # --- 硬件 profile 探测 & Blackwell 默认值自动覆盖 ---
    # 只在用户没有显式偏离 argparse 默认值时才生效
    _hw = detect_hardware_profile()
    if _hw["profile"] == "blackwell":
        _B200_OVERRIDES = {
            # (argparse默认值, Blackwell目标值)
            "d_model":              (768,  1536),
            "num_heads":            (12,   16),
            "num_layers":           (12,   18),
            "max_seq_len":          (2048, 3072),
            "batch_size":           (8,    8),
            "gradient_accumulation":(1,    2),
        }
        _explicit_cli_flags = set(sys.argv[1:])
        _flag_names = {
            "d_model": "--d-model",
            "num_heads": "--num-heads",
            "num_layers": "--num-layers",
            "max_seq_len": "--max-seq-len",
            "batch_size": "--batch-size",
            "gradient_accumulation": "--gradient-accumulation",
        }
        for attr, (default_val, blackwell_val) in _B200_OVERRIDES.items():
            if _flag_names.get(attr) not in _explicit_cli_flags and getattr(args, attr, default_val) == default_val:
                setattr(args, attr, blackwell_val)
        # bf16 + torch.compile 强制开启
        args.no_mixed_precision = False
        args.mixed_precision_dtype = "bf16"
        if not args.torch_compile:
            args.torch_compile = True
        logger.info(
            f"[HW] Blackwell detected ({_hw['gpu_name']}, {_hw['vram_gb']:.0f}GB) — "
            f"d_model={args.d_model}, layers={args.num_layers}, "
            f"seq={args.max_seq_len}, bs={args.batch_size}, "
            f"grad_accum={args.gradient_accumulation}, torch_compile=True"
        )
    elif _hw["profile"] == "hopper":
        logger.info(f"[HW] Hopper detected ({_hw['gpu_name']}, {_hw['vram_gb']:.0f}GB) — using default settings")
    else:
        logger.info(f"[HW] profile=default ({_hw['gpu_name']}, {_hw['vram_gb']:.0f}GB)")

    # --- --stage 速记: 按预设填入数据源开关、权重、HLBD 文件和超参 (显式参数优先) ---
    if args.stage:
        _applied = apply_stage_preset(args)
        print(f"[stage {args.stage}] 预设: " + ", ".join(_applied), flush=True)

    # --- 缓存目录 (在任何 HF import 之前设置) ---
    setup_cache_dir(args.cache_dir)

    # --- 日志 ---
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- 分布式初始化 ---
    dist_config = DistributedConfig(
        backend=args.distributed_backend if not args.no_distributed else "ddp",
        zero_stage=args.zero_stage,
        gradient_accumulation_steps=args.gradient_accumulation,
        use_gradient_checkpointing=args.gradient_checkpointing,
        use_mixed_precision=not args.no_mixed_precision,
        mixed_precision_dtype=args.mixed_precision_dtype,
    )

    if args.no_distributed:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        rank, world_size, local_rank, device = setup_distributed(dist_config)

    if rank == 0:
        logger.info("=" * 60)
        logger.info("APT 速食预训练 (QuickCook)")
        logger.info("=" * 60)
        logger.info(f"模型架构: {args.model_arch}")
        logger.info(f"分布式: backend={dist_config.backend}, "
                     f"world_size={world_size}, rank={rank}")
        logger.info(f"设备: {device}")
        logger.info(f"输出目录: {args.output_dir}")
        logger.info(f"HF 缓存: {os.environ.get('HF_HOME', '(默认)')}")

    # --- 随机种子 ---
    torch.manual_seed(args.seed + rank)

    # --- 分词器 ---
    tokenizer = None
    tok_path = os.path.join(args.output_dir, "tokenizer.json")

    # 共享缓存目录: 跨 run 复用, 避免每次新 output_dir 都重新训练
    # 默认: output_dir 的父目录下的 .tokenizer_cache
    _cache_dir = args.tokenizer_cache_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.output_dir)), ".tokenizer_cache"
    )
    _cache_tok = os.path.join(_cache_dir, f"tokenizer_{args.vocab_size}.json")

    # 优先级: --tokenizer-path > output_dir/tokenizer.json > shared cache > 重新训练
    _tok_src = None
    if args.tokenizer_path and os.path.exists(args.tokenizer_path):
        _tok_src = args.tokenizer_path
    elif os.path.exists(tok_path):
        _tok_src = tok_path
    elif os.path.exists(_cache_tok):
        _tok_src = _cache_tok

    if _tok_src:
        # 路径 A: 所有 rank 直接加载已有分词器 (无需 barrier)
        if rank == 0:
            logger.info(f"复用已有分词器: {_tok_src}")
        tokenizer = AdaptiveBPETokenizer.load(_tok_src)
    else:
        # 路径 B: rank 0 训练, 其他 rank 等待后加载
        if rank == 0:
            logger.info("未找到分词器, 从混合语料训练新分词器...")
            corpus_path_gz  = os.path.join(args.output_dir, "tokenizer_corpus.txt.gz")
            corpus_path_txt = os.path.join(args.output_dir, "tokenizer_corpus.txt")
            # corpus 缓存复用: 优先读 .gz，其次读 .txt，都没有就重新采样
            import gzip as _gzip
            if os.path.exists(corpus_path_gz):
                logger.info(f"  复用已有语料缓存 (gz): {corpus_path_gz}")
                with _gzip.open(corpus_path_gz, "rt", encoding="utf-8") as _f:
                    texts = [line.rstrip("\n") for line in _f if line.strip()]
                logger.info(f"  语料缓存加载: {len(texts)} 条")
            elif os.path.exists(corpus_path_txt):
                logger.info(f"  复用已有语料缓存 (txt): {corpus_path_txt}")
                with open(corpus_path_txt, encoding="utf-8") as _f:
                    texts = [line.rstrip("\n") for line in _f if line.strip()]
                logger.info(f"  语料缓存加载: {len(texts)} 条")
            else:
                texts = collect_tokenizer_corpus(
                    hlbd_path=args.hlbd_path,
                    text_path=args.text_path,
                    sample_size=args.tokenizer_sample_size,
                    output_path=corpus_path_gz,   # 直接保存为 .gz
                )

            tokenizer = AdaptiveBPETokenizer.train_from_iterator(
                iter(texts),
                vocab_size=args.vocab_size,
            )
            tokenizer.save(tok_path)
            # 同时写入共享缓存，下次新 output_dir 直接命中，跳过训练
            try:
                os.makedirs(_cache_dir, exist_ok=True)
                tokenizer.save(_cache_tok)
                logger.info(f"分词器已缓存到: {_cache_tok}")
            except Exception as _ce:
                logger.warning(f"写入共享 tokenizer 缓存失败 (不影响训练): {_ce}")
            logger.info(f"分词器训练完成, 词表: {tokenizer.vocab_size}")

        # 同步: 所有 rank 都必须到达这里, rank 0 写完文件后才放行
        if world_size > 1:
            dist.barrier()

        # 非 rank 0 从文件加载 (rank 0 已经有了)
        if rank != 0:
            if not os.path.exists(tok_path):
                raise FileNotFoundError(
                    f"分词器文件不存在: {tok_path}\n"
                    f"Rank {rank} 等待 rank 0 训练分词器, 但文件未生成。"
                )
            tokenizer = AdaptiveBPETokenizer.load(tok_path)

    if tokenizer is None:
        raise RuntimeError(
            "分词器初始化失败。请通过 --tokenizer-path 指定已有分词器, "
            "或确保数据源可用以训练新分词器。"
        )

    if rank == 0:
        logger.info(f"分词器词表大小: {tokenizer.vocab_size}")

    # 只读文件、验格式；load_state_dict 延迟到 VB/LECAC 包裹之后执行
    # 原因：VB 把 nn.Linear 包成 VBOptimizedLinearV64(self.base=Linear)，
    #       保存的 key 是 module.base.weight；裸模型 key 是 module.weight。
    #       若先 load 再包裹，strict=False 会静默全失败，导致续训实为重开。
    _resume_ckpt = None
    if args.resume:
        if rank == 0:
            logger.info(f"从检查点恢复: {args.resume}")
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"检查点文件不存在: {args.resume}")
        if args.resume.endswith(".gz"):
            import gzip as _gzip, io as _io
            with _gzip.open(args.resume, "rb") as _gz:
                _buf = _io.BytesIO(_gz.read())
            _resume_ckpt = torch.load(_buf, map_location="cpu")
        else:
            _resume_ckpt = torch.load(args.resume, map_location="cpu")
        if not isinstance(_resume_ckpt, dict) or "model_state_dict" not in _resume_ckpt:
            available_keys = list(_resume_ckpt.keys()) if isinstance(_resume_ckpt, dict) else type(_resume_ckpt).__name__
            raise KeyError(
                f"检查点格式不兼容: {args.resume}\n"
                f"  需要 key 'model_state_dict', 实际包含: {available_keys}\n"
                f"  可能原因: checkpoint 来自不同版本或不同训练脚本"
            )

    # --- 模型 (在读检查点之后建: 结构开关要跟检查点一致) ---
    # APT 默认只建 decoder-only 用到的权重; 续训时按检查点 model_config 里的记录 (旧检查点没有这一项 = 旧结构)
    if _resume_ckpt is not None:
        _decoder_only_weights = bool((_resume_ckpt.get("model_config") or {}).get("decoder_only_weights", False))
    else:
        _decoder_only_weights = args.model_arch == "apt" and not args.apt_legacy_weights
    # 归一化位置: 续训按检查点 (权重里另有 pre_norm_flag, 加载时以它为准); 旧检查点没有这一项 = post
    if _resume_ckpt is not None:
        _norm_position = (_resume_ckpt.get("model_config") or {}).get("norm_position", "post")
    else:
        _norm_position = args.norm_position
    # token 混合层: 续训按检查点; 旧检查点没有这一项 = attention
    if _resume_ckpt is not None:
        _token_mixer = (_resume_ckpt.get("model_config") or {}).get("token_mixer", "attention")
    else:
        _token_mixer = args.token_mixer
    # RoPE: 续训按检查点; 旧检查点没有这一项 = 不用
    if _resume_ckpt is not None:
        _use_rope = bool((_resume_ckpt.get("model_config") or {}).get("use_rope", False))
    else:
        _use_rope = bool(args.rope)
    model = create_model(
        arch=args.model_arch,
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_seq_len=args.max_seq_len,
        decoder_only_weights=_decoder_only_weights,
        norm_position=_norm_position,
        token_mixer=_token_mixer,
        use_rope=_use_rope,
    )
    if rank == 0 and args.model_arch == "apt":
        logger.info("APT 结构: " + ("只建 decoder-only 用到的权重" if _decoder_only_weights
                                    else "旧结构 (含不参与前向的 encoder 层和 cross-attn)")
                    + f", 层内归一化 {_norm_position}-norm"
                    + (f", token 混合 {_token_mixer}" if _token_mixer != "attention" else "")
                    + (", RoPE" if _use_rope else ""))

    # --- 协变结构: 检查点里记录了协变改造后的结构时先照着改, 否则权重形状对不上 ---
    _cov_spec = (_resume_ckpt.get("model_config") or {}).get("covariance_structure") if _resume_ckpt else None
    _cov_links_new = False   # 本次新加的层间连接参数, 检查点里的 optimizer state 对不上
    if _cov_spec or args.covariance:
        if args.model_arch != "apt":
            raise ValueError("协变目前只支持 --model-arch apt")
        if args.use_virtual_blackwell or args.use_lecac:
            raise ValueError("协变不能与 --use-virtual-blackwell / --use-lecac 同时使用 (它们会替换 nn.Linear)")
        from apt.model.layers.covariance import apply_structure, enable_links
        if _cov_spec:
            apply_structure(model, _cov_spec)
            if rank == 0:
                logger.info(f"[协变] 已按检查点恢复结构: {_cov_spec}")
                if _cov_spec.get("pending"):
                    logger.warning(f"[协变] 检查点保存时改动 {_cov_spec['pending']} 还在观察期, 没有复评; "
                                   f"旧模块不在检查点里, 续训沿用改动后的结构")
        if args.covariance:
            _cov_links_new = not (_cov_spec and _cov_spec.get("links") is not None)
            if world_size > 1:
                raise ValueError("协变会在训练中改变模型结构, 目前只支持单卡 (--no-distributed)")
            enable_links(model)

    total_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        logger.info(f"模型参数量: {total_params:,}")

    # 梯度检查点
    if dist_config.use_gradient_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        elif rank == 0:
            logger.warning("模型不支持 gradient_checkpointing_enable()")

    # ================================================================
    # 可选: 虚拟 GPU 加速组件初始化 (在分布式包装之前)
    # ================================================================
    vram_cfg = None
    vb_adapter = None
    va100_tier = None
    va100_signal = None

    # --- Virtual Blackwell: 替换 nn.Linear 为脉冲式量化感知版本 ---
    # 必须在 DDP/FSDP wrap 之前, 因为它修改模型结构
    if args.use_virtual_blackwell:
        if not _VIRTUAL_BLACKWELL_AVAILABLE:
            if rank == 0:
                logger.warning(
                    "已指定 --use-virtual-blackwell 但 vb_integration 不可用, "
                    "请确认 apt.vgpu.runtime.vb_integration 可导入。跳过。"
                )
        else:
            vb_config = VBConfigV64(
                pulse_interval=args.vb_pulse_interval,
                use_fake_int8=args.vb_use_fake_int8,
                gate_projected_mode=args.vb_gate_projected_mode,
            )
            model, vb_adapter = apply_virtual_blackwell_v64(model, vb_config)
            if rank == 0:
                replaced = getattr(model, "_vb_replaced_linears", "?")
                logger.info(
                    f"[Virtual Blackwell] 已替换 {replaced} 个 nn.Linear, "
                    f"pulse_interval={args.vb_pulse_interval}, "
                    f"fake_int8={args.vb_use_fake_int8}"
                )

    # --- LECAC: 激活值量化存储 + 梯度补偿 ---
    # 必须在 DDP/FSDP wrap 之前, 因为它修改模型结构 (替换 nn.Linear)
    if args.use_lecac:
        if not _LECAC_AVAILABLE:
            if rank == 0:
                logger.warning(
                    "已指定 --use-lecac 但 lecac 不可用, "
                    "请确认 apt.vgpu.runtime.lecac 可导入。跳过。"
                )
        else:
            import math as _math
            # 计算初始alpha：如果启用warmup，使用warmup起始值；否则使用基础值
            base_lecac_alpha = args.lecac_alpha if args.lecac_alpha is not None else 4.0 / _math.e
            if args.lecac_alpha_warmup:
                # 使用warmup初始alpha创建层（multiplier * base_alpha）
                initial_lecac_alpha = base_lecac_alpha * args.lecac_warmup_multiplier
            else:
                initial_lecac_alpha = base_lecac_alpha

            skip_names = tuple(args.lecac_skip_names) if args.lecac_skip_names else ()
            replace_linear_with_lecac(
                model,
                bits=args.lecac_bits,
                alpha=initial_lecac_alpha,
                orthogonal=args.lecac_orthogonal,
                skip_names=skip_names,
            )
            if rank == 0:
                lecac_count = sum(
                    1 for m in model.modules()
                    if type(m).__name__ == "LECACLinear"
                )
                alpha_info = f"alpha={initial_lecac_alpha:.4f}"
                if args.lecac_alpha_warmup:
                    alpha_info += f" (warmup: {initial_lecac_alpha:.4f} → {base_lecac_alpha:.4f})"
                logger.info(
                    f"[LECAC] 已替换 {lecac_count} 个 nn.Linear, "
                    f"bits={args.lecac_bits}, {alpha_info}, "
                    f"orthogonal={args.lecac_orthogonal}"
                )

                # 🔑 重要提示：推荐启用Alpha Warmup避免NaN
                if not args.lecac_alpha_warmup and _LECAC_WARMUP_AVAILABLE:
                    logger.warning(
                        "⚠️  [LECAC] 检测到未启用 Alpha Warmup！\n"
                        "   低学习率warmup期间可能出现Loss=NaN。\n"
                        "   推荐添加参数：--lecac-alpha-warmup\n"
                        "   详见文档: docs/QUICKSTART_WARMUP.md"
                    )

    # --- 加载 checkpoint 权重 (VB/LECAC 包裹完成后，key 格式已对齐) ---
    _resume_train_state = None   # 断点续训：步数 / 学习率调度 / optimizer，交给 trainer.train() 恢复
    if _resume_ckpt is not None:
        # checkpoint 由 torch.compile / DDP 包装后的模型保存时，键带 "_orig_mod." / "module." 前缀；
        # 这里加载的是未包装的模型（compile 在后面），不去前缀则 strict=False 下一个权重都加载不进去
        _sd = {}
        for _k, _v in _resume_ckpt["model_state_dict"].items():
            _k2 = _k
            while _k2.startswith(("_orig_mod.", "module.")):
                _k2 = _k2.split(".", 1)[1]
            _sd[_k2] = _v
        missing, unexpected = model.load_state_dict(_sd, strict=False)
        _n_model = len(model.state_dict())
        _n_loaded = _n_model - len(missing)
        if _n_loaded == 0:
            raise RuntimeError(
                f"--resume 没有加载到任何参数: {args.resume}\n"
                f"  模型键示例: {list(model.state_dict())[:3]}\n"
                f"  检查点键示例: {list(_sd)[:3]}\n"
                f"  检查点与模型结构不匹配（架构 / d_model / 层数 / VB/LECaC 包装是否一致？）"
            )
        del _sd
        if rank == 0:
            logger.info(f"--resume 键匹配: {_n_loaded}/{_n_model} 个模型参数已从检查点加载")
            if missing:
                logger.warning(f"检查点缺少 {len(missing)} 个参数 (模型新增层): {missing[:5]}...")
            if unexpected:
                logger.warning(f"检查点多出 {len(unexpected)} 个参数 (模型已删层): {unexpected[:5]}...")
            logger.info(f"模型权重已恢复: {args.resume} (step={_resume_ckpt.get('global_step', '?')})")
        if args.resume_weights_only:
            if rank == 0:
                logger.info("--resume-weights-only: 优化器 / 学习率调度 / 步数从头开始")
        else:
            _resume_train_state = {
                "path": args.resume,
                "global_step": int(_resume_ckpt.get("global_step", 0) or 0),
                "scheduler_state_dict": _resume_ckpt.get("scheduler_state_dict"),
                "optimizer_state_dict": _resume_ckpt.get("optimizer_state_dict"),
            }
            if _cov_links_new and _resume_train_state["optimizer_state_dict"] is not None:
                _resume_train_state["optimizer_state_dict"] = None
                if rank == 0:
                    logger.warning("[协变] 本次新增了层间连接参数, 检查点的 optimizer state 与参数列表对不上, "
                                   "AdamW 动量从零开始 (步数 / 学习率调度照常恢复)")
        _resume_ckpt = None  # 释放内存

    # --- Virtual VRAM: 激活值 offload 配置 (不修改模型, 训练时用 context) ---
    if args.use_virtual_vram:
        if not _VIRTUAL_VRAM_AVAILABLE:
            if rank == 0:
                logger.warning(
                    "已指定 --use-virtual-vram 但 virtual_vram 不可用, "
                    "请确认 apt.vgpu.runtime.virtual_vram 可导入。跳过。"
                )
        else:
            vram_cfg = VirtualVRAMConfig(
                enabled=True,
                min_tensor_bytes=args.vram_min_tensor_bytes,
                min_storage_bytes=0,  # v1.1 已废弃，保留向后兼容
                verbose=args.vram_verbose,
                max_tensor_bytes=args.vram_max_tensor_bytes,
                enable_block_offload=args.vram_enable_block_offload,
                block_size=args.vram_block_size,
                enable_prefetch=args.vram_enable_prefetch,
                prefetch_cache_size=args.vram_prefetch_cache_size,
                enable_quantization=args.vram_enable_quantization,
                quantization_bits=args.vram_quantization_bits,
                enable_paged_memory=args.vram_enable_paged_memory,
                page_size=args.vram_page_size,
                max_pages=args.vram_max_pages,
                enable_arc_memory=args.vram_enable_arc_memory,
                enable_weak_refs=args.vram_enable_weak_refs,
                enable_nested_v16=args.vram_enable_nested_v16,
                nested_block_size=args.vram_nested_block_size,
                nested_quantization_bits=args.vram_nested_quantization_bits,
            )
            if rank == 0:
                min_mb = args.vram_min_tensor_bytes / (1 << 20)
                logger.info(
                    f"[Virtual VRAM] 已配置: min_tensor={min_mb:.0f}MB, "
                    f"verbose={args.vram_verbose}, "
                    f"max_tensor={args.vram_max_tensor_bytes/(1<<20):.0f}MB, "
                    f"block_offload={args.vram_enable_block_offload}, "
                    f"prefetch={args.vram_enable_prefetch}, "
                    f"quantization={args.vram_enable_quantization}, "
                    f"paged_memory={args.vram_enable_paged_memory}, "
                    f"page_size={args.vram_page_size/(1<<20):.0f}MB, "
                    f"max_pages={args.vram_max_pages}, "
                    f"arc_memory={args.vram_enable_arc_memory}, "
                    f"weak_refs={args.vram_enable_weak_refs}, "
                    f"nested_v16={args.vram_enable_nested_v16}, "
                    f"nested_block_size={args.vram_nested_block_size}, "
                    f"nested_quant_bits={args.vram_nested_quantization_bits}"
                )

    # --- Virtual A100: 三层虚拟显存 + 信号采集 ---
    if args.use_virtual_a100:
        if not _VIRTUAL_A100_AVAILABLE:
            if rank == 0:
                logger.warning(
                    "已指定 --use-virtual-a100 但 virtual_a100 不可用, "
                    "请确认 va100/virtual_a100.py 可导入。跳过。"
                )
        else:
            hot_bytes = int(args.va100_vram_budget_gb * 1e9 * 0.6)
            warm_bytes = int(args.va100_cpu_budget_gb * 1e9 * 0.3)
            cold_bytes = int(100e9)
            va100_tier = VirtualVRAMBackend(hot_bytes, warm_bytes, cold_bytes)
            va100_signal = VA100SignalCollector()
            if rank == 0:
                logger.info(
                    f"[Virtual A100] 三层显存: "
                    f"hot={args.va100_vram_budget_gb*0.6:.1f}GB, "
                    f"warm={args.va100_cpu_budget_gb*0.3:.1f}GB, "
                    f"prefetch_window={args.va100_prefetch_window}"
                )

    # torch.compile (在 distributed wrap 之前，VB/LECAC 替换之后)
    # oscillator 使用 complex64，Inductor 不支持，跳过编译
    _compile_skip_archs = {"oscillator"}
    if (getattr(args, "torch_compile", False)
            and torch.cuda.is_available()
            and args.model_arch not in _compile_skip_archs):
        try:
            model = torch.compile(model)
            if rank == 0:
                logger.info("[torch.compile] 模型已编译")
        except Exception as _tc_err:
            if rank == 0:
                logger.warning(f"[torch.compile] 编译失败，跳过: {_tc_err}")
    elif getattr(args, "torch_compile", False) and args.model_arch in _compile_skip_archs:
        if rank == 0:
            logger.info(f"[torch.compile] 跳过 arch={args.model_arch}（含 complex64，Inductor 不支持）")

    # 分布式包装 (在 VB 替换之后)
    model = wrap_model_distributed(model, device, dist_config, rank, world_size)

    # --- 数据集 ---
    weights = {
        "c4_en": args.weight_c4,
        "chinese_c4": args.weight_mc4,
        "fineweb": args.weight_fineweb,
        "hlbd": args.weight_hlbd,
        "text": args.weight_text if args.text_path else 0.0,
        "bookcorpus": args.weight_bookcorpus,
        "cosmopedia": args.weight_cosmopedia,
        "prolong": args.weight_prolong,
        "wiki": args.weight_wiki,
        "arxiv": args.weight_arxiv,
        "finemath": args.weight_finemath if args.use_finemath else 0.0,
        "code": args.weight_code,
        "smollm": args.weight_smollm if args.use_smollm else 0.0,
        "baike": args.weight_baike if args.use_zh_knowledge else 0.0,
        "zh_cosmopedia": args.weight_zh_cosmopedia if args.use_zh_knowledge else 0.0,
    }

    if args.sft_data:
        # SFT 模式: 对话数据, 只对助手回答算 loss; 不使用预训练数据源
        if not args.resume:
            logger.warning("SFT 模式未指定 --resume: 将从随机初始化开始微调, 通常应从预训练检查点续训")
        train_dataset = SFTPackedDataset(
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            sft_spec=args.sft_data,
            user_tag=args.sft_user_tag,
            assistant_tag=args.sft_assistant_tag,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
        )
        if args.text_path:
            # SFT + 本地纯文本混合: 原文继续预训练, 对话数据做回放保住对话能力
            text_dataset = InterleavedStreamDataset(
                tokenizer=tokenizer,
                max_seq_len=args.max_seq_len,
                weights={"text": 1.0},
                text_path=args.text_path,
                text_doc_chars=args.text_doc_chars,
                use_c4=False, use_mc4_zh=False, use_fineweb=False,
                seed=args.seed,
                rank=rank,
                world_size=world_size,
            )
            train_dataset = SFTTextMixDataset(
                train_dataset, text_dataset, text_ratio=args.weight_text,
                seed=args.seed, rank=rank, world_size=world_size,
            )
            logger.info(f"SFT + 本地纯文本混合: 纯文本块占 {args.weight_text:.0%}, 其余为 SFT 对话")
    else:
        train_dataset = InterleavedStreamDataset(
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            weights=weights,
            hlbd_path=args.hlbd_path,
            text_path=args.text_path,
            text_doc_chars=args.text_doc_chars,
            datasets_dir=args.datasets_dir,
            use_c4=not args.no_c4,
            use_mc4_zh=not args.no_mc4,
            use_fineweb=not args.no_fineweb,
            use_bookcorpus=args.use_bookcorpus,
            use_cosmopedia=args.use_cosmopedia,
            cosmopedia_subset=args.cosmopedia_subset,
            use_prolong=args.use_prolong,
            prolong_path=args.prolong_path,
            prolong_subsets=args.prolong_subsets,
            use_wiki=args.use_wiki,
            use_arxiv=args.use_arxiv,
            use_finemath=args.use_finemath,
            finemath_config=args.finemath_config,
            use_code=args.use_code,
            code_languages=args.code_languages,
            use_smollm=args.use_smollm,
            smollm_subsets=args.smollm_subsets,
            use_zh_knowledge=args.use_zh_knowledge,
            baike_reverse_prob=args.baike_reverse_prob,
            baike_reverse_sentences=args.baike_reverse_sentences,
            wiki_mode=args.wiki_mode,
            wiki_langs=args.wiki_langs,
            arxiv_mode=args.arxiv_mode,
            code_mode=args.code_mode,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
            allow_missing_sources=args.allow_missing_sources,
        )

    # DataLoader 并行度: Blackwell 自动覆盖; 其余场景遵从 CLI 参数 (默认 0)
    # num_workers>=1 会 fork 子进程并写 /dev/shm; 登录节点 /dev/shm 常被占满
    _dl_num_workers = 4 if _hw["profile"] == "blackwell" else args.dataloader_num_workers
    _dl_prefetch = 4 if _hw["profile"] == "blackwell" else (2 if _dl_num_workers > 0 else None)

    _cov_config = None
    if args.covariance:
        from apt.model.layers.covariance import CovarianceConfig
        _cov_config = CovarianceConfig(
            interval=args.cov_interval, warmup_steps=args.cov_warmup,
            probe_batches=args.cov_probe_batches, probe_micro_batch=args.cov_probe_micro_batch,
            review_steps=args.cov_review_steps,
            max_experts=args.cov_max_experts, max_total_experts=args.cov_max_total_experts,
            cost_coef=args.cov_cost_coef, upcycle=not args.cov_no_upcycle, seed=args.seed,
            vanish_alarm=args.cov_vanish_alarm, vanish_stop=not args.cov_vanish_warn_only,
        )
        # 结构改动会让 torch.compile 重新编译; 放宽缓存上限, 避免改动几次后退回 eager
        try:
            import torch._dynamo as _dynamo   # 不能写 import torch._dynamo: 会让 main() 里的 torch 变成局部变量
            _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
        except Exception:
            pass

    # --- 训练 ---
    trainer = QuickCookTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        output_dir=args.output_dir,
        dist_config=dist_config,
        rank=rank,
        world_size=world_size,
        device=device,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        gradient_clip=args.gradient_clip,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        max_steps=args.max_steps,
        epochs=args.epochs,
        dataloader_num_workers=_dl_num_workers,
        dataloader_prefetch_factor=_dl_prefetch,
        compress_checkpoints=args.compress_checkpoints,
        save_optimizer_state=args.save_optimizer_state,
        disable_anomaly_detection=args.disable_anomaly_detection,
        # 可选: 虚拟 GPU 加速
        virtual_vram_config=vram_cfg,
        vb_adapter=vb_adapter,
        va100_tier_manager=va100_tier,
        va100_signal_collector=va100_signal,
        # 模型配置 (保存到 checkpoint)
        model_config={
            "arch": args.model_arch,
            "vocab_size": tokenizer.vocab_size,
            "d_model": args.d_model,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "max_seq_len": args.max_seq_len,
            **({"decoder_only_weights": True} if _decoder_only_weights else {}),
            **({"norm_position": _norm_position} if _norm_position != "post" else {}),
            **({"token_mixer": _token_mixer} if _token_mixer != "attention" else {}),
            **({"use_rope": True} if _use_rope else {}),
            **({"covariance_structure": _cov_spec} if _cov_spec else {}),
        },
        covariance_config=_cov_config,
        # LECaC Alpha Warmup (v2.0)
        lecac_alpha_warmup=args.lecac_alpha_warmup,
        lecac_warmup_steps=args.lecac_warmup_steps,
        lecac_warmup_multiplier=args.lecac_warmup_multiplier,
        lecac_warmup_schedule=args.lecac_warmup_schedule,
        profile_slices=args.profile_slices,
        profile_warmup_steps=args.profile_warmup_steps,
        profile_active_steps=args.profile_active_steps,
        profile_output_name=args.profile_output_name,
        # # TENSOREARCH_FORECAST_LOG_v3 forecast-trace toggle plumbing
        tensorearch_trace=args.tensorearch_trace,
        tensorearch_val_batches=args.tensorearch_val_batches,
        tensorearch_val_interval=args.tensorearch_val_interval,
    )

    trainer._resume_state = _resume_train_state

    try:
        trainer.train()
    except KeyboardInterrupt:
        if rank == 0:
            logger.warning("训练被用户中断")
    finally:
        if not args.no_distributed:
            cleanup_distributed()


if __name__ == "__main__":
    main()
