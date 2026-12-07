#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
APT 模型微调: 封装 pretrain_quickcook (QuickCook) 的续训流程。

微调 = 从已有检查点加载权重 (--resume --resume-weights-only), 用新的数据接着训练。
训练循环、分词、打包、学习率调度、检查点保存全部由 quickcook 完成, 这里只负责:
  1. 从检查点读出模型结构 (model_config), 找到配套的分词器;
  2. 按数据类型拼出 quickcook 参数:
       - SFT 对话 (.json / .jsonl, 支持 prompt/response、ShareGPT、OpenAI messages 等格式)
         → --sft-data, 只对助手回答计算 loss;
       - 本地纯文本 (.txt / .md 等文件或目录) → --text-path, 继续预训练;
       - 两者都给 → 混合, 纯文本块占 text_ratio (常用于 "学新书 + 对话回放防遗忘");
  3. 把 epochs 换算成步数 (quickcook 的数据流是无限循环的, 必须给 --max-steps);
  4. 用子进程运行 quickcook, 返回最终检查点路径。

用法:
    from apt.trainops.engine.finetuner import fine_tune_model
    ckpt = fine_tune_model("apt_b430.pt", "book.md", max_steps=3000, learning_rate=5e-5, save_path="ft_book")
    ckpt = fine_tune_model("apt_b430.pt", "book.md,sft/self_cog.json*100", epochs=3, text_ratio=0.5)

命令行:
    python -m apt.apps.cli fine-tune --model-path apt_b430.pt --data-path book.md --max-steps 3000 \\
        --learning-rate 5e-5 --save-path ft_book
"""

import glob
import math
import os
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

# 返回给调用方的检查点后缀 (quickcook 可能保存为 .pt 或 .pt.gz)
_CKPT_GLOBS = ("checkpoint_step_*.pt", "checkpoint_step_*.pt.gz")
SFT_EXTS = (".json", ".jsonl")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _log(logger, msg: str):
    """终端始终打印 (CLI 的 logger 可能只写文件); 给了 logger 时同时写日志"""
    print(msg, flush=True)
    if logger is not None:
        logger.info(msg)


def read_model_config(checkpoint_path: str) -> Dict:
    """读取 quickcook 检查点里的 model_config (arch / d_model / num_heads / num_layers / max_seq_len / vocab_size)"""
    import torch
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")
    try:
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:  # .pt.gz 等不能 mmap 的格式
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mc = ck.get("model_config") if isinstance(ck, dict) else None
    need = ("arch", "d_model", "num_heads", "num_layers", "max_seq_len")
    if not mc or any(k not in mc for k in need):
        raise ValueError(
            f"检查点缺少 model_config ({', '.join(need)}), 不是 quickcook 新版检查点: {checkpoint_path}\n"
            "请用 pretrain_quickcook.py --resume 重新保存一次")
    return dict(mc)


def find_tokenizer(checkpoint_path: str, tokenizer_path: Optional[str] = None) -> str:
    """显式给出就用它; 否则在检查点同目录找 tokenizer.json, 再找唯一的 tokenizer*.json"""
    if tokenizer_path:
        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError(f"分词器不存在: {tokenizer_path}")
        return tokenizer_path
    d = os.path.dirname(os.path.abspath(checkpoint_path))
    exact = os.path.join(d, "tokenizer.json")
    if os.path.isfile(exact):
        return exact
    cands = sorted(glob.glob(os.path.join(d, "tokenizer*.json")))
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(
        f"在检查点目录 {d} 里找不到唯一的分词器 (tokenizer.json / tokenizer*.json, 找到 {len(cands)} 个), "
        "请用 tokenizer_path / --tokenizer-path 指定")


def split_data_spec(spec: str) -> Tuple[Optional[str], Optional[str]]:
    """
    把逗号分隔的数据规格按类型分成 (SFT 对话, 纯文本)。
    .json / .jsonl 视为 SFT 对话, 其余 (文本文件、目录、通配符) 视为纯文本; 每项可带 "*N" 上采样后缀。
    """
    sft, text = [], []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        path = part.rsplit("*", 1)[0] if "*" in part and part.rsplit("*", 1)[1].isdigit() else part
        (sft if path.lower().endswith(SFT_EXTS) else text).append(part)
    return (",".join(sft) or None), (",".join(text) or None)


def abs_data_spec(spec: Optional[str]) -> Optional[str]:
    """数据规格里的每一项转成绝对路径 (quickcook 子进程的工作目录是仓库根目录), 保留 "*N" 后缀"""
    if not spec:
        return spec
    out = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        path, suffix = part, ""
        if "*" in part and part.rsplit("*", 1)[1].isdigit():
            path, n = part.rsplit("*", 1)
            suffix = "*" + n
        out.append(os.path.abspath(path) + suffix)
    return ",".join(out)


def count_epoch_chunks(tokenizer_path: str, max_seq_len: int, sft_data: Optional[str],
                       text_path: Optional[str], text_doc_chars: int = 6000) -> Tuple[int, int]:
    """
    分别估算一遍 SFT 数据、一遍纯文本数据会产生多少个训练块 (长度 ≤ max_seq_len)。
    用与 quickcook 相同的分词器和数据读取函数实际编码一遍, 按 token 总数 / max_seq_len 计 (打包空隙忽略不计)。
    """
    from apt.trainops.scripts.pretrain_quickcook import (
        AdaptiveBPETokenizer, SFTPackedDataset, iter_text_documents, resolve_text_files,
    )
    tok = AdaptiveBPETokenizer.load(tokenizer_path)
    sft_chunks = text_chunks = 0
    if sft_data:
        ds = SFTPackedDataset(tok, max_seq_len=max_seq_len, sft_spec=sft_data)
        sft_chunks = math.ceil(sum(len(t) for t, _ in ds.examples) / (max_seq_len + 1))
    if text_path:
        for doc in iter_text_documents(resolve_text_files(text_path), text_doc_chars):
            ids = tok.encode(doc)
            n = len(ids) if hasattr(ids, "__len__") else int(ids.numel())
            text_chunks += math.ceil((n + 1) / (max_seq_len + 1))
    return sft_chunks, text_chunks


def steps_for_epochs(epochs: float, batch_size: int, sft_chunks: int, text_chunks: int,
                     text_ratio: float) -> int:
    """
    epochs → 训练步数。
    只有一种数据: 遍历它 epochs 遍。两种混合: epochs 指纯文本 (新内容) 的遍数,
    步数 = 纯文本块数 × epochs / text_ratio / batch_size, 其余为 SFT 回放。
    """
    if epochs <= 0:
        raise ValueError(f"epochs 必须 > 0: {epochs}")
    if sft_chunks and text_chunks:
        samples = text_chunks * epochs / text_ratio
    else:
        samples = (sft_chunks or text_chunks) * epochs
    if samples <= 0:
        raise ValueError("训练数据编码后为空")
    return max(1, math.ceil(samples / batch_size))


def build_quickcook_args(
    checkpoint_path: str, tokenizer_path: str, model_config: Dict, output_dir: str,
    max_steps: int, sft_data: Optional[str] = None, text_path: Optional[str] = None,
    text_ratio: float = 0.5, batch_size: int = 8, learning_rate: float = 5e-5,
    save_steps: Optional[int] = None, log_interval: int = 50,
    extra_args: Sequence[str] = (),
) -> List[str]:
    """拼出 pretrain_quickcook 的命令行参数 (不含 python -m ...)"""
    if not (sft_data or text_path):
        raise ValueError("没有训练数据: 需要 SFT 对话 (.json/.jsonl) 或纯文本 (.txt/.md/目录)")
    if max_steps < 1:
        raise ValueError(f"max_steps 必须 ≥1: {max_steps}")
    args = [
        "--model-arch", str(model_config["arch"]),
        "--d-model", str(model_config["d_model"]),
        "--num-heads", str(model_config["num_heads"]),
        "--num-layers", str(model_config["num_layers"]),
        "--max-seq-len", str(model_config["max_seq_len"]),
        "--tokenizer-path", tokenizer_path,
        "--resume", checkpoint_path, "--resume-weights-only",
        "--max-steps", str(max_steps),
        "--batch-size", str(batch_size),
        "--lr", str(learning_rate),
        "--log-interval", str(log_interval),
        "--save-interval", str(save_steps or max_steps),
        "--output-dir", output_dir,
    ]
    if sft_data:
        args += ["--sft-data", sft_data]
        if text_path:
            if not 0.0 < text_ratio < 1.0:
                raise ValueError(f"SFT 与纯文本混合时 text_ratio 必须在 (0, 1) 之间: {text_ratio}")
            args += ["--text-path", text_path, "--weight-text", str(text_ratio)]
    else:
        # 只用纯文本: 关掉默认的网络数据源, 本地文本是唯一来源
        args += ["--text-path", text_path, "--weight-text", "1.0", "--no-c4", "--no-mc4", "--no-fineweb"]
    if "--no-distributed" not in extra_args and not os.environ.get("WORLD_SIZE"):
        args.append("--no-distributed")
    return args + list(extra_args)


def latest_checkpoint(output_dir: str) -> str:
    files = [f for g in _CKPT_GLOBS for f in glob.glob(os.path.join(output_dir, g))]
    if not files:
        raise FileNotFoundError(f"quickcook 运行结束但输出目录里没有检查点: {output_dir}")

    def _step(p):
        s = os.path.basename(p).replace("checkpoint_step_", "").split(".")[0]
        return int(s) if s.isdigit() else -1
    return max(files, key=_step)


class FineTuner:
    """APT 模型微调器: 从 quickcook 检查点出发, 用 quickcook 续训"""

    def __init__(self, model_path: str, tokenizer_path: Optional[str] = None,
                 logger: Optional[object] = None):
        self.model_path = os.path.abspath(model_path)
        self.logger = logger
        self.model_config = read_model_config(self.model_path)
        self.tokenizer_path = os.path.abspath(find_tokenizer(self.model_path, tokenizer_path))
        _log(logger, f"微调起点: {model_path}  ({self.model_config['arch']}, d_model={self.model_config['d_model']}, "
                     f"{self.model_config['num_layers']} 层, seq {self.model_config['max_seq_len']})")
        _log(logger, f"分词器: {self.tokenizer_path}")

    def plan(self, train_data_path: Optional[str] = None, sft_data: Optional[str] = None,
             text_path: Optional[str] = None, epochs: Optional[float] = None,
             max_steps: Optional[int] = None, batch_size: int = 8, text_ratio: float = 0.5,
             ) -> Tuple[Optional[str], Optional[str], int]:
        """确定 (SFT 数据, 纯文本数据, 步数); 不训练"""
        if train_data_path:
            s, t = split_data_spec(train_data_path)
            sft_data = ",".join(x for x in (sft_data, s) if x) or None
            text_path = ",".join(x for x in (text_path, t) if x) or None
        if not (sft_data or text_path):
            raise ValueError("没有训练数据: 给 train_data_path, 或 sft_data / text_path")
        sft_data, text_path = abs_data_spec(sft_data), abs_data_spec(text_path)
        if max_steps is None:
            if epochs is None:
                raise ValueError("需要 max_steps 或 epochs")
            _log(self.logger, "按 epochs 换算步数: 编码训练数据统计 token 数 ...")
            sft_c, text_c = count_epoch_chunks(self.tokenizer_path, int(self.model_config["max_seq_len"]),
                                               sft_data, text_path)
            max_steps = steps_for_epochs(epochs, batch_size, sft_c, text_c, text_ratio)
            desc = []
            if sft_c:
                desc.append(f"SFT {sft_c} 块")
            if text_c:
                desc.append(f"纯文本 {text_c} 块")
            _log(self.logger, f"一遍数据: {' + '.join(desc)}; {epochs} 遍"
                              f"{' (按纯文本计)' if sft_c and text_c else ''} → {max_steps} 步 (batch {batch_size})")
        return sft_data, text_path, int(max_steps)

    def fine_tune(
        self,
        train_data_path: Optional[str] = None,
        sft_data: Optional[str] = None,
        text_path: Optional[str] = None,
        epochs: Optional[float] = None,
        max_steps: Optional[int] = None,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        text_ratio: float = 0.5,
        save_path: str = "apt_model_finetuned",
        save_steps: Optional[int] = None,
        log_interval: int = 50,
        extra_args: Sequence[str] = (),
        dry_run: bool = False,
    ) -> str:
        """
        运行微调, 返回最终检查点路径 (dry_run=True 时只返回将要执行的命令, 不训练)。

        参数:
            train_data_path: 逗号分隔的数据; .json/.jsonl 当 SFT 对话, 其余当纯文本; 可带 "*N"
            sft_data / text_path: 也可以分别显式给出 (与 train_data_path 合并)
            epochs / max_steps: 二选一, max_steps 优先
            text_ratio: SFT 与纯文本混合时纯文本块所占比例
            save_path: quickcook 输出目录
            extra_args: 原样追加给 quickcook 的其他参数 (如 ["--dataloader-num-workers", "2"])
        """
        sft_data, text_path, steps = self.plan(train_data_path, sft_data, text_path, epochs,
                                               max_steps, batch_size, text_ratio)
        save_path = os.path.abspath(save_path)
        qc_args = build_quickcook_args(
            self.model_path, self.tokenizer_path, self.model_config, save_path, steps,
            sft_data=sft_data, text_path=text_path, text_ratio=text_ratio, batch_size=batch_size,
            learning_rate=learning_rate, save_steps=save_steps, log_interval=log_interval,
            extra_args=extra_args,
        )
        cmd = [sys.executable, "-m", "apt.trainops.scripts.pretrain_quickcook"] + qc_args
        if dry_run:
            return " ".join(cmd)
        _log(self.logger, "运行 quickcook: " + " ".join(cmd))
        env = dict(os.environ)
        env["PYTHONPATH"] = _REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        ret = subprocess.run(cmd, cwd=_REPO_ROOT, env=env).returncode
        if ret != 0:
            raise RuntimeError(f"quickcook 微调失败 (退出码 {ret}), 见上方日志")
        ckpt = latest_checkpoint(save_path)
        _log(self.logger, f"微调完成, 检查点: {ckpt}")
        return ckpt


def fine_tune_model(
    pretrained_model_path: str,
    train_data_path: Optional[str] = None,
    epochs: Optional[float] = None,
    max_steps: Optional[int] = None,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    save_path: str = "apt_model_finetuned",
    tokenizer_path: Optional[str] = None,
    logger: Optional[object] = None,
    **kwargs,
) -> str:
    """
    微调 APT 模型的便捷函数, 返回最终检查点路径。
    其余关键字参数 (sft_data / text_path / text_ratio / save_steps / log_interval / extra_args / dry_run)
    传给 FineTuner.fine_tune。
    """
    ft = FineTuner(pretrained_model_path, tokenizer_path=tokenizer_path, logger=logger)
    return ft.fine_tune(train_data_path=train_data_path, epochs=epochs, max_steps=max_steps,
                        batch_size=batch_size, learning_rate=learning_rate, save_path=save_path, **kwargs)


# ===== Backward compatibility alias =====
Finetuner = FineTuner
