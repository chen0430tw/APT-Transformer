# -*- coding: utf-8 -*-
"""
训练时间估算 (apt estimate)

做法: 用 apt train 实际会用的模型配置建出同一个模型, 在当前设备上真跑几步
前向 + 反向 + 优化器更新, 量出每个 batch 的耗时, 再乘以总 batch 数。
序列长度按训练数据实际分词后的长度算 (训练时按 batch 内最长样本补齐)。

不含: 训练循环本身的同步开销 (小模型上约占一半)、每轮结束的生成测试 / 保存模型 / 评估的时间。
"""
import math
import random
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F


class TrainingTimeEstimator:
    def __init__(self, model_config, dataset_size: int, batch_size: int, epochs: int,
                 logger=None, texts: Optional[List[str]] = None, tokenizer=None,
                 device: Optional[str] = None, accumulation_steps: int = 4,
                 warmup_batches: int = 2, timed_batches: int = 6):
        self.config = model_config
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.logger = logger
        self.texts = texts
        self.tokenizer = tokenizer
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.accumulation_steps = accumulation_steps
        self.warmup_batches = warmup_batches
        self.timed_batches = timed_batches

    # ------------------------------------------------------------------
    def _typical_seq_len(self) -> int:
        """训练时 batch 按最长样本补齐: 打乱后分 batch, 取每个 batch 最长长度的平均"""
        max_len = int(getattr(self.config, 'max_seq_len', 128))
        if not self.texts or self.tokenizer is None:
            return max_len
        lengths = []
        for t in self.texts:
            ids = self.tokenizer.encode(t, max_length=max_len, truncation=True)
            lengths.append(min(len(ids), max_len))
        rng = random.Random(0)
        rng.shuffle(lengths)
        batch_max = [max(lengths[i:i + self.batch_size]) for i in range(0, len(lengths), self.batch_size)]
        return max(2, int(round(sum(batch_max) / len(batch_max))))

    def _build_model(self):
        from apt.model.architectures.apt_model import APTLargeModel
        model = APTLargeModel(self.config).to(self.device)
        model.train()
        return model

    def _batch_step(self, model, ids):
        """和 trainer.train_model 里一个 batch 的计算相同: bf16 autocast 前向 + 交叉熵 + 反向"""
        pad_mask = torch.zeros_like(ids, dtype=torch.bool)
        use_amp = self.device == 'cuda'
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            logits = model(src_tokens=ids, tgt_tokens=ids, src_key_padding_mask=pad_mask, src_mask=None)
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
        (loss / self.accumulation_steps).backward()

    def _sync(self):
        if self.device == 'cuda':
            torch.cuda.synchronize()

    def estimate(self) -> Dict[str, Any]:
        seq_len = self._typical_seq_len()
        batches_per_epoch = math.ceil(self.dataset_size / self.batch_size)
        total_batches = batches_per_epoch * self.epochs
        result: Dict[str, Any] = {
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if self.device == 'cuda' else None,
            "dataset_size": self.dataset_size, "batch_size": self.batch_size, "epochs": self.epochs,
            "seq_len": seq_len, "batches_per_epoch": batches_per_epoch, "total_batches": total_batches,
        }

        model = None
        try:
            model = self._build_model()
            result["params_millions"] = sum(p.numel() for p in model.parameters()) / 1e6
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            vocab = int(self.config.vocab_size)
            ids = torch.randint(0, vocab, (self.batch_size, seq_len), device=self.device)

            for _ in range(self.warmup_batches):
                self._batch_step(model, ids)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self._sync()

            t0 = time.perf_counter()
            for _ in range(self.timed_batches):
                self._batch_step(model, ids)
            self._sync()
            batch_seconds = (time.perf_counter() - t0) / self.timed_batches

            t0 = time.perf_counter()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self._sync()
            step_seconds = time.perf_counter() - t0
        except torch.OutOfMemoryError:
            result["error"] = (f"显存不足: batch_size={self.batch_size}, seq_len={seq_len} 放不下, "
                               f"实际训练也会 OOM, 请减小 --batch-size")
            return result
        finally:
            del model
            if self.device == 'cuda':
                torch.cuda.empty_cache()

        # 每 accumulation_steps 个 batch 做一次优化器更新
        seconds_per_batch = batch_seconds + step_seconds / self.accumulation_steps
        total_seconds = seconds_per_batch * total_batches
        tokens_per_batch = self.batch_size * seq_len
        result.update({
            "seconds_per_batch": seconds_per_batch,
            "epoch_seconds": seconds_per_batch * batches_per_epoch,
            "total_seconds": total_seconds,
            "tokens_per_second": tokens_per_batch / seconds_per_batch,
            # 训练一步约 6 * 参数量 * token 数次浮点运算 (前向 2 + 反向 4)
            "achieved_tflops": 6 * result["params_millions"] * 1e6 * tokens_per_batch / seconds_per_batch / 1e12,
        })
        return result

    @staticmethod
    def format_time(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}秒"
        if seconds < 3600:
            return f"{seconds / 60:.1f}分钟"
        if seconds < 86400:
            return f"{seconds / 3600:.1f}小时"
        return f"{seconds / 86400:.1f}天"

    def print_estimation(self) -> Dict[str, Any]:
        r = self.estimate()
        print("\n" + "=" * 60)
        print("训练时间估算 (在本机实测几个 batch 后推算)")
        print("=" * 60)
        dev = r["gpu_name"] or "CPU"
        print(f"设备:         {dev}")
        if "params_millions" in r:
            print(f"模型参数:     {r['params_millions']:.1f}M")
        print(f"数据:         {r['dataset_size']} 条, batch {r['batch_size']}, 平均序列长度 {r['seq_len']}")
        print(f"每轮 batch 数: {r['batches_per_epoch']}, 共 {r['epochs']} 轮 = {r['total_batches']} 个 batch")
        if "error" in r:
            print(f"❌ {r['error']}")
            return r
        print(f"每个 batch:   {r['seconds_per_batch'] * 1000:.0f} ms ({r['tokens_per_second']:.0f} token/s, "
              f"约 {r['achieved_tflops']:.2f} TFLOPS)")
        print(f"每轮:         {self.format_time(r['epoch_seconds'])}")
        print(f"总计:         {self.format_time(r['total_seconds'])}")
        print("(只算前向/反向/参数更新的计算时间。apt train 每个 batch 还有 NaN 检查、进度条等同步开销,")
        print(" 107M 模型在 RTX 3070 上实测比这里慢约 2 倍; 也不含每轮结束的生成测试和保存模型)")
        print("=" * 60)
        return r
