# -*- coding: utf-8 -*-
"""
gpt2_model.py — 对照组: GPT-2 结构的 decoder-only 语言模型

来源: Radford et al. 2019 "Language Models are Unsupervised Multitask Learners" 及 OpenAI gpt-2 官方实现
     (https://github.com/openai/gpt-2/blob/master/src/model.py)。
用途: 作为 APT 的 GPT 式对照组, 与 APT 使用相同的 d_model / heads / layers / 分词器 / 数据 / 优化器,
      只有模型结构不同。

与官方实现逐项对应:
  - 词嵌入 wte + 可学习位置嵌入 wpe (长度 max_seq_len), 相加后 dropout
  - Block: x = x + attn(ln_1(x));  x = x + mlp(ln_2(x))          (pre-norm, GPT-2 相对 GPT-1 的改动)
  - attn:  c_attn = Linear(d, 3d) 出 Q/K/V, 因果缩放点积注意力, 注意力概率 dropout, c_proj = Linear(d, d), 残差 dropout
  - mlp:   c_fc = Linear(d, 4d) → GELU (tanh 近似, 官方 gelu) → c_proj = Linear(4d, d) → dropout
  - 最后一层之后再接 ln_f
  - LayerNorm eps = 1e-5
  - 输出层与 wte 共享权重, 无 bias
  - 初始化: 权重 N(0, 0.02), bias 0; 每个残差分支末端的 c_proj 权重按论文 2.3 节缩放为 0.02 / sqrt(2 · n_layer)

与官方实现的差别 (只为工程效率, 不改变数学):
  - 注意力用 F.scaled_dot_product_attention(is_causal=True, dropout_p=...) 计算。
  - 训练超参不用 GPT-2 原文的, 而是与 APT 完全相同的 quickcook 配置, 对照组只改变模型结构这一个变量。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.h = num_heads
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.attn_dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.c_proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout)
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2LM(nn.Module):
    """GPT-2 结构的 decoder-only 语言模型 (APT 对照组)"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        eos_token_id: int = 3,
        unk_token_id: Optional[int] = 1,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.h = nn.ModuleList([Block(d_model, num_heads, dropout) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * num_layers))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, **kwargs):
        T = input_ids.size(1)
        if T > self.max_seq_len:
            raise ValueError(f"序列长度 {T} 超过位置嵌入长度 {self.max_seq_len}")
        pos = torch.arange(T, device=input_ids.device)
        x = self.drop(self.wte(input_ids) + self.wpe(pos))
        for block in self.h:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            return loss, logits
        return logits

    @torch.no_grad()
    def generate_lm(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """自回归生成, 参数语义与 APTModel.generate_lm 相同; 只返回新生成的部分 [B, n]。
        上下文超过 max_seq_len 时只看最后 max_seq_len 个 token (位置嵌入是定长的)。"""
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        pad = self.pad_token_id if pad_token_id is None else pad_token_id
        was_training = self.training
        self.eval()
        cur = input_ids.clone()
        new = torch.empty((cur.size(0), 0), dtype=torch.long, device=cur.device)
        try:
            for _ in range(max_new_tokens):
                ctx = cur[:, -self.max_seq_len:]
                logits = self.forward(ctx)[:, -1, :].float()
                if repetition_penalty != 1.0:
                    prev = torch.gather(logits, 1, ctx)
                    prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                    logits.scatter_(1, ctx, prev)
                logits = logits / max(float(temperature), 1e-5)
                if pad is not None and 0 <= pad < logits.size(-1):
                    logits[:, pad] = -float("inf")
                if self.unk_token_id is not None and 0 <= self.unk_token_id < logits.size(-1):
                    logits[:, self.unk_token_id] = -float("inf")
                if do_sample:
                    if top_k > 0:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float("inf")
                    if 0 < top_p < 1.0:
                        sl, si = torch.sort(logits, descending=True)
                        cp = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
                        rm = cp > top_p
                        rm[..., 1:] = rm[..., :-1].clone()
                        rm[..., 0] = False
                        logits[torch.zeros_like(rm).scatter(1, si, rm)] = -float("inf")
                    nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                else:
                    nxt = torch.argmax(logits, dim=-1, keepdim=True)
                new = torch.cat([new, nxt], dim=1)
                cur = torch.cat([cur, nxt], dim=1)
                if eos is not None and (nxt == eos).all():
                    break
        finally:
            if was_training:
                self.train()
        return new
