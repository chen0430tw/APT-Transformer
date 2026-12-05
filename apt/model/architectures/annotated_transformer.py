# -*- coding: utf-8 -*-
"""
annotated_transformer.py — 对照组: Harvard "The Annotated Transformer" 的 decoder-only 版本

来源: https://nlp.seas.harvard.edu/2018/04/03/attention.html (Vaswani et al. 2017 的逐行实现)
用途: 作为 APT 的非 APT 对照组, 与 APT 使用相同的 d_model / heads / layers / 分词器 / 数据 / 优化器,
      只有模型结构不同。

与原文代码逐项对应 (原文是 encoder-decoder 翻译模型, 这里只保留 Decoder 一侧做语言模型):
  - LayerNorm:          a_2 * (x - mean) / (std + eps) + b_2, std 为无偏标准差, eps=1e-6 加在 std 上
  - SublayerConnection: x + dropout(sublayer(norm(x)))   (原文代码是 pre-norm, 注释 "the norm is first")
  - DecoderLayer:       self_attn + feed_forward 两个子层 (decoder-only 无 encoder, 去掉 src_attn)
  - Decoder:            N 层之后再接一个 LayerNorm
  - attention():        softmax(QK^T / sqrt(d_k)) 后对注意力概率做 dropout, 再乘 V
  - MultiHeadedAttention: 4 个带 bias 的 Linear(d_model, d_model) (Q/K/V/输出)
  - PositionwiseFeedForward: w_2(dropout(relu(w_1(x)))), d_ff = 4 * d_model (原文 2048 @ 512)
  - Embeddings:         lut(x) * sqrt(d_model)
  - PositionalEncoding: 正弦/余弦, max_len=5000, 相加后 dropout
  - Generator:          Linear(d_model, vocab)  (原文接 log_softmax; 这里返回 logits,
                        训练脚本的 CrossEntropy 内部做 log_softmax, 数学上等价)
  - 初始化:             所有 dim>1 参数 xavier_uniform (原文 make_model)
  - 权重共享:           按原论文 3.4 节 "share the same weight matrix between the two embedding layers
                        and the pre-softmax linear transformation", 输入嵌入与输出投影共享
                        (APT 同样共享, 保持对照公平)

与原文的差别 (只为工程效率, 不改变数学):
  - attention() 用 F.scaled_dot_product_attention(is_causal=True, dropout_p=...) 计算,
    等价于原文 masked_fill(mask==0, -1e9) + softmax + dropout(p_attn) + matmul(V)。
  - 训练超参 (优化器 / 学习率调度 / label smoothing) 不用原文的 Noam + Adam(0.9,0.98) + LS 0.1,
    而是与 APT 完全相同的 quickcook 训练配置, 这样对照组只改变模型结构这一个变量。

接口与 APTModel 的 LM 路径兼容:
    forward(input_ids) -> logits [B, T, V]
    generate_lm(input_ids, max_new_tokens, ...) -> 仅新生成的 token [B, n]
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def clones(module: nn.Module, n: int) -> nn.ModuleList:
    """产生 n 个相同结构的层 (原文 clones)"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class LayerNorm(nn.Module):
    """原文 LayerNorm: 用无偏 std, eps 加在 std 上 (与 nn.LayerNorm 的 var+eps 不同)"""

    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
    """残差 + LayerNorm, 原文代码为 pre-norm: x + dropout(sublayer(norm(x)))"""

    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadedAttention(nn.Module):
    """原文多头注意力: 4 个 Linear (Q/K/V/输出), 注意力概率上做 dropout"""

    def __init__(self, h: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nbatches, t, _ = x.shape
        # 1) 线性投影后拆成 h 个头: [B, h, T, d_k]
        query, key, value = [
            lin(x).view(nbatches, t, self.h, self.d_k).transpose(1, 2)
            for lin in self.linears[:3]
        ]
        # 2) 缩放点积注意力 + 因果掩码 (subsequent_mask) + 概率 dropout
        out = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        # 3) 拼接各头后做输出投影
        out = out.transpose(1, 2).contiguous().view(nbatches, t, self.h * self.d_k)
        return self.linears[-1](out)


class PositionwiseFeedForward(nn.Module):
    """原文 FFN: w_2(dropout(relu(w_1(x))))"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class DecoderLayer(nn.Module):
    """原文 DecoderLayer 去掉 src_attn (decoder-only 没有 encoder memory)"""

    def __init__(self, size: int, self_attn: MultiHeadedAttention,
                 feed_forward: PositionwiseFeedForward, dropout: float):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sublayer[0](x, self.self_attn)
        return self.sublayer[1](x, self.feed_forward)


class Decoder(nn.Module):
    """N 层 DecoderLayer + 最终 LayerNorm"""

    def __init__(self, layer: DecoderLayer, n: int):
        super().__init__()
        self.layers = clones(layer, n)
        self.norm = LayerNorm(layer.size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class Embeddings(nn.Module):
    """lut(x) * sqrt(d_model)"""

    def __init__(self, d_model: int, vocab: int):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """正弦/余弦位置编码, 相加后 dropout"""

    def __init__(self, d_model: int, dropout: float, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)].to(x.dtype)
        return self.dropout(x)


class AnnotatedTransformerLM(nn.Module):
    """Annotated Transformer 的 decoder-only 语言模型 (APT 对照组)"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 5000,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        tie_weights: bool = True,
        pad_token_id: int = 0,
        eos_token_id: int = 3,
        unk_token_id: Optional[int] = 1,
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id

        attn = MultiHeadedAttention(num_heads, d_model, dropout)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.tgt_embed = nn.Sequential(
            Embeddings(d_model, vocab_size),
            PositionalEncoding(d_model, dropout, max_len=max(5000, max_seq_len)),
        )
        self.decoder = Decoder(DecoderLayer(d_model, attn, ff, dropout), num_layers)
        self.generator = nn.Linear(d_model, vocab_size)

        # 原文 make_model: 所有 dim>1 的参数用 Glorot / fan_avg 初始化
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if tie_weights:
            self.generator.weight = self.tgt_embed[0].lut.weight

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, **kwargs):
        logits = self.generator(self.decoder(self.tgt_embed(input_ids)))
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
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
        """自回归生成, 参数语义与 APTModel.generate_lm 相同; 只返回新生成的部分 [B, n]"""
        eos = self.eos_token_id if eos_token_id is None else eos_token_id
        pad = self.pad_token_id if pad_token_id is None else pad_token_id
        was_training = self.training
        self.eval()
        cur = input_ids.clone()
        new = torch.empty((cur.size(0), 0), dtype=torch.long, device=cur.device)
        try:
            for _ in range(max_new_tokens):
                logits = self.forward(cur)[:, -1, :].float()
                if repetition_penalty != 1.0:
                    prev = torch.gather(logits, 1, cur)
                    prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                    logits.scatter_(1, cur, prev)
                logits = logits / max(float(temperature), 1e-5)
                if pad is not None and 0 <= pad < logits.size(-1):
                    logits[:, pad] = -float("inf")
                # 与 APT 一样屏蔽 <unk>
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
