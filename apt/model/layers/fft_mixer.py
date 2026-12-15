# -*- coding: utf-8 -*-
"""
FFT token 混合层 (config.token_mixer = "fft"): 替换解码器自注意力的因果长卷积

来源: ICLM 论文 (可逆复线性乘法) 的乘法 x ⊠_S y = S⁻¹((Sx)∘(Sy))。
取 S = DFT 时, ⊠_S 就是循环卷积: 原坐标下要 n² 次乘法, 换到频域只要逐点相乘,
加上 FFT/逆 FFT 共 O(n log n)。

因果性: 循环卷积会让位置 t 看到 t 之后的 token (卷积绕回)。先把序列和卷积核都补零到
长度 >= 2T, 循环卷积就等于线性卷积, 取前 T 个输出: y[t] = Σ_{s<=t} k[t-s]·u[s],
只依赖当前及之前的位置。

结构 (每层, 输入 x: (B, T, D)):
    u, g = 线性投影(x)                       # 值分支 / 门控分支
    u    = 因果短卷积(u)  (长度 3, 逐通道)   # 局部 n-gram
    y    = 因果 FFT 长卷积(u, k) + d ⊙ u     # k: 每个通道一条长度 max_len 的可学习卷积核
    out  = 输出投影(y ⊙ silu(g))             # 依赖输入的门控, 弥补卷积本身与内容无关

计算量 (每层, 每个样本, 乘加按 2 FLOPs):
    注意力:   投影 8·T·D²  + 打分与加权 4·T²·D
    FFT 混合: 投影 6·T·D²  + 3 次长度 N=2^ceil(log2 2T) 的实 FFT ≈ 3·2.5·N·log2(N)·D
T 小时投影占大头, 两者相近; T 越大, 注意力的 T² 项越占主导。
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.compiler.disable  # 中间结果是复数, Inductor 不支持; 其余部分 (投影/短卷积/门控) 照常编译
def causal_fft_conv(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    逐通道因果卷积 y[b,t,c] = Σ_{s<=t} k[c,t-s] · u[b,s,c], 用补零 FFT 计算。
    u: (B, T, C); k: (C, L), L >= T。返回 (B, T, C), dtype 同 u。
    """
    T = u.shape[1]
    if k.shape[1] < T:
        raise ValueError(f"序列长度 {T} 超过卷积核长度 {k.shape[1]} (max_seq_len)")
    n = 1 << (2 * T - 1).bit_length()  # >= 2T 的 2 的幂: 补零后循环卷积 = 线性卷积
    uf = torch.fft.rfft(u.float(), n=n, dim=1)              # (B, n/2+1, C)
    kf = torch.fft.rfft(k[:, :T].float().t(), n=n, dim=0)   # (n/2+1, C)
    y = torch.fft.irfft(uf * kf, n=n, dim=1)[:, :T]         # 频域逐点相乘 = 时域卷积
    return y.to(u.dtype)


class FFTTokenMixer(nn.Module):
    """与 AutopoieticAttention 相同的调用方式: forward(query, key, value, attn_mask, key_padding_mask) -> (out, None)。
    只用 query (自混合); attn_mask 不需要, 因果性由卷积本身保证。"""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.0, batch_first: bool = True,
                 short_kernel: int = 3):
        super().__init__()
        self.d_model = d_model
        self.max_len = int(max_len)
        self.batch_first = batch_first
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        # 因果短卷积 (逐通道): 左侧补 short_kernel-1 个零
        self.short_kernel = short_kernel
        self.short_conv = nn.Conv1d(d_model, d_model, short_kernel, groups=d_model, bias=True)
        # 长卷积核: 各通道按不同衰减率初始化 (从约 1 个 token 到约 max_len 个 token 的记忆), 多尺度
        t = torch.arange(self.max_len, dtype=torch.float32)
        decay = torch.exp(torch.linspace(math.log(1.0), math.log(1.0 / self.max_len), d_model))  # (D,)
        kernel = torch.randn(d_model, self.max_len) * torch.exp(-decay[:, None] * t[None, :])
        kernel = kernel / kernel.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.kernel = nn.Parameter(kernel)
        self.skip = nn.Parameter(torch.ones(d_model))  # d ⊙ u 直连

    def forward(self, query: torch.Tensor, key=None, value=None, attn_mask=None,
                key_padding_mask: Optional[torch.Tensor] = None, **kwargs) -> Tuple[torch.Tensor, None]:
        x = query if self.batch_first else query.transpose(0, 1)  # (B, T, D)
        u, g = self.in_proj(x).chunk(2, dim=-1)
        if key_padding_mask is not None:  # True = 补齐位置, 不参与混合
            u = u.masked_fill(key_padding_mask[..., None], 0.0)
        # 因果短卷积
        u = self.short_conv(F.pad(u.transpose(1, 2), (self.short_kernel - 1, 0))).transpose(1, 2)
        y = causal_fft_conv(u, self.kernel) + u * self.skip
        out = self.out_proj(self.dropout(y * F.silu(g)))
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, None
