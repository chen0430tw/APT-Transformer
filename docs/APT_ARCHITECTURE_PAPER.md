# APT：自生成变换器的架构、因果性与实证评估

**——从"自生成"设计到一个可检验的 decoder-only 语言模型**

> 代码版本：`46432af`（2026-12-15）· 主要文件：`apt/model/architectures/apt_model.py`、`apt/model/layers/{left_spin_smooth,fft_mixer,covariance}.py`、`apt/trainops/scripts/pretrain_quickcook.py`
> 前作：`docs/APT_VS_TRANSFORMER_COMPARISON.md`（受控对照与因果泄漏）、`docs/APT_COVARIANCE.md`（协变）、`docs/APT_TRAINING_STAGES.md`（训练流程与 1B 失败）
> 硬件：NVIDIA B200（前作）、H100 80GB（nano5，本文 §6.3）、RTX 3070 Laptop（本文 §6.2、§6.4）

---

## 摘要

APT（Autopoietic Transformer，自生成变换器）是一个 decoder-only 语言模型架构。它在 Transformer 的骨架上加入四类机制：

1. 自生成注意力分支；
2. 左旋平滑残差；
3. 训练中自我改写结构的"协变"；
4. 一个可替换注意力的因果 FFT token 混合层。

本文给出当前实现（`46432af`）的完整形式化，逐个组件证明它满足自回归因果性，并汇总三轮实验：前作的等算力对照、本文的组件消融，以及 FFT 混合层的长序列评估。

主要结论：

- **因果性**：当前 APT 的每个组件都满足 $\partial\,\mathrm{logit}_s/\partial t_u=0\ (u>s)$（定理 1）。历史上有三处违反或可能违反，都已修复并有回归测试：
  - 自生成门控用整段均值；
  - 左旋平滑推理时关闭，且状态不保存；
  - 旧版注意力把 bool 掩码当数值加到分数上。
- **默认配置的缺陷**：quickcook 的 APT 默认配置（post-norm、绝对位置编码）在 8 层时，注意力退化为对前文近似均匀的平均。600 步时 loss 为 4.97，同配置的标准 Transformer 为 3.35（§6.2）。
  - 主因是 post-norm：在全标准化配置上单独把它加回，loss 从 3.54 升到 4.58。
  - 次因是没有相对位置编码：3.54 → 3.82。
  - 自生成分支和左旋平滑对 loss 的影响在噪声以内。
  - 改用 `--norm-position pre --rope` 后，8 层注意力为 3.76。
- **FFT 混合层**：把 ICLM 乘法 $x\boxtimes_S y=S^{-1}((Sx)\circ(Sy))$ 取 $S=\text{DFT}$，再补零到 $\ge 2T-1$，得到严格因果的 $O(T\log T)$ 长卷积。在 H100、序列 4096、两者都用 pre-norm 的公平对照下：
  - 它比 APT 注意力快 **1.70 倍**；
  - 1000 步后留出 loss 为 **3.84，注意力为 3.98**；
  - 在 T=128 时反而慢约 30%。
- **负面结果**：
  - 前作中 APT 在所有因果指标上都不如参数少一半的 Annotated Transformer；
  - "自生成注意力"在数学上不改变注意力分布（命题 1）；
  - 1B 规模的一条龙训练失败，主因是 DBC-DAC 梯度钩子的放大 bug。

本文不主张 APT 的自生成机制本身带来了收益。现有证据只支持两点：(a) 修复后的 APT 是一个正确、可训练的因果语言模型；(b) 它的 FFT 混合层在长序列上有速度和早期样本效率上的优势。

---

## 1 引言

"自生成"（autopoiesis）指系统通过自身的运作不断生产和维持自身的组织（Maturana & Varela, 1980）。APT 的设计意图是把这一思想放进 Transformer，具体分两个时间尺度：

- **前向内的自生成**：注意力层除了按内容检索之外，再"生成"一个由输入本身调制的扰动分量（§2.3）。
- **训练中的自生成**：模型按反思证据改写自己的结构，包括开关层间连接、拆分与合并 FFN 专家、关闭无用的自生成分支（§2.7，"协变"）。

此外，APT 用左旋平滑残差（§2.4）限制残差更新的尖点，并提供一个可替换注意力的 FFT token 混合层（§2.5，来自对 ICLM 乘法的特化）。

这类设计容易出现两种问题，本项目都遇到过：

1. **名实不符**：组件的名字和注释宣称的能力，与它的数学形式不一致。
2. **评估失真**：任何用到序列级统计量的组件，都可能让 teacher-forcing 指标偏离真实生成时的表现（前作 §5）。

因此本文的方法是：**先形式化，再证明因果性，最后只用与生成过程一致的指标做实验。**

本文贡献：

- 当前 APT 的完整形式化，包括每个开关的实际默认值和配置上的注意事项（§2、§3）。
- 当前 APT 的因果性定理，以及三个历史缺陷的修复记录（§4）。
- FFT token 混合层：从 ICLM 乘法出发的推导、因果性引理和复杂度分析（§2.5、§4）。
- 组件消融，定位"APT 注意力学不动"的原因（§6.2）。
- FFT 混合层在 128–16384 长度上的速度，以及 H100 上 4096 长度的公平对照（§6.3）。

---

## 2 架构

### 2.0 记号

| 记号 | 含义 |
|---|---|
| $t_{1..T}$ | 输入 token 序列 |
| $d$, $H$, $d_h=d/H$ | 模型维度、头数、每头维度 |
| $L$ | 层数 |
| $E\in\mathbb R^{\lvert V\rvert\times d}$ | 嵌入矩阵，与输出投影共享 |
| $h^{(\ell)}\in\mathbb R^{T\times d}$ | 第 $\ell$ 层输出 |
| $\mathrm{N}(\cdot)$ | 归一化，默认 RMSNorm（Zhang & Sennrich, 2019） |

### 2.1 骨架

$$
h^{(0)}_t=\sqrt d\,E[t_t]+\mathrm{PE}_t
$$

$\mathrm{PE}$ 为正弦绝对位置编码。每层有一个 token 混合子层 $\mathcal M$ 和一个逐位置前馈子层 $\mathcal F$。两种归一化位置的写法如下：

$$
\textbf{post-norm（默认）}:\quad a=\mathrm N\big(\mathcal R_1(h,\ \mathcal M(h))\big),\qquad h'=\mathrm N\big(\mathcal R_2(a,\ \mathcal F(a))\big)
$$

$$
\textbf{pre-norm（`norm_position="pre"`）}:\quad a=\mathcal R_1\big(h,\ \mathcal M(\mathrm N(h))\big),\qquad h'=\mathcal R_2\big(a,\ \mathcal F(\mathrm N(a))\big)
$$

- $\mathcal R$ 是残差连接，默认为左旋平滑残差（§2.4）。
- 输出为 $p(t_{s+1}\mid t_{\le s})=\mathrm{softmax}\big(E\,\mathrm N(h^{(L)}_s)\big)$。
- $\mathcal F$ 默认是 SwiGLU（Shazeer, 2020），可替换为 MoE（§2.6）。
- $\mathcal M$ 默认是自生成注意力（§2.3），可替换为 FFT 混合层（§2.5）。

**表 1　开关与实际默认值**（`APTModelConfiguration` 与 `APTModel.__init__` 的 `getattr` 默认值）

| 配置 | 默认 | 说明 |
|---|---|---|
| `norm_position` | `post` | §6.2 表明 8 层以上应改为 `pre` |
| `use_rope` | False | 2026-12-15 前此项**不传给层**，开不开都一样（`f5d0fc7` 修复） |
| `token_mixer` | `attention` | `fft` 见 §2.5 |
| `use_autopoietic` / `autopoietic_gate` | True / `causal` | `mean` 只用于加载旧检查点 |
| `use_left_spin` | True | 参数见 §2.4 |
| `use_rmsnorm` / `use_swiglu` | True / True | |
| `d_ff` | 3072 | quickcook 不传，因此 d=512 时 FFN 宽 6d |
| `dropout` | 0.1 | |
| `use_dbc_dac` | False | 2026-12-10 起默认关闭（§2.8） |
| `use_moe` | False | 协变可把 dense FFN 升级为 MoE |
| `scale_embedding` | True | 嵌入乘 $\sqrt d$ |

**配置注意事项**：

- `left_spin_alpha` 和 `left_spin_tau` 在 2026-12-15 之前不起作用：左旋平滑实际用的是注意力的 `alpha` 和 `init_tau`。
  - quickcook 下两组默认值相同（0.1、1.0），所以不受影响。
  - CLI `apt train` 的配置是 `alpha=0.001`，左旋平滑的缓冲强度因此只有 0.001，近乎关闭。
  - 修复后两组参数各管各的。左旋平滑的 $\alpha,\tau$ 是不训练的参数，随 `state_dict` 保存，所以旧检查点加载后仍沿用当时的值，输出不变（`tests/test_left_spin_params.py`）。
- `moe_capacity_factor` 在 2026-12-15 之前没有被使用，MoE 没有容量截断。
  - 现在按序列、按前缀实现，保持因果（§2.6，引理 5）。
  - 容量随权重保存；没有它的旧检查点加载后沿用不限容量，输出不变（`tests/test_moe_capacity.py`）。

### 2.2 注意力核心

$$
A(x)=\mathrm{merge}_h\Big(\mathrm{softmax}\big(Q_hK_h^\top/\sqrt{d_h}+M\big)V_h\Big),\qquad [Q,K,V]=xW_{qkv}+b_{qkv}
$$

- $M$ 是因果掩码：$M_{su}=-\infty\ (u>s)$，其余为 0。
- 开启 `use_rope` 时，$Q_h$ 和 $K_h$ 先做旋转位置编码（Su et al., 2021）。
- 实现走 PyTorch SDPA，并显式传入 bool 掩码。
  - 由于传了显式掩码，SDPA 不会选 FlashAttention 内核，而是用 memory-efficient 内核。§6.3 的速度对照以此为基线。
  - 掩码语义曾经反过来（本模块 True=遮掉，SDPA 的 True=参与），已修复，代码里有注释说明。

### 2.3 自生成分支

$$
\mathrm{AutoAttn}(x)=W_o\Big[A(x)+\alpha\tanh(\tau)\,\mathrm{merge}_h\big(g_{h,s}\cdot (xU^\top V^\top)_{[h]}\big)\Big]+b_o
$$

$$
g_{\cdot,s}=\sigma\big(W_g\,\bar x_s+b_g\big)\in(0,1)^H,\qquad \bar x_s=\frac1s\sum_{u\le s}x_u\quad(\texttt{autopoietic\_gate="causal"})
$$

- $U\in\mathbb R^{r\times d}$、$V\in\mathbb R^{d\times r}$，秩 $r=d/\texttt{sr\_ratio}$（默认 sr_ratio=4）。
- $\alpha=0.1$；$\tau$ 可学习，初值 1。
- 累积均值在 fp32 中计算，避免半精度长序列累加丢精度。

**命题 1（前作）**：注意力概率与 $U,V,W_g,\tau$ 无关。自生成分支对位置 $s$ 的贡献是一个秩 $\le r$ 的线性映射作用在 $x_s$ 上，由一个依赖前缀的门控 $g_{\cdot,s}$ 调制。所以它是一个**前缀门控的低秩线性旁路**，不改变"看哪里"。名称里的"自生成"指的是对输出的扰动，不是对注意力分布的改写。

### 2.4 左旋平滑残差

把残差 $u'=u+\Delta u$ 改为 $u'=u+g\,\Delta u$，逐位置计算：

$$
s_t=\frac{\|\Delta u_t\|}{\varepsilon+\|u_t\|}+w_2\,\frac{\big|\|\Delta u_t\|-\delta\big|}{\varepsilon+\|\Delta u_t\|+\delta},\qquad
\phi_t=(1-\beta)\,\bar\phi+\beta\,\alpha\,\mathrm{softplus}(s_t-\tau),\qquad
g_t=\frac{1}{\sqrt{1+\phi_t^2}}
$$

- 参数：$\alpha=0.1,\ \tau=1,\ \beta=0.7,\ w_2=0.5$（$\alpha,\tau$ 由 `left_spin_alpha`、`left_spin_tau` 配置）。
- $\bar\phi$ 和 $\delta$ 是两个 0 维状态：上一次调用中 $\phi$ 的均值，以及 $\|\Delta u\|$ 的均值。

**状态语义（`46432af` 起）**：仿照 BatchNorm 的滑动统计（Ioffe & Szegedy, 2015）。

- 训练时每次前向更新状态；推理时做同样的平滑，但状态冻结。
- 状态随检查点保存。
- 没有状态的旧检查点视为"没有历史"（$\delta=0$），推理时不计加速度项；否则这一项会恒等于 1。

修复前有三个问题：

1. 推理时整段跳过平滑，训练和推理跑的不是同一个函数；
2. 状态不保存，加载后归零；
3. 如果在推理时打开平滑，状态会随推理输入变化，同一输入换个顺序，输出就不同。

**实测门控**：在本地训练的检查点上测 $g$。

- 8 层 post-norm 检查点：均值 0.983，最小 0.909；4 层 post-norm：均值 0.9988；8 层 pre-norm：均值 0.9984。
- "平滑"与"不平滑"两条路径的 loss 差不超过 0.0012（§6.4）。

也就是说，在现有超参下，左旋平滑对函数的影响很小。前作 §2.4 的解析估计是：只有当子层更新超过残差流范数的约 2 倍时，衰减才超过 1%。实测与此一致。

### 2.5 FFT token 混合层（`token_mixer="fft"`）

**来源**：ICLM 定义的乘法 $x\boxtimes_S y=S^{-1}\big((Sx)\circ(Sy)\big)$，其中 $S$ 可逆。这个代数与 $\mathbb C^n$ 上的逐坐标乘法同构，所以它本身不比普通乘法更快。只有当原坐标下的运算很贵、而 $S$ 有快速算法时，"换基 → 逐点乘 → 换回"才会带来加速。

取 $S=F$（DFT 矩阵）时：

$$
x\boxtimes_F y=F^{-1}\big((Fx)\circ(Fy)\big)=x\circledast y\quad(\text{循环卷积})
$$

- 原坐标下需要 $n^2$ 次乘法，换基后只需三次 FFT 加 $n$ 次逐点乘，共 $O(n\log n)$。
- 注意：$F\mathbf 1\ne\mathbf 1$，所以它不满足 ICLM 的归一化 $S\mathbf 1=\mathbf 1$。这时的单位元是 $\delta=e_0$，不是全 1 向量。本层只用到"共轭的逐坐标乘法"这一结构，不涉及 ICLM 的可逆覆盖结果。

**层的定义**（输入 $x\in\mathbb R^{T\times d}$）：

$$
[u,\ z]=xW_{\text{in}}+b_{\text{in}},\qquad u\leftarrow \mathrm{CausalConv}_3(u),\qquad
y_{\cdot,c}=k_c\ast_{\text{causal}}u_{\cdot,c}+d_c\,u_{\cdot,c},\qquad
\mathcal M(x)=W_{\text{out}}\big(y\odot\mathrm{SiLU}(z)\big)
$$

- $\mathrm{CausalConv}_3$ 是逐通道、长度 3、左侧补零的短卷积。
- $k_c\in\mathbb R^{L_{\max}}$ 是每个通道一条、长度为 `max_seq_len` 的可学习长卷积核。初始化为按指数衰减的随机核，衰减尺度从 1 个 token 到 $L_{\max}$ 个 token，按通道铺开，然后做 L2 归一化。
- $d_c$ 是直连系数。
- 补齐位置（key padding）在每层都把值分支清零。

这个结构与 H3（Fu et al., 2023）和 Hyena（Poli et al., 2023）的"短卷积 + 长卷积 + 门控"同类。不同之处是本层的长卷积核是直接参数化的，没有用隐式滤波器网络。它与 FNet（Lee-Thorp et al., 2022）的区别在于：FNet 用无参数的傅里叶变换做双向混合，本层是可学习核的因果卷积。

**因果卷积的计算**：

$$
(k\ast_{\text{causal}}u)_t=\sum_{s\le t}k_{t-s}\,u_s=\Big[F_N^{-1}\big(F_N\tilde k\circ F_N\tilde u\big)\Big]_t,\qquad t<T
$$

其中 $\tilde k,\tilde u$ 是补零到 $N=2^{\lceil\log_2(2T-1)\rceil}$ 的向量。见引理 2。

**复杂度**（每层、每个样本，乘加按 2 FLOPs 计）：

| | 投影 | 序列混合 |
|---|---|---|
| 注意力 | $8Td^2$ | $4T^2d$ |
| FFT 混合 | $6Td^2$ | $\approx 3\cdot 2.5\,N\log_2N\cdot d$ |

- FFT 在 fp32 中计算，输入为 bf16 时先转换再转回，避免长序列 FFT 的精度损失。
- `causal_fft_conv` 标注为 `torch.compiler.disable`，因为它的中间结果是复数，Inductor 不支持；层的其余部分照常编译。

### 2.6 MoE 前馈

可选的 MoE FFN 包括：

- TopK 路由（带训练期噪声）；
- 可选的 shared expert，其融合门控也使用累积均值（`_gate_pool(causal=True)`）；
- 辅助损失（负载均衡 + z-loss）。

**容量限制**（`moe_capacity_factor` $=f$，默认 1.25；None 或 $\le0$ 表示不限）：

- 同一序列内的分配按（位置，第几选择）排队。专家 $e$ 的第 $r$ 个分配在位置 $t$（从 0 起）处保留，当且仅当

$$
r\le C_t=\big\lceil f\,(t+1)\,k/E\big\rceil .
$$

- 超出的分配不计算，权重记 0，该 token 只靠残差和 shared expert 通过。
- 这与 Switch / GShard 的做法不同。它们按整个 batch 的 $B\cdot T$ 个 token 计算容量，按位置排优先级。那样一来，一个 token 是否被丢弃，取决于序列总长和同批的其他序列，整段前向与逐前缀前向也会不一致。

默认不启用 MoE。协变的 `upcycle` 会把 dense FFN 无损地升级为 2 专家、top-2 的 MoE（§2.7），这类层不设容量：丢弃分配会破坏升级和拆分的保函数性。

### 2.7 协变：训练中的结构自我改写

见 `docs/APT_COVARIANCE.md`。系统状态 $S_t=(M_t,K_t,B_t)$ 由三部分组成：

- $M_t$：模块；
- $K_t$：层间连接矩阵 $c\in\mathbb R^{(L+1)\times(L+1)}$，第 $i$ 层输入 $=\sum_j c_{ij}h_j$；
- $B_t$：FFN 的专家边界。

**流程**：

1. **反思**：每隔 `cov_interval` 步，在固定的探针批次上计算一阶 Taylor 重要度 $|\langle y,\partial\mathcal L/\partial y\rangle|$（Molchanov et al., 2019）。
2. **提议**：按优先级提出改动，依次为 merge、prune、link_on、link_off、split、upcycle、auto_off。
3. **立即复评**：改动后马上在探针上重算损失，上升超过 0.02 nats 就回退。
4. **延迟复评**：过一段时间再复评，与"不改结构时的预期"比较。
   - 预期值取两种外推的中点：对累计学习率 $\tau=\sum\text{lr}$ 线性外推，以及对 $\ln\tau$ 线性外推。
   - 回测 500 步后的误差为 RMSE 0.060 nats、偏差 −0.002。
   - 根据比较结果，接受、修正或回退。

**保函数性**：

- 新开的连接系数从 0 开始，开启那一刻函数不变（`test_identity_links_bit_exact`）。
- dense → 2 专家的升级在 $O(\varepsilon^2)$ 内保持函数，与 sparse upcycling（Komatsuzaki et al., 2023）思路一致。

### 2.8 DBC-DAC 梯度钩子（默认关闭）

对大参数张量，以 5% 的概率把梯度替换为行缩放后的低秩近似。

- 2026-12-10 之前的实现有 bug：多乘了一次奇异值；宽矩阵走左投影，行缩放抵消不掉。它会把梯度放大约 $10^2$–$10^4$ 倍，再经全局裁剪，其余各层当步几乎不更新（`3e51206` 修复）。
- 修复后默认关闭。本文的所有新实验都没有启用它。

---

## 3 与标准 Transformer 的差异

| # | 维度 | 标准 decoder-only（如 `standard-transformer`） | APT 默认 | APT 推荐（本文 §6.2） |
|---|---|---|---|---|
| 1 | 归一化位置 | pre-norm | post-norm + 最终归一化 | pre-norm |
| 2 | 位置编码 | RoPE | 正弦绝对 | 正弦绝对 + RoPE |
| 3 | 归一化 / FFN | RMSNorm / SwiGLU | RMSNorm / SwiGLU（宽 3072） | 同左 |
| 4 | token 混合 | 注意力 | 注意力 + 自生成旁路 | 注意力 + 自生成旁路，或 FFT 混合 |
| 5 | 残差 | 恒等 | 左旋平滑 | 同左（影响很小） |
| 6 | dropout | 0 | 0.1 | 0.1 |
| 7 | 结构 | 固定 | 固定；开启 `--covariance` 时可变 | — |

---

## 4 因果性

**定义**：模型 $f$ 满足自回归因果性，当且仅当对所有 $s<u$，有 $\partial f(t_{1..T})_s/\partial t_u=0$。等价地，$f(t_{1..T})_s=f(t_{1..s})_s$（整段前向的第 $s$ 位，等于只给前缀时的最后一位）。

**引理 1（逐位置组件）**：以下组件对位置 $s$ 的输出只依赖同一位置的输入，因此不引入跨位置依赖：嵌入、正弦位置编码、RoPE、RMSNorm/LayerNorm、SwiGLU、MoE 路由打分与专家计算、输出投影。

**引理 2（补零 FFT 卷积是因果的）**：设 $\tilde u,\tilde k\in\mathbb R^N$ 是 $u_{0..T-1}$ 和 $k_{0..T-1}$ 补零到长度 $N\ge 2T-1$ 的结果，则对 $t<T$：

$$
\big(\tilde k\circledast\tilde u\big)_t=\sum_{s\le t}k_{t-s}u_s .
$$

*证明*：循环卷积为 $(\tilde k\circledast\tilde u)_t=\sum_{j=0}^{N-1}\tilde k_{(t-j)\bmod N}\,\tilde u_j$。

- 对 $j\ge T$，$\tilde u_j=0$。
- 对 $t<j<T$，$(t-j)\bmod N=N+t-j\ge N-T+1\ge T$，所以 $\tilde k_{(t-j)\bmod N}=0$。

剩下的项正是 $j\le t$ 的部分，且此时 $(t-j)\bmod N=t-j$。∎

实现取 $N=2^{\lceil\log_2(2T-1)\rceil}$，卷积核截断为前 $T$ 项。所以混合层输出的第 $t$ 位只依赖 $u_{\le t}$；短卷积在左侧补零，同样是因果的。

**引理 3（序列门控）**：$\bar x_s=\frac1s\sum_{u\le s}x_u$ 只依赖前缀，所以 $g_{\cdot,s}$ 和自生成分支在位置 $s$ 的输出都是因果的。MoE shared expert 的融合门控使用同一个累积均值，同理。

**引理 4（左旋平滑）**：

- $g_t$ 只依赖 $u_t$、$\Delta u_t$ 以及状态 $(\bar\phi,\delta)$。
- 状态来自之前的调用：训练时是上一个 batch，推理时是冻结值。它不依赖当前序列的任何位置。

所以在当前序列内是因果的。训练时存在跨 batch 的耦合，但它不传递同一序列中未来 token 的信息。

**引理 5（MoE 容量）**：位置 $t$ 的分配名次 $r$ 只统计同一序列中位置 $\le t$ 的路由结果，$C_t$ 只依赖 $t$，所以"是否保留"只依赖前缀，与序列总长和同批的其他序列无关。

**定理 1**：在 `decoder_only=True` 下，当前 APT（任意组合 `token_mixer ∈ {attention, fft}`、`use_rope`、`norm_position`、`use_left_spin`、`use_autopoietic`、`use_moe`）满足自回归因果性。

*证明*：

- 每层的跨位置计算只出现在以下四处：带因果掩码的注意力 $A$（§2.2）、序列门控（引理 3）、FFT 混合（引理 2）、MoE 容量（引理 5）。
- 其余组件都是逐位置的（引理 1、引理 4）。
- 因果函数的复合仍是因果函数，层间连接 $\sum_j c_{ij}h_j$ 也是逐位置的线性组合。∎

**数值验证**：

| 检验 | 结果 |
|---|---|
| `tests/test_causal_gate.py`、`tests/test_fft_mixer.py`、`tests/test_rope_wiring.py`：改动后半段 token | 前半段 logits 的变化 < $10^{-5}$（fp32） |
| §6.3 训练后的检查点，H100、序列 4096、改动后半段 2048 个 token（注意力） | 前半段 logits 变化**恰好为 0** |
| 同上（FFT，bf16） | 最大变化 0.125，等于 bf16 在 logits 量级上的一个最小刻度；前半段 loss 四位小数不变 |
| 同上（FFT，fp32） | 最大变化 $1.4\times10^{-5}$，即 fp32 FFT 的舍入误差 |
| GPU、bf16、T=1024 的梯度检查 | 未来位置的梯度最大 $1.5\times10^{-5}$，过去位置的均值为 28 |

**历史缺陷**（都已修复，并有回归测试）：

| 缺陷 | 后果 | 修复 |
|---|---|---|
| 自生成门控用整段均值 $\frac1T\sum_u x_u$ | 英文 C4 上 teacher-forcing CE 比生成时低 0.371 nats，25.7% 位置的 top-1 依赖未来（前作 §5） | `8c11471`：累积均值；旧检查点按 `causal_gate_flag` 沿用旧算法 |
| `apt-lite` 把 bool 掩码当数值加到分数上 | 未来位置 +1 分，随机初始化时约 74% 的注意力落在未来 | `85d59c8` |
| 左旋平滑推理时关闭，状态不保存 | 训练和推理跑的不是同一个函数；推理输出可能依赖调用顺序 | `46432af` |

---

## 5 评估方法

吸取前作的教训，本文只采用以下两类指标：

- 与生成过程一致、并通过了未来扰动检验的指标；
- 在定理 1 成立的模型上计算的 teacher-forcing loss。由于定理 1，这时 teacher-forcing CE 与生成时 CE 相同。

**留出集**：§6.3 用的是训练时没读到的 arXiv 文档。具体做法是跳过数据流的前 4000 篇；训练 8000 段约等于前 1500 篇。

**统计口径**：

- quickcook 日志中的 loss 是"本日志窗口内累计 loss ÷ log_interval"，即窗口均值，不是单步值。
- 速度取第 250 到第 1000 步之间日志时间戳的差，排除数据流启动和分词器训练的时间。

---

## 6 实验

### 6.1 前作：与 Annotated Transformer 的等算力对照（摘要）

**设置**：4 层、d=512、序列 512、batch 32、lr 6e-4，各 100k 步（1.64B token），B200。APT 用的是当时的默认配置：post-norm、整段均值门控、DBC-DAC 开启（且带 bug）、绝对位置编码。

| 指标（生成时 CE / 困惑度） | Annotated（12.7M 非嵌入） | APT（23.7M 非嵌入） |
|---|---|---|
| 英文 C4 留出 | 4.075 / 58.9 | 4.650 / 104.6 |
| 中文维基留出 | 5.278 / 196 | 6.114 / 452 |
| HLBD 映射留出，贪心精确匹配 | 85.2% | 72.2% |
| 训练吞吐 | 1.60× | 1× |

APT 的参数量和 FLOPs 是对照组的 1.87 倍，却在所有因果指标上落后。

这组数字是在三个已知缺陷同时存在时测得的：门控泄漏、DBC-DAC 放大梯度、post-norm。修复后在这个规模上**还没有重训**（§8）。

### 6.2 消融：为什么 APT 注意力学不动

**设置**：

- 硬件和训练器：RTX 3070，quickcook。
- 数据：仓库 `docs/` 下全部 Markdown 文本。分词器为字节级 BPE，词表 4000。
- 模型：d=256、H=4、序列 512、batch 8、lr 6e-4，训练 600 步，1 个种子。
- 指标：第 501–600 步的窗口均值训练 loss。由于定理 1，它等于生成时 CE；但它不是留出指标。

**表 2　深度与 token 混合**

| 配置 | 注意力 | FFT 混合 |
|---|---|---|
| 4 层，默认（post-norm，绝对 PE） | 3.83 | 3.38 |
| 8 层，默认 | **4.97** | 3.70 |
| 8 层，`standard-transformer`（pre-norm、RoPE、dropout 0） | 3.35 | — |

**表 3　从"全标准化"出发，每次只加回一个 APT 默认设置**（8 层）

起点是 pre-norm + RoPE + 不用左旋平滑 + 不用自生成分支 + dropout 0，loss 为 3.54。

| 加回 | loss | 相对起点 |
|---|---|---|
| post-norm | **4.58** | +1.04 |
| 不用 RoPE | 3.82 | +0.28 |
| dropout 0.1 | 3.76 | +0.22 |
| 左旋平滑 | 3.5352 | 0.0000 |
| 自生成分支 | 3.53 | −0.00 |

**表 4　其他单项**（8 层，从默认配置出发）

| 改动 | 注意力 loss |
|---|---|
| 关闭自生成分支 | 4.94 |
| dropout 0 | 4.94 |
| 关闭左旋平滑 | 5.80 |
| 开启 RoPE（post-norm 不变） | 5.91 |
| **pre-norm + RoPE（其余 APT 默认不变）** | **3.76** |
| pre-norm，不用 RoPE | 3.98 |
| FFT 混合 + pre-norm | 3.50 |

**机制观察**：对 8 层默认配置的检查点，逐层计算注意力熵，取第 64 位以后的平均。

- 均匀分布的熵上界为 5.54，实测各层在 4.20–5.44 之间。
- "看前一个 token"的平均权重约 1.0–1.5%。
- 第 0 层打分的标准差只有 0.41。

注意力没有学会按位置选择，近似退化为对前文的平均。用手写因果注意力对照模块输出，fp32 下差 $1.8\times10^{-7}$，可以排除实现错误。

**解读**：

- post-norm 在深层时难以优化，与已有分析一致（Xiong et al., 2020）。
- APT 在 post-norm 之外还叠了一次最终归一化。
- 单项结果有约 ±1 的波动，例如"关闭左旋平滑"反而变差、"post-norm 下开 RoPE"变差。这说明在 post-norm 下训练对随机性高度敏感，模型在 5.8 附近的词频平台与逃逸之间随机落入。

**左旋平滑那一行"变化恰好为 0"的解释**：在 pre-norm 下实测 $g$ 的均值为 0.9984。bf16 在 1 附近的间距是 $2^{-8}\approx0.0039$，所以大部分 $g$ 会舍入为 1.0。这是推测，没有逐元素验证。

**局限**：600 步、单种子、训练集内指标。不同配置之间小于约 0.1 的差异不宜解读。

### 6.3 FFT 混合层：速度与长序列

**表 5　单层速度**

设置：RTX 3070，d=512，H=8，前向 + 反向，bf16 autocast，10 次取平均。注意力用 APT 的 `AutopoieticAttention`，因果掩码显式传入（memory-efficient 内核）。

| T | batch | 注意力 ms / MB | FFT ms / MB | 速度比 |
|---:|---:|---|---|---:|
| 128 | 32 | 4.04 / 120 | 5.79 / 199 | 0.70× |
| 512 | 8 | 5.25 / 129 | 5.49 / 201 | 0.96× |
| 1024 | 4 | 6.26 / 141 | 5.89 / 203 | 1.06× |
| 2048 | 2 | 9.56 / 171 | 6.32 / 207 | 1.51× |
| 4096 | 1 | 15.97 / 255 | 7.10 / 215 | 2.25× |
| 8192 | 1 | 51.31 / 731 | 14.70 / 395 | 3.49× |
| 16384 | 1 | 187.65 / 2454 | 33.20 / 882 | 5.65× |

- 短序列时 FFT 更慢、显存更多：fp32 FFT 加上 $N\approx 2T$ 的补零，固定开销较大。
- 如果注意力改走 FlashAttention 的 `is_causal` 路径，基线会更快，速度比会小于上表。

**H100 训练**（nano5，quickcook，d=512、H=8、8 层、序列上限 4096、batch 8、lr 6e-4、词表 32000，各 1000 步，1 个种子）：

**表 6a　C4 + FineWeb**（作业 530406；文档逐篇切段、不拼接，实际长度约 1–2K；post-norm）

| | 稳定速度 | 第 1000 步 loss | 显存峰值 |
|---|---|---|---|
| 注意力 | 8.2 步/秒 | 7.51 | 30.2 GB |
| FFT | 11.0 步/秒（1.34×） | 7.37 | 30.4 GB |
| FFT + `torch.compile` | 16.7 步/秒（编译约 4.5 分钟） | —（只跑 200 步） | 27.7 GB |

**表 6b　arXiv 长文档，每段 4096**

数据是 proof-pile-2 的 arXiv 子集。抽查 30 篇，中位长度 1.9 万 token，约 84% 的段是满的。

| 配置 | 速度（步/秒） | 第 1000 步训练 loss | 留出 loss（全段 / 前 512 位 / 后半段） |
|---|---|---|---|
| 注意力，post-norm（作业 530416） | 3.23 | 5.97 | 6.65 / 6.86 / 6.69 |
| FFT，post-norm（作业 530416） | 5.24 | 3.24 | 3.74 / 3.75 / 3.84 |
| **注意力，pre-norm + RoPE（作业 530453）** | **3.18** | **3.48** | **3.98 / 3.99 / 4.08** |
| **FFT，pre-norm（作业 530453）** | **5.40（1.70×）** | **3.33** | **3.84 / 3.85 / 3.94** |

**解读**：

- post-norm 下两者 loss 差 2.9，原因是注意力没有训起来（与 §6.2 一致），不是 FFT 本身强这么多。在 pre-norm 的公平对照下，差距是 0.14（约 3.5%）。
- 4096 长度下 FFT 快 1.70 倍，低于单层基准的 2.25 倍：FFN 和输出层在两种模型里相同，它们稀释了混合层的速度差。
- 两种模型都是前 512 位的 loss 低于后半段。这更可能是文档内容造成的（论文后半段多为公式、参考文献），不代表长上下文没有用上。本文没有对比"截断上下文"的 loss，因此不对长程利用程度下结论。

### 6.4 左旋平滑：训练与推理路径的差异

在三个本地检查点（§6.2）上，对同一批 8×512 的文本比较两种推理方式：一种跳过平滑（修复前的推理），一种打开平滑并用训练状态（修复后的推理）。状态先用 3 次训练模式前向预热。

| 检查点 | 门控 $g$ 均值 / 最小 | loss 不平滑 → 平滑 |
|---|---|---|
| 8 层 post-norm | 0.983 / 0.909 | 4.9798 → 4.9786 |
| 4 层 post-norm | 0.9988 / 0.9981 | 3.6248 → 3.6250 |
| 8 层 pre-norm + RoPE | 0.9984 / 0.9868 | 3.9933 → 3.9933 |

修复针对的是正确性。在这些短训练的模型上，它对数值几乎没有影响。如果训练更久，或者把缓冲强度调大，$g$ 会偏离 1 更多，差异也会随之增大。

### 6.5 协变（摘要，见 `docs/APT_COVARIANCE.md`、`docs/APT_TRAINING_STAGES.md` §3.1–3.2）

- **57M 一条龙**（d=512×4，八个阶段共 252k 步，B200）：
  - 协变共改动 71 次，接受 39 次；stage1 把第 2、3 层 FFN 升级为 2 专家（85.60M → 95.05M）；自生成分支一个都没有被关闭。
  - 与无协变的一条龙相比，sft 后常识问答"训练内"高约 20 点。但两条线的参数量、种子和数据顺序都不同，不能把差异归因于协变。
- **1B 一条龙**（d=2048×24）：全部评估为 0%，生成没有成句。
  - 事后查明主因是 DBC-DAC 的放大 bug（§2.8）：1B 每步至少触发一次的概率约 99.9%。
  - 1B 尚未用修复后的代码重训。

---

## 7 讨论

**哪些组件有证据支持**：

| 组件 | 证据 | 结论 |
|---|---|---|
| FFT 混合层 | §6.3 公平对照：T=4096 时快 1.70 倍，1000 步留出 loss 低 0.14 | 长序列上有速度优势；早期样本效率不差于注意力。长训练下的表现未知 |
| pre-norm + RoPE | §6.2：8 层注意力从 4.97 降到 3.76 | 应作为 APT 的推荐配置 |
| 自生成分支 | §6.2 表 3、表 4：去掉它，loss 不变；协变也从未关闭它；命题 1 表明它不改变注意力分布 | 没有可测的贡献，也没有危害 |
| 左旋平滑 | §6.4：$g\approx0.98$–$1.0$，对 loss 影响 $\le0.0012$ | 在现有超参下近似恒等 |
| 协变 | §6.5：机制工作正常（改动、复评、回退、续训都通过测试），但收益没有受控证据 | 需要"从同一检查点出发，开/不开协变"的对照 |
| DBC-DAC | 前作与 1B：带 bug 时严重有害；修复后没有正面证据 | 保持关闭 |

**"自生成"的名实**：

- 当前实现里，"前向内的自生成"是一个前缀门控的低秩线性旁路（命题 1）。
- 2025-12 的旧版确实改写注意力分数，但靠的是头同质化和非因果的全局统计（前作 §6），后者在自回归设定下本身就是缺陷。
- 训练尺度上的"自生成"（协变）在机制上成立：模型确实按证据改写自身结构。但它的收益还没有得到验证。

**方法论**：本项目的三个因果或一致性缺陷都通过了单元测试和训练 loss 的检查，真正暴露它们的都是"同一模型、两种计算方式"的一致性检验：

- 整段前向 vs 逐前缀前向；
- 训练路径 vs 推理路径；
- 改动未来 token 后，过去位置的输出是否变化。

对任何使用序列级或批级统计量的架构，这类检验都应作为常规测试。

---

## 8 局限与后续工作

**局限**：

- 所有新实验都是单种子、单规模，最长 1000 步（3300 万 token），没有置信区间。
- §6.2 使用训练集内指标，数据也小（仓库文档）。
- §6.3 的注意力基线没有走 FlashAttention，速度比偏向 FFT。
- 前作的对照组结论建立在三个已修复缺陷之上，修复后还没有在 100k 步规模上重训。

**后续实验**（按优先级）：

1. 在前作的设置下（4 层、d=512、100k 步、C4/FineWeb/HLBD），用 3 个种子比较以下四组的留出与生成指标：修复后的 APT（pre-norm + RoPE）、APT + FFT 混合、Annotated Transformer、`standard-transformer`。
2. 给注意力基线加 FlashAttention 的 `is_causal` 路径，重测表 5。
3. 长程利用：在 arXiv 上比较"完整 4096 上下文"与"截断到 512"的后半段 loss，分别对注意力和 FFT 测量。
4. 协变的受控对照：从同一检查点出发，开 / 不开 `--covariance` 各跑一次。
5. 用修复后的代码，以 pre-norm、RoPE、关闭 DBC-DAC 的配置重跑 1B stage1。

**代码层面的待办**：

- quickcook 中 APT 的默认值仍是 post-norm、不用 RoPE。为了保证旧命令的结构不变，本文没有修改默认值。

---

## 致谢

感谢國研院國網中心提供的计算与存储资源，使本研究得以顺利进行。

We thank the National Center for High-performance Computing (NCHC) for providing computational and storage resources.

---

## 附录 A　复现

```bash
# §6.2 消融 (本地, 每组约 40 秒)
python apt/trainops/scripts/pretrain_quickcook.py --output-dir <out> --no-c4 --no-mc4 --no-fineweb \
  --text-path docs/ --model-arch apt --d-model 256 --num-heads 4 --num-layers 8 --max-seq-len 512 \
  --vocab-size 4000 --batch-size 8 --gradient-accumulation 1 --lr 6e-4 --max-steps 600 \
  --log-interval 100 --no-distributed [--norm-position pre] [--rope] [--token-mixer fft]
#   对照: --model-arch standard-transformer
#   use_left_spin / use_autopoietic / dropout 没有命令行开关, 消融时通过包装脚本注入 APTModelConfiguration

# §6.3 公平对照 (nano5 H100, 作业 530453)
python -m apt.trainops.scripts.pretrain_quickcook --output-dir <out> --model-arch apt \
  --d-model 512 --num-heads 8 --num-layers 8 --max-seq-len 4096 --batch-size 8 \
  --gradient-accumulation 1 --lr 6e-4 --vocab-size 32000 --no-c4 --no-mc4 --no-fineweb \
  --use-arxiv --weight-arxiv 1.0 --weight-hlbd 0 --norm-position pre --max-steps 1000 \
  --no-distributed --token-mixer attention --rope      # 或 --token-mixer fft

# 测试
python -m pytest -q tests/test_fft_mixer.py tests/test_rope_wiring.py tests/test_left_spin_inference.py \
  tests/test_causal_gate.py tests/test_covariance.py tests/test_left_spin_params.py tests/test_moe_capacity.py
```

集群上的检查点与日志：`/work/twsuday816/fft_long_runs/{,arxiv/,fair/}`，`/work/twsuday816/fft_{long,arxiv,fair}_<作业号>.{out,err}`。泄漏检查与留出评估脚本（`leak_check.py`、`leak_fair.py`：取 arXiv 数据流第 4000 篇之后的文档，改动后半段 token 比较前半段 logits）尚未纳入仓库。

## 附录 B　相关提交

| 提交 | 内容 |
|---|---|
| `8c11471` | 自生成门控与 MoE shared 门控改为累积均值 |
| `85d59c8` | `apt-lite` 注意力掩码修复 |
| `3e51206` | DBC-DAC 放大 bug 修复，默认关闭 |
| `1799331` | FFT token 混合层，`--token-mixer` |
| `f5d0fc7` | `use_rope` 接线，quickcook `--rope` |
| `46432af` | 左旋平滑：推理时也做平滑，状态冻结并随检查点保存 |

## 附录 C　参考文献

- Fu, D. Y. et al. (2023). *Hungry Hungry Hippos: Towards Language Modeling with State Space Models.* ICLR.
- Ioffe, S. & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML.
- Komatsuzaki, A. et al. (2023). *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints.* ICLR.
- Lee-Thorp, J. et al. (2022). *FNet: Mixing Tokens with Fourier Transforms.* NAACL.
- Maturana, H. R. & Varela, F. J. (1980). *Autopoiesis and Cognition: The Realization of the Living.* Reidel.
- Molchanov, P. et al. (2019). *Importance Estimation for Neural Network Pruning.* CVPR.
- Poli, M. et al. (2023). *Hyena Hierarchy: Towards Larger Convolutional Language Models.* ICML.
- Rush, A. (2018). *The Annotated Transformer.*
- Shazeer, N. (2020). *GLU Variants Improve Transformer.* arXiv:2002.05202.
- Su, J. et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864.
- Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
- Xiong, R. et al. (2020). *On Layer Normalization in the Transformer Architecture.* ICML.
- Zhang, B. & Sennrich, R. (2019). *Root Mean Square Layer Normalization.* NeurIPS.
- 《可逆复线性乘法与最小可逆覆盖》（ICLM，预印本）。
