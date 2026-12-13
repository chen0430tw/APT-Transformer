# 自生成变换器 (APT) 与标准 Transformer 的受控对照研究

**——架构形式化、等算力训练对比与一个因果性缺陷的发现**

> 实验日期：2026-12-05 · 硬件：单张 NVIDIA B200 · 代码版本：工作区当前 `apt/model/architectures/apt_model.py`（未提交改动见附录 C）
> 原始结果文件：`eval_cmp_apt.txt`、`eval_cmp_ctrl.txt`（`evalcmp.py`），`leak2.txt`（`leakcheck.py`），`cmp_apt.log`、`cmp_ctrl.log`（训练日志）
>
> **后续修正**：§2.5 的 DBC-DAC 钩子有放大梯度的 bug（2026-12-10 修复，`3e51206`）；§2.3 / §5 的门控泄漏已按 §5.4 的第一种建议修复（2026-12-11，`8c11471`），见 §5.5。本文的数字都是修复前的模型测得的，没有重训。

---

## 摘要

我们在完全相同的数据、分词器、超参数、训练步数和随机种子下，从零训练了两个 4 层、d=512 的 decoder-only 语言模型：一个是本项目的自生成变换器 **APT**（自生成注意力 + 左旋平滑残差 + RMSNorm + SwiGLU + DBC-DAC 梯度稳定），另一个是 *The Annotated Transformer*（Rush, 2018；Vaswani et al., 2017）的忠实实现，作为**对照组**。各训练 100k 步、1.64B token。

主要发现：

1. **对照组在所有因果（生成时）指标上都优于 APT。** 尽管 APT 的非嵌入参数多 1.87 倍（23.65M vs 12.68M），对照组的留出困惑度仍然更低：
   - 英文 C4：58.9 vs 104.6
   - 中文维基：196 vs 452

   HLBD 映射任务的贪心精确匹配率（留出集）也是对照组更高：85.2% vs 72.2%。训练吞吐量方面，对照组是 APT 的 1.6 倍。
2. **APT 的自生成注意力分支违反因果性。** 门控 $g=\sigma(W_g\,\overline{x})$ 中的 $\overline{x}$ 是对**整条序列**（包含未来位置）取的均值，所以 teacher-forcing 前向会把未来 token 的信息泄漏给过去的位置。训练损失和常规评估 CE 都因此被系统性低估。
   - 我们用"逐前缀前向"测量了模型在真实生成时的 CE：英文 C4 上 APT 的 CE 从 4.279 升到 4.650（+0.371 nats），25.7% 位置的 top-1 预测发生翻转。
   - 同样的测量在对照组上差值恰好为 0。
3. **此前观察到的"APT 在 HLBD pair CE 上领先"是泄漏造成的假象。** 只在答案 token 上计算时，APT 的 teacher-forcing CE 是 0.286，仍差于对照组的 0.163；换成生成时 CE，APT 进一步升到 0.337。
4. **"自生成"在当前实现中并不改变注意力权重。** 新版自生成分支在数学上等价于一个按序列统计量门控的低秩线性旁路（命题 1）。这与 2025-12 旧版 APT 直接变换注意力分数的设计有本质不同（第 6 节）。

本研究只用了一个随机种子、一个规模，而且 APT 与对照组同时有七处结构差异，因此**不是消融实验**。第 8 节给出了把这些差异逐一拆开所需的消融方案。

---

## 1 引言

APT 的设计主张：在标准 Transformer 之上加入一组"自生成"机制，提升表示能力和训练稳定性。具体包括：自生成注意力、左旋平滑残差（LeftSpin）、DBC-DAC 梯度稳定，以及 RMSNorm、SwiGLU 等现代组件。要检验这一主张，至少需要三样东西：

- **(a)** 一个与之除架构外完全相同的基线；
- **(b)** 在训练分布之外的留出数据上测量；
- **(c)** 测量方式与模型的真实使用方式（自回归生成）一致。

本文的贡献：

- 用统一记号把 APT 当前实现与标准 Transformer 形式化，指出两者的全部差异点（§2），并逐条分析 APT 组件的实际效应（§2.3–2.6）。
- 一组受控对比实验（§3–4）。
- 发现并量化了 APT 自生成门控的因果泄漏，给出与模型生成过程严格一致的测量方法（§5）。
- 对 2025-12 旧版 APT 注意力的形式化分析，以及把旧权重迁移到新架构的"权重自映射"案例（§6）。

---

## 2 架构形式化

记号：输入 token 序列 $t_{1..T}$，模型维度 $d=512$，头数 $H=8$，每头维度 $d_h=64$，层数 $L=4$，词表 $|V|=65536$。$E\in\mathbb{R}^{|V|\times d}$ 为嵌入矩阵；两种模型都让输出投影与嵌入共享权重。$\mathrm{PE}$ 为正弦位置编码。

### 2.1 对照组：Annotated Transformer（decoder-only，pre-LN）

$$
h^{(0)}_t = \sqrt{d}\,E[t_t] + \mathrm{PE}_t
$$

$$
\begin{aligned}
a^{(\ell)} &= h^{(\ell-1)} + \mathrm{MHA}\big(\mathrm{LN}(h^{(\ell-1)})\big)\\
h^{(\ell)} &= a^{(\ell)} + W_2\,\mathrm{ReLU}\big(W_1\,\mathrm{LN}(a^{(\ell)})\big),\qquad W_1\in\mathbb{R}^{2048\times 512}
\end{aligned}
$$

$$
p(t_{s+1}\mid t_{\le s}) = \mathrm{softmax}\big(E\,\mathrm{LN}(h^{(L)}_s)\big)
$$

- $\mathrm{MHA}$ 是标准缩放点积注意力，用因果掩码保证位置 $s$ 只看到 $t_{\le s}$。
- $\mathrm{LN}$ 采用原文写法：无偏标准差，$\epsilon$ 加在标准差上。
- 初始化为 Xavier；dropout 为 0.1。
- 实现见 `apt/model/architectures/annotated_transformer.py`，注意力计算用 SDPA，数值上与原文的 `attention()` 相同。

**因果性**：所有跨位置的计算只发生在带因果掩码的注意力里，因此 $\partial\,\mathrm{logit}_s/\partial t_{u}=0$ 对所有 $u>s$ 成立。§5 的数值实验也验证了这一点。

### 2.2 APT（当前实现，`decoder_only=True` 路径）

quickcook 以默认配置构造 APT（`create_model` 只传入维度、头数、层数、序列长度），实际生效的组件如下：

$$
h^{(0)}_t = \sqrt{d}\,E[t_t] + \mathrm{PE}_t
$$

$$
\begin{aligned}
a^{(\ell)} &= \mathrm{RMSNorm}\Big(\mathcal{R}_{\text{attn}}\big(h^{(\ell-1)},\ \mathrm{AutoAttn}(h^{(\ell-1)})\big)\Big)\\
h^{(\ell)} &= \mathrm{RMSNorm}\Big(\mathcal{R}_{\text{ffn}}\big(a^{(\ell)},\ \mathrm{SwiGLU}(a^{(\ell)})\big)\Big)
\end{aligned}
$$

$$
p(t_{s+1}\mid\cdot) = \mathrm{softmax}\big(E\,\mathrm{RMSNorm}(h^{(L)}_s)\big)
$$

其中：

- **post-LN**：归一化放在残差相加**之后**（对照组为 pre-LN）。最后一层之后还有一个 `decoder_norm`，因此最终输出经过了两次归一化。
- **SwiGLU**：$\mathrm{SwiGLU}(x)=W_3\big(\mathrm{SiLU}(W_a x)\odot W_b x\big)$，隐层宽度取配置默认 `d_ff=3072`（对照组是 ReLU，隐层 2048）。
- **$\mathcal{R}$ 是左旋平滑残差**（§2.4）。训练时是带门控的残差，推理时退化为 $u+\Delta u$。
- **AutoAttn 是自生成注意力**（§2.3）。
- **DBC-DAC 梯度钩子**（§2.5）：本次训练时 `use_dbc_dac` 的配置默认值为 True，因此所有参数都注册了梯度钩子（2026-12-10 起默认改为 False，见 §2.5）。
- **未使用的编码器参数**：模型同时构造了 4 层编码器和每层的交叉注意力，这些参数在 decoder-only 路径中不参与计算。

**表 1　参数统计**

| 模型 | 总参数 | LM 路径实际使用 | 其中嵌入 | 非嵌入 |
|---|---:|---:|---:|---:|
| APT | 85.60M | 57.21M | 33.55M | **23.65M** |
| 对照组 | 46.23M | 46.23M | 33.55M | **12.68M** |

每层非嵌入参数的构成：

- **APT（约 5.91M/层）**：
  - QKV 融合投影 0.79M、输出投影 0.26M；
  - 自生成分支 $U,V,W_g$ 共 0.135M；
  - SwiGLU 4.73M。
- **对照组（约 3.15M/层）**：注意力 1.05M、FFN 2.10M。

**APT 在 LM 路径上的非嵌入参数和每 token FLOPs 都约为对照组的 1.87 倍。** 这一点是解读后文结果的前提：如果 APT 输了，原因不可能是容量不足。

### 2.3 自生成注意力：一个门控低秩线性旁路

设层输入为 $x\in\mathbb{R}^{T\times d}$，标准注意力输出（合并各头之后、输出投影之前）为 $A(x)$。实现为（`AutopoieticAttention.forward`）：

$$
\mathrm{AutoAttn}(x) = W_o\Big[A(x) + \alpha\tanh(\tau)\,\mathrm{merge}_h\big(g_h\cdot (x U^\top V^\top)_{[h]}\big)\Big] + b_o
$$

$$
g = \sigma\big(W_g\,\overline{x} + b_g\big)\in(0,1)^H,\qquad \overline{x}=\frac1T\sum_{u=1}^{T}x_u
$$

- $U\in\mathbb{R}^{r\times d}$、$V\in\mathbb{R}^{d\times r}$，秩 $r=d/\text{sr\_ratio}=128$。
- $\alpha=0.1$；$\tau$ 可学习。训练后各层的 $\alpha\tanh\tau$ 依次为 0.0976 / 0.0915 / 0.0847 / 0.0911。
- $(\cdot)_{[h]}$ 表示取第 $h$ 个头对应的 64 维切片。

**命题 1（自生成分支不改变注意力权重）**
注意力概率矩阵 $\mathrm{softmax}(QK^\top/\sqrt{d_h})$ 与 $U,V,W_g,\tau$ 无关。自生成分支对输出的贡献是

$$
\Delta(x)_s = \alpha\tanh(\tau)\;W_o\,\mathrm{diag}(g\otimes\mathbf 1_{d_h})\,V U\,x_s,
$$

即对每个位置的输入 $x_s$ 做同一个线性映射。这个映射的秩不超过 128，门控对整条序列共享。因此它等价于一个**序列级门控的低秩线性残差适配器**，没有"注意力自生成"的语义。代码注释里的"自生成扰动"是对输出的扰动，不是对注意力分布的扰动。

**命题 2（门控破坏因果性）**
$\overline{x}$ 对所有 $T$ 个位置求和，因此对任意 $s<u$，有 $\partial\,\Delta(x)_s/\partial x_u = \alpha\tanh\tau\,W_o\,\mathrm{diag}\big(\partial g/\partial x_u\big)VUx_s \neq 0$。

在 teacher-forcing 下，位置 $s$ 的输出依赖未来 token $t_{u>s}$。泄漏的信息带宽是每层每头 1 个标量（共 $L\times H=32$ 个），但优化器会主动利用这条通道（§5）。

生成时，`generate_lm` 不使用 KV 缓存，每一步对整个前缀重算。此时 $\overline{x}$ 是对当前前缀的均值，前缀里所有位置共用这一个门控值。这与训练时"整个 512 长度文档的均值"分布不同，是第二重训练/推理不一致。

### 2.4 左旋平滑残差：训练期近似恒等，推理期关闭

LeftSpinStep 把 $u'=u+\Delta u$ 替换为 $u'=u+g(\phi)\,\Delta u$：

$$
s = \frac{\|\Delta u\|}{\|u\|} + w_2\,\frac{\big|\|\Delta u\|-\delta_{\text{prev}}\big|}{\|\Delta u\|+\delta_{\text{prev}}},\qquad
\phi_t = (1-\beta)\phi_{\text{prev}} + \beta\,\alpha\,\mathrm{softplus}(s-\tau),\qquad
g = \frac{1}{\sqrt{1+\phi^2}}
$$

APT 层用的参数为 $\alpha=0.1,\ \tau=1,\ \beta=0.7,\ w_2=0.5$。稳态下 $\phi^*=0.1\,\mathrm{softplus}(s-1)$，代入得：

| 尖点强度 $s$ | 1 | 2 | 5 |
|---|---:|---:|---:|
| 门控 $g$ | 0.9976 | 0.9915 | 0.928 |

也就是说，只有当子层更新量超过残差流范数的约 2 倍时，衰减才超过 1%。另外两点：

- `LeftSpinResidual(adaptive=True)` 在 `eval()` 下直接返回 $u+\Delta u$，因此推理时它**完全不起作用**。
- $\phi_{\text{prev}}$ 和 $\delta_{\text{prev}}$ 是跨 batch 共享的 0 维 EMA 缓冲区，使样本的输出依赖前一个 batch 的统计量（批间耦合），只是数值很小。

**结论**：在当前超参下，左旋平滑在训练期近似恒等，在推理期关闭。它对结果的影响预计远小于 §2.3 的泄漏和 §2.6 的结构差异。上表的 $g$ 值是解析推导，未在训练中实测；若要确认，可以记录 `get_smooth_ratio()` 和门控分布。

### 2.5 DBC-DAC 梯度钩子：随机梯度替换

> **更正（2026-12-10）**：本次训练所用的实现有 bug：低秩重构多乘了一次奇异值，且宽矩阵走左投影，行缩放 $D$ 抵消不掉。实测它会把梯度放大约 $10^2$–$10^4$ 倍，再经全局裁剪，其余各层当步几乎不更新。24 层小模型对照（1500 步，2 个种子）中，只去掉该钩子，验证 loss 由约 6.9 降到 3.37；4 层由 3.63 降到 3.29（1 个种子）。因此本文 APT 一侧的结果很可能被它拖累，尚未重训验证。公式已修正，并默认关闭。

对每个元素数 ≥150,000 的参数张量，每次反向传播以 5% 的概率把梯度 $G$ 替换为 $\hat G = \mathrm{diag}(D)\,\mathrm{LR}_r\big(\mathrm{diag}(D)^{-1}G\big)$：

- $D$ 是行和（带符号，下限为阈值）；
- $\mathrm{LR}_r$ 是秩为 $r\approx0.1\min(m,n)$ 的随机投影近似。

元素数较少的张量只做 `nan_to_num`。这是一种**随机的有偏梯度扰动**，没有收敛性保证。在 Adam 之下，它在 5% 的步上把大矩阵的更新方向限制在一个低秩子空间里。本研究没有单独测量它的贡献（见 §8）。

### 2.6 差异汇总

| # | 维度 | 对照组 | APT | 是否影响因果性 |
|---|---|---|---|---|
| 1 | 归一化位置 | pre-LN | post-LN，外加一个最终归一化 | 否 |
| 2 | 归一化类型 | LayerNorm（原文写法） | RMSNorm | 否 |
| 3 | FFN | ReLU，隐层 2048 | SwiGLU，隐层 3072 | 否 |
| 4 | 注意力 | 标准 MHA | 标准 MHA + 序列门控低秩旁路 | **是**（命题 2） |
| 5 | 残差 | 恒等 | 左旋门控（训练期 ≈ 恒等，推理期关闭） | 否，但引入批间耦合 |
| 6 | 梯度 | 原样 | DBC-DAC 随机低秩替换 | 否 |
| 7 | 参数量 | 12.68M（非嵌入） | 23.65M（非嵌入） | — |

两者相同的部分：嵌入乘 $\sqrt d$、正弦位置编码、共享输出嵌入、dropout 0.1。

---

## 3 实验设置

| 项 | 设定（两组完全相同，只有 `--model-arch` 不同） |
|---|---|
| 数据 | quickcook cook2 默认配比：C4 / Chinese-C4 / FineWeb / HLBD 课程数据。HLBD 使用已剔除留出概念的 `stage2/HLBD_train.json` |
| 分词器 | 自适应字节级 BPE，词表 65,536（`qc_cook2/tokenizer.json`） |
| 规模 | d=512，H=8，L=4，序列长度 512，batch 32 |
| 优化 | lr 6e-4，quickcook 默认调度，100,000 步，共 1.638B token，随机种子相同 |
| 硬件 | 同一张 B200，两组**并行**训练 |
| 修复前提 | DataLoader 多 worker 分片修复已生效，各 worker 读到的数据不再重复 |

评估协议：

- **E1 留出 CE**：C4 en `validation` 拆分前 200 篇，以及 `pleisto/wikipedia-cn-20230720-filtered` 前 200 篇（长度 >200 字符，截断到 512 token）。两组都没有训练过这两份数据。
- **E2 生成时 CE**：每篇随机抽 24 个位置 $s$，只用前缀 $t_{\le s}$ 做前向，取最后一个位置的分布。这和 `generate_lm` 的计算逐位相同（§5）。
- **E3 HLBD 映射**：训练集内和留出集（训练中从未出现的概念）各抽 400 条做贪心解码，按任务类型统计精确匹配率和字符 F1。
- **E4 定性**：新组合泛化，以及开放续写（采样）。

---

## 4 结果

### 4.1 训练曲线

训练日志中的 loss（两组用同一个训练器、同一口径；teacher-forcing，因此 APT 的数值包含泄漏收益），取 1000 步窗口均值：

| 窗口起点（步） | 0 | 10k | 30k | 50k | 70k | 90k | 98k |
|---|---:|---:|---:|---:|---:|---:|---:|
| APT | 10.162 | 5.312 | 4.848 | 4.657 | 4.522 | 4.444 | 4.429 |
| 对照组 | 10.214 | 4.786 | 4.457 | 4.352 | 4.277 | 4.222 | 4.208 |

- 对照组在约 **34k 步**时达到 APT 第 100k 步的训练 loss，**样本效率约为 APT 的 3 倍**。
- 由于 APT 的训练 loss 本身被泄漏压低，真实差距比这张表显示的更大。

### 4.2 留出困惑度：teacher-forcing 与生成时

**表 2**　E1/E2，同一批位置（`leakcheck.py`，fp32，关闭 TF32）

| 数据集 | 位置数 | APT TF-CE | APT 生成 CE | Δ（泄漏） | APT top-1 翻转 | 对照 TF-CE | 对照 生成 CE | 对照 翻转 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 英文 C4 | 2400 | 4.279 | **4.650** | +0.371 | 25.7% | 4.075 | 4.075 | 0.0% |
| 中文维基 | 2400 | 5.818 | **6.114** | +0.296 | 23.6% | 5.278 | 5.278 | 0.0% |
| HLBD 训练集内（仅答案） | 667 | 0.327 | 0.419 | +0.092 | 2.1% | 0.187 | 0.187 | 0.0% |
| HLBD 留出集（仅答案） | 678 | 0.286 | 0.337 | +0.051 | 0.7% | 0.163 | 0.163 | 0.0% |

换算成困惑度（以生成 CE 计）：

| 数据集 | 对照组 | APT | 倍数 |
|---|---:|---:|---:|
| 英文 C4 | 58.9 | 104.6 | 1.78× |
| 中文维基 | 196 | 452 | 2.31× |

`evalcmp.py` 用全部 token 的 teacher-forcing 测量，结果一致：

| 数据集 | 对照组 CE / 困惑度 | APT CE / 困惑度 |
|---|---|---|
| 英文 C4 | 4.061 / 58.0 | 4.274 / 71.8 |
| 中文维基 | 5.300 / 200 | 5.778 / 323 |

### 4.3 HLBD 映射（贪心精确匹配）

**表 3**

| 任务类型 | APT 集内 | 对照 集内 | APT 留出 | 对照 留出 |
|---|---:|---:|---:|---:|
| 概念→中文 | 56.3% | 77.5% | 54.7% | 75.0% |
| 英文→中文 | 23.1% | 30.8% | 11.8% | 35.3% |
| 拼音→中文 | 58.1% | 77.4% | 43.6% | 66.7% |
| 中文→英文 | 91.4% | 100% | 75.0% | 94.4% |
| 概念→句法结构 | 51.7% | 100% | 63.6% | 93.9% |
| 概念→英文 / 日文 / 字卡 / 短语 / 拼音 / 韩文 | 90.5–100% | 95.7–100% | 86.2–100% | 89.7–100% |
| **总计（n=400）** | **75.8%** | **86.5%** | **72.2%** | **85.2%** |
| 字符 F1 总计 | 0.821 | 0.938 | 0.821 | 0.922 |

- 差距集中在需要**生成中文长句**的任务上（概念/英文/拼音→中文、句法结构）。
- 对于输出短、模板化的任务（→英文、→日文），两者都接近饱和。

`evalcmp.py` 还报告了"HLBD pair CE"（整段文本、teacher-forcing）：APT 1.524 优于对照组 1.736。**这与表 3 和表 2 的结论相反，原因见 §5.3。**

### 4.4 定性观察

- **跑题续写**：APT 有时把下一个任务的模板接着写下去。例如对"拼音: wǎn shàng jù huì -> 中文:"，APT 输出"记得晚上 jù huì -> 英文: Have a party in the evening"，对照组给出了标准答案。这与表 3 中 APT 长输出任务掉分一致。
- **新组合泛化**：两者表现接近（如"慢慢写作业 → Do homework slowly"）。两者也都犯同类错误（如"开心地打篮球 → Play basketball"漏掉副词）。
- **开放续写**：在这个规模（4 层，1.6B token）下两者都不具备可用的知识能力。两者的文本都是"流畅但空洞"，APT 的中文续写语法断裂更明显。

### 4.5 效率

| | APT | 对照组 |
|---|---:|---:|
| 并行训练时吞吐 | 133.3k tok/s（9.88 step/s） | 213.3k tok/s（15.63 step/s） |
| APT 单独占用 GPU 时（对照组结束后） | 178.9k tok/s | — |

由于前期两组共享 GPU，吞吐比例 1.60× 只能作为参考，但方向与 1.87× 的 FLOPs 比一致。

---

## 5 因果泄漏的测量与影响

### 5.1 测量方法

对因果模型 $f$ 有 $f(t_{1..T})_s = f(t_{1..s})_s$。我们比较两种 CE：

- **TF-CE**：用 $f(t_{1..T})_s$ 计算，即训练和常规评估的算法；
- **生成 CE**：用 $f(t_{1..s})_{s}$ 计算，即 `generate_lm` 每一步的真实计算。

两者之差就是模型对 $t_{>s}$ 的依赖程度。

健全性检查：

- 对照组在 6,145 个位置上的差值恰好为 0.000，top-1 翻转率为 0%。
- 在随机初始化的小模型上（`causal_test.py`）：
  - APT 默认配置改动未来 token 后，过去位置的 logits 会改变；
  - 把 $V$ 置零或设 `use_autopoietic=False` 后，变化恰好为 0；
  - 对照组的变化恰好为 0。

这把泄漏源唯一地定位到了自生成门控。

### 5.2 泄漏的规模

- **长文档**：英文 C4 上泄漏让 CE 降低 0.371 nats，中文维基上降低 0.296 nats；约 1/4 位置的 top-1 预测依赖未来信息。
- **HLBD 答案 token**：泄漏量较小（+0.05 至 +0.09）。答案在提示给定后几乎是确定的，未来信息带来的额外收益有限。

带宽只有 32 个标量的通道能带来 0.37 nats 的收益，说明门控 $g$ 编码了"这篇文档整体是什么"这类主题和语言信息。这类信息对预测文档开头的 token 尤其有价值。

### 5.3 "HLBD pair CE"假象的解释

evalcmp 的 pair CE 覆盖整条"提示 + 答案"，所以提示部分（如"概念: 悄悄迎新 -> 英文:"）也计入 CE。预测提示 token 本身很难，但泄漏门控能从序列后半段的答案内容中得到提示的主题信息。

只看答案 token 时，APT 的 teacher-forcing CE 就已经不如对照组（0.286 vs 0.163）。**此前 APT 在 pair CE 上的领先完全来自对提示部分的泄漏收益。**

### 5.4 对此前结论的影响

用 teacher-forcing loss 或 CE 判断 APT 优劣的已有结论都需要重新审视，包括：

- 训练日志；
- quickcook 的 loss landscape；
- 用 `m(input_ids=...)` 整段前向计算的各类 CE 评估。

只有贪心或采样生成得到的指标（如表 3 的精确匹配率）不受影响。

**修复建议**（第一种已于 2026-12-11 实施，见 §5.5）：

- 把门控改为因果累积均值 $\overline{x}_s=\frac1s\sum_{u\le s}x_u$，每个位置一个门控；
- 或者改为逐 token 门控 $g_s=\sigma(W_g x_s)$。

两者都能在 $O(T)$ 内实现，并与 KV 缓存兼容。修复后需要重新训练。

### 5.5 修复（2026-12-11）

**改动**（`8c11471`）：

- decoder 的自生成门控和 MoE shared_expert 的融合门控（`MoEFFN.shared_gate`，本研究未启用 MoE，但有同样的问题）都改为累积均值，每个位置一个门控。encoder 是双向的，保持整段均值。
- 新增配置 `autopoietic_gate`：`"causal"`（默认）或 `"mean"`（旧算法）。
- 门控方式随权重保存（`causal_gate_flag`）。没有该标记的旧检查点加载后自动沿用旧算法。本文的 `cmp_apt`、57M、b430、1B 检查点改动前后输出逐位一致，所以本文的数字仍可复现。
- 修复后，改动未来 token 时前面位置的 logits 变化恰好为 0，整段前向与逐前缀前向一致（`tests/test_causal_gate.py`）。

**新的观测**（都是修复前训练的模型；同样用 §5.1 的方法，比较同一位置的 TF-CE 与生成 CE）：

| 模型 | TF-CE | 生成 CE | 说明 |
|---|---|---|---|
| 57M stage1（`apt_cook2` 100k 步）| 4.70 | 4.91 | 留出 C4 / 中文 C4 / FineWeb，第 64 / 128 / 256 / 384 位 |
| 1B stage1（50k 步）| 9.49 | 9.49 | 第 32 / 64 / 128 / 200 位，256 个位置；1B 已塌缩，没有用上这条通道 |
| HLBD 游乐场 6 层 d256，70 轮，未见过的算术题答案 | 0.0065 | 4.57 | 训练时短样本补齐到约 200 长 |

游乐场一例说明，在短样本、补齐多的数据上，模型几乎可以完全靠门控读出答案：训练 loss 降到 0.001，但训练集内的 `8 × 8` 生成答 `18`。

**修复后的对比**（游乐场，同样的数据划分与配置，第 30 轮，未见过的样本逐字全对；1 个种子，两次跑在不同 GPU 上）：

| 任务 | 旧门控 | 累积均值门控 |
|---|---|---|
| HLBD Full 多语言映射 | 91.6% | 95.6% |
| 中文词 → 英文 | 89.1% | 97.8% |
| 算术 / 几何 / 物理 | 3.2% / 0% / 0% | 2.1% / 2.3% / 0% |

修复后 TF-CE 与生成 CE 完全相同，训练 loss 停在 0.17 左右（题目 token 本身不可预测），不再出现 0.001 这类假象。计算类任务仍然学不会，说明泄漏不是唯一原因。

**旧版注意力**：`apt_model_lite.py`（`--model-arch apt-lite`）仍是 §6.1 那种注意力分数变换。它除了用全局统计量，还把 bool 掩码当数值加到分数上：`forward_lm` 传的 causal 掩码是 True=遮掉，于是未来位置反而 +1 分，随机初始化时约 74% 的注意力落在未来 token 上。2026-12-11 一并修复（`85d59c8`，同样随权重保存标记，旧检查点沿用旧算法）。3 层小模型在中文词 → 英文上各训练 1500 步，未见过样本的生成全对由 0/46 升到 43/46。

---

## 6 旧版 APT（2025-12）：注意力分数变换与权重自映射

### 6.1 旧版自生成注意力的形式

旧版（`git show ae8c5e3:apt_model/modeling/apt_model.py`）对注意力分数 $S_h = Q_hK_h^\top/\sqrt{d_h}$ 做如下变换（每个样本单独处理）：

1. **截断与头平均**：$\bar S=\frac1H\sum_h \mathrm{clip}(S_h,\pm15)$。
2. **1×1 卷积网络**：$A=\mathrm{clip}\big(\mathrm{Conv}_2(\mathrm{ReLU}(\mathrm{clip}(\mathrm{Conv}_1(0.05\,\mathrm{clip}(\bar S,\pm8)),\pm5))),\pm5\big)$。这里的 $\epsilon=10^{-6}$ 被 clamp 成 0.05；`sr_layernorm` 有参数，但没有被调用。
3. **泰勒项与模糊熵**：
   - 泰勒项 $\mathcal T=\mathrm{clip}(1+2.5A,\ 0.5,\ 1.5)$；
   - 模糊熵权重 $F=\mathrm{softmax}_{\text{row}}\big(3\cdot(-P\log P)\big)$，其中 $P=\mathrm{softmax}(\bar S)$；
   - 组合 $Z=\sigma(\mathcal T)\odot F$。
4. **能量平衡与标准差匹配**：
   - $Z\leftarrow \gamma Z$，$\gamma=\mathrm{clip}(\|\bar S\|_F/\|Z\|_F,\ 0.8,\ 1.2)$；
   - 再与 $\bar S$ 按熵相关的比例 $\rho\in[0.4,0.8]$ 混合：$Z' = (1-\rho)\,\mathrm{std\_scale}(Z) + \rho\,\bar S$。
5. **自适应温度**：用整矩阵的分位数 $q_{75}-q_{25}$ 计算温度 $\tau_{\text{ad}}\in[1,2]$，$Z'\leftarrow Z'/\tau_{\text{ad}}$。
6. **恢复头特异性（只保留 0.2 倍）**：$\tilde S_h=\mathrm{clip}(Z' + 0.2\,(S_h-\bar S),\ \pm15)$。
7. **重新加上掩码**：加上因果掩码后 clip 到 $[-30,30]$，再做 softmax。

形式化后可以看到以下性质：

- **(i) 头的同质化**：各头的独有成分只保留 0.2 倍，主体 $Z'$ 由所有头共享。8 个头实际上近似于"1 个共享模式 + 8 个弱扰动"。
- **(ii) 非因果、依赖长度**：$\|\cdot\|_F$、均值、方差、分位数都在整个 $T\times T$ 矩阵上计算，被掩码的位置先被 clamp 到 −15，也参与统计。因此位置 $s$ 的输出依赖序列总长度和未来位置。
- **(iii) 掩码失效**：key padding 的 $-\infty$ 被 clamp 成 −15 后进入变换，之后没有被恢复（只有 attn_mask 被重新加上），所以 padding 位置会分到注意力。因果掩码也只恢复到 −30，而不是 $-\infty$。
- **(iv) 计算低效**：逐样本的 Python 循环、逐头 clone，以及大量 `.item()` 同步。在 §6.2 的转换评估中（d=256、T<64、batch 1），教师与学生交替前向平均每次约 37 ms，其中绝大部分耗时在旧版教师；新版学生的前向是常规 SDPA 计算。

### 6.2 权重自映射：把旧 checkpoint 迁移到新架构

旧版 HLBD 模型（`超天酱core.pt` = `tests/saved_models/hlbd_model_20251217_165158.pt`，encoder-decoder 结构，d=256、3+3 层、字符词表 5000）用当前代码加载时，只有约 1/3 的权重能对上。剩下的被随机初始化，chat 输出为空。我们实现了 `apt/trainops/checkpoints/convert_hlbd_legacy.py`，分两步：

1. **直接映射**（逐参数，数学等价）：
   - q/k/v 拼接成融合的 `qkv_proj`。交叉注意力在新代码中按 `[:C]/[C:2C]/[2C:]` 切片，同样等价。
   - `linear1/2` 映射到 `ffn.dense_ffn.0/3`；嵌入、范数、`tau` 原样复制。
   - 新模型配置为 LayerNorm + GELU dense FFN + 普通残差 + post-LN + 不缩放嵌入。为此新增了 `scale_embedding` 开关：旧模型训练时没有乘 $\sqrt d$，而输出层与嵌入共享权重，无法靠改权重来补偿。
   - 新版自生成分支的 $V$ 置零。
   - 结果：新模型 142 个张量全部有来源，旧模型只剩 `sr_conv1 / sr_layernorm / sr_conv2`（54 个张量）无对应。
2. **自映射校准**（蒸馏）：
   - 教师是 git 中旧版代码加载的原模型，学生是映射后的新架构模型；目标是最小化 $\mathrm{KL}(p_{\text{教师}}\,\|\,p_{\text{学生}})$。
   - 由于性质 (ii)，旧解码器在位置 $s$ 的输出会随序列总长变化，所以教师目标**逐前缀计算**：位置 $s$ 的目标等于教师只看前缀时最后一个位置的分布，也就是生成时真正用到的那个分布。
   - 不同长度的样本不 padding 拼批（性质 (iii) 会让 padding 改变教师输出），只把等长样本放进同一批。

60 个留出 prompt 上，每个 prompt 续写 24 步：

| 阶段 | 逐步 top-1 一致 | KL | 贪心续写逐字相同 | 逐字相同前缀比例 |
|---|---:|---:|---:|---:|
| 仅直接映射 | 69.4% | 0.0145 | 0% | 8.3% |
| 校准（教师 top-64 截断再归一化） | 85.3% | 2.331 | 0% | — |
| **校准（完整分布 KL，30 轮）** | **96.9%** | **0.00003** | **38.3%** | **43.9%** |

校准数据共 3,715 条序列、79,368 个位置：

- 训练 prompt 上教师的贪心续写和采样续写；
- HLBD 标准答案路径。

教师是旧代码，每个样本、每个头都有 Python 循环，单进程时卡在 CPU 单核上。转换器的 `--workers N` 把 prompt 分片给 N 个进程，默认在 CPU 上单线程运行：

- 在 B200 上，旧教师单线程 CPU 前向约 13 ms/次。
- 64 个进程共用一张 GPU 时（没有 MPS），只能分时执行，单次前向退化到约 500 ms。

在 B200 上用 128 个 CPU 进程，教师目标生成从单进程估计的约 47 分钟降到 436 秒；整个转换约 12 分钟。转换后的文件用 `python -m apt_model chat --model-path` 可以严格加载（没有兼容模式告警），并能正常对话。

截断版的问题：教师分布非常平（训练 loss 5.78），top-64 之外还有可观的概率质量。截断后重新归一化让目标比教师更尖锐，学生被训练得过度自信，于是 top-1 一致率上升而 KL 恶化。已改为完整分布 KL。另外，在这么平的分布上，贪心续写对微小差异极其敏感，"逐字相同"这个指标过于苛刻，因此另加了"逐字相同前缀比例"作为补充。

定性上，旧模型以 apt chat 的方式解码（编码器输入 `[BOS]+字符+[EOS]`，解码器从 `[BOS]` 开始，贪心）时，对几乎所有输入都给出同一串续写"?wrvvve愛しるるしし…"，基本不依赖输入。这与它在旧测试脚本中"一直回答爱爱爱"的现象一致，也与性质 (i)(ii) 的预期相符：头同质化，加上全局统计量把注意力推向均匀分布，削弱了解码器对编码器内容的选择性。截断校准后的学生输出"?sr랑vv?愛しるるしし…"，主体模式一致，前几个字符不同。完整分布校准后，学生输出"?wvvvve愛しるるしし…"或与教师逐字相同。剩下的分歧几乎都出在第 2–3 个字符：教师在这里几个候选字的概率几乎相等（KL 已经接近 0），argmax 对极小的数值差异很敏感。

这个案例从另一个角度说明了 §6.1 的结论：旧版的注意力变换无法用新版的参数化表达。直接映射只能保住 69% 的 top-1 行为，剩下的需要靠函数层面的蒸馏去逼近。

---

## 7 讨论

**容量不是瓶颈。** APT 的非嵌入参数和 FLOPs 是对照组的 1.87 倍，却在因果指标上全面落后，样本效率约为对照组的 1/3。可能的原因包括（需要 §8 的消融来区分）：

- **post-LN**：在只有 4 层、lr 6e-4、没有专门 warmup 设计的条件下，post-LN 的优化难度已有充分文献（Xiong et al., 2020）。APT 还在最后一层后叠加了一次归一化。
- **训练目标被泄漏"污染"**：模型把部分容量用于利用未来信息的门控通道，而这条通道在生成时不可用，且分布不同。表 2 中 25% 的 top-1 翻转率说明，模型有相当一部分预测依赖这条通道。
- **DBC-DAC 的随机低秩梯度替换**：对优化可能是负贡献。
- **SwiGLU**：在同等参数下通常优于 ReLU（Shazeer, 2020），所以它大概率不是 APT 落后的原因，反而可能掩盖了其他组件的负面影响。

**"自生成"名实不符。** 新版 APT 的"自生成注意力"在数学上不改变注意力分布（命题 1）。旧版确实改变了注意力分布，但通过头同质化（0.2 倍头特异性）和非因果的全局统计实现，后者在自回归设定下本身就是缺陷。两个版本都没有提供对"自生成"带来收益的实证支持。

**评估方法的教训。** 对任何含有序列级统计量（均值、范数、分位数、批统计）的架构，**必须**用逐前缀前向，或者等价的"未来扰动"测试，来验证 teacher-forcing 指标的有效性。本项目此前的 CE 和 loss 比较都缺少这一步。

---

## 8 局限性与建议的消融实验

**局限性**

- 单一随机种子；单一规模（4 层，d=512，1.6B token）；没有置信区间。表 3 每格 n 为 23–71，单格差异小于约 10 个百分点时不宜解读。
- APT 与对照组同时存在七处差异（表 §2.6），本研究只能说明"整体上 APT 更差"，不能把差距归因到具体组件。
- 两组前期共享 GPU，吞吐比较受干扰。
- 左旋平滑的门控值是解析推导，没有实测。

**建议的消融**（每项从 APT 出发只改一处，3 个种子，同等 token 量）

1. 门控因果化（累积均值或逐 token 门控）→ 量化泄漏修复后的真实 CE。（累积均值已实施，见 §5.5；本研究这一规模的重训尚未做。）
2. `use_autopoietic=False` → 量化自生成分支本身的净贡献。
3. post-LN → pre-LN。
4. `use_dbc_dac=False`。
5. `use_left_spin=False`（预计无差别，可以作为验证 §2.4 的对照）。
6. SwiGLU-3072 → ReLU-2048（对齐对照组参数量）。
7. 对照组 + SwiGLU（检验对照组的优势是否在更强的 FFN 下依然保持）。

---

## 附录 A　复现

```bash
# 训练 (B200 上的 run_cmp.sh; 两组只有 --model-arch 不同)
python3 -m apt.trainops.scripts.pretrain_quickcook --output-dir /workspace/cmp_apt --model-arch apt \
  --d-model 512 --num-heads 8 --num-layers 4 --max-seq-len 512 --batch-size 32 --max-steps 100000 \
  --lr 6e-4 --save-interval 10000 --log-interval 100 --no-distributed --disable-anomaly-detection \
  --tokenizer-path qc_cook2/tokenizer.json --hlbd-path stage2/HLBD_train.json
#   对照组: --output-dir /workspace/cmp_ctrl --model-arch annotated-transformer

# 评估
python3 evalcmp.py cmp_apt/checkpoint_step_100000.pt qc_cook2/tokenizer.json cmp_apt stage2/HLBD_train.json stage2/HLBD_holdout.json
python3 leakcheck.py cmp_apt/checkpoint_step_100000.pt cmp_ctrl/checkpoint_step_100000.pt qc_cook2/tokenizer.json \
  stage2/HLBD_train.json stage2/HLBD_holdout.json

# 旧 checkpoint 转换
python -m apt.trainops.checkpoints.convert_hlbd_legacy --input <旧.pt> --output <新.pt>
```

`evalcmp.py`、`leakcheck.py`、`causal_test.py`、`losscurve.py` 目前在会话的临时目录和 B200 的 `/workspace` 下，尚未纳入仓库。

## 附录 B　参考文献

- Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
- Rush, A. (2018). *The Annotated Transformer.* https://nlp.seas.harvard.edu/2018/04/03/attention.html
- Xiong, R. et al. (2020). *On Layer Normalization in the Transformer Architecture.* ICML.
- Shazeer, N. (2020). *GLU Variants Improve Transformer.* arXiv:2002.05202.
- Zhang, B. & Sennrich, R. (2019). *Root Mean Square Layer Normalization.* NeurIPS.

## 附录 C　本研究涉及的代码改动（未提交）

| 文件 | 改动 |
|---|---|
| `apt/model/architectures/annotated_transformer.py` | 新增：对照组实现 |
| `apt/trainops/scripts/pretrain_quickcook.py` | 注册 `annotated-transformer`；smollm / 中文知识源；低分片数据源本地重分片 |
| `apt/model/architectures/apt_model.py` | 新增 `scale_embedding` 开关（默认 True，行为不变） |
| `apt/trainops/checkpoints/checkpoint.py` | HLBD 格式按 seq2seq 加载；遇到旧布局时报错并给出转换命令，不再静默随机初始化；透传结构开关 |
| `apt/trainops/checkpoints/convert_hlbd_legacy.py` | 新增：旧 checkpoint 的权重映射与自映射校准 |
