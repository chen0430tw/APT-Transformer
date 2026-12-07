# 协变 (Covariance)：反思驱动的可重组模块化

> 代码: `apt/model/layers/covariance.py` · 接入: `apt/model/architectures/apt_model.py`、`apt/trainops/scripts/pretrain_quickcook.py` · 测试: `tests/test_covariance.py`

## 1. 定义与代码的对应

协变的定义是：系统状态 S_t = (M_t, K_t, B_t)，反思 r_t = R(S_t, e_t)，协变 S_{t+1} = C(S_t, r_t)。
它作用在模块内、模块间、模块边界三个层次上；每次改动都要记录、复评，然后接受、修正或回退。
自生成负责提出新的处理方式，协变负责把它整合成可运行的自身结构。

| 定义 | APT 里的实体 | 代码 |
|---|---|---|
| M_t 模块 | 每层的注意力、自生成分支 (`auto_u/auto_v/auto_gate`)、FFN 或 FFN 专家 | `APTModel.decoder_layers[i]` |
| K_t 模块间连接 | 层间连接矩阵 c (L+1)×(L+1)：第 i 层输入 = Σ_j c[i,j]·h_j | `CovariantLinks` |
| B_t 模块边界 | FFN 怎么切成专家：dense / MoE、专家数、哪个专家对哪些 token | `upcycle_dense` / `split_expert` / `merge_experts` / `prune_expert` |
| e_t 经验 | 训练流开头取出的探针批次（不参与训练） | `CovarianceController.add_probe` |
| R 反思 | 在探针上用一阶 Taylor 重要度 \|⟨y, ∂L/∂y⟩\| 量出每个模块、连接、专家的作用，再算专家的路由份额和专家间输出相似度 | `Reflector.reflect` |
| C 协变 | 依据 r_t 提出改动，按优先级执行第一个不在冷却期的改动 | `CovarianceOperator` |
| 记录 / 复评 / 接受 / 修正 / 回退 | 每个改动立刻复评一次，过 `review_steps` 步再延迟复评一次 | `CovarianceController._apply` / `_review`，记录写入 `covariance_log.jsonl` |

**为什么 K 用层间连接矩阵：** 初值是单位阵，也就是只开对角线、系数为 1。这时前向与原模型逐位相同（测试 `test_identity_links_bit_exact`）。新开的连接系数从 0 开始，开启那一刻不改变函数，用多少由训练决定。

**为什么 B 用专家边界：** APT 本来就有 MoE FFN（`MoEFFN` + `TopKRouter`）。dense FFN 可以无损升级为两个专家：两个专家是原 FFN 的 ±ε 扰动拷贝，路由权重为 0，用 top-2 平均。之后 FFN 的边界就能继续拆分、合并、裁剪。

## 2. 三个层次的操作

| 层次 | 操作 | 触发条件 (反思证据) | 函数是否保持 | 计算量 |
|---|---|---|---|---|
| 模块内 | 路由噪声 `noise_std` 调整 | 路由份额的熵 < 0.6 时 ×1.5（加大探索）；> 0.95 时 ×0.8 | 训练期近似保持 | 不变 |
| 模块间 | `link_on` 开启连接 (r, c) | 关闭的连接 \|∂L/∂c\| ≥ `enable_ratio` × 对角梯度中位数 | **是**（系数从 0 开始） | 一次加权和 |
| 模块间 | `link_off` 关闭连接 | 非对角系数 \|c\| < `prune_coef` 且贡献 \|c·∂L/∂c\| < 1e-4 | 近似 | — |
| 边界 | `upcycle` dense → 2 专家 (top-2) | 该层 FFN 重要度在 dense 层中最高，且高于本层注意力（和自生成分支） | **近似**（误差 O(ε²)） | 该层 FFN ×2 |
| 边界 | `split` 拆分过载专家 | 专家路由份额 > `split_load`/E | 近似 | 不变 (top_k 不变) |
| 边界 | `merge` 合并冗余专家 | 两专家输出的平均余弦相似度 > `merge_sim` | 否 | 不变，参数减少 |
| 边界 | `prune` 裁剪闲置专家 | 专家路由份额 < `prune_load`/E（至少保留 2 个） | 否 | 不变，参数减少 |
| 边界 | `auto_off` 关闭自生成分支 | 自生成分支重要度 < `auto_off_ratio` × 本层注意力重要度 | 否 | 减少 |

**路由份额**指专家 e 在全部 token 上分到的路由权重之和除以 token 数，所有专家的份额加起来是 1。之所以不用选中次数：top_k ≥ E 时每个专家都会被选中，选中次数恒为 1/E，看不出路由器偏向哪个专家。冒烟训练里 2 专家、top-2 的层就是这种情况。

提案的优先级依次是：merge、prune、link_on、link_off、split、upcycle、auto_off。也就是先减冗余，再做保持函数的改动，最后才做增加计算量的改动。

## 3. 复评、接受与回退

1. **立刻复评**：改动后马上在探针上重算损失。上升超过 `immediate_tol`（默认 0.02 nats）就回退。
2. **延迟复评**：过 `review_steps` 步后再算一次探针损失，与"不改结构时的预期"比较。
   - 预期值按**累计学习率 τ = Σ lr** 外推，而不是按步数。用当前结构最近 3 次反思的探针损失，分别对 τ 和 ln τ 做线性拟合，各自外推到复评时的 τ，取两者的中点。斜率为正时按 0 计。
     - 按步数直线外推忽略了学习率衰减和"越降越慢"，会系统性高估不改结构时的下降，复评因此偏向回退。
     - 对 τ 线性仍不计减速（偏乐观），对 ln τ 线性减速过快（偏悲观），中点最接近实际。回测数据见 §8。
   - 当前结构下反思不到 `min_history`（默认 3）次时不提改动：外推需要趋势。接受或回退后趋势从新结构重新估计，所以两次改动之间至少隔几次反思。
   - 增加计算量的改动还要额外多降 `cost_coef × 相对计算量增量`。
   - margin = 实际损失 − (预期 − 额外要求)。
   - margin ≤ 0：**接受**，趋势从新结构重新估计。
   - 0 < margin ≤ `review_tol`：**修正**，多观察一个周期，只延长一次。
   - margin 更大：**回退**，恢复旧模块对象或旧连接，同步优化器。该改动在 `tabu_reflections` 次反思内不再提出。
3. 同一时间只有一个改动在观察期内；有挂起的改动时不做新的反思。

**记录**：`<output-dir>/covariance_log.jsonl`，每行一个事件。
- `reflect`：带完整证据。
- `intra`：模块内调整。
- `apply`：改动、原因、前后损失、新结构。
- `review`：预期（中点 `expected`，以及 `expected_tau` / `expected_ln_tau` 两个外推）、实际、margin、决定。

## 4. 结构保存与续训

- 当前结构保存在检查点的 `model_config["covariance_structure"]` 里，包括连接 mask、每层 dense/MoE、专家数、top_k、noise_std 和自生成开关。
- `--resume` 时，`main()` 先按该结构改造新建的模型（`apply_structure`），再加载权重。改造后的结构不加 `--covariance` 也能加载。
- 别的脚本加载协变检查点时用 `load_covariant_state(model, ckpt)`，它会先改结构、再严格加载。
- 优化器在结构改动后由 `sync_optimizer` 同步：
  - 复用的参数对象保留 AdamW 动量；
  - 被替换的参数连同状态一起删除；
  - 新参数加入对应的 decay / no_decay 组；
  - 组内按 `named_parameters()` 排序，这样 `--save-optimizer-state` 保存的状态在续训时能对上参数（测试 `test_optimizer_state_roundtrip_after_structure_change`；去掉排序，这个测试会失败）。
- 层间连接系数 `covariant_links.coef` 放在 no_decay 组，不会被 weight decay 衰减向 0。
- 检查点在改动观察期内保存时（例如训练恰好在观察期结束），结构描述里带 `pending`。续训时会警告：这个改动没有复评，旧模块也不在检查点里，只能沿用改动后的结构。想避免的话，让 `--max-steps` / `--save-interval` 避开观察期。
- 从没有连接的检查点续训并开启 `--covariance` 时，参数列表变了，所以检查点里的 optimizer state 会被丢弃，并打印警告。步数和学习率调度照常恢复。

## 5. 用法

```bash
python -m apt.trainops.scripts.pretrain_quickcook --model-arch apt --no-distributed \
  ... (原有参数) ... \
  --covariance --cov-interval 1000 --cov-warmup 1000 --cov-review-steps 1000 --cov-probe-batches 4
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--covariance` | 关 | 启用协变 |
| `--cov-interval` | 1000 | 每多少步反思一次 |
| `--cov-warmup` | 1000 | 前多少步只反思、不改结构 |
| `--cov-probe-batches` | 4 | 探针批次数（从数据流开头取出，不参与训练） |
| `--cov-review-steps` | 1000 | 改动后多少步做延迟复评 |
| `--cov-max-experts` / `--cov-max-total-experts` | 8 / 16 | 专家数上限（dense 层按 1 计） |
| `--cov-cost-coef` | 0.02 | 每增加 100% 计算量，要求额外多降多少损失 (nats) |
| `--cov-no-upcycle` | 关 | 不把 dense FFN 拆成专家 |

其余阈值（`split_load`、`merge_sim`、`enable_ratio` 等）见 `CovarianceConfig`。

## 6. 其他改动

- `AutopoieticAttention`：新增 `_cov_capture` / `_cov_auto`，只在反思时保存自生成分支的输出，用来计算它的重要度。平时不开，不影响前向。
- `APTModel.forward_lm`：没有 `covariant_links` 时走原来的循环，有时按连接矩阵混合各层输出。
- `QuickCookTrainer._forward`：APT 的 MoE 路由辅助损失（负载均衡 + z-loss，已乘 `moe_aux_weight`）现在会加进训练损失。以前 quickcook 从不加这一项。全 dense 时它是不带梯度的 0，所以对已有训练没有影响。

## 7. 限制

- **只支持 APT 单卡**：world_size>1、`--use-virtual-blackwell`、`--use-lecac` 时会直接报错。DDP 和 DeepSpeed 不支持训练中途换模块。
- **专家操作只支持 SwiGLU FFN**（APT 默认）。
- **torch.compile**：每次结构改动都会触发重新编译。启用协变时把 dynamo `cache_size_limit` 提到 64，改动次数多了仍可能退回 eager。
- **探针很小**（默认 4 批）：一阶 Taylor 重要度和探针损失都有噪声。延迟复评的"不改的预期"在回测里 500 步后的误差约 0.06 nats（RMSE），比这更小的收益或损失分辨不出来。
- **新开连接的系数从 0 开始，靠学习率学**：学习率低时（例如 1e-4）几百步只能走到 1e-5 量级，复评时这条连接等于没开；stage1 的 6e-4 下能学到 0.17。
- **反思用 eager 前向 + 一次反向**（不经过 compile 包装），每个 `--cov-interval` 多花几个批次的时间。
  - 大模型上很占显存：1B、batch 32×1024 时整批反思让峰值从 107 GB 涨到 181 GB（B200 共 183 GB）。
  - `--cov-probe-micro-batch 8` 让反思和探针损失每次只算 8 条序列，峰值回到 107 GB。
  - 切开后损失、连接梯度和专家统计不变；Taylor 重要度的绝对值改为逐小批取，只影响同一次反思里的相对大小。
- **路由器是 top-k 选择**：如果 top_k=1，路由器拿不到 CE 梯度，所以升级时固定用 top-2。
- 协变只决定结构怎么变，不保证一定变好；是否真的带来收益，要看 `covariance_log.jsonl` 里的复评记录。

## 8. 验证

`tests/test_covariance.py` 共 10 项，用小 APT 模型在 CPU 上跑。
- 恒等连接逐位相同。
- 新连接不改函数但有梯度。
- 升级、拆分、合并、裁剪的形状与函数保持。
- 结构保存后在新模型上严格加载，输出逐位相同。
- 优化器同步保留复用参数的状态。
- 改结构后保存的 optimizer state 续训能对上。
- 反思证据齐全，探针模式不留副作用。
- 控制器的立刻回退、冷却期、延迟接受和延迟回退。

```bash
python -m pytest -q tests/test_covariance.py
```

**冒烟训练**（2026-12-07，RTX 3070 Laptop，d128×3 层，HLBD_Full_V2，`--cov-interval 20 --cov-review-steps 20`）：

| 运行 | 改动与复评 | 结果 |
|---|---|---|
| eager，160 步 | upcycle 第 2 层 → 接受；upcycle 第 0 层 → 接受；upcycle 第 1 层 → 延迟回退；auto_off 第 1 层 → 挂起时训练结束 | 正常 |
| 续训，160 → 220 步 | 按检查点恢复结构，199/199 个参数和 optimizer state 都恢复；挂起改动给出警告；split 第 2 层专家 1 → 延迟回退 | 正常 |
| `--torch-compile`，130 步 | 改动与复评的决定和 eager 完全相同，各步 loss 相差约 2% 以内 | 正常 |

**复评预期回测**（2026-12-07，B200，stage1 从零 4000 步，d512×4，batch 32）：同一种子、同一探针，反思照做但不改结构，每 125 步记一次探针损失，作为"不改结构"的真实轨迹。在每个点用前 3 次反思（间隔 500 步）预测之后的探针损失，误差 = 实际 − 预测（正 = 预测下降太多，复评偏向回退）：

| 预期 | 500 步后 偏差 / RMSE | 1000 步后 偏差 / RMSE |
|---|---|---|
| 旧：对步数线性 | +0.122 / 0.173 | +0.318 / 0.411 |
| 对 τ 线性 | +0.039 / 0.131 | +0.081 / 0.249 |
| 对 ln τ 线性 | −0.043 / 0.053 | −0.100 / 0.116 |
| **新：两者中点** | **−0.002 / 0.060** | **−0.009 / 0.106** |

改之前同一配置的协变 A/B 里，3 次延迟回退的 margin 是 0.03、0.09、0.04，都在旧预期的系统偏差之内。

**完整一条龙**（2026-12-07，B200，d512×4，stage1 → … → sft → 微调，每个阶段都开协变，共 252k 步）：
- 协变改动 71 次，接受 39 次。stage1 最多（30 / 17），sft 和微调各只有 2 次。
- stage1 把第 2、3 层 FFN 升级成 2 专家，参数 85.60M → 95.05M，之后各阶段都保留。
- 每个阶段的检查点都带结构，下一阶段 `--resume` 和 `fine-tune` 命令都按它恢复，评估脚本用 `load_model` 也能读。
- 与无协变的那条线相比，sft 上的常识问答高约 20 点，但模型规模和种子也不同，不能全算在协变上。
- 各阶段用时、改动数和评估对比见 `APT_TRAINING_STAGES.md` §3.1。

注意：quickcook 进度条上的 `loss` 是"本日志窗口内累计 loss ÷ log_interval"，每个窗口开头会归零，呈锯齿状，不能逐步比较。
