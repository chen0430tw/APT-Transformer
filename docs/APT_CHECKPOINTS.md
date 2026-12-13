# APT 检查点清单 (2026-12-06 整理)

本地所有 APT 检查点都在 `D:\APT-Transformer\.temp\checkpoints\` (`.temp/` 不进 git)。两台 vast.ai B200 上的权重都已下载到这里，
SHA-256 与远端核对一致，校验和汇总在 `.temp/checkpoints/SHA256SUMS.all`。各阶段的训练目的和完整结果见
`docs/APT_TRAINING_STAGES.md`。

模型都是 APT d512 × 4 层, 8 头, max_seq_len 512, 词表 65536, 总参数 85,597,332。只有 `cmp_ctrl` 例外，它是对照组 Transformer。

## 1. 先看这里

| 想做的事 | 用哪个 |
|---|---|
| 对话 (目前最好) | `apt_sft_rp5e5_step6000.pt` |
| 对话 + 知道自己是 APT | `apt_b430_1e4_step6000.pt` (常识比 sft_rp5e5 差) |
| 问答格式 "问题: X -> 答案:" / 继续做续训实验的起点 | `apt_think_step30000.pt` |
| 从知识训练之前重新开始 | `apt_stage3_step30000_weights.pt` (之后所有实验的共同起点) |
| 从零换架构对照 | `orig_b200_1205/cmp_apt_step100000.pt` vs `cmp_ctrl_step100000.pt` |

分词器: 除 `qc_cook` 外全部共用 `tokenizer_65536.json` (sha256 `19ab0656…`, 即当初的 `qc_cook2/tokenizer.json`)。
`qc_cook` 用的是 2 万篇样本训练的另一个分词器, 在 `orig_b200_1205/qc_cook_tokenizer/tokenizer.json`, 不能混用。

## 2. 血缘

```
12-04/05 原版 B200 (vast 端口 42384, 容器 dabc7f7937cc)          12-06 主线重跑 (vast 端口 41933, 容器 e7f22c8571aa)

qc_cook (第一版底座, 分词器不同, 已弃用)
qc_cook2 100k ─→ qc_stage2 20k ─→ qc_stage3 30k ─┬─→ qc_sft 6k                stage3 30k (同一份权重)
  (= stage1)                                      │                              └→ extra 30k → extra_zh 30k → think 30k
                                                  └─→ qc_extra 30k → qc_extra_zh 30k     ├→ sft 6k (无回放)
                                                         ├→ qc_cs 10k                     ├→ sft_rp1e4 6k (回放 ×4)
                                                         └→ qc_rev_{none,tag,plain,bk,bkh} 20k └→ sft_rp5e5 6k (回放 ×4)
cmp_apt 100k / cmp_ctrl 100k (从零, 只差架构)                                                       └→ b430_1e4 6k
```

12-06 的 extra / extra_zh 与原版 qc_extra / qc_extra_zh 配置相同，只有 extra_zh 的 HLBD 里多了常识反训练 ×15。
两版权重都保留着，结果也接近 (见第 4 节)。

## 3. 文件清单

`.temp/checkpoints/` 顶层 (12-06 主线重跑 + 原版主线的纯权重):

| 文件 | 大小 | 来源 / 起点 | 训练 | 备注 |
|---|---|---|---|---|
| `apt_cook2_step100000_weights.pt` | 344 MB | 原版 qc_cook2, 从零 | 100k 步 lr 6e-4, C4/FineWeb/Chinese-C4/HLBD | stage1 语言底座, 只含权重 |
| `apt_stage2_step20000_weights.pt` | 344 MB | 原版 qc_stage2 ← cook2 | 20k 步 lr 2e-4, 中文加重 | 只含权重 |
| `apt_stage3_step30000_weights.pt` | 344 MB | 原版 qc_stage3 ← stage2 | 30k 步 lr 2e-4, + 知识数据源 | 只含权重; 之后所有实验的起点 |
| `apt_sft_step6000_weights.pt` | 344 MB | 原版 qc_sft ← stage3 | 6k 步 lr 1e-4, COIG + Belle | 当初的对话模型, 只含权重 |
| `apt_extra_step30000.pt` | 344 MB | 12-06 ← stage3 | `--stage extra` | |
| `apt_extra_zh_step30000.pt` | 344 MB | 12-06 ← extra | `--stage extra_zh` | |
| `apt_think_step30000.pt` | 344 MB | 12-06 ← extra_zh | `--stage think` | 问答格式最好 |
| `apt_sft_step6000.pt` | 344 MB | 12-06 ← think | sft lr 1e-4, 无回放 | 反例: 遗忘 think 的能力 |
| `apt_sft_rp1e4_step6000.pt` | 344 MB | 12-06 ← think | sft lr 1e-4, HLBD 回放 ×4 | |
| `apt_sft_rp5e5_step6000.pt` | 344 MB | 12-06 ← think | sft lr 5e-5, HLBD 回放 ×4 | 对话最好 |
| `apt_b430_1e4_step6000.pt` | 344 MB | 12-06 ← sft_rp5e5 | sft lr 1e-4, + 自我认知 ×100 + 430理论 | 见训练阶段文档 b430 节 |
| `tokenizer_65536.json` | 5 MB | qc_cook2 | | 共用分词器 |
| `HLBD_holdout.json`, `eval_stage2.txt`, `evalcur.py` | | 原版 stage2 | | stage2 的留出集、评估结果和评估脚本 |

`.temp/checkpoints/orig_b200_1205/` (原版 B200 上只有那里有的, 12-06 下载):

| 文件 | 大小 | 起点 | 训练 (`evals/run_*.sh` 有完整命令) |
|---|---|---|---|
| `qc_cook_step100000.pt` | 306 MB | 从零 | 第一版底座, 100k 步 lr 6e-4, 分词器样本 2 万篇 (`run_qc_cook.sh`) |
| `qc_extra_step30000.pt` | 801 MB | qc_stage3 | 原版 extra (`run_extra.sh`), 含优化器状态 |
| `qc_extra_zh_step30000.pt` | 801 MB | qc_extra | 原版 extra_zh, 无常识反训练 (`run_extra_zh.sh`), 含优化器状态 |
| `qc_cs_step10000.pt` | 344 MB | qc_extra_zh | 常识反训练首版: 常识 ×6, HLBD 0.25, 10k 步 lr 1e-4 (`run_cs.sh`) |
| `qc_rev_none_step20000.pt` | 344 MB | qc_extra_zh | 反转诅咒对照: 常识 ×15, 无反序句, 20k 步 lr 1e-4 (`run_rev3.sh`) |
| `qc_rev_tag_step20000.pt` | 344 MB | qc_extra_zh | 同上, 加 "反序: " 前缀的保实体倒序句 |
| `qc_rev_plain_step20000.pt` | 344 MB | qc_extra_zh | 同上, 倒序句不加前缀 |
| `qc_rev_bk_step20000.pt` | 344 MB | qc_extra_zh | 同 none, 再加百科流反序 `--baike-reverse-prob 0.5` (`run_bk.sh`) |
| `qc_rev_bkh_step20000.pt` | 344 MB | qc_extra_zh | 百科流反序 + 常识带标记反序 |
| `cmp_apt_step100000.pt` | 344 MB | 从零 | APT, cook2 配置 100k 步, HLBD 用剔除留出的 stage2 训练集 (`run_cmp.sh`) |
| `cmp_ctrl_step100000.pt` | 185 MB | 从零 | 对照组 `--model-arch annotated-transformer`, 其余与 cmp_apt 完全相同 |

同目录:
- `data/stage2/`: 原版 stage2 用的 `HLBD_train.json` 和 `HLBD_holdout.json`，按概念剔除了留出题。
- `data/stage3/`: 原版 stage3 用的 `HC_train.json`、`HC_holdout.json` 和 `hlbd_spec.txt`，同样剔除了留出题。
- `data/rev3/`: rev 实验用的 `cs_none/tagged/plain.txt` 和 `cs_tagged_holdout.json`。
- `evals/`: 原版机器上的全部评估结果、评估脚本和启动脚本。
- `SHA256SUMS.remote`: 远端算的校验和。

仓库里的 `data/HLBD_Full_V2.json` 等完整版含有留出题。所以要复现原版留出评估, 必须用这里的 data/。

12-06 主线的评估输出、日志和脚本在 `.temp/run_b200_20261206/`，其中包括 `run_all.sh`、`run_sft2.sh`、`run_430.sh`，以及 `eval*.py`。

## 4. 主要结果速查

原版实验 (贪心解码, 问答格式):

| 检查点 | 中文 / 英文常识探针 | 常识反训练·训练内问答 | 留出·百科方向问答 | 留出·反方向问答 (需泛化) |
|---|---|---|---|---|
| qc_extra | 0/25, 0/15 | — | — | — |
| qc_extra_zh | 2/25, 1/15 | 0.5% | 1.0% | 0.0% |
| qc_cs | 3/25, 1/15 | 36.5% | 25.0% | 0.0% |
| qc_rev_none | 2/25, 1/15 | 79.5% | 72.9% | 0.0% |
| qc_rev_tag | 1/25, 1/15 | 80.0% | 68.8% | **21.7%** |
| qc_rev_plain | 1/25, 1/15 | 76.0% | 67.7% | 18.8% |
| qc_rev_bk | 2/25, 1/15 | 80.0% | 75.0% | 0.0% |
| qc_rev_bkh | 3/25, 1/15 | 77.5% | 70.8% | 14.5% |

rev 系列的留出集 (`cs_tagged_holdout.json`) 与之后仓库里的 `HLBD_Commonsense_Reverse_holdout.json` 不是同一份, 不能和 12-06 的数字直接比。
结论: 只有在常识数据里加保实体倒序句才能让反方向问答从 0 起来; 百科流整体反序 (bk) 没用。

原版 Hardcore 数学/生肖/物理 (`eval_hc_*.txt`, 训练集内总计精确): stage3 2.8% → extra_zh 27.0% (主要是反向学英文 90%)。

APT vs 对照组 (`eval_cmp_*.txt`, `leak*.txt`, 同数据同步数):

| | C4 留出 CE | 中文维基 CE | HLBD 映射训练集内精确 |
|---|---|---|---|
| cmp_apt (APT, teacher forcing) | 4.274 | 5.778 | 75.8% |
| cmp_apt 生成时 (逐前缀) | 4.650 | 6.114 | |
| cmp_ctrl (对照组) | **4.061** | **5.300** | **86.5%** |

APT 的自生成门控对整段序列取均值, 训练时能看到未来 token (泄漏), 生成时看不到, 所以生成时 CE 高约 0.3 ~ 0.4,
top-1 有约 25% 的位置翻转。对照组参数只有 APT LM 路径的一半多, 却各项都更好。详见 `docs/APT_VS_TRANSFORMER_COMPARISON.md`。

2026-12-11 起门控改为只看当前位置及之前 (`8c11471`)。本页所有检查点都是修复前训练的, 权重里没有 `causal_gate_flag`,
加载时会提示并自动沿用旧算法, 输出与修复前逐位一致; 但在它们上面续训时泄漏仍在, 训练 loss 仍会偏低。
要用修复后的门控, 需要从头训练。各阶段表里的训练 loss / teacher-forcing CE 都含泄漏收益, 生成类指标 (精确匹配) 不受影响。

12-06 主线 (extra → think → sft → b430) 的完整结果表见 `docs/APT_TRAINING_STAGES.md` 第 3 节和 b430 节。

## 5. 怎么加载

```python
import torch, sys
sys.path.insert(0, "tools/visualization")
from quickcook_landscape import _load_state          # 去掉 torch.compile 的 _orig_mod. 前缀
from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer, create_model

tok = AdaptiveBPETokenizer.load(".temp/checkpoints/tokenizer_65536.json")
ck = _load_state(".temp/checkpoints/apt_sft_rp5e5_step6000.pt"); mc = ck["model_config"]
m = create_model(mc["arch"], mc["vocab_size"], mc["d_model"], mc["num_heads"], mc["num_layers"], mc["max_seq_len"])
m.load_state_dict(ck["model_state_dict"], strict=True)
```

- 续训: `--resume <检查点> --resume-weights-only`。
  - 只含权重的 `_weights.pt` 和完整检查点都能用。
  - 带优化器状态的 `qc_extra` / `qc_extra_zh` 也可以不加 `--resume-weights-only`，连优化器一起恢复。
- 交互对话: `.temp/run_b200_20261206/chat_apt.py <tokenizer> <检查点>` (要 GPU; 路径按 vast 写的, 本地用要改脚本里的 `R`)。
  对话模板是 `用户：{问}\n助手：`。
- 在 B200 上续训要显式加 `--gradient-accumulation 1`。

## 6. 还在别处、没有下载的

- nano5 `/work/twsuday816/rev4 ~ rev8`, `/work/twsuday816/main/s2` (合并额外训练): 见训练阶段文档第 7 节, 权重在 nano5。
- 原版 B200 上的早期冒烟检查点 (`ctrl_*`, `qc_apt_bug/fix1/fixed`, `qc_live`): 修 bug 之前的短跑, 没有保留价值, 未下载。
- 两台 vast 实例销毁后, 上面列出的本地文件就是唯一副本。
