# APT 训练阶段规划 (2026-12 修订)

模型: APT d512 × 4 层, 8 头, max_seq_len 512, 词表 65536 (`tokenizer_65536.json`), 单卡 batch 32 × 512 = 16K token/步。
训练脚本: `apt/trainops/scripts/pretrain_quickcook.py`, 各阶段的配置写在 `STAGE_PRESETS` 里, 用 `--stage <名字>` 调用。

## 1. 主线

```
stage1 ─→ stage2 ─→ stage3 ─→ extra ─→ extra_zh ─→ think ─→ sft ─→ b430
语言底座    中文加重   结构映射    额外训练     额外训练      思维训练    对话   自我认知
(cook2)              +知识数据源  ·英文知识    ·中文知识
                                            +常识反训练                   +430理论
└──────────────────────── 全部完成 (2026-12-06) ────────────────────────┘
```

extra 之后各阶段在 vast.ai 单卡 B200 上从 stage3 30k 一次跑完 (约 42 步/秒, 每个 30k 阶段约 13 分钟)。
**目前最好的模型**: 问答格式用 `think`, 对话用 `sft` (HLBD 回放, lr 5e-5); 需要自我认知时用 `b430` (lr 1e-4),
代价是凭记忆的常识进一步下降。各阶段结果见第 3 节。

每个阶段都从上一阶段的最终权重续训 (`--resume-weights-only`: 只取权重, 优化器和学习率调度从头开始)。
学习率按 quickcook 的余弦调度: 前 10% 步预热到 `--lr`, 之后降到 0。

## 2. 各阶段

stage1 ~ extra_zh 的配置与当初在 B200 上的实际运行一致 (命令取自运行记录)。当初 stage2 / stage3 的 HLBD 用的是剔除了留出概念的
`stage2/HLBD_train.json` 和 `stage3/HC_train.json`, 这两份文件不在仓库里; 预设改用仓库里的完整版 `HLBD_Full_V2.json` /
`HLBD_Hardcore_Full_V2.json`, 所以用预设重跑时, 旧的 HLBD 映射留出评估会被训练数据覆盖。

### stage1 语言底座 (= cook2, 已完成)

- 从零, 100k 步, lr 6e-4, 共约 1.64B token, 分词器从同一混合语料抽 10 万篇训练。
- 数据: C4 (en) 0.35 / FineWeb 0.25 / Chinese-C4 0.20 / HLBD 映射 (`HLBD_Full_V2`) 0.10。只有网页和 HLBD, 没有任何知识类数据。
- 结果: 训练 CE 7.78 (1k 步) → 5.08 (50k 步, 之后的记录没有保存)。

### stage2 中文加重 (= qc_stage2, 已完成)

- 20k 步, lr 2e-4。
- 数据: C4 0.25 / Chinese-C4 **0.40** / FineWeb 0.25 / HLBD 0.10。
- 结果: HLBD 映射训练集内精确 15.5%。

### stage3 结构映射 + 知识数据源 (= qc_stage3, 已完成)

- 30k 步, lr 2e-4。HLBD 加 Hardcore ×3, 权重 0.25。
- 第一次打开知识类数据源: 中英文维基 0.12 / Cosmopedia 0.08 / FineMath 0.06 / arXiv (proof-pile-2) 0.02 / 代码 0.03,
  其余为 C4 0.12 / Chinese-C4 0.24 / FineWeb 0.08。
- 结果: 中文常识探针 0/25, 英文 0/15。之后所有续训实验 (rev4 ~ rev8) 都从这里开始。
- 检查点: 本地 `.temp/checkpoints/apt_stage3_step30000_weights.pt`, nano5 `/work/twsuday816/rev4/apt_stage3_step30000_weights.pt`。

### extra 额外训练·英文知识 (= qc_extra, 已完成)

- 30k 步, lr 2e-4。
- 数据: SmolLM-Corpus (cosmopedia-v2 + fineweb-edu-dedup) **0.55** / Chinese-C4 0.15 / 中文维基 0.08 / FineMath 0.05 /
  HLBD (Full + Hardcore ×3) 0.12。不用 C4、FineWeb。
- 结果: 中文常识探针 0/25, 英文 0/15, 与当初 qc_extra 相同; 其余各项都在 0 ~ 5%。

### extra_zh 额外训练·中文知识 (= qc_extra_zh + 常识反训练, 已完成)

- 30k 步, lr 2e-4。
- 数据: 百度百科 **0.30** / 中文 Cosmopedia 0.18 / 中文维基 0.08 / SmolLM 0.15 (防止英文知识遗忘) / Chinese-C4 0.05 /
  FineMath 0.03 / HLBD 0.12。
- **与当初唯一的不同**: HLBD 里加入常识反训练 (`HLBD_Commonsense_Reverse.txt` ×15, 带 `反序:` 保实体反序句)。
  中文事实在这一阶段第一次大量出现, 让它们一开始就带正反两个方向, 而不是之后再补 (反转诅咒, 见 `data/README.md`)。
- 百科流不做机械反序 (`--baike-reverse-prob 0`): 实验中 jieba / BPE 切分的百科反序都没有增益。
- 当初结果 (无常识反训练): 中文常识探针 2/25。
- 验收: 中文常识探针 ≥ 5/25; 常识反训练留出·反方向问答 ≥ 20%。
- 结果: **两项都没达到**。中文常识探针 1/25, 反方向问答 6.6%; 常识反训练只占 HLBD 0.12 的一部分, 训练内问答也只有 63.5%。
  到 think 把 HLBD 权重提到 0.58 后才练到 93.5% / 44.1%, 说明常识反训练需要足够的曝光量。

### think 思维训练 (= rev8 配置, 已完成)

- 30k 步, lr 1e-4。
- HLBD: Full + Hardcore ×3 + 常识反训练 ×15 + 频移 (`HLBD_FreqShift.txt`) ×6 + 联想 (`HLBD_Association.txt`) ×10, 权重 0.58;
  其余: 百科 0.40 / 中文 Cosmopedia 0.10 / 中文维基 0.05 / SmolLM 0.10 / Chinese-C4 0.05 / FineMath 0.02。
- HLBD 权重 0.58 与 rev8 相同: 每加一份数据都要上调 HLBD 权重, 让已有数据每行的曝光量不被稀释。
- 验收 (rev8 从 stage3 续训时的成绩): 频移留出 ≥ 85%, 联想·给前提 ≥ 85%, 联想·记忆 (非类属) ≥ 25%。
- 亲属问法冲突已修 (3363d82): 频移问 "…。反过来，B是A的什么人？" (换方向), 联想问 "…。按辈分推算，A是C的什么人？" (两跳串联);
  修之前问法相似、答案体系不同, rev8 里频移亲属留出从 88% 降到 74%。
- 结果: 频移留出 96.5% (亲属 96.7%, rev8 74%), 联想·给前提 84.2%, 联想·记忆 (非类属) 35.0%, 反方向问答 44.1% (rev8 16.2%),
  中文常识探针 4/25。只有联想·给前提差验收线 0.8 个百分点: 其中亲属题从 rev8 的 98.1% 降到 84.6%, 原因还没查。

### sft 对话 (已完成, 带 HLBD 回放)

- 6k 步, **lr 5e-5**, 只对助手回答计算 loss。`--sft-data`: COIG-CQIA (44,693 条) + Belle 多轮对话 (99,997 条) +
  **HLBD 问答回放 ×4** (`tools/hlbd_to_sft.py` 把常识反训练 / 频移 / 联想里的 12,149 条问答转成对话, 已核对不含留出题),
  回放约占 25%。对话数据用 `scripts/prepare_apt_datasets.py --sft` 生成。
- 当初的 qc_sft 是从 stage3 直接做的; 主线改为接在 think 之后, 让对话模型带上额外训练和思维训练的成果。
- **不带回放会把 think 的能力全部洗掉**: 只用对话数据 (lr 1e-4) 训完后, 频移留出 96.5% → 0.2%, 常识反训练训练内问答
  93.5% → 6.0%; 改用对话模板提问也一样 (回答只是复述题目), 是真的遗忘而不是换了作答格式。
- 带回放后, 上下文推理在对话里保住了 (对话模板下频移 94.2%、联想·给前提 93.8%), 但凭记忆的部分仍然大幅下降
  (常识正反问答 93.5% → 59.5%, 反方向问答 44.1% → 16.9%, 联想·记忆 35.0% → 3.3%): 每条事实被回放的次数远少于 think 阶段。
  lr 5e-5 各项都比 1e-4 好。
- 副作用: 问 "中国的首都是哪里？" 时会先写一段 "回忆〔…〕" 再答, 这是频移数据里回忆链的格式 (实验已证明它对凭记忆反答无效)。
- 验收 (能正常多轮对话; think 的各项留出下降不超过 5 个百分点): 上下文推理达到, 凭记忆的几项没有达到。
- 可以再试: 回放加大到 ×8 ~ 12 并把 lr 降到 3e-5; 把事实陈述句也做成对话放进回放; 从频移数据里去掉回忆链。

### b430 自我认知 + 《430理论》(SFT, 已完成, 不在 quickcook 预设里)

- 从 sft (回放 ×4, lr 5e-5) 6k 起, 再做 6k 步 SFT (`--stage sft` + 下面的 `--sft-data`), lr 5e-5 与 1e-4 各跑一次。
- 数据都用 `tools/doc_to_sft.py` 从 Markdown 转成对话:
  - 自我认知: `data/APT_SelfCognition.md` (18 组, 94 种问法) ×100。
  - 《430理论》(作者的原稿, 约 156 万字, 不在仓库里): 逐节讲读 5,449 条 (按标题切节, 每块 ≤ 380 字, 问 "讲讲《430理论》
    第X卷「节」", 答原文, 覆盖除代码块外的全书, 约 124 万 token) ×12; 定义问答 367 条 ×40, 另留出 19 条只用于评估。
  - 防遗忘: COIG-CQIA + Belle 全量 + HLBD 问答回放 ×4。430 部分约占训练 token 的两成多。
- 结果 (对话模板, 贪心; 评估脚本 `evalb430.py`, 在 `.temp/run_b200_20261206/`):

  | 评估 | sft (起点) | b430 lr 5e-5 | **b430 lr 1e-4** |
  |---|---|---|---|
  | 自我认知·没训练过的问法 (含关键词) | 0/18 | 7/18 | **12/18** |
  | 430 定义·训练内 (与原文字二元组 F1 / 编号写对) | — | 0.117 / 10/40 | 0.127 / 18/40 |
  | 430 定义·留出问法 | — | 0.093 / 4/19 | 0.111 / 9/19 |
  | 430 逐节讲读·训练内 (F1) | — | 0.041 | 0.038 |
  | 对话模板·频移留出 / 联想·给前提 | 94.2% / 93.8% | 93.3% / 92.5% | 95.0% / 95.0% |
  | 常识反训练·训练内问答 | 59.5% | 41.5% | 32.5% |
  | 反方向问答 (需泛化) | 16.9% | 10.3% | 6.6% |
  | 中文常识探针 | 6/25 | 3/25 | 3/25 |

- 自我认知学会了: 能答出名字、开发者、参数量、架构; 但 "能上网吗" 仍会顺着对话数据答 "当然可以",
  "上下文窗口多长" 会陷入重复, 英文问法基本不认。
- **《430理论》没有学会**: 模型只学到格式和术语 (能写出 "**定义 x.y**（名称）【B】（新定义）"), 定义正文是重复或编造的。
  86M 的模型背不下约 124 万 token 的原文; GPT-OSS-20B 用 LoRA 续训原文也没能闭卷答对定义 (见那次实验记录)。
- 凭记忆的常识又下降了一截 (430 原文挤掉了 HLBD 回放的比例), 上下文推理不受影响。
- 可以再试: 把书改写成少量短问答 (每个核心概念一两句话的解释 + 公式), 不再背原文; 或者推理时检索原文放进上下文。
- 检查点 (本地): `.temp/checkpoints/apt_b430_1e4_step6000.pt`。

## 3. 各阶段结果 (2026-12-06, vast.ai B200)

贪心解码; 问答格式 = "问题: X -> 答案:", 输出第一行含标准答案即判对。对话模板 = "用户：X\n助手：" (SFT 的格式), 判分同上。

| 评估 | stage3 | extra | extra_zh | **think** | sft 无回放 (lr 1e-4) | sft 回放 ×4 lr 1e-4 | **sft 回放 ×4 lr 5e-5** |
|---|---|---|---|---|---|---|---|
| 中文 / 英文常识探针 | 0/25, 0/15 | 0/25, 0/15 | 1/25, 1/15 | 4/25, 0/15 | 5/25, 0/15 | 6/25, 0/15 | 6/25, 0/15 |
| 常识反训练·训练内问答 | 0% | 0% | 63.5% | **93.5%** | 6.0% | 50.5% | 59.5% |
| 留出事实·百科方向问答 | 0% | 0% | 50.0% | **84.4%** | 8.3% | 53.1% | 62.5% |
| 反方向问答 (需泛化) | 0% | 0% | 6.6% | **44.1%** | 1.5% | 8.1% | 16.9% |
| 频移留出合计 | 0.5% | 0.4% | 1.2% | **96.5%** | 0.2% | 87.3% | 91.9% |
| 　其中亲属 | 0% | 0% | 0% | 96.7% | 0% | 96.0% | 97.3% |
| 联想·给前提 | 6.9% | 4.4% | 12.8% | 84.2% | 24.6% | 84.2% | 84.7% |
| 联想·记忆 (非类属) | 3.3% | 1.7% | 10.0% | **35.0%** | 15.0% | 3.3% | 3.3% |
| 对话模板·频移留出 (抽 120) | — | — | — | 23.3%* | 21.7%* | 95.8% | 94.2% |
| 对话模板·联想·给前提 (抽 80) | — | — | — | 50.0%* | 23.8%* | 93.8% | 93.8% |
| 对话模板·反方向问答 | — | — | — | 14.0% | 1.5% | 12.5% | 19.9% |

\* think 没学过对话模板, 无回放 sft 只是复述题目; 这几个数字主要来自宽松判分 (复述题目里的 "前面还是后面" 也算含答案)。
stage3 的频移 / 联想评估用的是修亲属问句之前的题目 (同一批题, 只差提示词), 其余阶段用修之后的。

检查点 (本地): `.temp/checkpoints/apt_{extra,extra_zh,think}_step30000.pt`, `apt_{sft,sft_rp1e4,sft_rp5e5}_step6000.pt`
(sft = 无回放, sft_rp* = 带回放); 评估原始输出、日志和评估脚本在 `.temp/run_b200_20261206/`。

## 4. 用 quickcook 跑: `--stage`

命令行里显式给出的参数优先, 预设不会覆盖 (例如 `--stage think --lr 5e-5` 用 5e-5)。启动时会打印实际用了哪些预设值。
除 `1` 和 `math` 外, 没给 `--resume` 会直接报错; `--stage sft` 没给 `--sft-data` 也会报错。

```bash
COMMON="--model-arch apt --d-model 512 --num-heads 8 --num-layers 4 --max-seq-len 512 --batch-size 32 \
  --tokenizer-path tokenizer_65536.json --no-distributed"
# stage1 ~ 3 已完成, 从 stage3 30k 接着往下
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage extra    --resume apt_stage3_step30000_weights.pt --output-dir extra
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage extra_zh --resume extra/checkpoint_step_30000.pt    --output-dir extra_zh
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage think    --resume extra_zh/checkpoint_step_30000.pt --output-dir think
python scripts/prepare_apt_datasets.py --sft --output-dir sft_data
python tools/hlbd_to_sft.py --out sft_data/hlbd_sft_replay.json \
  data/HLBD_Commonsense_Reverse.txt data/HLBD_FreqShift.txt data/HLBD_Association.txt \
  --holdout data/HLBD_Commonsense_Reverse_holdout.json data/HLBD_FreqShift_holdout.json data/HLBD_Association_holdout.json
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage sft      --resume think/checkpoint_step_30000.pt    --output-dir sft \
  --sft-data sft_data/coig-cqia_train.json,sft_data/belle-multiturn_train.json,sft_data/hlbd_sft_replay.json*4
```

在 Blackwell (B200) 上要显式加 `--gradient-accumulation 1`: quickcook 检测到 Blackwell 时会把没显式给出的梯度累积改成 2。

`--stage math` 是旧的数学推理强化配置 (proof-pile-2 / finemath-4plus / auto_math_text / 代码), 不在主线上。

### 本地纯文本继续预训练: `--text-path`

把书稿、语料等本地纯文本直接当预训练数据，不用先转成 SFT 对话。

```bash
# 只用一本书, 从 b430 接着做继续预训练 (关掉 HF 数据源, 不给 --hlbd-path)
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --resume apt_b430_1e4_step6000.pt --resume-weights-only \
  --text-path 430理论.md --no-c4 --no-mc4 --no-fineweb --lr 5e-5 --max-steps 3000 --output-dir cpt430
# 和其他数据源混合: 书 ×4 + 一个目录下的全部 .txt/.md, 占 30%
  --text-path book.md*4,corpus/ --weight-text 0.3
```

- **`--text-path`**：逗号分隔的文件、目录或通配符，`*N` 表示上采样 N 倍。
  - 目录会递归收集 `.txt/.md/.markdown/.text/.rst/.tex`。
  - 显式写出的文件不限扩展名。
  - 文件不存在、为空或不是 UTF-8 时直接报错。
- **切文档**：先按空行分段，再把连续段落合并成约 `--text-doc-chars`（默认 6000）字符的一篇文档，文档不跨文件。每篇文档内部连续切成 `max_seq_len` 的训练块。
- **读取**：文件逐行流式读取，大文件不会整个读进内存。读完一遍从头循环。文档按序号轮流分给各 rank 和 DataLoader worker。
- **采样权重**：`--weight-text`，默认 0.5，和其他数据源的权重一起归一化。
- **分词器**：训练新分词器时，本地文本也会加入分词器语料。
- **验证**（2026-12-07，RTX 3070）：
  - 《430理论》（3.13 MB，约 112 万 token）切成 254 篇文档、2296 个训练块。原文的非空白字符一个不少，99.98% 的 token 进入训练块；丢掉的是几篇文档末尾不足 32 token 的尾巴。
  - 从 b430 起跑 300 步（batch 4，lr 5e-5，2 个 worker），每 50 步的平均 loss 从 2.82 降到约 2.5–2.8。
  - 测试：`tests/test_text_source.py`。

#### 原文 + 对话回放混合 (`--sft-data` 与 `--text-path` 同时给)

只用原文续训会把对话能力冲掉：在 3070 上从 b430 用《430理论》原文续训 3000 步（batch 4，lr 5e-5，全书约 5 遍）后，自我认知从 6/8 掉到 1/8，问"你是谁"会答成书里的句子。

两个参数同时给时进入混合模式：每个训练块以 `--weight-text` 的概率取原文（整块算 loss），否则取 SFT 对话（只对回答算 loss）。

```bash
# b430 的配方, 把逐节讲读 (b430_read) 换成原文; 原文 50%
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage sft --resume apt_b430_1e4_step6000.pt --lr 1e-4 \
  --sft-data "$S/coig-cqia_train.json,$S/belle-multiturn_train.json,$S/hlbd_sft_replay.json*4,$S/b430_defs.json*40,$S/self_cog.json*100" \
  --text-path 430理论.md --weight-text 0.5 --output-dir mix430
```

**结果**（2026-12-07，vast.ai B200）：
- 6000 步，batch 32，用时约 4.5 分钟，全书过了约 42 遍。
- loss 从 3.18 降到 2.85。

| 评估 (对话模板 / 续写, 贪心) | b430 | 只用原文 3000 步 | **原文 + 回放 6000 步** |
|---|---|---|---|
| 书稿正文续写 F1 (40 处, 前 20 字全对) | 0.100 (0/40) | 0.143 (0/40) | 0.126 (0/40) |
| 自我认知·8 题快测 | 6/8 | 1/8 | 5/8 |
| 自我认知·没训练过的问法 (`evalb430.py`) | 12/18 | — | 9/18 |
| 430 定义·训练内 F1 (编号写对) | 0.127 (18/40) | — | 0.141 (15/40) |
| 430 定义·留出问法 F1 (编号写对) | 0.111 (9/19) | — | 0.122 (9/19) |
| 430 逐节讲读·训练内 F1 | 0.038 | — | 0.059 |

**结论**：
- 回放能保住大部分对话能力。
- 原文看了 42 遍仍然一处都背不出来。和 b430 那次的结论一样，86M 的模型背不下约 112 万 token 的原文，F1 的提升只说明模型学到了用词和格式。
- 评估脚本：`eval_cpt.py`（书稿续写 + 8 题自我认知快测）。
- 结果和检查点在本地 `.temp/mix430/`。

## 5. 每个阶段统一跑的评估

| 评估 | 脚本 (nano5) | 看什么 |
|---|---|---|
| 常识探针 | `rev4/evalknow.py` | 中文 25 题 / 英文 15 题续写 |
| 常识反训练留出 | `rev5/evalrev.py` | 训练内问答 / 百科方向 / 凭记忆反答 |
| 频移留出 | `rev6/evalfs.py` | 换方向 |
| 联想留出 | `rev8/evalassoc.py` | 两跳串联 |
| 对话模板 | `evalchat.py` | 同一批留出题分别用问答格式和对话模板提问, 区分 "遗忘" 和 "换了作答格式" |

这些评估脚本还没放进仓库; 改成 B200 路径的副本在 `.temp/run_b200_20261206/`, 前四个的原件在 nano5 对应目录。
从 extra 开始每个阶段都跑全部评估, 任何一项比上一阶段下降超过 10 个百分点就先停下排查, 不进入下一阶段。

## 6. 成本

实际: extra → sft 在 vast.ai 单卡 B200 上跑完用了约 54 分钟 (约 42 步/秒), 带回放重做 SFT 两个学习率并行约 13 分钟 (含评估)。

在 nano5 上的估算 (normal2, H200 150 元/GPU 小时, 实测约 12 ~ 13 步/秒):

| 阶段 | 步数 | 单卡时长 (含启动) | 约计 |
|---|---|---|---|
| extra | 30k | 0.75 小时 | 115 元 |
| extra_zh | 30k | 0.75 小时 | 115 元 |
| think | 30k | 0.75 小时 | 115 元 |
| sft | 6k | 0.15 小时 | 25 元 |
| 评估 (每阶段) | — | 约 0.05 小时 | 10 元 |
| 合计 | | 约 2.6 小时 | 约 410 元 |

## 7. 已做过的偏离主线的实验

| 实验 | 起点 | 内容 | 结果 |
|---|---|---|---|
| rev4 ~ rev8 | stage3 30k | 百科 0.40 混合 + 常识反训练 / 频移 / 联想, 30k 步 lr 1e-4 | 见 `data/README.md` 实验记录 |
| 合并额外训练 (`/work/twsuday816/main/s2`) | stage3 30k | extra 与 extra_zh 合成一次 + 常识反训练 ×15: 百科 0.30 / 中文 Cosmopedia 0.12 / 中英文维基 0.10 / SmolLM 0.12 / Chinese-C4 0.06 / FineWeb 0.06 / FineMath 0.04 / HLBD 0.20, 60k 步 lr 3e-4 | 中文常识探针 3/25, 英文 0/15; 常识反训练训练内 95.0%, 反方向问答 (需泛化) 50.7% |

合并额外训练的反方向问答 (50.7%) 远高于 rev5 ~ rev8 (10 ~ 22%), 但和那些实验相比同时改了步数 (60k)、学习率 (3e-4)、
HLBD 组成 (没有 Hardcore, 常识反训练占比更高), 而且百科 / 维基里本来就有一部分反方向的自然句, 几个因素的贡献还分不开。
和主线对照: 主线 extra_zh 的反方向问答只有 6.6%, think 为 44.1%; 合并版在 HLBD 0.20、60k 步下达到 50.7%,
再次说明常识反训练的效果主要取决于曝光量。

## 8. 待定

- **模型规模**: d512 × 4 约 47M 参数, 其中嵌入约 34M, 非嵌入只有约 13M; 中文常识探针一直在 0 ~ 6/25, 主要瓶颈可能在容量。
  换更大的模型 (如 d768 × 12) 要从 stage1 重新训练, 成本约增加 10 倍。
- **读资料作答数据**: 实验表明凭记忆反答很难训练出来, 题目里给出前提时换方向能到 90%; 推理时检索 + 读资料作答是补救办法,
  需要新写生成器 (资料句按百科方向写, 问题按反方向问, 混入无关句), 做好后加进 think。
- **剔除留出的 HLBD**: 若要继续评估 HLBD 映射的泛化, 需要把 `stage2/HLBD_train.json` / `stage3/HC_train.json` 的做法
  (按概念剔除留出) 重新做一份放进仓库。
