# APT 训练阶段规划 (2026-12 修订)

模型: APT d512 × 4 层, 8 头, max_seq_len 512, 词表 65536 (`tokenizer_65536.json`), 单卡 batch 32 × 512 = 16K token/步。
训练脚本: `apt/trainops/scripts/pretrain_quickcook.py`, 各阶段的配置写在 `STAGE_PRESETS` 里, 用 `--stage <名字>` 调用。

## 1. 主线

```
stage1 ─→ stage2 ─→ stage3 ─→ extra ─→ extra_zh ─→ think ─→ sft
语言底座    中文加重   结构映射    额外训练     额外训练      思维训练    对话
(cook2)              +知识数据源  ·英文知识    ·中文知识
                                            +常识反训练
└──────── 已完成 ────────┘    └──────────── 待训练 (nano5) ────────────┘
```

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

### extra 额外训练·英文知识 (= qc_extra, 待重跑)

- 30k 步, lr 2e-4。
- 数据: SmolLM-Corpus (cosmopedia-v2 + fineweb-edu-dedup) **0.55** / Chinese-C4 0.15 / 中文维基 0.08 / FineMath 0.05 /
  HLBD (Full + Hardcore ×3) 0.12。不用 C4、FineWeb。
- 当初结果: 中文常识探针 0/25, 英文 0/15。当初的检查点在 B200 上, 已经没有了。

### extra_zh 额外训练·中文知识 (= qc_extra_zh + 常识反训练, 待重跑)

- 30k 步, lr 2e-4。
- 数据: 百度百科 **0.30** / 中文 Cosmopedia 0.18 / 中文维基 0.08 / SmolLM 0.15 (防止英文知识遗忘) / Chinese-C4 0.05 /
  FineMath 0.03 / HLBD 0.12。
- **与当初唯一的不同**: HLBD 里加入常识反训练 (`HLBD_Commonsense_Reverse.txt` ×15, 带 `反序:` 保实体反序句)。
  中文事实在这一阶段第一次大量出现, 让它们一开始就带正反两个方向, 而不是之后再补 (反转诅咒, 见 `data/README.md`)。
- 百科流不做机械反序 (`--baike-reverse-prob 0`): 实验中 jieba / BPE 切分的百科反序都没有增益。
- 当初结果 (无常识反训练): 中文常识探针 2/25。
- 验收: 中文常识探针 ≥ 5/25; 常识反训练留出·反方向问答 ≥ 20%。

### think 思维训练 (= rev8 配置, 待训练)

- 30k 步, lr 1e-4。
- HLBD: Full + Hardcore ×3 + 常识反训练 ×15 + 频移 (`HLBD_FreqShift.txt`) ×6 + 联想 (`HLBD_Association.txt`) ×10, 权重 0.58;
  其余: 百科 0.40 / 中文 Cosmopedia 0.10 / 中文维基 0.05 / SmolLM 0.10 / Chinese-C4 0.05 / FineMath 0.02。
- HLBD 权重 0.58 与 rev8 相同: 每加一份数据都要上调 HLBD 权重, 让已有数据每行的曝光量不被稀释。
- 验收 (rev8 从 stage3 续训时的成绩): 频移留出 ≥ 85%, 联想·给前提 ≥ 85%, 联想·记忆 (非类属) ≥ 25%。
- 训练前要先处理: 频移问 "B 是 A 的什么人" (儿子/女儿), 联想问 "A 是 C 的什么人" (外公/舅舅), 问法相似、答案体系不同,
  rev8 里频移亲属留出因此从 88% 降到 74%。

### sft 对话 (= qc_sft, 待训练)

- 6k 步, lr 1e-4, `--sft-data` coig-cqia + belle 多轮对话, 只对助手回答计算 loss。
- 当初是从 stage3 直接做的; 主线改为接在 think 之后, 让对话模型带上额外训练和思维训练的成果。
- 验收: 能正常多轮对话; think 阶段的各项留出下降不超过 5 个百分点。

## 3. 用 quickcook 跑: `--stage`

命令行里显式给出的参数优先, 预设不会覆盖 (例如 `--stage think --lr 5e-5` 用 5e-5)。启动时会打印实际用了哪些预设值。
除 `1` 和 `math` 外, 没给 `--resume` 会直接报错; `--stage sft` 没给 `--sft-data` 也会报错。

```bash
COMMON="--model-arch apt --d-model 512 --num-heads 8 --num-layers 4 --max-seq-len 512 --batch-size 32 \
  --tokenizer-path tokenizer_65536.json --no-distributed"
# stage1 ~ 3 已完成, 从 stage3 30k 接着往下
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage extra    --resume apt_stage3_step30000_weights.pt --output-dir extra
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage extra_zh --resume extra/checkpoint_step_30000.pt    --output-dir extra_zh
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage think    --resume extra_zh/checkpoint_step_30000.pt --output-dir think
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage sft      --resume think/checkpoint_step_30000.pt    --output-dir sft \
  --sft-data coig-cqia_train.json,belle-multiturn_train.json
```

`--stage math` 是旧的数学推理强化配置 (proof-pile-2 / finemath-4plus / auto_math_text / 代码), 不在主线上。

## 4. 每个阶段统一跑的评估

| 评估 | 脚本 (nano5) | 看什么 |
|---|---|---|
| 常识探针 | `rev4/evalknow.py` | 中文 25 题 / 英文 15 题续写 |
| 常识反训练留出 | `rev5/evalrev.py` | 训练内问答 / 百科方向 / 凭记忆反答 |
| 频移留出 | `rev6/evalfs.py` | 换方向 |
| 联想留出 | `rev8/evalassoc.py` | 两跳串联 |

这四个评估脚本目前只在 nano5 和本地临时目录里, 还没放进仓库。
从 extra 开始每个阶段都跑全部评估, 任何一项比上一阶段下降超过 10 个百分点就先停下排查, 不进入下一阶段。

## 5. 成本 (nano5 normal2, H200 150 元/GPU 小时, 实测约 12 ~ 13 步/秒)

| 阶段 | 步数 | 单卡时长 (含启动) | 约计 |
|---|---|---|---|
| extra | 30k | 0.75 小时 | 115 元 |
| extra_zh | 30k | 0.75 小时 | 115 元 |
| think | 30k | 0.75 小时 | 115 元 |
| sft | 6k | 0.15 小时 | 25 元 |
| 评估 (每阶段) | — | 约 0.05 小时 | 10 元 |
| 合计 | | 约 2.6 小时 | 约 410 元 |

## 6. 已做过的偏离主线的实验

| 实验 | 起点 | 内容 | 结果 |
|---|---|---|---|
| rev4 ~ rev8 | stage3 30k | 百科 0.40 混合 + 常识反训练 / 频移 / 联想, 30k 步 lr 1e-4 | 见 `data/README.md` 实验记录 |
| 合并额外训练 (`/work/twsuday816/main/s2`) | stage3 30k | extra 与 extra_zh 合成一次 + 常识反训练 ×15: 百科 0.30 / 中文 Cosmopedia 0.12 / 中英文维基 0.10 / SmolLM 0.12 / Chinese-C4 0.06 / FineWeb 0.06 / FineMath 0.04 / HLBD 0.20, 60k 步 lr 3e-4 | 中文常识探针 3/25, 英文 0/15; 常识反训练训练内 95.0%, 反方向问答 (需泛化) 50.7% |

合并额外训练的反方向问答 (50.7%) 远高于 rev5 ~ rev8 (10 ~ 22%), 但和那些实验相比同时改了步数 (60k)、学习率 (3e-4)、
HLBD 组成 (没有 Hardcore, 常识反训练占比更高), 而且百科 / 维基里本来就有一部分反方向的自然句, 几个因素的贡献还分不开。
主线的 extra_zh 结果出来后可以和它对照。

## 7. 待定

- **模型规模**: d512 × 4 约 47M 参数, 其中嵌入约 34M, 非嵌入只有约 13M; 中文常识探针一直在 0 ~ 3/25, 主要瓶颈可能在容量。
  换更大的模型 (如 d768 × 12) 要从 stage1 重新训练, 成本约增加 10 倍。
- **读资料作答数据**: 实验表明凭记忆反答很难训练出来, 题目里给出前提时换方向能到 90%; 推理时检索 + 读资料作答是补救办法,
  需要新写生成器 (资料句按百科方向写, 问题按反方向问, 混入无关句), 做好后加进 think。
- **剔除留出的 HLBD**: 若要继续评估 HLBD 映射的泛化, 需要把 `stage2/HLBD_train.json` / `stage3/HC_train.json` 的做法
  (按概念剔除留出) 重新做一份放进仓库。
