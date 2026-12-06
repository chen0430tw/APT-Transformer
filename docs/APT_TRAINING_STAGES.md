# APT 训练 Stage 重新规划 (2026-12)

模型: APT d512 × 4 层, 8 头, max_seq_len 512, 词表 65536 (`tokenizer_65536.json`), 单卡 batch 32 × 512 = 16K token/步。
训练脚本: `apt/trainops/scripts/pretrain_quickcook.py`。

## 1. 现状: 已经跑过的阶段

| 阶段 | 起点 | 步数 / lr | 数据 | 结果 |
|---|---|---|---|---|
| cook2 | 从零 | 100k / 6e-4 | 默认 Web 混合 + `HLBD_Full_V2` | 语言底座, CE 7.8 → 5.1 |
| stage2 | cook2 100k | 20k / 2e-4 | C4 0.25 / mC4 0.40 / FineWeb 0.25 / HLBD 0.10 | HLBD 映射训练集内精确 15.5% |
| stage3 | stage2 20k | 30k / 2e-4 | 同上 + `HLBD_Hardcore` ×3 | 之后所有实验的起点 |
| extra | stage3 30k | 30k / 2e-4 | 知识源 (维基 / arXiv / Code, 日志未完整取回) | — |
| extra_zh | extra 30k | 30k / 2e-4 | 百科 0.30 / 中文 cosmopedia 0.18 / 中文维基 0.08 / smollm 0.15 / HLBD 0.12 | 中文常识探针 2/25 |
| sft | stage3 30k | 6k / 1e-4 | coig-cqia + belle 多轮对话 | 对话格式 |
| rev4 ~ rev8 | stage3 30k | 30k / 1e-4 | 百科 0.40 + 常识反训练 / 频移 / 联想 | 见 `data/README.md` 实验记录 |

累计约 3.4B token (cook2 1.6B + 其余各 0.3 ~ 0.5B)。

### 现有顺序的问题

1. **知识来得太晚, 而且只有一个方向。** 百科等知识源在 extra / extra_zh 才加入, 这时模型已经按 "百科方向" 记住了事实;
   之后再补反向数据只能救回 10 ~ 20% (反转诅咒)。事实应该在第一次学到时就是双向的。
2. **分支太多, 没有主线。** extra、extra_zh、sft、rev4 ~ rev8 都从不同的检查点分出去, 收获 (常识反训练、频移、联想)
   没有累积到同一个模型里。
3. **推理数据和知识数据分开训。** 频移 / 联想单独加进来时, 原有能力会被挤掉 (频移的亲属留出 88% → 74%);
   新数据加入时必须按每行曝光量配权重, 并保留旧数据回放。
4. **缺少 "读资料再回答" 的训练。** 实验结论是凭记忆反答训练不出来, 但题目里给出前提时换方向、两跳串联都能到 90%;
   推理时检索 + 读资料作答是唯一可行的补救, 而现在没有任何数据教模型用检索到的资料。

## 2. 新的 Stage 规划

主线一条, 每个阶段都从上一阶段的最终检查点续训 (`--resume-weights-only`), 已有数据在后续阶段按比例回放。

| Stage | 名称 | 起点 | 步数 / lr | 目标 |
|---|---|---|---|---|
| S1 | 语言底座 | 复用 cook2 100k | — | 中英文语言模型 (已完成, 不重跑) |
| S2 | 双向知识注入 | S1 | 60k / 3e-4 | 学常识, 而且一开始就是双向的 |
| S3 | 结构映射 | S2 | 30k / 2e-4 | HLBD 多语言映射 + Hardcore |
| S4 | 思维训练 | S3 | 30k / 1e-4 | 换方向 (频移) + 两跳串联 (联想) + 读资料作答 |
| S5 | 对话对齐 | S4 | 6k / 1e-4 | 对话格式; 可选人格 SFT (超天酱) |

### S2 双向知识注入 (60k 步, 约 1B token)

| 数据 | 权重 |
|---|---|
| 百度百科 | 0.30 |
| 中文 cosmopedia | 0.12 |
| 中文 + 英文维基 | 0.10 |
| smollm (英文教科书) | 0.12 |
| mC4 / FineWeb (语言回放) | 0.12 |
| finemath | 0.04 |
| HLBD: `HLBD_Commonsense_Reverse.txt` (带 `反序:`) ×15 + `HLBD_Full_V2` | 0.20 |

- 常识反训练从这一阶段就加入, 让核心事实第一次出现就带正反两个方向和保实体反序句。
- 百科流不开机械反序 (`--baike-reverse-prob` 保持 0): 实验中 jieba / BPE 切分的百科反序都没有增益。
- 验收: 常识探针 (evalknow) 中文 ≥ 8/25; 常识反训练留出的反方向问答 ≥ 20%; 留出困惑度不高于 S1。

### S3 结构映射 (30k 步)

- HLBD: `HLBD_Full_V2` + `HLBD_Hardcore_Full_V2` ×3 + 常识反训练 ×15 (回放), HLBD 总权重 0.30。
- 其余 0.70 沿用 S2 的知识与语言数据, 防止知识被映射任务挤掉。
- 验收: HLBD 映射留出精确率高于 stage3 基线; 常识探针与反向问答不低于 S2 的 90%。

### S4 思维训练 (30k 步)

| 数据 | 上采样 | 作用 |
|---|---|---|
| `HLBD_FreqShift.txt` | ×6 | 换方向: 正 / 反 / 合 + 举一反三 |
| `HLBD_Association.txt` | ×10 | 两跳串联: 事实 / 联想 / 关联 |
| 读资料作答 (新数据, 待做) | ×8 | `资料: 北京是中国的首都。 问题: 中国的首都是哪里？ -> 答案: 北京` |
| 常识反训练 + HLBD Full/Hardcore | 同 S3 | 回放 |

- HLBD 权重 0.45, 其余 0.55 为 S2 的知识与语言回放 (等比缩小)。rev8 的 HLBD 占比是 0.58 / (0.58 + 0.72) ≈ 0.446,
  文件和倍数也与 rev8 相同, 所以已有数据每行的曝光量与 rev8 一致。
- 读资料作答数据做好之前, `--stage 4` 预设里只有频移 + 联想; 做好后把它加进 `_HLBD_S4`。
- 加入前先修两份数据的亲属问法冲突: 频移问 "B 是 A 的什么人" (儿子/女儿), 联想问 "A 是 C 的什么人" (外公/舅舅),
  问法相似、答案体系不同, 同时训练使频移亲属留出从 88% 降到 74%。
- 读资料作答: 资料句按百科方向写 (o 作主语), 问题按反方向问; 资料里混入 1 ~ 2 条无关句, 防止模型只抄第一句。
  这是凭记忆反答的替代路径: 推理时用检索把百科句放进上下文。
- 验收: 频移留出 ≥ 90%, 联想·给前提 ≥ 90%, 联想·记忆 (非类属) ≥ 30%, 读资料作答留出 ≥ 80%。

### S5 对话对齐 (6k 步)

- `--sft-data` coig-cqia + belle 多轮对话, 只在回答部分计损失 (quickcook SFT 模式)。
- 可选: 人格 SFT (`examples/training_scripts/training/sft_persona_yandere.py`) 只用于旧 HLBD seq2seq 模型,
  APT 主线若要人格, 需另做 quickcook 格式的人格对话数据。
- 验收: chat 能正常多轮对话; S4 的各项留出下降不超过 5 个百分点。

## 3. 用 quickcook 跑: `--stage`

各阶段的预设写在 `pretrain_quickcook.py` 的 `STAGE_PRESETS` 里: 数据源开关、各数据权重、HLBD 文件与上采样倍数
(取仓库 `data/` 下的文件)、步数、学习率, 2~5 还会打开 `--resume-weights-only`。
命令行里显式给出的参数优先, 预设不会覆盖 (例如 `--stage 4 --lr 5e-5` 用 5e-5)。启动时会打印实际用了哪些预设值。

```bash
COMMON="--model-arch apt --d-model 512 --num-heads 8 --num-layers 4 --max-seq-len 512 --batch-size 32 \
  --tokenizer-path tokenizer_65536.json --no-distributed"
# S1 已有 (cook2 100k), 不重跑
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage 2 --resume cook2/checkpoint_step_100000.pt --output-dir s2
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage 3 --resume s2/checkpoint_step_60000.pt  --output-dir s3
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage 4 --resume s3/checkpoint_step_30000.pt  --output-dir s4
python -m apt.trainops.scripts.pretrain_quickcook $COMMON --stage 5 --resume s4/checkpoint_step_30000.pt  --output-dir s5 \
  --sft-data coig_cqia.jsonl,belle.jsonl
```

- `--stage 2~5` 没给 `--resume` 会直接报错; `--stage 5` 没给 `--sft-data` 也会报错。
- 原来的 `--stage 2` (数学推理强化: proof-pile-2 / finemath / cosmopedia / code) 改名为 `--stage math`, 内容不变。
- 学习率: quickcook 用余弦调度, 前 10% 步预热到 `--lr`, 之后降到 0。

## 4. 每个阶段统一跑的评估

| 评估 | 脚本 | 看什么 |
|---|---|---|
| 留出困惑度 | quickcook 内置 | 语言能力没退化 |
| HLBD 映射 | `evalhc.py` | 多语言映射 |
| 常识探针 | `evalknow.py` | 中文 25 题 / 英文 15 题 |
| 常识反向留出 | `tools/eval_hlbd_commonsense_reverse.py` | 凭记忆反答 |
| 频移留出 | `evalfs.py` | 换方向 |
| 联想留出 | `evalassoc.py` | 两跳串联 |

S2 之后每个阶段都跑全部评估, 任何一项比上一阶段下降超过 10% 就先停下排查, 不进入下一阶段。

## 5. 成本 (nano5 normal2, H200 150 元/GPU 小时, 单卡约 14 步/秒)

| Stage | 步数 | 单卡时长 | 约计 |
|---|---|---|---|
| S2 | 60k | 1.2 小时 | 180 元 |
| S3 | 30k | 0.6 小时 | 90 元 |
| S4 | 30k | 0.6 小时 | 90 元 |
| S5 | 6k | 0.15 小时 | 25 元 |
| 评估 (每阶段) | — | 约 0.1 小时 | 15 元 |
| 合计 | | 约 3 小时 | 约 450 元 |

## 6. 待定

- **模型规模**: d512 × 4 (约 47M 参数, 其中嵌入约 34M) 很小; 若要换更大的模型 (如 d768 × 12), 需要从 S1 重新训练,
  成本约增加 10 倍。
- **S1 是否重跑**: 复用 cook2 最省钱; cook2 的 Web 混合以英文为主, 若希望中文底座更强, 可在 S2 前加 20k 步中文语料。
- **读资料作答数据**: 需要新写生成器, 并在 S4 之前做完。
