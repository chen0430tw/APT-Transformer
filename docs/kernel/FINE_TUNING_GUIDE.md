# APT 模型微调指南

微调就是从一个已有的 quickcook 检查点加载权重，再用新数据接着训练。

`fine-tune` 命令和 `apt.trainops.engine.finetuner` 只是 `pretrain_quickcook` 的一层封装。训练循环、分词、打包、学习率调度和检查点保存，都和主线训练 (见 [APT_TRAINING_STAGES.md](../APT_TRAINING_STAGES.md)) 是同一套代码。

封装替你做的事:

1. **读取模型结构**：从检查点的 `model_config` 读出 `arch / d_model / num_heads / num_layers / max_seq_len`，不用手写。
2. **找分词器**：在检查点旁边找 `tokenizer.json`，找不到就找唯一的 `tokenizer*.json`，也可以用 `--tokenizer-path` 指定。quickcook 会把分词器存进输出目录，所以微调结果可以直接作为下一次微调的起点。
3. **按数据类型选择训练方式**：

   | `--data-path` 里的项 | 训练方式 | 算 loss 的部分 |
   |---|---|---|
   | `.json` / `.jsonl` | SFT 对话 (`用户：…\n助手：…`)，格式支持 prompt/response、instruction/input/output、ShareGPT、OpenAI messages | 只算助手回答 |
   | 其他文件、目录、通配符 (`.txt .md .markdown .text .rst .tex`) | 本地纯文本继续预训练 | 整段都算 |
   | 两种都有 | 混合，纯文本块占 `--text-ratio`，其余是 SFT 对话 | 各按各的 |

   规则:
   - 多项之间用逗号分隔，每项可以加 `*N` 上采样 N 倍。
   - 只给纯文本时，会关掉默认的网络数据源，本地文本就是唯一来源。

4. **换算训练步数**：quickcook 的数据流会无限循环，所以必须给出步数。给了 `--max-steps` 就直接用；否则用分词器把数据实际编码一遍，按 `--epochs` 换算成步数。
   - 一遍数据的块数约等于 token 数 ÷ `max_seq_len`。
   - 混合时，epochs 指纯文本 (也就是新内容) 过几遍，SFT 部分按比例跟着走。
   - 梯度累积固定为 1，每步就是 `--batch-size` 个样本，换算才对得上。不显式给出的话，Blackwell 档位会把梯度累积改成 2，实际训练的遍数会翻倍。
5. **启动训练**：用子进程运行 quickcook，结束后返回最后一个检查点的路径。

## 命令行

```bash
# 对话 SFT
python -m apt_model fine-tune --model-path apt.pt --data-path chat.json --max-steps 3000 --learning-rate 5e-5

# 本地纯文本继续预训练, 按遍数换算步数
python -m apt_model fine-tune --model-path apt.pt --data-path book.md --epochs 3 --batch-size 8

# 学一本书 + 对话回放防遗忘 (纯文本 50%)
python -m apt_model fine-tune --model-path apt.pt \
  --data-path "book.md,sft/self_cog.json*100,sft/hlbd_sft_replay.json*4" --text-ratio 0.5 --epochs 20
```

| 参数 | 说明 |
|---|---|
| `--model-path` | 起点检查点 (quickcook 格式, 需含 `model_config`) |
| `--data-path` | 训练数据，见上表 |
| `--max-steps` | 总步数，给了就不按 `--epochs` 换算 |
| `--epochs` | 数据遍数，没给 `--max-steps` 时用来换算步数 (默认 20) |
| `--batch-size` / `--learning-rate` | 每步样本数 / 学习率 (微调常用 5e-5 到 1e-4) |
| `--text-ratio` | 混合时纯文本块所占比例 (默认 0.5) |
| `--tokenizer-path` | 分词器，默认在检查点旁边找 |
| `--save-path` | 输出目录 |
| `--save-steps` | 每隔多少步存一次检查点，结束时一定会存 |
| `--covariance` | 微调期间继续做协变 (反思 → 结构改动 → 复评)，只支持单卡，见 [APT_COVARIANCE.md](../APT_COVARIANCE.md) |

起点检查点带协变结构 (`model_config["covariance_structure"]`) 时，不论给不给 `--covariance`，都会先按它恢复结构再加载权重。

**不支持的旧选项**：`--val-data-path`、`--freeze-*`、`--max-samples` 会直接报错，不会被静默忽略，因为 quickcook 没有验证集早停和层冻结。`--early-stopping-patience`、`--eval-steps` 对 fine-tune 不起作用。

## Python

```python
from apt.trainops.engine.finetuner import FineTuner, fine_tune_model

ckpt = fine_tune_model("apt.pt", "book.md,chat.json*4", epochs=3, batch_size=8,
                       learning_rate=5e-5, text_ratio=0.5, save_path="ft_out")

ft = FineTuner("apt.pt")                       # 读 model_config, 找分词器
print(ft.fine_tune("book.md", epochs=1, dry_run=True))   # 只看将要执行的 quickcook 命令和换算出的步数
ckpt = ft.fine_tune(sft_data="chat.json", text_path="corpus/", max_steps=2000,
                    extra_args=["--dataloader-num-workers", "2"])   # extra_args 原样传给 quickcook
```

`fine_tune` 返回最终检查点路径。数据路径可以是相对路径，会被转成绝对路径。需要 quickcook 的其他功能时 (协变、`--torch-compile` 等)，通过 `extra_args` 传入。

## 经验 (2026-12, 86M 的 APT)

- **只用原文续训会冲掉对话能力**：用《430理论》原文从 b430 续训 3000 步后，自我认知从 6/8 掉到 1/8。要保住对话能力，就混入对话回放 (`--text-ratio 0.5`)。
- **背不下整本书**：原文加回放、全书过 42 遍之后，依然一处原文都背不出来。小模型想答出书里的内容，更可行的是把书改写成短问答做 SFT，或者推理时检索原文放进上下文。
- 详细数字见 [APT_TRAINING_STAGES.md](../APT_TRAINING_STAGES.md) 的"本地纯文本继续预训练"一节。
