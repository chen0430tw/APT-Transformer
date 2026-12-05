# Data Directory

This directory contains datasets for APT-Transformer training.

## Available Datasets

- `HLBD_Hardcore_Full.json` - HLBD Hardcore dataset (575 samples)
  - 5 modules: geometry, arithmetic, zodiac, physics, reverse_english
  - Designed to prevent shortcut learning

- `HLBD_Commonsense_Reverse.txt` - HLBD 常识反训练 (常识锚点 + 正问/反问), 纯文本一行一条
  - 303 条事实 (首都 / 省会 / 作者 / 人物 / 之最 / 化学式 / 元素符号 / 食性 / 年份 / 发明 / 数量 / 定义 / 分类)
  - 每条事实给出双向陈述、正反问答、判断反例和关系卡, 缓解 "百科只写一个方向" 导致的反转诅咒
  - 默认附带保实体反序句 (`反序: 首都的中国是北京。`): 只有双向表述时留出事实的反方向问答 0%,
    加入反序句后 21.7% (B200 实测, 详见生成脚本文件头); 评估用 `tools/eval_hlbd_commonsense_reverse.py`
  - `HLBD_Commonsense_Reverse_holdout.json`: 反转泛化留出集 (训练里只出现百科方向), 只用于评估
  - 由 `tools/generate_hlbd_commonsense_reverse.py` 生成; quickcook 用法: `--hlbd-path "...,data/HLBD_Commonsense_Reverse.txt*4"`

## Dataset Format

All datasets use JSON format with the following structure:

```json
{
  "metadata": {
    "total_samples": 575,
    "modules": ["geometry", "arithmetic", "zodiac", "physics", "reverse_english"]
  },
  "data": {
    "module_name": [
      {"input": "...", "output": "..."},
      ...
    ]
  }
}
```

## Generating New Datasets

Use the dataset generation tool:

```bash
python tools/generate_hlbd_hardcore.py
```
