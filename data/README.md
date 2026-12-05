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

- `HLBD_FreqShift.txt` - HLBD 频移思维 (正 / 反 / 合 三式 + 举一反三), 纯文本一行一条
  - 每条知识写成一行 `正：这是红色的苹果。 反：苹果是红色的。 合：这苹果是红色的。`, 再配两个方向的问答和
    "题目给出一个方向、问另一个方向" 的举一反三问答
  - 数据块: 属性 / 常识事实 (复用常识反训练的事实库) / 比较 (大↔小, 早↔晚, 含传递) / 亲属 (父亲↔儿子) /
    方位 (左↔右, 前↔后, 上↔下) / 句式 (主动↔被动↔把字句) / 因果 / 类属 / 整体与部分 / 算术 (加↔减, 乘↔除)
  - `HLBD_FreqShift_holdout.json`: 举一反三留出集, 这些组合 (按无序对) 在训练文本里完全不出现, 只用于评估
  - 常识反训练留出集里的事实不写进本数据集, 两份数据可以一起训练
  - 由 `tools/generate_hlbd_freqshift.py` 生成; quickcook 用法: `--hlbd-path "...,data/HLBD_FreqShift.txt*8"`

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
