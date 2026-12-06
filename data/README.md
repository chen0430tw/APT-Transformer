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

- `HLBD_Association.txt` - HLBD 联想思维 (事实 / 联想 / 关联 两跳推理链), 纯文本一行一条
  - 每条写成 `事实：苹果是红色的。 联想：红色是一种色彩。 关联：所以苹果有色彩。`, 两跳事实各自另起一行,
    再配 "推理链作答" 和 "题目给出前提" 两种问答; 链的方向都从 A 往前走, 不需要反向回忆
  - 数据块: 属性 / 类属 (类的特征传给成员) / 地点 (景点→城市→省或国家) / 大洲 / 化学 (化学式→元素, 自动拆分) /
    世纪 (年份自动换算) / 作品 (作者的时代) / 食性 / 材料性质 / 天体 / 亲属组合 (父亲的母亲→奶奶, 只考给前提), 共 1588 条链
  - `HLBD_Association_holdout.json`: 两跳组合留出集, 两跳事实在训练里各自出现, 但链、结论和问题都不出现;
    `联想组合_记忆` 只给问题, `联想组合_给前提` 在题目里写出两跳事实
  - 不使用常识反训练留出事实的 s→o 表述, 可与 HLBD_Commonsense_Reverse 一起训练
  - 由 `tools/generate_hlbd_association.py` 生成; quickcook 用法: `--hlbd-path "...,data/HLBD_Association.txt*10"`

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
