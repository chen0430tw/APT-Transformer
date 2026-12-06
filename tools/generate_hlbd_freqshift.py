#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HLBD 频移思维 (FreqShift) 数据集生成器 — 正 / 反 / 合 三式 + 举一反三

动机:
  常识反训练的实验 (tools/generate_hlbd_commonsense_reverse.py) 说明: 自回归模型只会说训练过的那个方向,
  不会自己把关系倒过来用 (反转诅咒)。保实体反序训练只能把没见过反向表述的事实救回 10~20%。
  这里换一个思路: 直接把同一个意思换方向的说法全部写出来, 并且把 "换方向" 本身当作一种可以学的操作来训练:

    正：这是红色的苹果。 反：苹果是红色的。 合：这苹果是红色的。

  每条知识写成一行 正/反/合 (三种说法在同一个上下文里共现), 再配上两个方向的问答,
  以及 "给出前提, 让模型换个方向说" 的举一反三问答 (逆关系: 大↔小, 早↔晚, 父亲↔儿子, 主动↔被动, 加↔减 ...)。

数据块:
  属性     这是红色的苹果 / 苹果是红色的 / 这苹果是红色的 (+ 同属性举一反三: 樱桃也是红色的)
  事实     常识反训练的 660 条事实 (首都 / 作者 / 之最 ...) 的 正(s→o) / 反(o→s) / 合(同行双向);
           常识反训练留出集里的事实整条跳过, 两份数据可以一起训练而不泄漏留出
  比较     真实有序事实 (动物大小 / 行星大小 / 山峰高低 / 朝代早晚 ...) + 随机数字: A比B大 ↔ B比A小, 含传递推理
  亲属     A是B的父亲 ↔ B是A的儿子 (按 B 的性别选女儿/儿子), 老师↔学生, 师父↔徒弟 ...
           问答写成「反过来，B是A的什么人？」: 与联想思维的两跳亲属题 (「按辈分推算，A是C的什么人？」)
           区分开, 否则两份数据一起训练时问法相似、答案体系不同, 互相干扰
  方位     照片里A在B的左边 ↔ B在A的右边; 排队A在B前面 ↔ B在A后面; 书在桌子上面 ↔ 桌子在书下面
  句式     猫抓住了老鼠 ↔ 老鼠被猫抓住了 ↔ 猫把老鼠抓住了 (主动 / 被动 / 把字句)
  因果     因为下雨了，所以地面湿了 ↔ 地面湿了，是因为下雨了
  类属     水果包括苹果 ↔ 苹果属于水果 ↔ 苹果是一种水果
  整体     汽车有轮子 ↔ 轮子是汽车的一部分
  算术     3加5等于8 ↔ 8减5等于3; 3乘4等于12 ↔ 12除以4等于3

留出评估 (举一反三泛化):
  比较 / 亲属 / 方位 / 句式 / 算术 的一部分组合在训练文本里完全不出现。留出题把前提写在题目里, 问换方向后的说法,
  例如「问题: 赵磊是周婷的爷爷。反过来，周婷是赵磊的什么人？ -> 答案: 孙女」。
  答对 = 学会了 "换方向" 这个操作, 而不是背过这句话。

输出:
  data/HLBD_FreqShift.txt             训练文本, 一行一条 (# 开头为注释), HLBDDataProcessor 直接读取
  data/HLBD_FreqShift_holdout.json    留出评估 (HLBD Hardcore 格式: data.<模块>[{input, output}])

用法:
  python tools/generate_hlbd_freqshift.py
  quickcook: --hlbd-path "data/HLBD_Full_V2.json,data/HLBD_Commonsense_Reverse.txt*15,data/HLBD_FreqShift.txt*8"
"""
import argparse
import importlib.util
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def qa(q, a):
    return f"问题: {q} -> 答案: {a}"


def triad(zheng, fan, he):
    return f"正：{zheng} 反：{fan} 合：{he}"


# ============================================================================
# 素材库
# ============================================================================

# (物体, 属性, 维度问法, 属性大类) — 正：这是{属性}的{物体}  反：{物体}是{属性}的  合：这{物体}是{属性}的
ATTRIBUTES = [
    ("苹果", "红色", "什么颜色", "颜色"), ("樱桃", "红色", "什么颜色", "颜色"), ("草莓", "红色", "什么颜色", "颜色"),
    ("香蕉", "黄色", "什么颜色", "颜色"), ("柠檬", "黄色", "什么颜色", "颜色"), ("玉米", "黄色", "什么颜色", "颜色"),
    ("橘子", "橙色", "什么颜色", "颜色"), ("胡萝卜", "橙色", "什么颜色", "颜色"),
    ("茄子", "紫色", "什么颜色", "颜色"), ("葡萄", "紫色", "什么颜色", "颜色"),
    ("草地", "绿色", "什么颜色", "颜色"), ("黄瓜", "绿色", "什么颜色", "颜色"), ("树叶", "绿色", "什么颜色", "颜色"),
    ("天空", "蓝色", "什么颜色", "颜色"), ("大海", "蓝色", "什么颜色", "颜色"),
    ("雪", "白色", "什么颜色", "颜色"), ("牛奶", "白色", "什么颜色", "颜色"), ("云", "白色", "什么颜色", "颜色"),
    ("煤", "黑色", "什么颜色", "颜色"), ("乌鸦", "黑色", "什么颜色", "颜色"),
    ("糖", "甜", "什么味道", "味道"), ("蜂蜜", "甜", "什么味道", "味道"), ("西瓜", "甜", "什么味道", "味道"),
    ("盐", "咸", "什么味道", "味道"), ("酱油", "咸", "什么味道", "味道"),
    ("醋", "酸", "什么味道", "味道"), ("青梅", "酸", "什么味道", "味道"),
    ("辣椒", "辣", "什么味道", "味道"), ("芥末", "辣", "什么味道", "味道"),
    ("苦瓜", "苦", "什么味道", "味道"), ("黑咖啡", "苦", "什么味道", "味道"),
    ("冰块", "冰凉", "冷还是热", "冷热"), ("雪糕", "冰凉", "冷还是热", "冷热"),
    ("开水", "滚烫", "冷还是热", "冷热"), ("火炉", "滚烫", "冷还是热", "冷热"),
    ("铁锅", "铁做", "用什么做", "材料"), ("木椅", "木头做", "用什么做", "材料"), ("纸箱", "纸做", "用什么做", "材料"),
    ("棉被", "棉花做", "用什么做", "材料"), ("玻璃杯", "玻璃做", "用什么做", "材料"), ("皮鞋", "皮革做", "用什么做", "材料"),
    ("足球", "圆", "什么形状", "形状"), ("硬币", "圆", "什么形状", "形状"), ("魔方", "方", "什么形状", "形状"),
    ("骰子", "方", "什么形状", "形状"),
]

# 真实有序事实: (前置量词, 正比较词, 反比较词, 从大到小排好的实体, 比较时的维度后缀)
ORDERED = [
    ("动物", "大", "小", ["蓝鲸", "大象", "马", "狗", "猫", "老鼠", "蚂蚁"], "体型"),
    ("行星", "大", "小", ["木星", "土星", "天王星", "海王星", "地球", "金星", "火星", "水星"], "个头"),
    ("山峰", "高", "低", ["珠穆朗玛峰", "乔戈里峰", "富士山", "华山", "泰山"], "海拔"),
    ("动物", "跑得快", "跑得慢", ["猎豹", "马", "人", "乌龟", "蜗牛"], "速度"),
    ("河流", "长", "短", ["长江", "黄河", "珠江", "淮河"], "长度"),
    ("国家", "大", "小", ["俄罗斯", "加拿大", "中国", "巴西", "澳大利亚", "印度"], "面积"),
    ("朝代", "早", "晚", ["夏朝", "商朝", "周朝", "秦朝", "汉朝", "晋朝", "隋朝", "唐朝", "宋朝", "元朝", "明朝", "清朝"], "时间"),
    ("东西", "重", "轻", ["大象", "牛", "人", "猫", "老鼠"], "体重"),
    ("东西", "热", "冷", ["太阳表面", "开水", "温水", "冰水"], "温度"),
    ("材料", "硬", "软", ["金刚石", "铁", "木头", "棉花"], "硬度"),
]

MALE = ["张伟", "王强", "李刚", "刘洋", "陈杰", "杨帆", "赵磊", "黄勇", "周涛", "吴斌", "徐亮", "孙浩"]
FEMALE = ["王芳", "李娜", "张敏", "刘静", "陈丽", "杨洁", "赵燕", "黄玲", "周婷", "吴霞", "徐慧", "孙悦"]

# (A 为男的称谓, A 为女的称谓, B 为男时的逆称谓, B 为女时的逆称谓)
KINSHIP = [
    ("父亲", "母亲", "儿子", "女儿"), ("爸爸", "妈妈", "儿子", "女儿"), ("爷爷", "奶奶", "孙子", "孙女"),
    ("外公", "外婆", "外孙", "外孙女"), ("哥哥", "姐姐", "弟弟", "妹妹"), ("弟弟", "妹妹", "哥哥", "姐姐"),
    ("丈夫", None, None, "妻子"), (None, "妻子", "丈夫", None),
    ("老师", "老师", "学生", "学生"), ("师父", "师父", "徒弟", "徒弟"), ("医生", "医生", "病人", "病人"),
    ("领导", "领导", "下属", "下属"), ("教练", "教练", "队员", "队员"),
]

OBJECTS = ["苹果", "香蕉", "杯子", "书包", "铅笔", "台灯", "闹钟", "花瓶", "足球", "雨伞", "帽子", "手机",
           "钥匙", "茶壶", "相框", "玩具熊", "地球仪", "篮子"]

# (上面的东西, 下面的东西) — 只用物理上说得通的组合
ABOVE = [("书", "桌子"), ("杯子", "桌子"), ("猫", "沙发"), ("台灯", "书桌"), ("帽子", "头"), ("雪", "屋顶"),
         ("鸟窝", "树枝"), ("风筝", "房子"), ("月亮", "山顶"), ("被子", "床"), ("画", "沙发"), ("飞机", "云")]

# (主语, 动词, 宾语) — 正：S V了 O  反：O 被 S V了  合：S 把 O V了
SVO = [
    ("猫", "抓住", "老鼠"), ("小明", "打破", "杯子"), ("大风", "吹倒", "大树"), ("妈妈", "洗干净", "衣服"),
    ("弟弟", "吃完", "蛋糕"), ("警察", "抓住", "小偷"), ("老师", "表扬", "学生"), ("小狗", "叼走", "拖鞋"),
    ("雨水", "打湿", "衣服"), ("哥哥", "修好", "自行车"), ("姐姐", "写完", "作业"), ("大火", "烧毁", "房子"),
    ("爸爸", "关上", "门"), ("小猫", "打翻", "牛奶"), ("医生", "治好", "病人"), ("工人", "建好", "大桥"),
    ("妹妹", "弄丢", "钥匙"), ("太阳", "晒干", "衣服"), ("同学们", "打扫干净", "教室"), ("农民", "收割完", "麦子"),
    ("厨师", "做好", "饭菜"), ("邮递员", "送来", "信"), ("洪水", "冲垮", "堤坝"), ("奶奶", "织好", "毛衣"),
    ("小鸟", "吃掉", "虫子"), ("司机", "停好", "汽车"), ("我", "读完", "这本书"), ("他", "借走", "雨伞"),
    ("蜜蜂", "蛰伤", "小狗"), ("小刚", "踢进", "足球"),
]

# 动词元素 × 实体类型: (动词, 可作主语的实体, 可作宾语的实体) — 组合生成几百组主谓宾 (只配语义说得通的类别)
_KIDS = ["小明", "小红", "小刚", "小丽", "弟弟", "妹妹"]
_ADULTS = ["妈妈", "爸爸", "爷爷", "奶奶", "哥哥", "姐姐"]
_PEOPLE = _KIDS + _ADULTS + ["我", "他", "她"]
VERB_FRAMES = [
    ("打破", _PEOPLE + ["小猫", "小狗"], ["杯子", "碗", "盘子", "花瓶", "镜子", "窗户玻璃"]),
    ("吃完", _PEOPLE, ["蛋糕", "面包", "苹果", "饺子", "米饭", "西瓜"]),
    ("洗干净", _ADULTS + ["我"], ["衣服", "袜子", "碗", "盘子", "床单", "苹果"]),
    ("写完", _KIDS + ["我", "他", "她"], ["作业", "日记", "信", "作文"]),
    ("读完", _PEOPLE, ["这本书", "报纸", "故事书", "那封信"]),
    ("关上", _PEOPLE + ["大风"], ["门", "窗户", "抽屉"]),
    ("打开", _PEOPLE, ["门", "窗户", "抽屉", "箱子", "电视"]),
    ("吹倒", ["大风", "台风"], ["大树", "篱笆", "广告牌", "自行车"]),
    ("打湿", ["雨水", "大雨", "海浪"], ["衣服", "头发", "书包", "鞋子"]),
    ("晒干", ["太阳"], ["衣服", "被子", "稻谷", "毛巾"]),
    ("修好", ["爸爸", "哥哥", "爷爷", "师傅", "工人"], ["自行车", "电脑", "手表", "椅子", "水管"]),
    ("弄丢", _PEOPLE, ["钥匙", "手套", "钱包", "雨伞", "铅笔"]),
    ("抓住", ["猫", "小猫"], ["老鼠"]), ("抓住", ["警察"], ["小偷"]), ("抓住", _KIDS, ["蝴蝶", "蜻蜓", "小鱼"]),
    ("送来", ["邮递员", "快递员"], ["信", "包裹", "报纸"]),
    ("叼走", ["小狗", "小猫", "老鹰", "乌鸦"], ["拖鞋", "骨头", "小鱼", "面包", "小鸡"]),
    ("打扫干净", _PEOPLE + ["同学们"], ["教室", "房间", "院子", "厨房"]),
    ("做好", ["妈妈", "奶奶", "爸爸", "厨师"], ["饭菜", "蛋糕", "饺子", "早饭"]),
    ("搬走", _ADULTS + ["工人"], ["桌子", "椅子", "箱子", "沙发"]),
    ("擦干净", _PEOPLE, ["桌子", "窗户", "黑板", "皮鞋"]),
    ("喝完", _PEOPLE, ["牛奶", "果汁", "那杯水", "汤"]),
    ("剪断", _ADULTS, ["绳子", "电线"]),
    ("撕破", _KIDS + ["小狗"], ["纸", "作业本", "衣服", "画"]),
    ("推倒", _KIDS + ["大风"], ["积木", "篱笆"]),
    ("救出", ["消防员"], ["小猫", "孩子", "老人"]),
    ("治好", ["医生"], ["病人", "奶奶的病"]),
    ("表扬", ["老师", "妈妈"], ["学生", "小明", "小红"]),
    ("批评", ["老师"], ["学生", "小刚"]),
    ("借走", _PEOPLE, ["书", "雨伞", "自行车", "铅笔"]),
    ("种下", ["爷爷", "农民", "同学们"], ["树苗", "种子", "玉米"]),
    ("收割完", ["农民"], ["麦子", "稻子"]),
    ("挂上", ["妈妈", "姐姐"], ["窗帘", "灯笼", "画"]),
    ("点燃", ["爸爸", "哥哥"], ["蜡烛", "鞭炮"]),
    ("吓跑", ["小狗", "小猫"], ["小鸟", "鸽子"]),
    ("咬坏", ["老鼠", "小狗"], ["鞋子", "电线", "书包"]),
    ("冲走", ["洪水", "大水"], ["小桥", "木头"]),
    ("融化", ["太阳", "阳光"], ["积雪", "冰块"]),
]

# (原因, 结果)
CAUSES = [
    ("下雨了", "地面湿了"), ("天气太冷", "湖面结冰了"), ("他没吃早饭", "他上午很饿"), ("闹钟没响", "他迟到了"),
    ("植物缺水", "叶子枯萎了"), ("用电太多", "保险丝烧断了"), ("太阳落山了", "天黑了"), ("她认真复习", "她考得很好"),
    ("风很大", "树叶被吹落了"), ("冰块放在太阳下", "冰块融化了"), ("月球挡住了太阳", "发生了日食"),
    ("地球自转", "有了白天和黑夜"), ("地球公转", "有了四季变化"), ("他每天锻炼", "他身体很健康"),
    ("水烧开了", "壶里冒出了白气"), ("路面结冰", "汽车容易打滑"), ("他感冒了", "他一直咳嗽"),
    ("灯泡坏了", "房间里很暗"),
]

CATEGORIES = {
    "水果": ["苹果", "香蕉", "橘子", "葡萄", "西瓜", "梨", "桃子", "草莓"],
    "蔬菜": ["白菜", "胡萝卜", "土豆", "黄瓜", "菠菜", "茄子", "芹菜"],
    "交通工具": ["汽车", "火车", "飞机", "轮船", "自行车", "地铁"],
    "乐器": ["钢琴", "小提琴", "吉他", "二胡", "笛子", "鼓"],
    "文具": ["铅笔", "橡皮", "尺子", "钢笔", "卷笔刀"],
    "家具": ["桌子", "椅子", "床", "沙发", "衣柜"],
    "哺乳动物": ["狗", "猫", "牛", "马", "老虎", "鲸"],
    "鸟类": ["麻雀", "老鹰", "鸽子", "企鹅", "鸵鸟"],
    "昆虫": ["蜜蜂", "蝴蝶", "蚂蚁", "蜻蜓", "蚊子"],
    "球类运动": ["足球", "篮球", "排球", "乒乓球", "羽毛球"],
}

# (整体, 部分)
PART_WHOLE = [
    ("汽车", "轮子"), ("鸟", "翅膀"), ("鱼", "鳃"), ("树", "树根"), ("人体", "心脏"), ("房子", "屋顶"),
    ("书", "封面"), ("手", "手指"), ("自行车", "链条"), ("电脑", "键盘"), ("花", "花瓣"), ("钟表", "指针"),
    ("眼睛", "瞳孔"), ("椅子", "椅背"),
]


# ============================================================================
# 各数据块: 每块返回 (训练行列表, {留出模块: [(input, output)]})
# ============================================================================

def block_attribute():
    lines = []
    by_attr = defaultdict(list)
    for obj, attr, dim, _ in ATTRIBUTES:
        by_attr[attr].append(obj)
    for obj, attr, dim, kind in ATTRIBUTES:
        a = f"{attr}的"   # 红色的 / 甜的 / 铁做的
        lines.append(triad(f"这是{a}{obj}。", f"{obj}是{a}。", f"这{obj}是{a}。"))
        lines.append(qa(f"{obj}是{dim}的？", a))
        lines.append(qa(f"这是{a}{obj}。{obj}是{dim}的？", a))
        others = [o for o in by_attr[attr] if o != obj]
        if others:
            lines.append(qa(f"举一个和{obj}一样是{a}东西。", others[0]))
            lines.append(f"举一反三：{obj}是{a}，" + "，".join(f"{o}也是{a}" for o in others) + "。")
    return lines, {}


def _load_cs_facts():
    path = ROOT / "tools" / "generate_hlbd_commonsense_reverse.py"
    spec = importlib.util.spec_from_file_location("hlbd_cs_rev", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_facts(random.Random(42)) + mod.build_facts(random.Random(43), mod.EXTRA_TABLES)


# 关系元素名: 回忆三元组〔实体｜关系｜实体〕中间那一格
RELATION_ELEMENT = {
    "capital": "首都", "work": "作者", "person": "称号", "superlative": "之最", "formula": "化学式",
    "element": "元素符号", "food": "主要食物", "year": "年份", "invention": "成就", "quantity": "数量",
}


def block_recall(skip_questions):
    """先回忆、再换方向 (三元组回忆链)。
    常识题按 s→o 方向问 (中国的首都是哪里？), 模型记住的却常常只有百科方向 (北京是中国的首都)。
    答案先写出百科方向的三元组和陈述, 再推出所问方向:
      问题: 中国的首都是哪里？ -> 答案: 回忆〔北京｜首都｜中国〕北京是中国的首都。所以中国的首都是北京。
    三元组按百科方向排 (o｜关系元素｜s), 与 HLBD 关系卡 "实体 -> 关系: 实体" 一致。
    只用常识反训练留出集以外的事实; 留出事实正是评估: 训练里只有它们的百科方向, 看模型能否靠回忆链答出反问。"""
    lines = []
    for f in _load_cs_facts():
        if any(q in skip_questions for q, _ in f.s2o_q):
            continue
        if not (f.s2o_anchor and f.o2s_anchor and f.s2o_q) or f.rel in ("definition", "category"):
            continue
        if f.rel == "person":
            zheng, fan, (q, _) = f.s2o_anchor[-1], f.o2s_anchor[-1], f.s2o_q[-1]
        else:
            zheng, fan, (q, _) = f.s2o_anchor[0], f.o2s_anchor[0], f.s2o_q[0]
        rel = RELATION_ELEMENT.get(f.rel)
        if f.rel == "province":
            rel = f.card[0].split("-> ")[1].split(":")[0]      # 省会 / 首府
        lines.append(qa(q, f"回忆〔{f.o}｜{rel}｜{f.s}〕{fan}所以{zheng}"))
    return lines, {}


def block_facts(skip_questions):
    """复用常识反训练的事实库, 正=s→o, 反=o→s, 合=同一行双向。常识反训练留出集里的事实跳过。"""
    facts = _load_cs_facts()
    lines, skipped = [], 0
    for f in facts:
        if any(q in skip_questions for q, _ in f.s2o_q):
            skipped += 1
            continue
        if not (f.s2o_anchor and f.o2s_anchor):
            continue
        if f.rel == "person":
            # 人物的第一条正向句是身份 (王羲之是东晋著名的书法家), 和反向句 (书圣是王羲之) 不是同一个关系; 改用称号那一对
            zheng, fan = f.s2o_anchor[-1], f.o2s_anchor[-1]      # 王羲之被称为“书圣”。 / 被称为“书圣”的是王羲之。
            he = f"{zheng[:-1]}，{fan}"
        else:
            zheng, fan = f.s2o_anchor[0], f.o2s_anchor[0]
            he = f.both[0] if f.both else f"{zheng[:-1]}；{fan}"
        lines.append(triad(zheng, fan, he))
        # 人物问称号用最后一个正向问题 (有什么称号或身份), 其他关系用第一个
        s2o = f.s2o_q[-1] if f.rel == "person" and f.s2o_q else (f.s2o_q[0] if f.s2o_q else None)
        o2s = f.o2s_q[0] if f.o2s_q else None
        if s2o:
            lines.append(qa(*s2o))
        if o2s:
            lines.append(qa(*o2s))
            # 举一反三: 题目里给出一个方向, 问另一个方向
            lines.append(qa(f"{zheng}那么{o2s[0]}", o2s[1]))
        if s2o:
            lines.append(qa(f"{fan}那么{s2o[0]}", s2o[1]))
    return lines, skipped


def compare_items(a, b, w1, w2, kind):
    """a 比 b {w1} (真实成立)。返回 (训练行, 举一反三问答 (input, output))."""
    zheng, fan = f"{a}比{b}{w1}。", f"{b}比{a}{w2}。"
    lines = [triad(zheng, fan, f"{a}比{b}{w1}，{b}比{a}{w2}。"),
             qa(f"{a}和{b}比，哪个更{w1.replace('跑得', '')}？", a),
             qa(f"{a}和{b}比，哪个更{w2.replace('跑得', '')}？", b)]
    probe = (f"{zheng}那么{b}比{a}怎么样？", f"{b}比{a}{w2}", [f"{a}比{b}{w1}", f"{b}比{a}{w2}"])
    return lines, probe


def block_compare(rng, holdout_frac):
    lines, hold = [], []
    pairs = []
    for _, w1, w2, items, _ in ORDERED:
        for i, j in itertools.combinations(range(len(items)), 2):
            pairs.append((items[i], items[j], w1, w2))
    # 随机数字比较
    nums = set()
    while len(nums) < 240:
        x, y = rng.sample(range(1, 100), 2)
        nums.add((max(x, y), min(x, y)))
    pairs += [(str(a), str(b), "大", "小") for a, b in sorted(nums)]
    rng.shuffle(pairs)
    k = round(len(pairs) * holdout_frac)
    held_pairs = set()
    for idx, (a, b, w1, w2) in enumerate(pairs):
        ls, probe = compare_items(a, b, w1, w2, None)
        if idx < k:
            hold.append(probe)          # 这一对在训练里完全不出现
            held_pairs.add((a, b, w1))
            continue
        lines += ls
        lines.append(qa(*probe[:2]))
    # 传递推理 (只用训练对里的真实有序列表, 三元组任意取)
    for _, w1, w2, items, _ in ORDERED:
        for i, j, m in itertools.combinations(range(len(items)), 3):
            a, b, c = items[i], items[j], items[m]
            if {(a, b, w1), (b, c, w1), (a, c, w1)} & held_pairs:
                continue
            if rng.random() < 0.35:
                lines.append(f"举一反三：{a}比{b}{w1}，{b}比{c}{w1}，所以{a}比{c}{w1}，{c}比{a}{w2}。")
    return lines, {"举一反三_比较": hold}


def block_kinship(rng, n_train, n_hold):
    combos = []
    for a, b in itertools.permutations(MALE + FEMALE, 2):
        a_m, b_m = a in MALE, b in MALE
        for rm, rf, im, inf in KINSHIP:
            r = rm if a_m else rf
            inv = im if b_m else inf
            if r and inv:
                combos.append((a, b, r, inv))
    # 按 "两个人" 这一无序对留出: 甲乙互换以后的说法 (乙是甲的姐姐 ↔ 甲是乙的弟弟) 就是留出题的答案, 不能进训练
    pair_sets = sorted({frozenset((a, b)) for a, b, _, _ in combos}, key=sorted)
    rng.shuffle(pair_sets)
    held_sets = set(pair_sets[:max(1, round(len(pair_sets) * n_hold / len(combos)))])
    rng.shuffle(combos)
    held = [c for c in combos if frozenset(c[:2]) in held_sets][:n_hold]
    train = [c for c in combos if frozenset(c[:2]) not in held_sets][:n_train]
    # 问句带 "反过来，" (换方向), 与联想思维的两跳亲属题 "按辈分推算，" (串联) 区分
    hold = [(f"{a}是{b}的{r}。反过来，{b}是{a}的什么人？", inv, [f"{a}是{b}的{r}", f"{b}是{a}的{inv}"])
            for a, b, r, inv in held]
    lines = []
    for a, b, r, inv in train:
        lines.append(triad(f"{a}是{b}的{r}。", f"{b}是{a}的{inv}。", f"{a}是{b}的{r}，{b}是{a}的{inv}。"))
        lines.append(qa(f"{a}是{b}的{r}。反过来，{b}是{a}的什么人？", inv))
        lines.append(qa(f"{b}是{a}的{inv}。反过来，{a}是{b}的什么人？", r))
    # 举一反三: 称谓对照
    for rm, rf, im, inf in KINSHIP:
        for r in dict.fromkeys(x for x in (rm, rf) if x):
            if im and inf and im != inf:
                lines.append(f"举一反三：甲是乙的{r}，如果乙是男的，乙就是甲的{im}；如果乙是女的，乙就是甲的{inf}。")
            elif im or inf:
                lines.append(f"举一反三：甲是乙的{r}，那么乙就是甲的{im or inf}。")
    return lines, {"举一反三_亲属": hold}


def block_position(rng, n_lr, n_q, holdout_frac):
    lines, hold = [], []
    lr = [(a, b) for a, b in itertools.permutations(OBJECTS, 2)]
    rng.shuffle(lr)
    lr = lr[:n_lr]
    k = round(len(lr) * holdout_frac)
    for idx, (a, b) in enumerate(lr):
        probe = (f"照片里，{a}在{b}的左边。{b}在{a}的哪一边？", "右边", [f"{a}在{b}的左边", f"{b}在{a}的右边"])
        if idx < k:
            hold.append(probe); continue
        lines.append(triad(f"照片里，{a}在{b}的左边。", f"照片里，{b}在{a}的右边。", f"照片里从左到右是{a}和{b}。"))
        lines.append(qa(*probe[:2]))
        lines.append(qa(f"照片里，{b}在{a}的右边。{a}在{b}的哪一边？", "左边"))
    people = MALE + FEMALE
    q = [(a, b) for a, b in itertools.permutations(people, 2)]
    rng.shuffle(q)
    q = q[:n_q]
    k = round(len(q) * holdout_frac)
    for idx, (a, b) in enumerate(q):
        probe = (f"排队的时候，{a}排在{b}前面。{b}排在{a}的前面还是后面？", "后面", [f"{a}排在{b}前面", f"{b}排在{a}后面"])
        if idx < k:
            hold.append(probe); continue
        lines.append(triad(f"排队的时候，{a}排在{b}前面。", f"排队的时候，{b}排在{a}后面。", f"{a}和{b}排队，{a}在前，{b}在后。"))
        lines.append(qa(*probe[:2]))
    for top, bottom in ABOVE:
        lines.append(triad(f"{top}在{bottom}上面。", f"{bottom}在{top}下面。", f"{bottom}上面有{top}。"))
        lines.append(qa(f"{top}在{bottom}上面。{bottom}在{top}的上面还是下面？", "下面"))
    lines.append("举一反三：A在B的左边，B就在A的右边；A在B上面，B就在A下面；A排在B前面，B就排在A后面。")
    return lines, {"举一反三_方位": hold}


def svo_combos(r, n):
    """动词元素 × 实体类型 组合出主谓宾: 每个动词只配语义说得通的主语类和宾语类, 再随机抽 n 组。"""
    combos = set()
    for verb, subs, objs in VERB_FRAMES:
        for s in subs:
            for o in objs:
                if s != o:
                    combos.add((s, verb, o))
    combos = sorted(combos)
    r.shuffle(combos)
    return combos[:n]


def block_svo(rng, holdout_frac, n_combo=0, seed=0):
    items = list(SVO)
    rng.shuffle(items)          # 与扩充前消耗同样的随机数, 后面各块的留出不变
    k = round(len(items) * holdout_frac)
    if n_combo:
        # 手写清单的留出/训练划分保持不变; 组合出来的新三元组用独立随机数另外划分, 且不与手写清单重复
        r2 = random.Random(seed + 7)
        hand = set(items)
        extra = [c for c in svo_combos(r2, n_combo + len(hand)) if c not in hand][:n_combo]
        k2 = round(len(extra) * holdout_frac)
        items = items[:k] + extra[:k2] + items[k:] + extra[k2:]
        k += k2
    lines, hold = [], []
    for idx, (s, v, o) in enumerate(items):
        zheng, fan, he = f"{s}{v}了{o}。", f"{o}被{s}{v}了。", f"{s}把{o}{v}了。"
        if idx < k:
            keys = [zheng[:-1], fan[:-1], he[:-1]]
            hold.append((f"{zheng}换成被字句怎么说？", fan[:-1], keys))
            hold.append((f"{fan}换成主动的说法怎么说？", zheng[:-1], keys))
            continue
        lines.append(triad(zheng, fan, he))
        lines.append(qa(f"{zheng}换成被字句怎么说？", fan[:-1]))
        lines.append(qa(f"{fan}换成主动的说法怎么说？", zheng[:-1]))
        lines.append(qa(f"{zheng}换成把字句怎么说？", he[:-1]))
        lines.append(qa(f"{fan}是谁{v}了{o}？", s))
    lines.append("举一反三：「A 做了 B」可以说成「B 被 A 做了」，也可以说成「A 把 B 做了」，三句话是同一个意思。")
    return lines, {"举一反三_句式": hold}


def block_cause():
    lines = []
    for c, e in CAUSES:
        lines.append(triad(f"因为{c}，所以{e}。", f"{e}，是因为{c}。", f"{c}，导致{e}。"))
        lines.append(qa(f"因为{c}，所以{e}。{e}的原因是什么？", c))
        lines.append(qa(f"{e}，是因为{c}。{c}带来了什么结果？", e))
    return lines, {}


def block_category(rng):
    lines = []
    for cat, items in CATEGORIES.items():
        for it in items:
            lines.append(triad(f"{cat}包括{it}。", f"{it}属于{cat}。", f"{it}是一种{cat}。"))
            lines.append(qa(f"{it}属于哪一类？", cat))
            lines.append(qa(f"{cat}包括{it}。那么{it}属于什么？", cat))
        others = items[:]
        rng.shuffle(others)
        lines.append(f"举一反三：{others[0]}是一种{cat}，" + "、".join(others[1:]) + f"也都是{cat}。")
        lines.append(qa(f"举出几种{cat}。", "、".join(items[:3])))
    return lines, {}


def block_part_whole():
    lines = []
    for whole, part in PART_WHOLE:
        lines.append(triad(f"{whole}有{part}。", f"{part}是{whole}的一部分。", f"{part}长在{whole}上，是{whole}的一部分。"
                           if whole in ("鸟", "鱼", "树", "人体", "手", "花", "眼睛") else f"{part}是{whole}上的一部分。"))
        lines.append(qa(f"{part}是什么东西的一部分？", whole))
        lines.append(qa(f"{whole}有{part}。那么{part}和{whole}是什么关系？", f"{part}是{whole}的一部分"))
    return lines, {}


def block_arith(rng, n_add, n_mul, holdout_frac):
    # 按无序数对留出: 训练里的 b+a 的 "合" 句会写出 a+b 的逆运算, 所以两种顺序要一起留出
    add = set()
    while len(add) < n_add:
        x, y = rng.randint(1, 60), rng.randint(1, 60)
        add.add((min(x, y), max(x, y)))
    mul = [(a, b) for a in range(2, 13) for b in range(a, 13)][:n_mul]
    rng.shuffle(mul)
    mul = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in mul]
    lines, hold = [], []
    add = sorted(add)
    rng.shuffle(add)
    add = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in add]
    k = round(len(add) * holdout_frac)
    for idx, (a, b) in enumerate(add):
        c = a + b
        probe = (f"已知{a}加{b}等于{c}，{c}减{b}等于几？", str(a), [f"{a}加{b}等于{c}", f"{c}减{b}等于{a}"])
        if idx < k:
            hold.append(probe); continue
        lines.append(triad(f"{a}加{b}等于{c}。", f"{c}减{b}等于{a}。", f"{a}加{b}等于{c}，{c}减{a}等于{b}。"))
        lines.append(qa(*probe[:2]))
    k = round(len(mul) * holdout_frac)
    for idx, (a, b) in enumerate(mul):
        c = a * b
        probe = (f"已知{a}乘{b}等于{c}，{c}除以{b}等于几？", str(a), [f"{a}乘{b}等于{c}", f"{c}除以{b}等于{a}"])
        if idx < k:
            hold.append(probe); continue
        lines.append(triad(f"{a}乘{b}等于{c}。", f"{c}除以{b}等于{a}。", f"{a}乘{b}等于{c}，{c}除以{a}等于{b}。"))
        lines.append(qa(*probe[:2]))
    lines.append("举一反三：加法和减法互为逆运算，a加b等于c，就有c减b等于a；乘法和除法互为逆运算，a乘b等于c，就有c除以b等于a。")
    return lines, {"举一反三_算术": hold}


def main():
    ap = argparse.ArgumentParser(description="生成 HLBD 频移思维 (正/反/合 + 举一反三) 数据集")
    ap.add_argument("--out", default="data/HLBD_FreqShift.txt")
    ap.add_argument("--holdout-out", default="data/HLBD_FreqShift_holdout.json")
    ap.add_argument("--commonsense-holdout", default="data/HLBD_Commonsense_Reverse_holdout.json",
                    help="常识反训练留出集: 其中的事实不写进本数据集, 避免两份数据一起训练时泄漏")
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--svo-combos", type=int, default=600, help="动词元素 × 实体类型组合生成的主谓宾数 (0=只用手写清单)")
    ap.add_argument("--no-recall", dest="recall", action="store_false", help="不生成三元组回忆链问答")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    skip_q = set()
    cs_hold = ROOT / args.commonsense_holdout
    if cs_hold.exists():
        for v in json.loads(cs_hold.read_text(encoding="utf-8"))["data"].values():
            skip_q.update(it["input"] for it in v)

    blocks, holdout, leak_keys = {}, defaultdict(list), []

    def add(name, res):
        ls, hd = res
        blocks[name] = ls
        for k, v in hd.items():
            for q, a, keys in v:
                holdout[k].append({"input": q, "output": a})
                leak_keys.extend(keys)

    add("属性", block_attribute())
    fact_lines, n_skip = block_facts(skip_q)
    blocks["事实"] = fact_lines
    add("比较", block_compare(rng, args.holdout_frac))
    add("亲属", block_kinship(rng, n_train=900, n_hold=150))
    add("方位", block_position(rng, n_lr=360, n_q=240, holdout_frac=args.holdout_frac))
    add("句式", block_svo(rng, args.holdout_frac, n_combo=args.svo_combos, seed=args.seed))
    add("因果", block_cause())
    add("类属", block_category(rng))
    add("整体", block_part_whole())
    add("算术", block_arith(rng, n_add=500, n_mul=121, holdout_frac=args.holdout_frac))
    if args.recall:
        add("回忆", block_recall(skip_q))

    # 留出泄漏检查: 留出组合的正反两种说法都不能出现在任何训练行里 (数字两侧不能紧挨数字, 避免 7比3大 误配 17比3大)
    all_lines = [l for ls in blocks.values() for l in ls]
    corpus = "\n".join(all_lines)
    leak = [k for k in set(leak_keys) if re.search(r"(?<![0-9])" + re.escape(k) + r"(?![0-9])", corpus)]
    assert not leak, f"留出组合泄漏进训练文本: {leak[:5]}"

    lines, seen = [], set()
    for l in all_lines:
        if l not in seen:
            seen.add(l); lines.append(l)
    rng.shuffle(lines)

    out = ROOT / args.out
    header = [
        "# HLBD 频移思维 (FreqShift) — 由 tools/generate_hlbd_freqshift.py 生成, 请勿手改",
        "# 每行一条训练文本; # 开头为注释。正：原方向 反：换方向 合：两个方向合在一句; 另有两个方向的问答和举一反三问答。",
        f"# 共 {len(lines)} 行: " + ", ".join(f"{k} {len(v)}" for k, v in blocks.items())
        + f"; 常识反训练留出事实跳过 {n_skip} 条; seed={args.seed}",
    ]
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header + lines) + "\n")

    hold = {
        "metadata": {
            "description": "HLBD 频移思维的举一反三留出集: 这些组合在训练文本里完全不出现, 题目给出一个方向的前提, "
                           "问换方向后的说法。答对 = 学会了换方向这个操作。不要放进训练。",
            "source": args.out, "seed": args.seed,
            "total_samples": sum(len(v) for v in holdout.values()), "modules": sorted(holdout),
        },
        "data": dict(sorted(holdout.items())),
    }
    with open(ROOT / args.holdout_out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(hold, ensure_ascii=False, indent=2))

    print(f"训练文本 {len(lines)} 行 → {out}")
    for k, v in blocks.items():
        print(f"  {k:4s} {len(v):5d} 行")
    print(f"常识反训练留出事实跳过 {n_skip} 条")
    print(f"留出评估 {hold['metadata']['total_samples']} 题 → {args.holdout_out}: "
          + ", ".join(f"{k} {len(v)}" for k, v in sorted(holdout.items())))


if __name__ == "__main__":
    main()
