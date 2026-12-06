#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HLBD 联想思维 (Association) 数据集生成器 — 事实 / 联想 / 关联 两跳推理链

  事实：苹果是红色的。 联想：红色是一种色彩。 关联：所以苹果有色彩。

每条是一个两跳链: 事实 (A 与 B 的关系) + 联想 (B 与 C 的关系) → 关联 (A 与 C 的关系)。
链的方向全部从 A 出发往前走 (A→B→C), 不需要反向回忆, 避开反转诅咒;
频移思维 (HLBD_FreqShift) 训练 "换方向", 这份数据训练 "接着往下想"。

数据块 (除 "属性" 外的事实都可核对):
  属性     苹果是红色的 → 红色是一种色彩 → 所以苹果有色彩
  类属     企鹅是鸟类 → 鸟类身上长着羽毛 → 所以企鹅身上长着羽毛 (类的共同特征传给成员)
  地点     西湖在杭州 → 杭州是浙江的省会 → 所以西湖在浙江;  埃菲尔铁塔在巴黎 → 巴黎是法国的首都 → 所以在法国
  大洲     北京是中国的首都 → 中国在亚洲 → 所以北京在亚洲
  化学     H2O是水的化学式 → H是氢的元素符号 → 所以水含有氢元素 (由化学式自动拆出元素)
  世纪     1949年，中华人民共和国成立 → 1949年属于20世纪 → 所以中华人民共和国成立是在20世纪 (自动换算)
  作品     司马迁写了《史记》 → 司马迁是西汉的史学家 → 所以《史记》出自西汉的史学家之手
  食性     大熊猫主要以竹子为食 → 竹子是植物 → 所以大熊猫主要吃植物
  材料     铁钉是铁做的 → 铁会生锈 → 所以铁钉会生锈
  天体     地球绕着太阳转 → 太阳是一颗恒星 → 所以地球绕着一颗恒星转
每条链写成一行 事实/联想/关联, 两跳事实各自另起一行单独出现, 再配一条 "推理链作答" 的问答和一条 "题目给出前提" 的问答。

留出评估 (两跳组合泛化):
  每类可提问的链随机留出约 15%: 两跳事实照常单独出现在训练里, 但这条链、它的结论、它的问题都不出现。
  - 联想组合_记忆: 只问问题 (西湖在哪个省级行政区？), 模型要自己把两条记住的事实串起来
  - 联想组合_给前提: 题目里写出两跳事实, 再问 (测在上下文里串联)
  与常识反训练 (HLBD_Commonsense_Reverse) 一起训练时不泄漏它的留出: 涉及其留出事实的 s→o 表述一律不用

输出:
  data/HLBD_Association.txt            训练文本, 一行一条 (# 开头为注释)
  data/HLBD_Association_holdout.json   留出评估 (data.<模块>[{input, output}]; 多个答案用 、 分隔, 需全部答出)

用法:
  python tools/generate_hlbd_association.py
  quickcook: --hlbd-path "...,data/HLBD_FreqShift.txt*6,data/HLBD_Association.txt*10"
"""
import argparse
import importlib.util
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def qa(q, a):
    return f"问题: {q} -> 答案: {a}"


def body(s):
    return s[:-1] if s and s[-1] in "。！？" else s


class Chain:
    def __init__(self, kind, fact, assoc, concl, q=None, a=None, ctx_only=False):
        self.kind, self.fact, self.assoc, self.concl = kind, fact, assoc, concl   # 三句都带句号; concl 以 "所以" 开头
        self.q, self.a = q, a                                                     # 开放式问题与标准答案 (None = 不参与留出)
        self.ctx_only = ctx_only    # 虚构人名的假设关系: 不单独写出两跳事实, 只考 "给前提" 推理


def _load_cs():
    path = ROOT / "tools" / "generate_hlbd_commonsense_reverse.py"
    spec = importlib.util.spec_from_file_location("hlbd_cs_rev", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 素材
# ============================================================================

ATTR_CHAINS = [  # (物体, 属性, 属性的上位概念)
    ("苹果", "红色", "色彩"), ("樱桃", "红色", "色彩"), ("香蕉", "黄色", "色彩"), ("柠檬", "黄色", "色彩"),
    ("橘子", "橙色", "色彩"), ("茄子", "紫色", "色彩"), ("草地", "绿色", "色彩"), ("天空", "蓝色", "色彩"),
    ("雪", "白色", "色彩"), ("煤", "黑色", "色彩"),
    ("糖", "甜", "味道"), ("蜂蜜", "甜", "味道"), ("盐", "咸", "味道"), ("醋", "酸", "味道"),
    ("辣椒", "辣", "味道"), ("苦瓜", "苦", "味道"),
    ("足球", "圆", "形状"), ("硬币", "圆", "形状"), ("魔方", "方", "形状"),
    ("冰块", "冰凉", "温度感觉"), ("开水", "滚烫", "温度感觉"),
]

CLASS_MEMBERS = {
    "哺乳动物": ["狗", "猫", "牛", "马", "老虎", "狮子", "鲸", "海豚", "蝙蝠", "大象", "大熊猫", "兔子", "熊", "狼",
             "狐狸", "猴子", "长颈鹿", "斑马", "骆驼", "袋鼠", "羊", "猪", "松鼠", "河马", "北极熊", "海豹"],
    "鸟类": ["麻雀", "老鹰", "鸽子", "企鹅", "鸵鸟", "燕子", "孔雀", "乌鸦", "喜鹊", "啄木鸟", "天鹅", "鸭子", "鹦鹉",
           "猫头鹰", "丹顶鹤", "火烈鸟"],
    "鱼类": ["鲤鱼", "鲨鱼", "金鱼", "草鱼", "带鱼", "金枪鱼", "鲈鱼", "三文鱼", "鳕鱼", "小丑鱼"],
    "爬行动物": ["蛇", "乌龟", "鳄鱼", "蜥蜴", "壁虎", "变色龙", "海龟", "科莫多巨蜥"],
    "两栖动物": ["青蛙", "蟾蜍", "蝾螈", "大鲵"],
    "昆虫": ["蜜蜂", "蝴蝶", "蚂蚁", "蜻蜓", "蚊子", "蝗虫", "蟋蟀", "瓢虫", "苍蝇", "萤火虫", "螳螂", "蝉"],
    "植物": ["松树", "柳树", "银杏", "玫瑰", "菊花", "荷花", "小麦", "水稻", "杨树", "桃树", "竹子", "向日葵",
           "仙人掌", "玉米", "牡丹", "梅花"],
}
# (类, 联想句谓语, 问题模板 {x}, 答案) — 问题为 None 的不参与留出
CLASS_PROPS = [
    ("哺乳动物", "用乳汁哺育幼崽", None, None),
    ("哺乳动物", "是脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "脊椎动物"),
    ("哺乳动物", "是恒温动物", "{x}是恒温动物还是变温动物？", "恒温动物"),
    ("鸟类", "身上长着羽毛", "{x}身上长着什么？", "羽毛"),
    ("鸟类", "是脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "脊椎动物"),
    ("鸟类", "是恒温动物", "{x}是恒温动物还是变温动物？", "恒温动物"),
    ("鸟类", "通过产卵繁殖", None, None),
    ("鸟类", "有喙", "{x}的嘴叫什么？", "喙"),
    ("鱼类", "用鳃呼吸", "{x}用什么呼吸？", "鳃"),
    ("鱼类", "是脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "脊椎动物"),
    ("鱼类", "是变温动物", "{x}是恒温动物还是变温动物？", "变温动物"),
    ("鱼类", "生活在水中", "{x}生活在什么地方？", "水中"),
    ("爬行动物", "是脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "脊椎动物"),
    ("爬行动物", "是变温动物", "{x}是恒温动物还是变温动物？", "变温动物"),
    ("两栖动物", "是脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "脊椎动物"),
    ("两栖动物", "是变温动物", "{x}是恒温动物还是变温动物？", "变温动物"),
    ("昆虫", "有六条腿", "{x}有几条腿？", "六条"),
    ("昆虫", "是无脊椎动物", "{x}是脊椎动物还是无脊椎动物？", "无脊椎动物"),
    ("昆虫", "的身体分为头、胸、腹三部分", "{x}的身体分为哪几部分？", "头、胸、腹"),
    ("昆虫", "有一对触角", "{x}有几对触角？", "一对"),
    ("植物", "能进行光合作用", "{x}能进行什么作用？", "光合作用"),
    ("植物", "通过根吸收水分", "{x}通过什么吸收水分？", "根"),
    ("植物", "需要阳光才能生长", None, None),
]

# (景点, 所在城市) — 城市须是省会/首府或国家首都
LANDMARKS = [
    ("西湖", "杭州"), ("兵马俑", "西安"), ("大雁塔", "西安"), ("布达拉宫", "拉萨"), ("黄鹤楼", "武汉"),
    ("岳麓书院", "长沙"), ("滕王阁", "南昌"), ("中山陵", "南京"), ("趵突泉", "济南"), ("中央大街", "哈尔滨"),
    ("故宫", "北京"), ("天安门", "北京"), ("埃菲尔铁塔", "巴黎"), ("卢浮宫", "巴黎"), ("大本钟", "伦敦"),
    ("古罗马斗兽场", "罗马"), ("克里姆林宫", "莫斯科"), ("勃兰登堡门", "柏林"), ("白宫", "华盛顿"),
    ("景福宫", "首尔"), ("雅典卫城", "雅典"), ("大皇宫", "曼谷"),
    ("灵隐寺", "杭州"), ("雷峰塔", "杭州"), ("夫子庙", "南京"), ("明孝陵", "南京"), ("钟楼", "西安"),
    ("武侯祠", "成都"), ("杜甫草堂", "成都"), ("宽窄巷子", "成都"), ("滇池", "昆明"), ("大昭寺", "拉萨"),
    ("广州塔", "广州"), ("越秀山", "广州"), ("东湖", "武汉"), ("橘子洲", "长沙"), ("大明湖", "济南"),
    ("千佛山", "济南"), ("二七纪念塔", "郑州"), ("青秀山", "南宁"), ("甲秀楼", "贵阳"), ("三坊七巷", "福州"),
    ("大召寺", "呼和浩特"), ("沈阳故宫", "沈阳"), ("太阳岛", "哈尔滨"), ("晋祠", "太原"), ("包公园", "合肥"),
    ("八一起义纪念馆", "南昌"), ("中山桥", "兰州"), ("塔尔寺", "西宁"), ("骑楼老街", "海口"), ("西夏王陵", "银川"),
    ("颐和园", "北京"), ("天坛", "北京"), ("外滩", "上海"), ("东方明珠", "上海"), ("解放碑", "重庆"),
    ("洪崖洞", "重庆"), ("五大道", "天津"),
    ("凯旋门", "巴黎"), ("万神殿", "罗马"), ("伦敦塔桥", "伦敦"), ("大英博物馆", "伦敦"), ("东京塔", "东京"),
    ("浅草寺", "东京"), ("红场", "莫斯科"), ("普拉多博物馆", "马德里"), ("美泉宫", "维也纳"), ("布拉格城堡", "布拉格"),
    ("印度门", "新德里"), ("林肯纪念堂", "华盛顿"), ("玉佛寺", "曼谷"), ("帕特农神庙", "雅典"), ("贝伦塔", "里斯本"),
    ("梵高博物馆", "阿姆斯特丹"), ("小美人鱼雕像", "哥本哈根"), ("渔人堡", "布达佩斯"),
]
MUNICIPALITIES = ["北京", "上海", "天津", "重庆"]   # 直辖市: 景点在直辖市 → 所以在中国

CONTINENT = {
    "亚洲": ["中国", "日本", "韩国", "朝鲜", "印度", "泰国", "越南", "伊朗", "沙特阿拉伯", "菲律宾", "马来西亚", "蒙古",
           "哈萨克斯坦", "巴基斯坦", "缅甸", "老挝", "柬埔寨", "尼泊尔", "孟加拉国", "阿富汗", "伊拉克", "叙利亚",
           "约旦", "黎巴嫩", "卡塔尔", "阿拉伯联合酋长国", "阿曼", "乌兹别克斯坦", "吉尔吉斯斯坦", "塔吉克斯坦",
           "土库曼斯坦", "文莱", "东帝汶", "不丹", "马尔代夫"],
    "欧洲": ["法国", "英国", "德国", "意大利", "西班牙", "希腊", "葡萄牙", "荷兰", "瑞典", "挪威", "芬兰", "丹麦", "波兰",
           "奥地利", "瑞士", "爱尔兰", "乌克兰", "匈牙利", "捷克", "比利时", "白俄罗斯", "立陶宛", "拉脱维亚",
           "爱沙尼亚", "罗马尼亚", "保加利亚", "塞尔维亚", "克罗地亚", "斯洛伐克", "斯洛文尼亚", "冰岛", "阿尔巴尼亚"],
    "非洲": ["埃及", "肯尼亚", "尼日利亚", "埃塞俄比亚", "坦桑尼亚", "摩洛哥", "阿尔及利亚", "利比亚", "苏丹", "加纳",
           "塞内加尔", "安哥拉", "津巴布韦", "赞比亚", "乌干达"],
    "北美洲": ["美国", "加拿大", "墨西哥", "古巴", "牙买加"],
    "南美洲": ["巴西", "阿根廷", "智利", "秘鲁", "哥伦比亚", "委内瑞拉", "厄瓜多尔", "乌拉圭", "巴拉圭"],
    "大洋洲": ["澳大利亚", "新西兰"],
}
# 横跨两洲的国家 (俄罗斯 / 土耳其 / 阿塞拜疆 / 格鲁吉亚 / 亚美尼亚) 不出大洲链
# 常识反训练首都表之外再补的 (国家, 首都, 大洲); 首都与国名相同或有争议的不收
EXTRA_COUNTRIES = [
    ("巴林", "麦纳麦", "亚洲"), ("马耳他", "瓦莱塔", "欧洲"), ("摩尔多瓦", "基希讷乌", "欧洲"),
    ("北马其顿", "斯科普里", "欧洲"), ("黑山", "波德戈里察", "欧洲"), ("波黑", "萨拉热窝", "欧洲"),
    ("卢旺达", "基加利", "非洲"), ("喀麦隆", "雅温得", "非洲"), ("马达加斯加", "塔那那利佛", "非洲"),
    ("莫桑比克", "马普托", "非洲"), ("纳米比亚", "温得和克", "非洲"), ("博茨瓦纳", "哈博罗内", "非洲"),
    ("马里", "巴马科", "非洲"), ("刚果民主共和国", "金沙萨", "非洲"), ("毛里塔尼亚", "努瓦克肖特", "非洲"),
    ("尼日尔", "尼亚美", "非洲"), ("乍得", "恩贾梅纳", "非洲"), ("巴拿马", "巴拿马城", "北美洲"),
    ("哥斯达黎加", "圣何塞", "北美洲"), ("洪都拉斯", "特古西加尔巴", "北美洲"), ("尼加拉瓜", "马那瓜", "北美洲"),
    ("萨尔瓦多", "圣萨尔瓦多", "北美洲"), ("多米尼加", "圣多明各", "北美洲"), ("海地", "太子港", "北美洲"),
    ("圭亚那", "乔治敦", "南美洲"), ("苏里南", "帕拉马里博", "南美洲"), ("斐济", "苏瓦", "大洋洲"),
    ("巴布亚新几内亚", "莫尔兹比港", "大洋洲"), ("萨摩亚", "阿皮亚", "大洋洲"), ("汤加", "努库阿洛法", "大洋洲"),
]

# 化学链补充的 (物质, 化学式) — 不在常识反训练化学式表里, 元素符号须都在常识反训练的元素表中
ASSOC_FORMULAS = [
    ("氢氧化镁", "Mg(OH)2"), ("氯化镁", "MgCl2"), ("硫酸镁", "MgSO4"), ("碳酸镁", "MgCO3"), ("氯化钙", "CaCl2"),
    ("硫酸钙", "CaSO4"), ("硝酸钾", "KNO3"), ("碳酸钾", "K2CO3"), ("硫酸钠", "Na2SO4"), ("硝酸钠", "NaNO3"),
    ("碳酸氢钙", "Ca(HCO3)2"), ("硫酸亚铁", "FeSO4"), ("氯化铁", "FeCl3"), ("氯化亚铁", "FeCl2"), ("硫化氢", "H2S"),
    ("三氧化硫", "SO3"), ("五氧化二磷", "P2O5"), ("氧化铝", "Al2O3"), ("氢氧化铝", "Al(OH)3"), ("氯化铝", "AlCl3"),
    ("硫酸铝", "Al2(SO4)3"), ("氧化锌", "ZnO"), ("硫酸锌", "ZnSO4"), ("氯化锌", "ZnCl2"), ("氯化银", "AgCl"),
    ("溴化银", "AgBr"), ("碘化钾", "KI"), ("氟化钙", "CaF2"), ("氟化氢", "HF"), ("溴化氢", "HBr"), ("二氧化钛", "TiO2"),
    ("氧化汞", "HgO"), ("硫化锌", "ZnS"), ("氧化铅", "PbO"), ("甲醇", "CH3OH"), ("乙烯", "C2H4"), ("乙炔", "C2H2"),
    ("乙烷", "C2H6"), ("丙烷", "C3H8"), ("蔗糖", "C12H22O11"), ("尿素", "CO(NH2)2"), ("碳酸", "H2CO3"),
    ("亚硫酸", "H2SO3"), ("次氯酸", "HClO"), ("氢氧化铜", "Cu(OH)2"), ("氯化铜", "CuCl2"), ("硝酸铜", "Cu(NO3)2"),
    ("氧化亚铜", "Cu2O"), ("四氯化碳", "CCl4"), ("二硫化碳", "CS2"), ("硅酸钠", "Na2SiO3"), ("氯化铵", "NH4Cl"),
    ("硝酸铵", "NH4NO3"), ("碳酸氢铵", "NH4HCO3"), ("磷酸钙", "Ca3(PO4)2"), ("氯化锂", "LiCl"), ("氧化镍", "NiO"),
    ("氯化钴", "CoCl2"), ("重铬酸钾", "K2Cr2O7"), ("二氧化锡", "SnO2"), ("氟化钠", "NaF"), ("溴化钾", "KBr"),
]

# 亲属组合: A 与 B 的关系 + B 与 C 的关系 → 按辈分推算，A 是 C 的什么人 (人名虚构, 只在给出前提时推理)
MALE_NAMES = ["张伟", "王强", "李刚", "刘洋", "陈杰", "杨帆", "赵磊", "黄勇", "周涛", "吴斌", "徐亮", "孙浩", "马超", "朱军"]
FEMALE_NAMES = ["王芳", "李娜", "张敏", "刘静", "陈丽", "杨洁", "赵燕", "黄玲", "周婷", "吴霞", "徐慧", "孙悦", "马琳", "朱红"]

FOOD_KIND = {
    "竹子": "植物", "桉树叶": "植物", "桑叶": "植物", "树叶": "植物", "青草": "植物", "蚂蚁和白蚁": "昆虫",
    "蚜虫": "昆虫", "海豹": "动物", "磷虾": "动物", "小鱼": "动物", "鱼和磷虾": "动物",
    "斑马、羚羊等动物": "动物", "老鼠等小动物": "动物", "其他动物的肉": "动物",
}

# (物品, 材料, [材料性质])
MATERIALS = [
    ("铁钉", "铁", ["会生锈", "能导电"]), ("铁锅", "铁", ["会生锈", "能导电"]),
    ("铜线", "铜", ["能导电"]), ("铜锁", "铜", ["能导电"]),
    ("玻璃杯", "玻璃", ["容易碎", "是透明的"]), ("玻璃窗", "玻璃", ["容易碎", "是透明的"]),
    ("木椅", "木头", ["能燃烧", "能浮在水面上"]), ("木筷", "木头", ["能燃烧", "能浮在水面上"]),
    ("纸箱", "纸", ["能燃烧", "怕水"]), ("报纸", "纸", ["能燃烧", "怕水"]),
    ("橡皮筋", "橡胶", ["有弹性", "不导电"]), ("轮胎", "橡胶", ["有弹性", "不导电"]),
    ("棉被", "棉花", ["柔软保暖"]), ("棉袜", "棉花", ["柔软保暖"]),
]

# (事实, 联想, 关联, 问题, 答案)
SKY = [
    ("地球绕着太阳转。", "太阳是一颗恒星。", "所以地球绕着一颗恒星转。", "地球绕着什么天体转？", "恒星"),
    ("月球绕着地球转。", "地球是一颗行星。", "所以月球绕着一颗行星转。", "月球绕着什么天体转？", "行星"),
    ("火星绕着太阳转。", "太阳是一颗恒星。", "所以火星绕着一颗恒星转。", "火星绕着什么天体转？", "恒星"),
    ("月球的光来自太阳。", "太阳自己会发光。", "所以月球的光是反射太阳的光。", "月球的光是从哪里来的？", "太阳"),
    ("人类生活在地球上。", "地球是太阳系的一颗行星。", "所以人类生活在太阳系里。", "人类生活在哪个星系？", "太阳系"),
]


def century(year):
    m = re.fullmatch(r"(公元前)?(\d+)年", year)
    if not m:
        return None
    c = (int(m.group(2)) - 1) // 100 + 1
    return f"{m.group(1) or ''}{c}世纪"


# ============================================================================
# 构建
# ============================================================================

def build_chains(cs, cs_held_q):
    chains = []

    for obj, attr, cat in ATTR_CHAINS:
        a = f"{attr}的"
        chains.append(Chain("属性", f"{obj}是{a}。", f"{attr}是一种{cat}。", f"所以{obj}有{cat}。"))

    props = defaultdict(list)
    for cls, pred, qt, ans in CLASS_PROPS:
        props[cls].append((pred, qt, ans))
    for cls, members in CLASS_MEMBERS.items():
        for x in members:
            fact = f"{x}是一种{cls}。" if cls == "植物" else f"{x}是{cls}。"
            for pred, qt, ans in props[cls]:
                chains.append(Chain("类属", fact, f"{cls}{pred}。", f"所以{x}{pred}。",
                                    qt.format(x=x) if qt else None, ans))

    seat = {city: (prov, term) for prov, city, term in cs.PROVINCES}
    capital = {city: country for country, city in cs.CAPITALS + cs.EXTRA_CAPITALS}
    for lm, city in LANDMARKS:
        if city in seat:
            prov, term = seat[city]
            chains.append(Chain("地点", f"{lm}在{city}。", f"{city}是{prov}的{term}。", f"所以{lm}在{prov}。",
                                f"{lm}在哪个省级行政区？", prov))
        if city in MUNICIPALITIES and city not in capital:
            chains.append(Chain("地点", f"{lm}在{city}。", f"{city}是中国的直辖市。", f"所以{lm}在中国。",
                                f"{lm}在哪个国家？", "中国"))
        if city in capital:
            country = capital[city]
            chains.append(Chain("地点", f"{lm}在{city}。", f"{city}是{country}的首都。", f"所以{lm}在{country}。",
                                f"{lm}在哪个国家？", country))

    cont_of = {c: k for k, cs_ in CONTINENT.items() for c in cs_}
    for country, city in cs.CAPITALS + cs.EXTRA_CAPITALS:
        if country in cont_of:   # 百科方向 (o→s) 句, 不泄漏常识反训练的留出
            k = cont_of[country]
            chains.append(Chain("大洲", f"{city}是{country}的首都。", f"{country}在{k}。", f"所以{city}在{k}。",
                                f"{city}在哪个大洲？", k))

    for country, city, k in EXTRA_COUNTRIES:
        chains.append(Chain("大洲", f"{city}是{country}的首都。", f"{country}在{k}。", f"所以{city}在{k}。",
                            f"{city}在哪个大洲？", k))

    sym2el = dict((s, e) for e, s in cs.ELEMENTS + cs.EXTRA_ELEMENTS)
    for sub, fm in cs.FORMULAS + cs.EXTRA_FORMULAS + ASSOC_FORMULAS:
        syms = list(dict.fromkeys(re.findall(r"[A-Z][a-z]?", fm)))
        assert all(s in sym2el for s in syms), f"化学式 {fm} 含有元素表里没有的符号"
        els = [sym2el[s] for s in syms]
        for s, el in zip(syms, els):
            chains.append(Chain("化学", f"{fm}是{sub}的化学式。", f"{s}是{el}的元素符号。", f"所以{sub}含有{el}元素。"))
        # 整体问题: 含有哪些元素 (挂在第一条链上)
        chains[-len(syms)].q, chains[-len(syms)].a = f"{sub}含有哪些元素？", "、".join(els)

    for ev, yr in cs.YEARS + cs.EXTRA_YEARS:
        c = century(yr)
        if c and f"{ev}是在哪一年？" not in cs_held_q:
            chains.append(Chain("世纪", f"{ev}于{yr}。", f"{yr}属于{c}。", f"所以{ev}是在{c}。",
                                f"{ev}是在哪个世纪？", c))

    people = {n: (era, role) for n, era, role, _ in cs.PEOPLE + cs.EXTRA_PEOPLE if era}
    for w, a in cs.WORKS + cs.EXTRA_WORKS:
        if a in people:
            era, role = people[a]
            chains.append(Chain("作品", f"{a}写了《{w}》。", f"{a}是{era}的{role}。", f"所以《{w}》出自{era}的{role}之手。",
                                f"《{w}》出自哪个时代或国家的人之手？", era))

    for an, fd in cs.FOODS + cs.EXTRA_FOODS:
        kind = FOOD_KIND.get(fd)
        if kind and f"{an}主要吃什么？" not in cs_held_q:
            chains.append(Chain("食性", f"{an}主要以{fd}为食。", f"{fd}是{kind}。", f"所以{an}主要吃{kind}。",
                                f"{an}主要吃植物还是动物？" if kind != "昆虫" else f"{an}主要吃哪一类生物？", kind))

    for item, mat, ps in MATERIALS:
        for p in ps:
            chains.append(Chain("材料", f"{item}是{mat}做的。", f"{mat}{p}。", f"所以{item}{p}。"))
        chains[-len(ps)].q, chains[-len(ps)].a = f"{item}是用什么材料做的？它有什么特点？", f"{mat}、{ps[0]}"

    for f, s, c, q, a in SKY:
        chains.append(Chain("天体", f, s, c, q, a))
    chains += kinship_chains()
    return chains


def kinship_chains(n=700, seed=7):
    """A 是 B 的 r1, B 是 C 的 r2 (父亲/母亲) → A 是 C 的什么人。称谓按 A 的性别、B 的性别 (父系/母系)、长幼决定。"""
    r = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        b_male = r.random() < 0.5
        r2 = "父亲" if b_male else "母亲"
        a_male = r.random() < 0.5
        kind = r.choice(["parent", "sibling"])
        if kind == "parent":
            r1 = "父亲" if a_male else "母亲"
            res = ("爷爷" if a_male else "奶奶") if b_male else ("外公" if a_male else "外婆")
        else:
            older = r.random() < 0.5
            r1 = ("哥哥" if older else "弟弟") if a_male else ("姐姐" if older else "妹妹")
            if b_male:
                res = ("伯伯" if older else "叔叔") if a_male else "姑姑"
            else:
                res = "舅舅" if a_male else "姨妈"
        a = r.choice(MALE_NAMES if a_male else FEMALE_NAMES)
        b = r.choice(MALE_NAMES if b_male else FEMALE_NAMES)
        c = r.choice(MALE_NAMES + FEMALE_NAMES)
        if len({a, b, c}) < 3 or (a, b, c) in seen:
            continue
        seen.add((a, b, c))
        # 问句带 "按辈分推算，" (两跳串联), 与频移思维的单前提亲属题 "反过来，" (换方向) 区分
        out.append(Chain("亲属", f"{a}是{b}的{r1}。", f"{b}是{c}的{r2}。", f"所以{a}是{c}的{res}。",
                         f"按辈分推算，{a}是{c}的什么人？", res, ctx_only=True))
    return out


def main():
    ap = argparse.ArgumentParser(description="生成 HLBD 联想思维 (事实/联想/关联) 数据集")
    ap.add_argument("--out", default="data/HLBD_Association.txt")
    ap.add_argument("--holdout-out", default="data/HLBD_Association_holdout.json")
    ap.add_argument("--commonsense-holdout", default="data/HLBD_Commonsense_Reverse_holdout.json")
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cs_held_q = set()
    p = ROOT / args.commonsense_holdout
    if p.exists():
        for v in json.loads(p.read_text(encoding="utf-8"))["data"].values():
            cs_held_q.update(it["input"] for it in v)
    chains = build_chains(_load_cs(), cs_held_q)

    # 按类型留出带问题的链; 同一个问题 (同物体的多条链) 一起留出
    by_kind = defaultdict(list)
    for c in chains:
        if c.q:
            by_kind[c.kind].append(c.q)
    held_q = set()
    for kind, qs in by_kind.items():
        qs = sorted(set(qs))
        held_q.update(rng.sample(qs, round(len(qs) * args.holdout_frac)))
    # 与留出问题同一物体 / 事件的链 (如同一化学式的其他元素链) 也整组留出
    held_fact = {c.fact for c in chains if c.q in held_q}
    by_q = ("类属", "大洲", "亲属")      # 这几类按问题留出 (同一事实句被多条链共用)
    held = [c for c in chains if c.fact in held_fact and c.kind not in by_q] + \
           [c for c in chains if c.q in held_q and c.kind in by_q]
    held_ids = {id(c) for c in held}

    lines, holdout, leak_keys = [], defaultdict(list), []
    blocks = defaultdict(int)
    for c in chains:
        ls = [] if c.ctx_only else [c.fact, c.assoc]   # 两跳事实各自单独出现 (留出链也保留, 组合测试的前提)
        if id(c) in held_ids:
            leak_keys.append(body(c.concl))            # 含 "所以", 避免 氧化钙 误配 氢氧化钙
        else:
            ls.append(f"事实：{c.fact} 联想：{c.assoc} 关联：{c.concl}")
            if c.q:
                if not c.ctx_only:
                    ls.append(qa(c.q, f"{body(c.fact)}，{body(c.assoc)}，{body(c.concl)}"))
                ls.append(qa(f"{c.fact}{c.assoc}{c.q}", c.a))
            else:
                ls.append(qa(f"{c.fact}{c.assoc}由此能联想到什么？", body(c.concl)))
        blocks[c.kind] += len(ls)
        lines += ls
    for c in chains:
        if id(c) in held_ids and c.q:
            if not c.ctx_only:
                holdout["联想组合_记忆"].append({"input": c.q, "output": c.a, "kind": c.kind})
                leak_keys.append(c.q)
            holdout["联想组合_给前提"].append({"input": f"{c.fact}{c.assoc}{c.q}", "output": c.a, "kind": c.kind})
            leak_keys.append(f"{c.fact}{c.assoc}")

    out_lines, seen = [], set()
    for l in lines:
        if l not in seen:
            seen.add(l); out_lines.append(l)
    corpus = "\n".join(out_lines)
    # 问题前面不能紧挨汉字 (氧化钙含有哪些元素？ 不算出现在 氢氧化钙含有哪些元素？ 里)
    leak = [k for k in set(leak_keys) if re.search(r"(?<![一-鿿《])" + re.escape(k), corpus)]
    assert not leak, f"留出结论/问题泄漏进训练文本: {leak[:5]}"
    rng.shuffle(out_lines)

    header = [
        "# HLBD 联想思维 (Association) — 由 tools/generate_hlbd_association.py 生成, 请勿手改",
        "# 每行一条训练文本; # 开头为注释。事实：A与B 联想：B与C 关联：所以A与C; 另有推理链作答与给前提的问答。",
        f"# 共 {len(out_lines)} 行, 推理链 {len(chains)} 条 (留出 {len(held_ids)} 条): "
        + ", ".join(f"{k} {v}" for k, v in blocks.items()) + f"; seed={args.seed}",
    ]
    with open(ROOT / args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header + out_lines) + "\n")
    hold = {
        "metadata": {
            "description": "HLBD 联想思维的两跳组合留出集: 两跳事实在训练里各自单独出现, 但这条推理链、结论和问题都不出现。"
                           "联想组合_记忆 只给问题; 联想组合_给前提 在题目里写出两跳事实。多个答案用 、 分隔, 需全部答出。",
            "source": args.out, "seed": args.seed,
            "total_samples": sum(len(v) for v in holdout.values()), "modules": sorted(holdout),
        },
        "data": dict(sorted(holdout.items())),
    }
    with open(ROOT / args.holdout_out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(hold, ensure_ascii=False, indent=2))

    print(f"训练文本 {len(out_lines)} 行, 推理链 {len(chains)} 条 (留出 {len(held_ids)} 条) → {args.out}")
    kinds = defaultdict(int)
    for c in chains:
        kinds[c.kind] += 1
    for k, n in kinds.items():
        print(f"  {k:4s} 链 {n:4d}  行 {blocks[k]:5d}  留出 {sum(1 for c in held if c.kind == k)}")
    print(f"留出评估 {hold['metadata']['total_samples']} 题 → {args.holdout_out}")


if __name__ == "__main__":
    main()
