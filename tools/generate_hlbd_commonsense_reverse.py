#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HLBD 常识反训练 (Commonsense Reverse) 数据集生成器

动机 (反转诅咒 / Reversal Curse):
  百度百科这类正文几乎只按 "词条实体 → 属性" 一个方向写事实, 例如「北京，简称京，是中华人民共和国的首都」。
  常识题却常常反着问:「中国的首都是___」。小模型学到的是表面的字词共现 (北京 → 首都),
  并没有学到可以双向使用的关系, 所以看过百科也答不出反问。

本数据集对每条事实 (s, 关系, o) 同时给出:
  1. 常识锚点 (双向陈述): 「中国的首都是北京。」「北京是中国的首都。」以及两个方向写在同一行里的句子,
     让同一个上下文里同时出现正反两个方向 (双向共现是缓解反转诅咒最直接的手段)。
  2. 正问 / 反问:  问题: 中国的首都是哪里？ -> 答案: 北京
                   问题: 北京是哪个国家的首都？ -> 答案: 中国
  3. 判断与反例 (防止只学到 "X 是首都" 这种捷径):
                   问题: 东京是中国的首都吗？ -> 答案: 不是，中国的首都是北京
  4. HLBD 关系卡:  概念: 中国 -> 首都: 北京 / 首都: 北京 -> 国家: 中国

反转泛化留出 (默认开启):
  每类关系随机留出约 15% 的事实, 外加与常识探针 (evalknow) 重叠、且探针问的是 "反方向" 的事实。
  这些事实在训练文件里只出现 "百科方向" (o 作主语) 的陈述与问答, 另一方向的问题写进留出评估文件。
  训练后在留出集上答对 = 模型学会了把反问关系迁移到没见过反向表述的事实上, 而不是背答案。
  --probe-facts train 可把探针事实改为完整训练 (此时 evalknow 不再是留出评估)。

保实体反序训练 (默认 --reverse-train tagged):
  只有双向陈述/问答时, 留出事实的反方向问答 0% (反转诅咒, 模型只学会训练过的那个方向)。
  给每条陈述追加实体不倒的整句倒序版本 (「反序: 首都的中国是北京。」) 后, 反方向首次可以答对。
  B200 实测 (APT d512x4, 从 qc_extra_zh 30k 续训 20000 步, 本文件 x15 上采样, 三组同配置并行):
                               none     tagged    plain
    训练内问答 (抽 200)         79.5%    80.0%     76.0%
    留出·百科方向 (训练过)       72.9%    68.8%     67.7%
    留出·反方向问答 (需泛化)      0.0%    21.7%     18.8%
  tagged 答对的反方向例子: 土耳其→安卡拉, 波兰→华沙, 辽宁→沈阳, 广西→南宁, 《西游记》→吴承恩,
  《子夜》→茅盾, 《傲慢与偏见》→简·奥斯汀, 大熊猫→竹子 (none 组全错)。
  倒序是纯机械变换, 同样可以套用到百度百科等只写单一方向的语料。

输出:
  data/HLBD_Commonsense_Reverse.txt              训练文本, 一行一条 (# 开头为注释), HLBDDataProcessor 直接读取
  data/HLBD_Commonsense_Reverse_holdout.json     留出评估 (HLBD Hardcore 格式: data.<模块>[{input, output}])

用法:
  python tools/generate_hlbd_commonsense_reverse.py
  quickcook 中与其他 HLBD 文件一起使用 (可上采样): --hlbd-path "data/HLBD_Full_V2.json,data/HLBD_Commonsense_Reverse.txt*4"
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

# ============================================================================
# 事实库
# ============================================================================

# (国家, 首都)
CAPITALS = [
    ("中国", "北京"), ("日本", "东京"), ("法国", "巴黎"), ("美国", "华盛顿"), ("英国", "伦敦"),
    ("德国", "柏林"), ("意大利", "罗马"), ("西班牙", "马德里"), ("俄罗斯", "莫斯科"), ("韩国", "首尔"),
    ("朝鲜", "平壤"), ("印度", "新德里"), ("泰国", "曼谷"), ("越南", "河内"), ("埃及", "开罗"),
    ("加拿大", "渥太华"), ("澳大利亚", "堪培拉"), ("巴西", "巴西利亚"), ("阿根廷", "布宜诺斯艾利斯"),
    ("墨西哥", "墨西哥城"), ("土耳其", "安卡拉"), ("希腊", "雅典"), ("葡萄牙", "里斯本"), ("荷兰", "阿姆斯特丹"),
    ("瑞典", "斯德哥尔摩"), ("挪威", "奥斯陆"), ("芬兰", "赫尔辛基"), ("丹麦", "哥本哈根"), ("波兰", "华沙"),
    ("奥地利", "维也纳"), ("瑞士", "伯尔尼"), ("爱尔兰", "都柏林"), ("新西兰", "惠灵顿"), ("菲律宾", "马尼拉"),
    ("马来西亚", "吉隆坡"), ("蒙古", "乌兰巴托"), ("伊朗", "德黑兰"), ("沙特阿拉伯", "利雅得"), ("肯尼亚", "内罗毕"),
    ("尼日利亚", "阿布贾"), ("古巴", "哈瓦那"), ("智利", "圣地亚哥"), ("秘鲁", "利马"), ("哈萨克斯坦", "阿斯塔纳"),
    ("巴基斯坦", "伊斯兰堡"), ("乌克兰", "基辅"), ("匈牙利", "布达佩斯"), ("捷克", "布拉格"), ("比利时", "布鲁塞尔"),
    ("缅甸", "内比都"), ("老挝", "万象"), ("柬埔寨", "金边"), ("尼泊尔", "加德满都"),
]

# (省级行政区, 省会/首府, 称谓)
PROVINCES = [
    ("河北", "石家庄", "省会"), ("山西", "太原", "省会"), ("辽宁", "沈阳", "省会"), ("吉林", "长春", "省会"),
    ("黑龙江", "哈尔滨", "省会"), ("江苏", "南京", "省会"), ("浙江", "杭州", "省会"), ("安徽", "合肥", "省会"),
    ("福建", "福州", "省会"), ("江西", "南昌", "省会"), ("山东", "济南", "省会"), ("河南", "郑州", "省会"),
    ("湖北", "武汉", "省会"), ("湖南", "长沙", "省会"), ("广东", "广州", "省会"), ("海南", "海口", "省会"),
    ("四川", "成都", "省会"), ("贵州", "贵阳", "省会"), ("云南", "昆明", "省会"), ("陕西", "西安", "省会"),
    ("甘肃", "兰州", "省会"), ("青海", "西宁", "省会"), ("内蒙古", "呼和浩特", "首府"), ("广西", "南宁", "首府"),
    ("西藏", "拉萨", "首府"), ("宁夏", "银川", "首府"), ("新疆", "乌鲁木齐", "首府"),
]

# (作品, 作者)
WORKS = [
    ("红楼梦", "曹雪芹"), ("西游记", "吴承恩"), ("水浒传", "施耐庵"), ("三国演义", "罗贯中"),
    ("呐喊", "鲁迅"), ("狂人日记", "鲁迅"), ("子夜", "茅盾"), ("家", "巴金"), ("骆驼祥子", "老舍"),
    ("茶馆", "老舍"), ("雷雨", "曹禺"), ("围城", "钱锺书"), ("边城", "沈从文"), ("史记", "司马迁"),
    ("道德经", "老子"), ("孙子兵法", "孙武"), ("资治通鉴", "司马光"), ("本草纲目", "李时珍"),
    ("天工开物", "宋应星"), ("聊斋志异", "蒲松龄"), ("儒林外史", "吴敬梓"), ("离骚", "屈原"),
    ("哈姆雷特", "莎士比亚"), ("罗密欧与朱丽叶", "莎士比亚"), ("战争与和平", "列夫·托尔斯泰"),
    ("悲惨世界", "雨果"), ("巴黎圣母院", "雨果"), ("老人与海", "海明威"), ("堂吉诃德", "塞万提斯"),
    ("物种起源", "达尔文"), ("神曲", "但丁"), ("浮士德", "歌德"), ("傲慢与偏见", "简·奥斯汀"),
    ("百年孤独", "加西亚·马尔克斯"), ("小王子", "圣埃克苏佩里"), ("钢铁是怎样炼成的", "奥斯特洛夫斯基"),
]

# (人物, 时代/国家, 身份, 独有称号或描述 — 用于反问; None 表示没有唯一描述, 不出反问)
PEOPLE = [
    ("李白", "唐代", "诗人", "诗仙"), ("杜甫", "唐代", "诗人", "诗圣"), ("王维", "唐代", "诗人", "诗佛"),
    ("白居易", "唐代", "诗人", None), ("苏轼", "北宋", "文学家", "东坡居士"),
    ("王羲之", "东晋", "书法家", "书圣"), ("孔子", "春秋时期", "思想家和教育家", "儒家学派的创始人"),
    ("老子", "春秋时期", "思想家", "道家学派的创始人"), ("孟子", "战国时期", "思想家", "亚圣"),
    ("屈原", "战国时期", "诗人", None), ("秦始皇", "秦朝", "皇帝", "中国历史上第一个皇帝"),
    ("司马迁", "西汉", "史学家", None), ("张衡", "东汉", "科学家", "地动仪的发明者"),
    ("张仲景", "东汉", "医学家", "医圣"), ("华佗", "东汉", "医学家", "麻沸散的发明者"),
    ("诸葛亮", "三国时期", "政治家和军事家", "蜀汉丞相"), ("祖冲之", "南北朝", "数学家", "把圆周率精确到小数点后第七位的人"),
    ("岳飞", "南宋", "抗金名将", None), ("郑和", "明代", "航海家", "七下西洋的航海家"),
    ("李时珍", "明代", "医药学家", "药圣"), ("鲁迅", "中国现代", "作家", None),
    ("牛顿", "英国", "物理学家", "提出万有引力定律的科学家"), ("爱因斯坦", "", "物理学家", "提出相对论的科学家"),
    ("达尔文", "英国", "生物学家", "提出进化论的科学家"), ("爱迪生", "美国", "发明家", None),
    ("贝多芬", "德国", "作曲家", "乐圣"), ("莫扎特", "奥地利", "作曲家", None), ("莎士比亚", "英国", "剧作家", None),
    ("居里夫人", "", "科学家", "发现镭的科学家"), ("门捷列夫", "俄国", "化学家", "编制元素周期表的科学家"),
]

# (描述, 答案)  — 「之最」
SUPERLATIVES = [
    ("中国最长的河流", "长江"), ("世界上最高的山峰", "珠穆朗玛峰"), ("太阳系中最大的行星", "木星"),
    ("人体最大的器官", "皮肤"), ("世界上最大的海洋", "太平洋"), ("世界上面积最大的国家", "俄罗斯"),
    ("面积最大的大洲", "亚洲"), ("人口最多的大洲", "亚洲"), ("世界上最大的热带沙漠", "撒哈拉沙漠"),
    ("非洲最长的河流", "尼罗河"), ("世界上流量最大的河流", "亚马孙河"), ("世界上最深的海沟", "马里亚纳海沟"),
    ("中国面积最大的省级行政区", "新疆"), ("中国最大的淡水湖", "鄱阳湖"), ("中国最大的咸水湖", "青海湖"),
    ("中国最大的平原", "东北平原"), ("中国最大的盆地", "塔里木盆地"), ("中国最大的岛屿", "台湾岛"),
    ("世界上最大的岛屿", "格陵兰岛"), ("世界上最大的湖泊", "里海"), ("距离太阳最近的行星", "水星"),
    ("太阳系中最小的行星", "水星"), ("世界上最大的动物", "蓝鲸"), ("陆地上最大的动物", "非洲象"),
    ("陆地上跑得最快的动物", "猎豹"), ("人体最长的骨头", "股骨"), ("人体最坚硬的物质", "牙釉质"),
    ("自然界最硬的物质", "金刚石"), ("密度最小的气体", "氢气"), ("空气中含量最多的气体", "氮气"),
    ("地壳中含量最多的元素", "氧"), ("地壳中含量最多的金属元素", "铝"),
]

# (物质, 化学式)
FORMULAS = [
    ("水", "H2O"), ("二氧化碳", "CO2"), ("氧气", "O2"), ("氢气", "H2"), ("氮气", "N2"), ("氯化钠", "NaCl"),
    ("甲烷", "CH4"), ("氨气", "NH3"), ("一氧化碳", "CO"), ("臭氧", "O3"), ("硫酸", "H2SO4"), ("氯化氢", "HCl"),
    ("氢氧化钠", "NaOH"), ("碳酸钙", "CaCO3"), ("葡萄糖", "C6H12O6"), ("过氧化氢", "H2O2"), ("二氧化硫", "SO2"),
    ("硝酸", "HNO3"),
]

# (元素, 元素符号)
ELEMENTS = [
    ("金", "Au"), ("银", "Ag"), ("铁", "Fe"), ("铜", "Cu"), ("钠", "Na"), ("钾", "K"), ("钙", "Ca"), ("碳", "C"),
    ("氧", "O"), ("氢", "H"), ("氮", "N"), ("铝", "Al"), ("锌", "Zn"), ("铅", "Pb"), ("汞", "Hg"), ("硅", "Si"),
    ("氯", "Cl"), ("硫", "S"),
]

# (动物, 主要食物)
FOODS = [
    ("大熊猫", "竹子"), ("考拉", "桉树叶"), ("蚕", "桑叶"), ("食蚁兽", "蚂蚁和白蚁"), ("企鹅", "鱼和磷虾"),
    ("长颈鹿", "树叶"), ("啄木鸟", "树干里的虫子"), ("蜜蜂", "花蜜和花粉"), ("老虎", "其他动物的肉"),
]

# (事件, 年份)
YEARS = [
    ("中华人民共和国成立", "1949年"), ("第二次世界大战结束", "1945年"), ("中国人民抗日战争胜利", "1945年"),
    ("第一次世界大战爆发", "1914年"), ("辛亥革命爆发", "1911年"), ("五四运动爆发", "1919年"),
    ("鸦片战争爆发", "1840年"), ("人类首次登上月球", "1969年"), ("香港回归祖国", "1997年"),
    ("澳门回归祖国", "1999年"), ("北京举办夏季奥运会", "2008年"), ("中国加入世界贸易组织", "2001年"),
    ("美国发表《独立宣言》", "1776年"), ("法国大革命爆发", "1789年"), ("中国第一颗原子弹爆炸成功", "1964年"),
    ("秦朝统一六国", "公元前221年"), ("中国首次载人航天飞行成功", "2003年"),
]

# (发明或发现, 动词, 人物)
INVENTIONS = [
    ("万有引力定律", "提出", "牛顿"), ("相对论", "提出", "爱因斯坦"), ("进化论", "提出", "达尔文"),
    ("电话", "发明", "贝尔"), ("改良蒸汽机", "完成", "瓦特"), ("青霉素", "发现", "弗莱明"),
    ("元素周期表", "编制", "门捷列夫"), ("改进造纸术", "完成", "蔡伦"), ("活字印刷术", "发明", "毕昇"),
    ("地动仪", "发明", "张衡"), ("飞机", "发明", "莱特兄弟"), ("镭元素", "发现", "居里夫人"),
    ("杂交水稻", "培育", "袁隆平"),
]

# (主体, 数量, 量词问法, 反问 — None 表示不出反问)
QUANTITIES = [
    ("一年", "12个月", "几个月", "12个月是多长时间？"), ("平年", "365天", "多少天", None),
    ("闰年", "366天", "多少天", None), ("一周", "7天", "几天", "7天是多长时间？"),
    ("一天", "24小时", "多少小时", "24小时是多长时间？"), ("一小时", "60分钟", "多少分钟", "60分钟是多长时间？"),
    ("一分钟", "60秒", "多少秒", None), ("一个世纪", "100年", "多少年", "100年是多长时间？"),
    ("一米", "100厘米", "多少厘米", None), ("一千米", "1000米", "多少米", None), ("一千克", "1000克", "多少克", None),
    ("一打", "12个", "几个", None), ("十二生肖", "12种动物", "几种动物", None), ("太阳系", "8颗行星", "几颗行星", None),
    ("一副扑克牌", "54张牌", "多少张牌", None), ("成年人的身体", "206块骨头", "多少块骨头", None),
]

# (概念, 定义, 反问) — 定义类事实, 反问给出定义问概念
DEFINITIONS = [
    ("光合作用", "绿色植物利用光能，把二氧化碳和水转化成有机物并释放氧气的过程",
     "绿色植物利用光能把二氧化碳和水转化成有机物、并释放氧气的过程叫什么？"),
    ("DNA", "脱氧核糖核酸，是生物体主要的遗传物质", "生物体主要的遗传物质是什么？"),
    ("长城", "中国古代修建的军事防御工程", "中国古代用来抵御北方游牧民族的著名军事防御工程是什么？"),
    ("月球", "地球唯一的天然卫星", "地球唯一的天然卫星是什么？"),
    ("地球", "围绕太阳公转的一颗行星，也是人类居住的星球", "人类居住的、围绕太阳公转的行星叫什么？"),
    ("太阳", "太阳系中心的恒星", "太阳系中心的恒星是什么？"),
    ("蒸发", "液体表面的分子变成气体的过程", "液体在表面变成气体的现象叫什么？"),
    ("凝固", "物质从液态变成固态的过程", "物质从液态变成固态的过程叫什么？"),
    ("熔化", "物质从固态变成液态的过程", "物质从固态变成液态的过程叫什么？"),
    ("升华", "物质从固态直接变成气态的过程", "物质从固态直接变成气态的过程叫什么？"),
    ("质数", "只能被1和它本身整除的大于1的自然数", "只能被1和它本身整除的大于1的自然数叫什么？"),
    ("日食", "月球运行到太阳和地球之间、挡住太阳光的现象", "月球运行到太阳和地球之间、挡住太阳光的现象叫什么？"),
    ("月食", "地球运行到太阳和月球之间、地球的影子挡住月球的现象", "地球的影子挡住月球的现象叫什么？"),
    ("重力", "由于地球的吸引而使物体受到的力", "由于地球的吸引而使物体受到的力叫什么？"),
    ("细胞", "生物体结构和功能的基本单位", "生物体结构和功能的基本单位是什么？"),
    ("心脏", "推动血液在全身循环流动的器官", "推动血液在全身循环流动的器官是什么？"),
    ("肺", "人体进行气体交换的主要器官", "人体进行气体交换的主要器官是什么？"),
    ("叶绿体", "植物细胞中进行光合作用的场所", "植物细胞中进行光合作用的场所是什么？"),
    ("疫苗", "用来预防传染病的生物制品", "用来预防传染病的生物制品叫什么？"),
    ("彩虹", "阳光经过空气中的小水滴折射和反射后形成的彩色光带", "阳光经过小水滴折射和反射后形成的彩色光带叫什么？"),
    ("中国古代四大发明", "造纸术、印刷术、火药和指南针", "造纸术、印刷术、火药和指南针合称什么？"),
]

# (事物, 类别, 常见误解) — 分类判断, 只出正问 + 反例 (类别反问一对多, 不出)
CATEGORIES = [
    ("鲸", "哺乳动物", "鱼类"), ("海豚", "哺乳动物", "鱼类"), ("蝙蝠", "哺乳动物", "鸟类"), ("企鹅", "鸟类", "哺乳动物"),
    ("蛇", "爬行动物", "两栖动物"), ("青蛙", "两栖动物", "爬行动物"), ("鲨鱼", "鱼类", "哺乳动物"),
    ("蜘蛛", "节肢动物，不是昆虫", "昆虫"), ("太阳", "恒星", "行星"), ("月球", "卫星", "行星"), ("地球", "行星", "恒星"),
    ("番茄", "植物的果实", "动物"), ("蘑菇", "真菌", "植物"),
]

# 与 evalknow 常识探针重叠、且探针问的是 "反方向" 的事实: (关系名, s) 。
# 默认放进留出集: 训练里只有百科方向 (o 作主语) 的表述, 探针本身成为反转泛化测试。
PROBE_REVERSE_FACTS = {
    ("capital", "中国"), ("capital", "日本"), ("capital", "法国"), ("capital", "美国"), ("capital", "英国"),
    ("superlative", "太阳系中最大的行星"), ("formula", "水"), ("work", "红楼梦"), ("work", "西游记"),
    ("superlative", "中国最长的河流"), ("superlative", "世界上最高的山峰"), ("superlative", "人体最大的器官"),
    ("food", "大熊猫"),
}

# 与 evalknow 探针重叠、探针问的就是百科方向的事实: 必须完整训练, 不参与随机留出 (常识锚点)
PROBE_ANCHOR_FACTS = {
    ("person", "李白"), ("person", "孔子"), ("person", "秦始皇"), ("person", "鲁迅"),
    ("quantity", "一年"), ("year", "中华人民共和国成立"),
}


# ============================================================================
# 每条事实 → 各种表述
# ============================================================================

def qa(q, a):
    return f"问题: {q} -> 答案: {a}"


def join_names(names, sep="、"):
    names = list(dict.fromkeys(names))
    return sep.join(names)


class Fact:
    """一条可双向表述的事实。
    s2o_*: 以 s 开头、问 o 的方向 (常识题的问法, 如「中国的首都是___」)
    o2s_*: 以 o 开头的方向 (百科词条的写法, 如「北京是中国的首都」)
    """

    def __init__(self, rel, s, o, s2o_anchor, o2s_anchor, s2o_q, o2s_q, card, cloze=None, neg=None, both=None):
        self.rel, self.s, self.o = rel, s, o
        self.s2o_anchor, self.o2s_anchor = s2o_anchor, o2s_anchor      # 陈述句列表
        self.s2o_q, self.o2s_q = s2o_q, o2s_q                          # [(问题, 答案)]
        self.card = card                                               # HLBD 关系卡列表
        self.cloze = cloze                                             # (前缀, 答案) s2o 方向续写, 用于留出评估
        self.neg = neg or []                                           # [(问题, 答案)]
        self.both = both or []                                         # 正反两个方向写在同一行
        self.aliases = []


def build_facts(rng):
    facts = []

    def distractor(pool, avoid):
        cands = [x for x in pool if x not in avoid]
        return rng.choice(cands)

    caps = [c for _, c in CAPITALS]
    for s, o in CAPITALS:
        d = distractor(caps, {o})
        alias = "中华人民共和国" if s == "中国" else None
        o2s = [f"{o}是{s}的首都。", f"{o}，是{s}的首都。"] + ([f"{o}是{alias}的首都。"] if alias else [])
        facts.append(Fact(
            "capital", s, o,
            s2o_anchor=[f"{s}的首都是{o}。", f"{s}的首都在{o}。"],
            o2s_anchor=o2s,
            s2o_q=[(f"{s}的首都是哪里？", o), (f"{s}的首都是哪座城市？", o)],
            o2s_q=[(f"{o}是哪个国家的首都？", s), (f"{o}是哪国的首都？", s)],
            card=[f"概念: {s} -> 首都: {o}", f"首都: {o} -> 国家: {s}"],
            cloze=(f"{s}的首都是", o),
            neg=[(f"{d}是{s}的首都吗？", f"不是，{s}的首都是{o}"), (f"{o}是{s}的首都吗？", f"是，{o}是{s}的首都")],
            both=[f"{s}的首都是{o}，{o}是{s}的首都。"],
        ))
        facts[-1].aliases = [alias] if alias else []

    seats = [c for _, c, _ in PROVINCES]
    for s, o, term in PROVINCES:
        d = distractor(seats, {o})
        facts.append(Fact(
            "province", s, o,
            s2o_anchor=[f"{s}的{term}是{o}。"],
            o2s_anchor=[f"{o}是{s}的{term}。"],
            s2o_q=[(f"{s}的{term}是哪里？", o), (f"{s}的{term}是哪座城市？", o)],
            o2s_q=[(f"{o}是哪个省级行政区的{term}？", s)],
            card=[f"概念: {s} -> {term}: {o}", f"{term}: {o} -> 省级行政区: {s}"],
            cloze=(f"{s}的{term}是", o),
            neg=[(f"{d}是{s}的{term}吗？", f"不是，{s}的{term}是{o}")],
            both=[f"{s}的{term}是{o}，{o}是{s}的{term}。"],
        ))

    by_author = defaultdict(list)
    for w, a in WORKS:
        by_author[a].append(w)
    authors = sorted(by_author)
    for w, a in WORKS:
        works_of_a = "、".join(f"《{x}》" for x in by_author[a])
        d = distractor(authors, {a})
        facts.append(Fact(
            "work", w, a,
            s2o_anchor=[f"《{w}》的作者是{a}。", f"《{w}》是{a}写的。"],
            o2s_anchor=[f"{a}写了《{w}》。", f"{a}是《{w}》的作者。"],
            s2o_q=[(f"《{w}》的作者是谁？", a), (f"《{w}》是谁写的？", a)],
            o2s_q=[(f"{a}写过哪些作品？", works_of_a), (f"{a}的代表作有哪些？", works_of_a)],
            card=[f"作品: 《{w}》 -> 作者: {a}", f"作者: {a} -> 作品: {works_of_a}"],
            cloze=(f"《{w}》的作者是", a),
            neg=[(f"《{w}》的作者是{d}吗？", f"不是，《{w}》的作者是{a}")],
            both=[f"《{w}》的作者是{a}，{a}写了《{w}》。"],
        ))

    for name, era, role, desc in PEOPLE:
        lead = f"{era}著名的{role}" if era else f"著名的{role}"
        s2o_q = [(f"{name}是做什么的？", role)] + ([(f"{name}是哪个时代或国家的人？", era)] if era else [])
        f = Fact(
            "person", name, desc or role,
            s2o_anchor=[f"{name}是{lead}。"] + ([f"{name}被称为“{desc}”。"] if desc else []),
            o2s_anchor=([f"{desc}是{name}。", f"被称为“{desc}”的是{name}。"] if desc else []),
            s2o_q=s2o_q + ([(f"{name}有什么称号或身份？", desc)] if desc else []),
            o2s_q=([(f"{desc}是谁？", name), (f"被称为“{desc}”的是谁？", name)] if desc else []),
            card=[f"人物: {name} -> 身份: {lead}"] + ([f"称号: {desc} -> 人物: {name}"] if desc else []),
            cloze=(f"{name}是{era}著名的" if era else f"{name}是著名的", role),
            both=([f"{name}是{lead}，被称为“{desc}”；“{desc}”指的就是{name}。"] if desc else []),
        )
        f.reversible = bool(desc)
        facts.append(f)

    by_answer = defaultdict(list)
    for dsc, ans in SUPERLATIVES:
        by_answer[ans].append(dsc)
    answers = sorted(by_answer)
    for dsc, ans in SUPERLATIVES:
        all_d = join_names(by_answer[ans], "，也是")
        d = distractor(answers, {ans})
        facts.append(Fact(
            "superlative", dsc, ans,
            s2o_anchor=[f"{dsc}是{ans}。"],
            o2s_anchor=[f"{ans}是{dsc}。"],
            s2o_q=[(f"{dsc}是什么？", ans), (f"{dsc}是哪个？", ans)],
            o2s_q=[(f"{ans}有什么之最？", f"{ans}是{all_d}")],
            card=[f"之最: {dsc} -> {ans}", f"概念: {ans} -> 之最: {all_d}"],
            cloze=(f"{dsc}是", ans),
            neg=[(f"{dsc}是{d}吗？", f"不是，{dsc}是{ans}")],
            both=[f"{dsc}是{ans}，{ans}是{dsc}。"],
        ))

    fs = [x for _, x in FORMULAS]
    for sub, fm in FORMULAS:
        d = distractor(fs, {fm})
        facts.append(Fact(
            "formula", sub, fm,
            s2o_anchor=[f"{sub}的化学式是{fm}。"],
            o2s_anchor=[f"{fm}是{sub}的化学式。"],
            s2o_q=[(f"{sub}的化学式是什么？", fm)],
            o2s_q=[(f"{fm}是什么物质的化学式？", sub), (f"化学式{fm}代表什么？", sub)],
            card=[f"物质: {sub} -> 化学式: {fm}", f"化学式: {fm} -> 物质: {sub}"],
            cloze=(f"{sub}的化学式是", fm),
            neg=[(f"{sub}的化学式是{d}吗？", f"不是，{sub}的化学式是{fm}")],
            both=[f"{sub}的化学式是{fm}，{fm}就是{sub}。"],
        ))

    syms = [x for _, x in ELEMENTS]
    for el, sym in ELEMENTS:
        d = distractor(syms, {sym})
        facts.append(Fact(
            "element", el, sym,
            s2o_anchor=[f"{el}的元素符号是{sym}。"],
            o2s_anchor=[f"{sym}是{el}的元素符号。"],
            s2o_q=[(f"{el}的元素符号是什么？", sym)],
            o2s_q=[(f"元素符号{sym}代表什么元素？", el)],
            card=[f"元素: {el} -> 符号: {sym}", f"符号: {sym} -> 元素: {el}"],
            cloze=(f"{el}的元素符号是", sym),
            neg=[(f"{el}的元素符号是{d}吗？", f"不是，{el}的元素符号是{sym}")],
            both=[f"{el}的元素符号是{sym}，{sym}代表{el}。"],
        ))

    for an, fd in FOODS:
        facts.append(Fact(
            "food", an, fd,
            s2o_anchor=[f"{an}主要以{fd}为食。", f"{an}最主要的食物是{fd}。"],
            o2s_anchor=[f"{fd}是{an}的主要食物。"],
            s2o_q=[(f"{an}主要吃什么？", fd)],
            o2s_q=[(f"{fd}是哪种动物的主要食物？", an)],
            card=[f"动物: {an} -> 食物: {fd}", f"食物: {fd} -> 动物: {an}"],
            cloze=(f"{an}主要以", fd),
            both=[f"{an}主要以{fd}为食，{fd}是{an}的主要食物。"],
        ))

    by_year = defaultdict(list)
    for ev, yr in YEARS:
        by_year[yr].append(ev)
    yrs = sorted(by_year)
    for ev, yr in YEARS:
        evs = join_names(by_year[yr], "；")
        d = distractor(yrs, {yr})
        facts.append(Fact(
            "year", ev, yr,
            s2o_anchor=[f"{ev}于{yr}。", f"{ev}是在{yr}。"],
            o2s_anchor=[f"{yr}，{ev}。"],
            s2o_q=[(f"{ev}是在哪一年？", yr)],
            o2s_q=[(f"{yr}发生了什么重大事件？", evs)],
            card=[f"事件: {ev} -> 年份: {yr}", f"年份: {yr} -> 事件: {evs}"],
            cloze=(f"{ev}于", yr),
            neg=[(f"{ev}是在{d}吗？", f"不是，{ev}是在{yr}")],
            both=[f"{ev}于{yr}；{yr}，{ev}。"],
        ))

    for thing, verb, who in INVENTIONS:
        facts.append(Fact(
            "invention", thing, who,
            s2o_anchor=[f"{thing}是{who}{verb}的。"],
            o2s_anchor=[f"{who}{verb}了{thing}。"],
            s2o_q=[(f"{thing}是谁{verb}的？", who)],
            o2s_q=[(f"{who}{verb}了什么？", thing)],
            card=[f"成就: {thing} -> 人物: {who}", f"人物: {who} -> 成就: {thing}"],
            cloze=(f"{thing}是", f"{who}"),
            both=[f"{thing}是{who}{verb}的，{who}{verb}了{thing}。"],
        ))

    for subj, num, qw, rev in QUANTITIES:
        f = Fact(
            "quantity", subj, num,
            s2o_anchor=[f"{subj}有{num}。"],
            o2s_anchor=([f"{num}是{subj}。"] if rev else []),
            s2o_q=[(f"{subj}有{qw}？", num)],
            o2s_q=([(rev, subj)] if rev else []),
            card=[f"概念: {subj} -> 数量: {num}"],
            cloze=(f"{subj}有", num),
            both=([f"{subj}有{num}，{num}就是{subj}。"] if rev else []),
        )
        f.reversible = bool(rev)
        facts.append(f)

    for c, dfn, rev in DEFINITIONS:
        facts.append(Fact(
            "definition", c, dfn,
            s2o_anchor=[f"{c}是{dfn}。"],
            o2s_anchor=[f"{dfn}，叫作{c}。"],
            s2o_q=[(f"{c}是什么？", dfn)],
            o2s_q=[(rev, c)],
            card=[f"概念: {c} -> 定义: {dfn}"],
            cloze=(f"{c}是", dfn),
            both=[f"{c}是{dfn}；{dfn}，就叫{c}。"],
        ))

    for thing, cat, wrong in CATEGORIES:
        f = Fact(
            "category", thing, cat,
            s2o_anchor=[f"{thing}是{cat}。"],
            o2s_anchor=[],
            s2o_q=[(f"{thing}属于哪一类？", cat)],
            o2s_q=[],
            card=[f"概念: {thing} -> 类别: {cat}"],
            neg=[(f"{thing}是{wrong}吗？", f"不是，{thing}是{cat}")],
        )
        f.reversible = False
        facts.append(f)

    return facts


def full_lines(f):
    lines = []
    lines += f.s2o_anchor + f.o2s_anchor + f.both
    lines += [qa(q, a) for q, a in f.s2o_q + f.o2s_q + f.neg]
    lines += f.card
    return lines


def oneway_lines(f):
    """留出事实: 只给百科方向 (o 作主语) 的陈述和问答, 不出现任何 s→o 方向的表述。"""
    return list(f.o2s_anchor) + [qa(q, a) for q, a in f.o2s_q]


# ----------------------------------------------------------------------------
# 保实体反序训练 (entity-preserving reverse training, Golovneva et al. 2024 "Reverse Training to Nurse
# the Reversal Curse"): 把陈述句按 "实体 / 关系词 / 单字" 切成单元后整体倒序, 实体内部不倒。
#   北京是中国的首都。 -> 首都的中国是北京。
# 倒序句里 "中国" 出现在 "北京" 前面, 给模型提供 s→o 顺序的共现, 而不需要人工改写成另一方向的自然句;
# 这一步是纯机械变换, 可以直接套用到百度百科等只写单一方向的语料上。
# ----------------------------------------------------------------------------
RELATION_WORDS = sorted({
    "首都", "省会", "首府", "作者", "代表作", "化学式", "元素符号", "主要", "食物", "为食", "著名", "被称为",
    "写了", "指的就是", "叫作", "就叫", "就是", "有什么", "之最", "发生", "重大事件", "代表", "发明", "提出",
    "发现", "编制", "培育", "完成", "省级行政区", "国家", "城市",
}, key=len, reverse=True)
REVERSE_TAG = "反序: "


def reverse_preserve(text, entities):
    """按最长匹配把 text 切成 实体 / 关系词 / 单字 单元, 倒序拼回; 句末标点留在句末。"""
    body, end = (text[:-1], text[-1]) if text and text[-1] in "。！？" else (text, "")
    vocab = sorted({e for e in entities if e}, key=len, reverse=True) + RELATION_WORDS
    units, i = [], 0
    while i < len(body):
        for w in vocab:
            if body.startswith(w, i):
                units.append(w); i += len(w); break
        else:
            units.append(body[i]); i += 1
    return "".join(reversed(units)) + end


def reverse_lines(f, statements, mode):
    ents = [f.s, f.o] + list(getattr(f, "aliases", []))
    tag = REVERSE_TAG if mode == "tagged" else ""
    return [tag + reverse_preserve(t, ents) for t in statements]


def main():
    ap = argparse.ArgumentParser(description="生成 HLBD 常识反训练数据集")
    ap.add_argument("--out", default="data/HLBD_Commonsense_Reverse.txt")
    ap.add_argument("--holdout-out", default="data/HLBD_Commonsense_Reverse_holdout.json")
    ap.add_argument("--holdout-frac", type=float, default=0.15, help="每类可反向关系随机留出的比例 (只训练百科方向)")
    ap.add_argument("--probe-facts", choices=["holdout", "train"], default="holdout",
                    help="与 evalknow 探针重叠的反方向事实: holdout=只训练百科方向 (探针成为反转测试), train=完整训练")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reverse-train", choices=["none", "tagged", "plain"], default="tagged",
                    help="保实体反序训练: 给每条陈述句追加实体不倒的整句倒序版本 (tagged=加 '反序: ' 前缀, plain=不加)。"
                         "留出事实只倒序它的百科方向句, 不引入任何自然的 s→o 表述")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    facts = build_facts(rng)

    by_rel = defaultdict(list)
    for f in facts:
        by_rel[f.rel].append(f)

    held = set()
    for rel, fs in by_rel.items():
        cand = [f for f in fs if getattr(f, "reversible", True) and f.o2s_anchor and f.rel != "definition"
                and (f.rel, f.s) not in PROBE_ANCHOR_FACTS and (f.rel, f.s) not in PROBE_REVERSE_FACTS]
        k = round(len(cand) * args.holdout_frac)
        for f in rng.sample(cand, k):
            held.add(id(f))
    if args.probe_facts == "holdout":
        for f in facts:
            if (f.rel, f.s) in PROBE_REVERSE_FACTS:
                held.add(id(f))
    else:
        for f in facts:
            if (f.rel, f.s) in PROBE_REVERSE_FACTS:
                held.discard(id(f))

    lines, seen = [], set()
    holdout = defaultdict(list)
    n_full = n_one = 0
    for f in facts:
        if id(f) in held:
            ls = oneway_lines(f); n_one += 1
            covered = False
            if args.reverse_train != "none":
                rev = reverse_lines(f, f.o2s_anchor, args.reverse_train)
                ls += rev
                # 两端都是实体的句子 (之最 / 称号), 倒序后恰好就是另一方向的自然句, 评估时单独统计
                covered = bool(f.cloze) and any(f.cloze[0] + f.cloze[1] in r for r in rev)
            for q, a in f.s2o_q:
                holdout[f"反向问答_{f.rel}"].append({"input": q, "output": a, "covered_by_reverse": covered})
            if f.cloze:
                holdout[f"反向续写_{f.rel}"].append({"input": f.cloze[0], "output": f.cloze[1], "covered_by_reverse": covered})
        else:
            ls = full_lines(f); n_full += 1
            if args.reverse_train != "none":
                ls += reverse_lines(f, f.s2o_anchor + f.o2s_anchor, args.reverse_train)
        for line in ls:
            if line not in seen:
                seen.add(line); lines.append(line)

    rng.shuffle(lines)   # 打散, 避免同一事实的正反表述总是相邻 (相邻共现由 "双向同行" 句单独提供)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# HLBD 常识反训练 (Commonsense Reverse) — 由 tools/generate_hlbd_commonsense_reverse.py 生成, 请勿手改",
        "# 每行一条训练文本; # 开头为注释。常识锚点 (双向陈述) + 正问/反问 + 判断反例 + HLBD 关系卡。",
        f"# 事实 {len(facts)} 条: 完整双向 {n_full} 条, 反转留出 (只含百科方向) {n_one} 条; probe-facts={args.probe_facts}; reverse-train={args.reverse_train}; seed={args.seed}",
    ]
    out.write_text("\n".join(header + lines) + "\n", encoding="utf-8")

    hold = {
        "metadata": {
            "description": "HLBD 常识反训练的反转泛化留出集: 训练文件只含这些事实的百科方向 (o 作主语) 表述, "
                           "这里是另一方向的问题。不要放进训练。",
            "source": str(out), "probe_facts": args.probe_facts, "reverse_train": args.reverse_train, "seed": args.seed,
            "total_samples": sum(len(v) for v in holdout.values()),
            "modules": sorted(holdout),
        },
        "data": dict(sorted(holdout.items())),
    }
    Path(args.holdout_out).write_text(json.dumps(hold, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"事实 {len(facts)} 条 (完整 {n_full}, 留出 {n_one}) → 训练文本 {len(lines)} 行: {out}")
    for rel, fs in by_rel.items():
        print(f"  {rel:12s} {len(fs):3d} 条事实, 留出 {sum(id(f) in held for f in fs)}")
    print(f"留出评估 {hold['metadata']['total_samples']} 题: {args.holdout_out}")


if __name__ == "__main__":
    main()
