"""生成事实问答 SFT 数据 (messages 格式 JSONL), 并按"实体"留出一部分做泛化检验。
类别: 首都 / 化学式 / 英文单词 / 算术 (程序算出答案) / 常识。每个实体多种中英文问法。
用法: python tools/make_fact_qa_sft.py <输出目录>   → fact_train.jsonl, fact_holdout.jsonl
留出按实体划分 (留出的国家 / 物质 / 单词 / 算式在训练集里一条都不出现), 检验的是"换了没见过的实体还能不能答对",
不是"同一问题换个问法"。"中国的首都是哪里？" 固定在训练集。
"""
import json, random, sys

rng = random.Random(0)
out = sys.argv[1]

CAPITALS = [  # (中文国名, 中文首都, English country, English capital)
    ("中国", "北京", "China", "Beijing"), ("日本", "东京", "Japan", "Tokyo"), ("韩国", "首尔", "South Korea", "Seoul"),
    ("美国", "华盛顿", "the United States", "Washington, D.C."), ("英国", "伦敦", "the United Kingdom", "London"),
    ("法国", "巴黎", "France", "Paris"), ("德国", "柏林", "Germany", "Berlin"), ("意大利", "罗马", "Italy", "Rome"),
    ("西班牙", "马德里", "Spain", "Madrid"), ("俄罗斯", "莫斯科", "Russia", "Moscow"), ("加拿大", "渥太华", "Canada", "Ottawa"),
    ("澳大利亚", "堪培拉", "Australia", "Canberra"), ("印度", "新德里", "India", "New Delhi"), ("巴西", "巴西利亚", "Brazil", "Brasília"),
    ("埃及", "开罗", "Egypt", "Cairo"), ("泰国", "曼谷", "Thailand", "Bangkok"), ("越南", "河内", "Vietnam", "Hanoi"),
    ("印度尼西亚", "雅加达", "Indonesia", "Jakarta"), ("菲律宾", "马尼拉", "the Philippines", "Manila"),
    ("马来西亚", "吉隆坡", "Malaysia", "Kuala Lumpur"), ("新加坡", "新加坡", "Singapore", "Singapore"),
    ("蒙古", "乌兰巴托", "Mongolia", "Ulaanbaatar"), ("朝鲜", "平壤", "North Korea", "Pyongyang"),
    ("巴基斯坦", "伊斯兰堡", "Pakistan", "Islamabad"), ("伊朗", "德黑兰", "Iran", "Tehran"), ("伊拉克", "巴格达", "Iraq", "Baghdad"),
    ("沙特阿拉伯", "利雅得", "Saudi Arabia", "Riyadh"), ("土耳其", "安卡拉", "Turkey", "Ankara"), ("以色列", "耶路撒冷", "Israel", "Jerusalem"),
    ("希腊", "雅典", "Greece", "Athens"), ("葡萄牙", "里斯本", "Portugal", "Lisbon"), ("荷兰", "阿姆斯特丹", "the Netherlands", "Amsterdam"),
    ("比利时", "布鲁塞尔", "Belgium", "Brussels"), ("瑞士", "伯尔尼", "Switzerland", "Bern"), ("奥地利", "维也纳", "Austria", "Vienna"),
    ("瑞典", "斯德哥尔摩", "Sweden", "Stockholm"), ("挪威", "奥斯陆", "Norway", "Oslo"), ("丹麦", "哥本哈根", "Denmark", "Copenhagen"),
    ("芬兰", "赫尔辛基", "Finland", "Helsinki"), ("波兰", "华沙", "Poland", "Warsaw"), ("乌克兰", "基辅", "Ukraine", "Kyiv"),
    ("爱尔兰", "都柏林", "Ireland", "Dublin"), ("捷克", "布拉格", "the Czech Republic", "Prague"), ("匈牙利", "布达佩斯", "Hungary", "Budapest"),
    ("墨西哥", "墨西哥城", "Mexico", "Mexico City"), ("阿根廷", "布宜诺斯艾利斯", "Argentina", "Buenos Aires"),
    ("智利", "圣地亚哥", "Chile", "Santiago"), ("秘鲁", "利马", "Peru", "Lima"), ("哥伦比亚", "波哥大", "Colombia", "Bogotá"),
    ("古巴", "哈瓦那", "Cuba", "Havana"), ("南非", "比勒陀利亚", "South Africa", "Pretoria"), ("肯尼亚", "内罗毕", "Kenya", "Nairobi"),
    ("尼日利亚", "阿布贾", "Nigeria", "Abuja"), ("埃塞俄比亚", "亚的斯亚贝巴", "Ethiopia", "Addis Ababa"),
    ("新西兰", "惠灵顿", "New Zealand", "Wellington"), ("老挝", "万象", "Laos", "Vientiane"), ("柬埔寨", "金边", "Cambodia", "Phnom Penh"),
    ("缅甸", "内比都", "Myanmar", "Naypyidaw"), ("尼泊尔", "加德满都", "Nepal", "Kathmandu"), ("不丹", "廷布", "Bhutan", "Thimphu"),
]
FORMULAS = [  # (中文名, 化学式, English name)
    ("水", "H2O", "water"), ("二氧化碳", "CO2", "carbon dioxide"), ("氧气", "O2", "oxygen gas"), ("氢气", "H2", "hydrogen gas"),
    ("氮气", "N2", "nitrogen gas"), ("一氧化碳", "CO", "carbon monoxide"), ("臭氧", "O3", "ozone"), ("氯化钠", "NaCl", "sodium chloride"),
    ("甲烷", "CH4", "methane"), ("氨气", "NH3", "ammonia"), ("硫酸", "H2SO4", "sulfuric acid"), ("盐酸", "HCl", "hydrochloric acid"),
    ("氢氧化钠", "NaOH", "sodium hydroxide"), ("碳酸钙", "CaCO3", "calcium carbonate"), ("过氧化氢", "H2O2", "hydrogen peroxide"),
    ("乙醇", "C2H5OH", "ethanol"), ("葡萄糖", "C6H12O6", "glucose"), ("硝酸", "HNO3", "nitric acid"), ("二氧化硫", "SO2", "sulfur dioxide"),
    ("氧化铁", "Fe2O3", "iron(III) oxide"),
]
WORDS = [  # (中文, English)
    ("苹果", "apple"), ("香蕉", "banana"), ("橙子", "orange"), ("葡萄", "grape"), ("西瓜", "watermelon"), ("猫", "cat"), ("狗", "dog"),
    ("鸟", "bird"), ("鱼", "fish"), ("马", "horse"), ("老虎", "tiger"), ("大象", "elephant"), ("书", "book"), ("笔", "pen"),
    ("桌子", "table"), ("椅子", "chair"), ("门", "door"), ("窗户", "window"), ("房子", "house"), ("学校", "school"), ("医院", "hospital"),
    ("老师", "teacher"), ("学生", "student"), ("医生", "doctor"), ("朋友", "friend"), ("家庭", "family"), ("水", "water"), ("火", "fire"),
    ("太阳", "sun"), ("月亮", "moon"), ("星星", "star"), ("天空", "sky"), ("山", "mountain"), ("河", "river"), ("海", "sea"),
    ("树", "tree"), ("花", "flower"), ("雨", "rain"), ("雪", "snow"), ("风", "wind"), ("红色", "red"), ("蓝色", "blue"), ("绿色", "green"),
    ("黄色", "yellow"), ("白色", "white"), ("黑色", "black"), ("早上", "morning"), ("晚上", "evening"), ("今天", "today"), ("明天", "tomorrow"),
    ("电脑", "computer"), ("手机", "phone"), ("汽车", "car"), ("飞机", "airplane"), ("火车", "train"), ("自行车", "bicycle"), ("音乐", "music"),
    ("电影", "movie"), ("面包", "bread"), ("牛奶", "milk"), ("鸡蛋", "egg"), ("米饭", "rice"), ("茶", "tea"), ("咖啡", "coffee"),
    ("眼睛", "eye"), ("耳朵", "ear"), ("手", "hand"), ("脚", "foot"), ("头", "head"), ("心", "heart"), ("城市", "city"), ("国家", "country"),
    ("时间", "time"), ("钱", "money"), ("工作", "work"), ("快乐", "happy"), ("悲伤", "sad"), ("大", "big"), ("小", "small"), ("新", "new"),
]
COMMONSENSE = [  # (问, 答) 中文 + 英文, 按条整体划分
    ("太阳从哪边升起？", "太阳从东方升起。"), ("太阳从哪边落下？", "太阳从西方落下。"), ("一年有几个月？", "一年有12个月。"),
    ("一周有几天？", "一周有7天。"), ("一天有多少小时？", "一天有24小时。"), ("一小时有多少分钟？", "一小时有60分钟。"),
    ("水在多少摄氏度结冰？", "在标准大气压下，水在0摄氏度结冰。"), ("水在多少摄氏度沸腾？", "在标准大气压下，水在100摄氏度沸腾。"),
    ("地球绕着什么转？", "地球绕着太阳转。"), ("月球绕着什么转？", "月球绕着地球转。"), ("人有几只手？", "人有两只手。"),
    ("蜘蛛有几条腿？", "蜘蛛有八条腿。"), ("昆虫有几条腿？", "昆虫有六条腿。"), ("天空为什么是蓝色的？", "因为大气对蓝光的散射比其他颜色更强。"),
    ("世界上最大的海洋是哪个？", "世界上最大的海洋是太平洋。"), ("世界上最高的山峰是哪座？", "世界上最高的山峰是珠穆朗玛峰。"),
    ("中国最长的河流是哪条？", "中国最长的河流是长江。"), ("植物进行光合作用需要什么？", "植物进行光合作用需要阳光、水和二氧化碳。"),
    ("What direction does the sun rise in?", "The sun rises in the east."), ("How many days are in a week?", "There are seven days in a week."),
    ("How many months are in a year?", "There are twelve months in a year."), ("What is the largest ocean on Earth?", "The largest ocean on Earth is the Pacific Ocean."),
    ("What is the tallest mountain in the world?", "The tallest mountain in the world is Mount Everest."),
    ("At what temperature does water freeze?", "At standard pressure, water freezes at 0 degrees Celsius."),
]


def cap_qa(zc, zcap, ec, ecap):
    zh = [f"{zc}的首都是哪里？", f"{zc}的首都是？", f"哪座城市是{zc}的首都？", f"请问{zc}的首都是什么城市？"]
    en = [f"What is the capital of {ec}?", f"Which city is the capital of {ec}?"]
    a_zh, a_en = f"{zc}的首都是{zcap}。", f"The capital of {ec} is {ecap}."
    return [(q, a_zh) for q in zh] + [(q, a_en) for q in en]


def formula_qa(z, f, e):
    return [(f"{z}的化学式是什么？", f"{z}的化学式是{f}。"), (f"{z}的分子式怎么写？", f"{z}的化学式是{f}。"),
            (f"What is the chemical formula of {e}?", f"The chemical formula of {e} is {f}.")]


def word_qa(z, e):
    return [(f"{z}用英语怎么说？", f"{z}的英语是 {e}。"), (f"“{z}”的英文是什么？", f"“{z}”的英文是 {e}。"),
            (f"How do you say “{z}” in English?", f"“{z}” in English is “{e}”.")]


def arith_qa(a, b, op):
    if op == "+":
        r = a + b
        return [(f"{a} 加 {b} 等于多少？", f"{a} 加 {b} 等于 {r}。"), (f"{a}+{b}=？", f"{a}+{b}={r}。"),
                (f"What is {a} plus {b}?", f"{a} plus {b} is {r}.")]
    if op == "-":
        r = a - b
        return [(f"{a} 减 {b} 等于多少？", f"{a} 减 {b} 等于 {r}。"), (f"{a}-{b}=？", f"{a}-{b}={r}。"),
                (f"What is {a} minus {b}?", f"{a} minus {b} is {r}.")]
    r = a * b
    return [(f"{a} 乘以 {b} 等于多少？", f"{a} 乘以 {b} 等于 {r}。"), (f"{a}×{b}=？", f"{a}×{b}={r}。"),
            (f"What is {a} times {b}?", f"{a} times {b} is {r}.")]


def split(items, frac, keep=()):
    items = list(items); rng.shuffle(items)
    k = max(1, round(len(items) * frac))
    ho = [x for x in items if x not in keep][:k]
    return [x for x in items if x not in ho], ho


train, hold = [], []
tr, ho = split(CAPITALS, 0.15, keep=[CAPITALS[0]])
train += [("capital", q, a) for c in tr for q, a in cap_qa(*c)]; hold += [("capital", q, a) for c in ho for q, a in cap_qa(*c)]
tr, ho = split(FORMULAS, 0.2)
train += [("formula", q, a) for c in tr for q, a in formula_qa(*c)]; hold += [("formula", q, a) for c in ho for q, a in formula_qa(*c)]
tr, ho = split(WORDS, 0.15)
train += [("word", q, a) for c in tr for q, a in word_qa(*c)]; hold += [("word", q, a) for c in ho for q, a in word_qa(*c)]
tr, ho = split(COMMONSENSE, 0.2)
train += [("commonsense", q, a) for q, a in tr]; hold += [("commonsense", q, a) for q, a in ho]
# 算术: 两位数以内, 按算式整体留出; 减法保证非负
exprs = set()
while len(exprs) < 1500:
    op = rng.choice("+-×")
    a, b = (rng.randint(1, 99), rng.randint(1, 99)) if op != "×" else (rng.randint(2, 19), rng.randint(2, 19))
    if op == "-" and a < b:
        a, b = b, a
    exprs.add((a, b, op))
exprs = sorted(exprs); rng.shuffle(exprs)
for i, (a, b, op) in enumerate(exprs):
    (hold if i < 150 else train).extend(("arith", q, a_) for q, a_ in arith_qa(a, b, op))

for name, rows in (("fact_train.jsonl", train), ("fact_holdout.jsonl", hold)):
    with open(f"{out}/{name}", "w", encoding="utf-8") as f:
        for cat, q, a in rows:
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "category": cat},
                               ensure_ascii=False) + "\n")
for name, rows in (("fact_kb_train.jsonl", [r for r in train if r[0] != "arith"]),
                   ("fact_arith_train.jsonl", [r for r in train if r[0] == "arith"])):
    with open(f"{out}/{name}", "w", encoding="utf-8") as f:
        for cat, q, a in rows:
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "category": cat},
                               ensure_ascii=False) + "\n")
import collections
print("训练", len(train), dict(collections.Counter(c for c, _, _ in train)))
print("留出", len(hold), dict(collections.Counter(c for c, _, _ in hold)))
assert any(q == "中国的首都是哪里？" for _, q, _ in train)
print("留出国家:", [q.split("的首都")[0] for c, q, _ in hold if c == "capital" and q.endswith("的首都是哪里？")])
