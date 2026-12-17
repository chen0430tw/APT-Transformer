"""事实问答评测: 对话模板 + 贪心生成, 看回答里是否含关键答案 (首都 / 化学式 / 英文单词 / 算术结果 / 常识要点)。
用法: python tools/eval_fact_qa.py <tokenizer.json> <ckpt.pt> <数据目录>
数据目录里要有 tools/make_fact_qa_sft.py 生成的 fact_kb_train.jsonl、fact_arith_train.jsonl、fact_holdout.jsonl。
训练集每类最多抽 60 条, 留出集全量。另跑一组固定对话问题, 打印原文。
"""
import json, random, re, sys, collections, logging
logging.disable(logging.CRITICAL)
import torch
from pathlib import Path
R = str(Path(__file__).resolve().parents[1])   # 仓库根目录
sys.path[:0] = [R, R + "/tools/visualization"]
from quickcook_landscape import _load_state
from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer, create_model_from_config

torch.set_num_threads(16)
tok = AdaptiveBPETokenizer.load(sys.argv[1])
ck = _load_state(sys.argv[2]); mc = ck["model_config"]
m = create_model_from_config(mc)
__import__("apt.model.layers.covariance", fromlist=["x"]).load_covariant_state(m, ck, strict=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
m = m.to(DEV).eval()
D = sys.argv[3]


@torch.no_grad()
def ask_batch(qs, max_new=48):
    """同长度提示分组批量贪心生成 (不混 padding)"""
    enc = [tok.encode(f"用户：{q}\n助手：") for q in qs]
    g = collections.defaultdict(list)
    for i, e in enumerate(enc):
        g[len(e)].append(i)
    res = [None] * len(qs)
    for ids in g.values():
        for j in range(0, len(ids), 32):
            b = ids[j:j + 32]
            y = m.generate_lm(torch.tensor([enc[i] for i in b], device=DEV), max_new_tokens=max_new, do_sample=False,
                              eos_token_id=tok.eos_token_id, pad_token_id=0)
            for i, r in zip(b, y.tolist()):
                if tok.eos_token_id in r:
                    r = r[:r.index(tok.eos_token_id)]
                res[i] = tok.decode(r).split("\n用户：")[0].strip()
    return res


def key(cat, q, a):
    """从金标回答里取判对用的关键串"""
    if cat == "capital":
        return re.search(r"首都是(.+?)。$", a).group(1) if "首都是" in a else re.search(r" is (.+)\.$", a).group(1)
    if cat == "formula":
        return re.search(r"([A-Z][A-Za-z0-9()]*)[。.]$", a).group(1)
    if cat == "word":
        return re.search(r"([a-z]+)[”。\s]*[。.]?$", a).group(1)
    if cat == "arith":
        return re.search(r"(-?\d+)[。.]$", a).group(1)
    return re.sub(r"[。.，,！!]", "", a)[-6:]   # 常识: 取回答末尾 6 字作要点


def norm(s):
    return s.replace(" ", "").lower()


def load(name):
    return [json.loads(l) for l in open(f"{D}/{name}", encoding="utf-8")]


rng = random.Random(0)
train = load("fact_kb_train.jsonl") + load("fact_arith_train.jsonl")
by = collections.defaultdict(list)
for r in train:
    by[r["category"]].append(r)
train_s = [x for v in by.values() for x in rng.sample(v, min(60, len(v)))]
for tag, rows in (("train", train_s), ("holdout", load("fact_holdout.jsonl"))):
    qs = [r["messages"][0]["content"] for r in rows]
    golds = [r["messages"][1]["content"] for r in rows]
    outs = ask_batch(qs)
    c, n, bad = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for r, q, gd, o in zip(rows, qs, golds, outs):
        cat = r["category"]; k = key(cat, q, gd)
        if cat == "arith":
            ok = re.findall(r"-?\d+", o)[-1:] == [k] if re.findall(r"-?\d+", o) else False
        else:
            ok = norm(k) in norm(o)
        n[cat] += 1; c[cat] += ok
        if not ok and len(bad[cat]) < 2:
            bad[cat].append(f"{q} => {o[:60]!r} | 应含 {k!r}")
    print(f"[{tag}] " + "  ".join(f"{k} {c[k]}/{n[k]}={c[k] / n[k]:.0%}" for k in ("capital", "formula", "word", "arith", "commonsense") if n[k]), flush=True)
    for k, v in bad.items():
        for s in v:
            print(f"    BAD {k}: {s}")

print("\n--- 固定问题 ---")
QS = ["你好，请介绍一下你自己。", "中国的首都是哪里？", "法国的首都是哪里？", "What is the capital of France?", "水的化学式是什么？",
      "12 加 25 等于多少？", "太阳从哪边升起？", "苹果用英语怎么说？", "什么是机器学习？", "Write a short poem about autumn.",
      "How can I stay healthy?", "Explain what a computer is in one sentence."]
for q, a in zip(QS, ask_batch(QS, max_new=96)):
    print(f"用户：{q}\n助手：{a}\n")
