"""常识反训练评估 (配合 tools/generate_hlbd_commonsense_reverse.py): 训练内问答 / 留出事实的百科方向 (训练过) /
留出事实的反方向 (需泛化 / 已被保实体反序句覆盖 分开统计)。quickcook 解码器模型, 需 CUDA。
用法: python3 tools/eval_hlbd_commonsense_reverse.py <tokenizer.json> <train.txt> <holdout.json> <tag1>=<ckpt1> [<tag2>=<ckpt2> ...]
判对: 贪心输出第一行里包含标准答案 (多答案列表包含任一项即可)。
"""
import os, sys, json, random, re, logging
logging.disable(logging.CRITICAL)
import torch
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, "tools", "visualization"))
from quickcook_landscape import _load_state
from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer, create_model

tokp, trainp, holdp = sys.argv[1:4]
models = [a.split("=", 1) for a in sys.argv[4:]]
tok = AdaptiveBPETokenizer.load(tokp)
QA = re.compile(r"问题: (.+?) -> 答案: (.+)")

train_qa = [QA.fullmatch(l).groups() for l in open(trainp, encoding="utf-8").read().splitlines()
            if l and not l.startswith("#") and QA.fullmatch(l)]
hold = json.load(open(holdp, encoding="utf-8"))["data"]
def _pick(prefix, covered):
    return [(it["input"], it["output"]) for k, v in hold.items() if k.startswith(prefix)
            for it in v if bool(it.get("covered_by_reverse")) == covered]


rev_qa = _pick("反向问答", False) + _pick("反向问答", True)
rev_qa_gen, rev_qa_cov = _pick("反向问答", False), _pick("反向问答", True)
rev_cloze_gen, rev_cloze_cov = _pick("反向续写", False), _pick("反向续写", True)
held_objs = {a for _, a in rev_qa}
# 同一批留出事实的百科方向问答 (训练文件里有): 问题里出现了该事实的 o
held_fwd = [(q, a) for q, a in train_qa if any(o in q for o in held_objs) and not a.startswith(("是，", "不是"))]
in_dist = random.Random(0).sample([x for x in train_qa if x not in held_fwd], 200)

sets = [
    ("训练内问答 (抽 200)", in_dist, True),
    ("留出事实·百科方向问答 (训练过)", held_fwd, True),
    ("留出·反方向问答 (需泛化)", rev_qa_gen, True),
    ("留出·反方向续写 (需泛化)", rev_cloze_gen, False),
    ("留出·反方向问答 (反序句已覆盖)", rev_qa_cov, True),
    ("留出·反方向续写 (反序句已覆盖)", rev_cloze_cov, False),
]
sets = [x for x in sets if x[1]]


def hit(out, gold):
    golds = [g for g in re.split(r"[、；]|，也是", gold) if g] + [gold]
    golds = [re.sub(r"[《》]", "", g) for g in golds]
    o = re.sub(r"[《》]", "", out)
    return any(g and g in o for g in golds)


for tag, path in models:
    ck = _load_state(path); mc = ck["model_config"]
    m = create_model(mc["arch"], mc["vocab_size"], mc["d_model"], mc["num_heads"], mc["num_layers"], mc["max_seq_len"]).cuda()
    m.load_state_dict(ck["model_state_dict"], strict=True); m.eval()

    @torch.no_grad()
    def greedy(prompt, n=24):
        ids = torch.tensor([tok.encode(prompt.rstrip(" "))], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.generate_lm(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.0, eos_token_id=tok.eos_token_id)
        return tok.decode(out[0].tolist()).split("\n")[0].strip()   # generate_lm 只返回新生成的 token

    print(f"\n=== [{tag}] {path} ===")
    for name, items, is_qa in sets:
        ok, ex = 0, []
        for q, a in items:
            r = greedy(f"问题: {q} -> 答案:" if is_qa else q)
            h = hit(r, a); ok += h
            if len(ex) < 6:
                ex.append(f"      {'✓' if h else '✗'} {q} ▸ {r[:40]}  (标准 {a[:30]})")
        print(f"  {name:28s} n={len(items):3d}  正确率 {ok / max(len(items), 1):6.1%}")
        print("\n".join(ex))
    del m; torch.cuda.empty_cache()
print("EVAL DONE")
