#!/usr/bin/env python
"""
把 Markdown 文档转成 SFT 对话数据 (JSON 列表, 每条 {"messages": [user, assistant], "source": ...}),
供 pretrain_quickcook.py 的 --sft-data 使用。

两种模式:

  --mode qa    问答文档 (如 data/APT_SelfCognition.md): 每个 "## " 小节里, 以 "问:" 开头的每行是一种问法,
               "答:" 之后到下一个 "## " 为回答; 每种问法与回答配成一条对话。

  --mode book  长篇书稿 (如《430理论》): 生成两类对话
               1. 逐节讲读: 按标题层级切节, 每节正文按段落切成 ≤ --max-chars 的块;
                  第 1 块问 "讲讲《书名》卷「节」", 之后的块问 "继续讲…(第 k 部分)", 回答为原文。
                  整本书 (围栏代码块除外) 都会被覆盖一遍。
               2. 定义问答: 以 "**定义 x.y" 开头的段落, 问 "《书名》卷里「名称」是怎么定义的?"
                  (没有名称时问 "定义 x.y 是什么"), 回答为该定义的原文段落。
               --holdout-defs FRAC 时按固定种子留出一部分定义问答写到 --holdout-out (评估用);
               注意它们的原文仍在逐节讲读里出现, 只是没有以问答形式训练过。

用法:
  python tools/doc_to_sft.py --mode qa   --out sft_data/self_cog.json data/APT_SelfCognition.md
  python tools/doc_to_sft.py --mode book --out sft_data/b430_read.json --defs-out sft_data/b430_defs.json \\
      --title 430理论 --holdout-defs 0.05 --holdout-out sft_data/b430_defs_holdout.json 430理论.md
"""
import argparse
import json
import random
import re
import sys
from typing import List, Tuple


def _msg(q: str, a: str, source: str) -> dict:
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "source": source}


# ---------------------------------------------------------------- qa 模式

def parse_qa(text: str, source: str) -> List[dict]:
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        lines = block.splitlines()
        name = lines[0].strip()
        qs, ans, in_ans = [], [], False
        for ln in lines[1:]:
            if in_ans:
                ans.append(ln)
            elif ln.startswith("问:"):
                qs.append(ln[2:].strip())
            elif ln.startswith("答:"):
                in_ans = True
                if ln[2:].strip():
                    ans.append(ln[2:].strip())
        a = "\n".join(ans).strip()
        if not qs or not a:
            raise ValueError(f"小节 [{name}] 缺少问法或回答")
        out.extend(_msg(q, a, f"{source}:{name}") for q in qs)
    if not out:
        raise ValueError("没有解析出任何问答 (需要 '## 小节' + '问:' + '答:')")
    return out


# ---------------------------------------------------------------- book 模式

HEAD = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
DEF = re.compile(r"^(?:[-*]\s+)?\*\*定义\s*([0-9]+(?:\.[0-9]+)*)\s*(?:[（(]([^）)]{1,40})[）)])?\s*\*\*"
                 r"(?:\s*[（(]([^）)]{1,40})[）)])?")
DEF_BOLDNAME = re.compile(r"^(?:[-*]\s+)?\*\*定义\s*([0-9]+(?:\.[0-9]+)*)\s*[（(]([^）)]{1,40})[）)]")


def _sections(text: str) -> List[Tuple[List[str], List[str]]]:
    """[(标题路径, 正文段落列表)]; 围栏代码块整体跳过, 其中的 # 注释不当标题"""
    secs, path, paras, cur = [], [], [], []
    in_fence = False

    def flush_para():
        if cur:
            p = "\n".join(cur).strip()
            if p and p != "---":
                paras.append(p)
            cur.clear()

    def flush_sec():
        flush_para()
        if paras:
            secs.append((list(path), list(paras)))
        paras.clear()

    for ln in text.splitlines():
        if FENCE.match(ln):
            in_fence = not in_fence
            flush_para()
            continue
        if in_fence:
            continue
        m = HEAD.match(ln)
        if m:
            flush_sec()
            lvl = len(m.group(1))
            path[:] = path[:lvl - 1] + [""] * max(0, lvl - 1 - len(path)) + [m.group(2).strip()]
            continue
        if not ln.strip():
            flush_para()
        else:
            cur.append(ln.rstrip())
    flush_sec()
    return secs


def _split_long(p: str, max_chars: int) -> List[str]:
    if len(p) <= max_chars:
        return [p]
    sents = re.split(r"(?<=[。！？；\n])", p)
    out, buf = [], ""
    for s in sents:
        while len(s) > max_chars:  # 单句超长: 硬切
            if buf:
                out.append(buf); buf = ""
            out.append(s[:max_chars]); s = s[max_chars:]
        if len(buf) + len(s) > max_chars and buf:
            out.append(buf); buf = ""
        buf += s
    if buf.strip():
        out.append(buf)
    return [x.strip() for x in out if x.strip()]


def _chunks(paras: List[str], max_chars: int) -> List[str]:
    pieces = [x for p in paras for x in _split_long(p, max_chars)]
    out, buf = [], ""
    for x in pieces:
        if buf and len(buf) + 2 + len(x) > max_chars:
            out.append(buf); buf = ""
        buf = x if not buf else buf + "\n\n" + x
    if buf:
        out.append(buf)
    return out


def _vol_and_sec(path: List[str], title: str) -> Tuple[str, str]:
    names = [p for p in path if p]
    if len(path) >= 2 and path[1]:
        vol = path[1].replace("　", " ").split(" ")[0]  # "第一卷　宇宙数学" → "第一卷"
        vol_full = path[1].replace("　", "《", 1) + "》" if "　" in path[1] else path[1]
    else:
        vol, vol_full = "", ""
    sec = names[-1] if names else title
    # 节标题只是编号或 "引言/小结" 这类泛称时, 带上上一级标题
    if len(names) >= 2 and (len(sec) <= 6 or re.fullmatch(r"[0-9.\s]+", sec)):
        sec = f"{names[-2]} · {sec}"
    return vol_full or vol, sec


READ_Q = ["讲讲《{t}》{v}「{s}」。", "《{t}》{v}「{s}」讲了什么？", "介绍一下《{t}》{v}中的「{s}」。",
          "请讲解《{t}》{v}「{s}」这一节。"]
CONT_Q = ["继续讲《{t}》{v}「{s}」（第 {k} 部分）。", "接着讲《{t}》{v}「{s}」，第 {k} 部分。"]
DEF_Q = ["《{t}》{v}里，「{n}」是怎么定义的？", "在《{t}》{v}中，什么是「{n}」？", "《{t}》{v}的「{n}」的定义是什么？"]
DEFNUM_Q = ["《{t}》{v}的定义 {d} 是什么？", "请给出《{t}》{v}定义 {d} 的内容。"]


def parse_book(text: str, title: str, max_chars: int, seed: int):
    rng = random.Random(seed)
    reads, defs, seen_defs = [], [], set()
    for path, paras in _sections(text):
        vol, sec = _vol_and_sec(path, title)
        v = vol if vol else ""
        chunks = _chunks(paras, max_chars)
        for k, ch in enumerate(chunks, 1):
            tpl = rng.choice(READ_Q) if k == 1 else rng.choice(CONT_Q)
            reads.append(_msg(tpl.format(t=title, v=v, s=sec, k=k), ch, f"{title}:read"))
        for i, p in enumerate(paras):
            m = DEF.match(p) or DEF_BOLDNAME.match(p)
            if not m:
                continue
            # 章首的条目清单 ("- **定义 7.1**（微极限）\n- **定理 7.4**…") 不是定义正文
            if sum(1 for ln in p.splitlines() if re.match(r"^\s*[-*]\s+\*\*", ln)) >= 2:
                continue
            num = m.group(1)
            key = f"{title}:def:{v}:{num}"
            if key in seen_defs:
                continue
            seen_defs.add(key)
            name = None
            for g in m.groups()[1:]:
                if g and not re.match(r"^(经典|新定义|A|B|C|有一处|Fast|Fridy)", g) and "【" not in g:
                    name = g.strip(); break
            # 定义行之后的公式块 / 续句常在下一段: 不足 200 字时接上后续段落, 遇到下一个加粗条目为止
            ans, j = p, i + 1
            while len(ans) < 200 and j < len(paras) and not re.match(r"^(?:[-*]\s+)?\*\*", paras[j]):
                ans = ans + "\n\n" + paras[j]; j += 1
            ans = _split_long(ans, max_chars)[0]
            if name:
                q = rng.choice(DEF_Q).format(t=title, v=v, n=name)
            else:
                q = rng.choice(DEFNUM_Q).format(t=title, v=v, d=num)
            defs.append(_msg(q, ans, key))
    return reads, defs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--mode", choices=["qa", "book"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--defs-out", help="book 模式: 定义问答的输出文件")
    ap.add_argument("--title", help="book 模式: 书名 (问题里的《》)")
    ap.add_argument("--max-chars", type=int, default=380, help="book 模式: 每块最多字数 (上下文 512 词元)")
    ap.add_argument("--holdout-defs", type=float, default=0.0)
    ap.add_argument("--holdout-out")
    ap.add_argument("--seed", type=int, default=430)
    args = ap.parse_args()

    if args.mode == "qa":
        recs = []
        for f in args.inputs:
            recs += parse_qa(open(f, encoding="utf-8").read(), source=f.replace("\\", "/").split("/")[-1])
        json.dump(recs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(f"qa: {len(recs)} 条 → {args.out}")
        return

    if not args.title or not args.defs_out:
        sys.exit("book 模式需要 --title 和 --defs-out")
    text = "\n".join(open(f, encoding="utf-8").read() for f in args.inputs)
    reads, defs = parse_book(text, args.title, args.max_chars, args.seed)
    hold = []
    if args.holdout_defs > 0:
        if not args.holdout_out:
            sys.exit("--holdout-defs 需要 --holdout-out")
        idx = list(range(len(defs)))
        random.Random(args.seed).shuffle(idx)
        cut = set(idx[:int(len(defs) * args.holdout_defs)])
        hold = [d for i, d in enumerate(defs) if i in cut]
        defs = [d for i, d in enumerate(defs) if i not in cut]
        json.dump(hold, open(args.holdout_out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    json.dump(reads, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    json.dump(defs, open(args.defs_out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    n_chars = sum(len(r["messages"][1]["content"]) for r in reads)
    print(f"book: 讲读 {len(reads)} 条 ({n_chars} 字) → {args.out}; 定义 {len(defs)} 条 → {args.defs_out}"
          + (f"; 留出 {len(hold)} 条 → {args.holdout_out}" if hold else ""))


if __name__ == "__main__":
    main()
