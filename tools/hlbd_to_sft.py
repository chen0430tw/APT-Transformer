#!/usr/bin/env python3
"""把 HLBD 纯文本数据里的问答行转成 SFT 对话格式, 用作 SFT 阶段的回放数据。

SFT 只用对话数据训练时, 之前阶段学到的 HLBD 能力 (换方向 / 两跳串联 / 常识正反问答) 会被洗掉;
把这些问答按 SFT 的对话模板混进去, 让模型在对话里也保留这些能力。

输入: HLBD 纯文本 (每行一条, # 开头为注释), 只取 "问题: X -> 答案: Y" 形式的行, 其余行 (正/反/合陈述等) 跳过。
输出: JSON 列表, 每条 {"messages": [{"role": "user", "content": X}, {"role": "assistant", "content": Y}], "source": ...},
      pretrain_quickcook --sft-data 可直接读取 (支持 '*N' 上采样)。

传入留出集时, 会检查留出题没有出现在输出的用户问题里 (生成器本身已保证训练文本不含留出, 这里再核对一次)。

用法:
  python tools/hlbd_to_sft.py --out hlbd_sft_replay.json \
      data/HLBD_Commonsense_Reverse.txt data/HLBD_FreqShift.txt data/HLBD_Association.txt \
      --holdout data/HLBD_Commonsense_Reverse_holdout.json data/HLBD_FreqShift_holdout.json data/HLBD_Association_holdout.json
"""
import argparse
import json
import re
from pathlib import Path

QA_RE = re.compile(r"^问题: (.+?) -> 答案: (.+)$")


def holdout_inputs(path):
    data = json.load(open(path, encoding="utf-8"))["data"]
    groups = data.values() if isinstance(data, dict) else [data]
    return {str(x["input"]).strip() for g in groups for x in g}


def main():
    ap = argparse.ArgumentParser(description="HLBD 问答行 -> SFT 对话格式 (回放数据)")
    ap.add_argument("inputs", nargs="+", help="HLBD 纯文本文件")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", nargs="*", default=[], help="留出集 JSON, 用于核对不泄漏")
    args = ap.parse_args()

    held = set()
    for h in args.holdout:
        held |= holdout_inputs(h)

    out, seen = [], set()
    for p in args.inputs:
        n = 0
        for line in open(p, encoding="utf-8"):
            m = QA_RE.match(line.rstrip("\n"))
            if not m:
                continue
            q, a = m.group(1).strip(), m.group(2).strip()
            if (q, a) in seen:
                continue
            seen.add((q, a))
            out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                        "source": Path(p).stem})
            n += 1
        print(f"{p}: {n} 条问答")

    leaks = [r["messages"][0]["content"] for r in out if r["messages"][0]["content"] in held]
    if leaks:
        raise SystemExit(f"留出题出现在回放数据里 ({len(leaks)} 条), 例: {leaks[:3]}")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"共 {len(out)} 条 -> {args.out}" + (f" (已核对 {len(held)} 道留出题不在其中)" if held else ""))


if __name__ == "__main__":
    main()
