"""取 HuggingFaceTB/smol-smoltalk 的英文对话, 写成 quickcook --sft-data 可读的 JSONL (messages 格式)。
只保留 user/assistant 轮次, 总字符 <= 2000 (模型上下文 512 token), 取前 N 条。
用法: python tools/prep_smoltalk_en_sft.py <输出.jsonl> <条数>
"""
import json, sys, collections
from datasets import load_dataset
out, n_max = sys.argv[1], int(sys.argv[2])
ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
kept, seen, src = 0, 0, collections.Counter()
with open(out, "w", encoding="utf-8") as f:
    for ex in ds:
        seen += 1
        msgs = [{"role": m["role"], "content": m["content"]} for m in ex["messages"] if m["role"] in ("user", "assistant")]
        if not any(m["role"] == "assistant" for m in msgs):
            continue
        if sum(len(m["content"]) for m in msgs) > 2000:
            continue
        f.write(json.dumps({"messages": msgs, "source": ex.get("source", "smol-smoltalk")}, ensure_ascii=False) + "\n")
        kept += 1; src[ex.get("source", "?")] += 1
        if kept >= n_max:
            break
print(f"扫描 {seen} 条, 保留 {kept} 条 -> {out}")
print("来源分布:", dict(src.most_common(12)))
