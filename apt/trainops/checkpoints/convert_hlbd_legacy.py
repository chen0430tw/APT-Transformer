#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
旧版 (2025-12) HLBD encoder-decoder APT checkpoint → 当前 APT 架构 的权重转换 (权重映射 + 自映射校准)

旧 checkpoint 由 tests/test_hlbd_quick_learning.py 保存 (键: model_state_dict / tokenizer_char_to_id / config ...),
模型代码是当时的 apt_model/modeling/apt_model.py。当前架构的注意力、FFN、归一化都改过, 直接 load_state_dict
只有约 1/3 的键对得上, 其余被随机初始化, chat 输出为空或乱码。

转换分两步:

1. 直接映射 (逐参数, 数学上等价的部分)
     token_embedding / output_projection (共享)        → 原样
     self_attn|multihead_attn.{q,k,v}_proj              → qkv_proj (按 q,k,v 顺序拼接;
                                                          交叉注意力里新代码按 [:C]/[C:2C]/[2C:] 切片, 同样等价)
     out_proj / tau / norm1..3 / encoder_norm / decoder_norm → 原样
     linear1 / linear2                                  → ffn.dense_ffn.0 / ffn.dense_ffn.3
   新模型配置成与旧版相同的结构: LayerNorm (非 RMSNorm)、GELU dense FFN (非 SwiGLU)、普通残差 (无左旋)、
   post-LN、embedding 不乘 √d (scale_embedding=False)、encoder-decoder (decoder_only=False)。
   新版的低秩自生成分支 auto_v 置零, 该分支输出恒为 0, 不扰动映射结果。

2. 自映射校准 (蒸馏)
   旧注意力在 softmax 前对分数做了 头平均 → 1x1 卷积 (sr_conv1/sr_layernorm/sr_conv2) → 泰勒展开 → 模糊熵
   → 能量平衡 → 动态标准差 → 自适应温度 → 各头只保留 0.2 倍偏差 的变换; 新架构没有对应参数, 无法逐参数换算。
   做法: 用 git 里旧版本的模型代码 (--legacy-rev) 加载原 checkpoint 作教师, 映射后的新架构模型作学生,
   让学生在 apt chat 实际使用的推理形态上复现教师的下一个 token 分布:
       编码器输入 = [BOS] + 字符 + [EOS], 解码器从 [BOS] 开始逐步续写。
   注意旧注意力的统计量 (分数均值/范数/分位数) 覆盖整个 T×T 矩阵, 所以旧解码器在位置 t 的输出会随序列总长变化,
   "整段 teacher forcing 一次前向" 得到的 logits 与逐步生成时不同。教师目标因此逐前缀计算:
   位置 t 的目标 = 教师只看前缀 [0..t] 时最后一个位置的分布 (正是生成时用到的那个)。
   不同长度的样本不做 padding 拼 batch (旧代码里 padding 掩码会被 clamp 到 -15 后参与变换, 不是精确屏蔽),
   只把等长样本放在同一 batch, 教师输出与单条推理完全一致。

   校准数据:
     a. HLBD 数据集 6 种映射 (emoji/短语/英文/拼音/日文/韩文 → 中文) 的源文本, 解码器前缀取标准答案中文;
     b. 同一批源文本 + 中文文本 + 词表随机字符串, 解码器前缀取教师自己的贪心续写和采样续写
        (采样参数与 apt chat 默认一致: temperature 0.7, top_p 0.9, top_k 50)。
   损失: KL(教师‖学生), 用教师的完整分布 (不截断 top-k)。

验证: 在留出的 prompt 上比较教师/学生逐步分布的 top-1 一致率、KL, 以及贪心续写是否逐字相同。

用法:
    python -m apt.trainops.checkpoints.convert_hlbd_legacy --input D:/超天酱core.pt --output D:/超天酱core.apt2.pt
"""

import argparse
import importlib.util
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

logger = logging.getLogger("convert_hlbd_legacy")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PAD, UNK, BOS, EOS = 0, 1, 2, 3
# 旧 HLBD 训练脚本 create_small_hlbd_config 之外的字段取当时 APTModelConfiguration 的默认值
LEGACY_DEFAULTS = dict(activation="gelu", epsilon=1e-6, alpha=0.1, init_tau=1.0, sr_ratio=4, batch_first=True)
# 转换后的新架构配置: 结构与旧版一致
CONVERTED_FLAGS = dict(
    use_rmsnorm=False, use_swiglu=False, use_left_spin=False, use_moe=False,
    decoder_only=False, use_cross_attn=True, scale_embedding=False,
    pad_token_id=PAD, unk_token_id=UNK, bos_token_id=BOS, eos_token_id=EOS,
)


# ----------------------------------------------------------------------------
# 教师: git 中旧版本的模型代码
# ----------------------------------------------------------------------------

def extract_legacy_source(rev: str, legacy_file: str = None,
                          rel_path: str = "apt_model/modeling/apt_model.py") -> str:
    """返回旧版模型源码文件路径: 给了 legacy_file 直接用 (浅克隆仓库取不到旧 rev 时), 否则从 git 取出。"""
    if legacy_file:
        return os.path.abspath(legacy_file)
    src = subprocess.run(["git", "-C", REPO_ROOT, "show", f"{rev}:{rel_path}"],
                         capture_output=True, check=True).stdout
    path = os.path.join(tempfile.mkdtemp(prefix="apt_legacy_"), "apt_legacy_model.py")
    with open(path, "wb") as f:
        f.write(src)
    return path


def load_legacy_module(path: str):
    """把旧版模型源码作为独立模块导入 (旧文件只依赖 torch/标准库)。"""
    spec = importlib.util.spec_from_file_location("apt_legacy_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 旧代码每次注意力前向都把调试统计追加写入 ./autopoietic_debug.log, 转换时关掉 (不影响计算)
    mod.AutopoieticAttention.log_debug = lambda self, message: None
    return mod


def build_teacher(mod, ckpt, device):
    c = ckpt["config"]
    cfg = mod.APTModelConfiguration(
        vocab_size=c["vocab_size"], d_model=c["d_model"], max_seq_len=c["max_seq_len"],
        num_encoder_layers=c["num_encoder_layers"], num_decoder_layers=c["num_decoder_layers"],
        num_heads=c["num_heads"], d_ff=c["d_ff"], dropout=c["dropout"],
        use_autopoietic=c.get("use_autopoietic", True), use_dbc_dac=c.get("use_dbc_dac", False),
    )
    model = mod.APTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval()


# ----------------------------------------------------------------------------
# 学生: 当前架构 + 直接映射
# ----------------------------------------------------------------------------

def converted_config_dict(ckpt):
    c = dict(ckpt["config"])
    for k, v in LEGACY_DEFAULTS.items():
        c.setdefault(k, v)
    c.update(CONVERTED_FLAGS)
    return c


def build_student(config_dict, device, dropout=None):
    from apt.model.architectures.apt_model import APTModel, APTModelConfiguration
    cfg = dict(config_dict)
    if dropout is not None:
        cfg["dropout"] = dropout
    return APTModel(APTModelConfiguration(**cfg)).to(device)


def map_legacy_state_dict(old_sd, new_sd):
    """旧键 → 新键。返回 (新 state_dict, 未使用的旧键列表)。"""
    out = {}
    used = set()
    for k in new_sd:
        if k in old_sd and old_sd[k].shape == new_sd[k].shape:
            out[k] = old_sd[k].clone()
            used.add(k)
    for k in list(new_sd):
        for attn in (".self_attn.", ".multihead_attn."):
            if attn not in k:
                continue
            base = k.split(attn)[0] + attn
            if k.endswith("qkv_proj.weight") or k.endswith("qkv_proj.bias"):
                suf = k.rsplit(".", 1)[1]
                parts = [base + f"{p}_proj.{suf}" for p in ("q", "k", "v")]
                out[k] = torch.cat([old_sd[p] for p in parts], dim=0)
                used.update(parts)
            elif k.endswith("auto_v.weight"):
                out[k] = torch.zeros_like(new_sd[k])
        if ".ffn.dense_ffn.0." in k:
            src = k.replace(".ffn.dense_ffn.0.", ".linear1.")
            out[k] = old_sd[src].clone(); used.add(src)
        elif ".ffn.dense_ffn.3." in k:
            src = k.replace(".ffn.dense_ffn.3.", ".linear2.")
            out[k] = old_sd[src].clone(); used.add(src)
    for k in new_sd:
        if k not in out:
            out[k] = new_sd[k].clone()   # auto_u / auto_gate: 随机初始化, auto_v=0 使其输出不起作用
    for k in out:
        if out[k].shape != new_sd[k].shape:
            raise ValueError(f"映射后形状不符: {k} {tuple(out[k].shape)} vs {tuple(new_sd[k].shape)}")
    return out, [k for k in old_sd if k not in used]


# ----------------------------------------------------------------------------
# 前向 (两种实现接口一致: encode / decode / output_projection)
# ----------------------------------------------------------------------------

def last_logits(model, src, dec):
    """单步推理: src [B,S] (无 padding), dec [B,T] → 最后一个位置的 logits [B,V]。"""
    memory = model.encode(src_tokens=src, src_key_padding_mask=(src == PAD))
    out = model.decode(tgt_tokens=dec, memory=memory, memory_key_padding_mask=(src == PAD))
    return model.output_projection(out)[:, -1, :].float()


# ----------------------------------------------------------------------------
# 校准数据
# ----------------------------------------------------------------------------

def load_hlbd_texts(path):
    with open(path, encoding="utf-8") as f:
        content = f.read()
    i = content.find("samples = [")
    if i < 0:
        raise ValueError(f"{path} 中找不到 samples 数据")
    j = content.find("[", i)
    depth, end = 0, j
    for n, ch in enumerate(content[j:]):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end = j + n + 1
                break
    samples = json.loads(content[j:end])
    fields = (("level_1", "emoji"), ("level_2", "短语"), ("level_5", "英文"),
              ("level_4", "拼音"), ("level_7", "日文"), ("level_8", "韩文"))
    pairs, chinese = [], []
    for s in samples:
        zh = s.get("level_6", {}).get("中文", "")
        if not isinstance(zh, str) or not zh:
            continue
        chinese.append(zh)
        for lv, key in fields:
            src = s.get(lv, {}).get(key, "")
            if isinstance(src, str) and src:   # 个别样本的字段是 dict (结构化短语), 只取纯文本
                pairs.append((src, zh))
    return pairs, chinese


def encode_chars(text, char_to_id, max_chars):
    return [char_to_id.get(ch, UNK) for ch in text][:max_chars]


def _bucket(items, key):
    d = defaultdict(list)
    for it in items:
        d[key(it)].append(it)
    return d


@torch.no_grad()
def teacher_rollouts(teacher, prompts, steps, device, mode, batch_size, rng):
    """教师逐步续写, 记录每一步最后位置的 logits。
    prompts: list[list[int]] 编码器输入 (含 BOS/EOS)
    mode: 'greedy' | 'sample' | ('gold', targets) ; 返回 list of (src, dec_ids[T], targets[T,V])"""
    records = []
    idx = list(range(len(prompts)))
    gold = None
    if isinstance(mode, tuple):
        mode, gold = mode
    groups = _bucket(idx, key=lambda i: (len(prompts[i]), len(gold[i]) if gold is not None else 0))
    for (_, _), members in sorted(groups.items()):
        for b in range(0, len(members), batch_size):
            ids = members[b:b + batch_size]
            src = torch.tensor([prompts[i] for i in ids], device=device)
            n_steps = len(gold[ids[0]]) + 1 if gold is not None else steps
            dec = torch.full((len(ids), 1), BOS, device=device, dtype=torch.long)
            step_logits = []
            for t in range(n_steps):
                lg = last_logits(teacher, src, dec)
                step_logits.append(lg.cpu())
                if t == n_steps - 1:
                    break
                if gold is not None:
                    nxt = torch.tensor([[gold[i][t]] for i in ids], device=device)
                else:
                    x = lg.clone()
                    x[:, PAD] = -float("inf"); x[:, UNK] = -float("inf")
                    if mode == "greedy":
                        nxt = x.argmax(-1, keepdim=True)
                    else:
                        x = x / 0.7
                        v, _ = torch.topk(x, 50)
                        x[x < v[:, [-1]]] = -float("inf")
                        sp, si = torch.sort(x, descending=True)
                        cp = torch.cumsum(F.softmax(sp, -1), -1)
                        rm = cp > 0.9
                        rm[:, 1:] = rm[:, :-1].clone(); rm[:, 0] = False
                        sp[rm] = -float("inf")
                        x = torch.full_like(x, -float("inf")).scatter(1, si, sp)
                        nxt = torch.multinomial(F.softmax(x, -1), 1, generator=rng)
                dec = torch.cat([dec, nxt], dim=1)
            T = torch.stack(step_logits, dim=1)   # [B, steps, V]
            for r, i in enumerate(ids):
                records.append((prompts[i], dec[r].cpu(), T[r]))
    return records


def compress_targets(records):
    """logits → 完整 log 概率 (fp16)。
    不截断成 top-k: 这类小模型的输出分布很平, top-k 之外还有可观的概率质量, 截断后重新归一化会让目标比教师更尖锐,
    学生被训练得过度自信 (实测 top-64 截断时留出集 KL 从 0.015 恶化到 2.2)。"""
    return [(torch.tensor(src), dec, F.log_softmax(logits, dim=-1).half()) for src, dec, logits in records]


# ----------------------------------------------------------------------------
# 学生训练 / 评估
# ----------------------------------------------------------------------------

def make_batches(data, batch_size, shuffle, rng=None):
    groups = _bucket(range(len(data)), key=lambda i: (len(data[i][0]), len(data[i][1])))
    batches = []
    for _, members in groups.items():
        members = list(members)
        if shuffle:
            rng.shuffle(members)
        for b in range(0, len(members), batch_size):
            batches.append(members[b:b + batch_size])
    if shuffle:
        rng.shuffle(batches)
    return batches


def student_logits(student, src, dec):
    memory = student.encode(src_tokens=src, src_key_padding_mask=(src == PAD))
    out = student.decode(tgt_tokens=dec, memory=memory, memory_key_padding_mask=(src == PAD))
    return student.output_projection(out).float()


def batch_loss(student, data, ids, device):
    src = torch.stack([data[i][0] for i in ids]).to(device)
    dec = torch.stack([data[i][1] for i in ids]).to(device)
    lt = torch.stack([data[i][2] for i in ids]).to(device).float()       # 教师 log p  [B,T,V]
    logp = F.log_softmax(student_logits(student, src, dec), dim=-1)      # 学生 log q  [B,T,V]
    loss = (lt.exp() * (lt - logp)).sum(-1).mean()                       # KL(p‖q), 逐位置平均
    top1 = (logp.argmax(-1) == lt.argmax(-1)).float().mean()
    return loss, top1


@torch.no_grad()
def eval_raw(student, teacher, prompts, device, steps):
    """逐 prompt 的原始统计: (prompt, 教师续写, 学生续写, top-1 一致步数, 步数, KL 之和)。
    学生贪心续写的每一步, 比较教师在同一前缀上的分布。"""
    student.eval()
    rows = []
    for p in prompts:
        src = torch.tensor([p], device=device)
        outs = []
        agree = kl = n = 0
        for who in ("teacher", "student"):
            dec = torch.full((1, 1), BOS, device=device, dtype=torch.long)
            for _ in range(steps):
                lt = last_logits(teacher, src, dec)
                ls = last_logits(student, src, dec)
                drive = lt if who == "teacher" else ls
                if who == "student":
                    pt, lps = F.softmax(lt, -1), F.log_softmax(ls, -1)
                    kl += (pt * (torch.log(pt + 1e-12) - lps)).sum().item()
                    x_t, x_s = lt.clone(), ls.clone()
                    for x in (x_t, x_s):
                        x[:, PAD] = -float("inf"); x[:, UNK] = -float("inf")
                    agree += int(x_t.argmax() == x_s.argmax()); n += 1
                x = drive.clone(); x[:, PAD] = -float("inf"); x[:, UNK] = -float("inf")
                nxt = x.argmax(-1, keepdim=True)
                dec = torch.cat([dec, nxt], 1)
                if nxt.item() == EOS:
                    break
            outs.append(dec[0, 1:].tolist())
        rows.append((p, outs[0], outs[1], agree, n, kl))
    return rows


def summarize_eval(rows):
    agree = sum(r[3] for r in rows); n = sum(r[4] for r in rows); kl = sum(r[5] for r in rows)
    same_seq = prefix = 0.0
    for _, a, b, *_ in rows:
        same_seq += int(a == b)
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        prefix += k / max(len(a), 1)   # 学生续写与教师逐字相同的前缀占教师续写长度的比例
    m = max(len(rows), 1)
    return (dict(top1=agree / max(n, 1), kl=kl / max(n, 1), same_seq=same_seq / m, prefix=prefix / m),
            [(p, a, b) for p, a, b, *_ in rows])


# ----------------------------------------------------------------------------
# 多进程: 旧版教师逐样本 Python 循环 + .item() 同步, 单进程卡在 CPU 单核 (GPU 利用率 <40%)。
# 把 prompt 分片给 N 个进程, 各自加载教师, 结果写到临时目录再合并。
# 工作进程默认在 CPU 上单线程运行: 教师很小 (d256, T<64), B200 上单线程 CPU 前向约 13 ms;
# 多个进程共用一张 GPU 时 (无 MPS) 只能分时执行, 实测 64 进程下单次前向退化到约 500 ms。
# ----------------------------------------------------------------------------

def _worker_main(rank, job, out_dir):
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)
    device = torch.device(job["device"])
    ckpt = torch.load(job["input"], map_location="cpu", weights_only=False)
    teacher = build_teacher(load_legacy_module(job["legacy_path"]), ckpt, device)
    shard = job["shards"][rank]
    if job["kind"] == "rollout":
        gen = torch.Generator(device=device).manual_seed(job["seed"] * 1000 + rank)
        recs = []
        for mode, prompts, gold in shard:
            if prompts:
                recs += teacher_rollouts(teacher, prompts, job["steps"], device,
                                         ("gold", gold) if mode == "gold" else mode, job["batch_size"], gen)
        result = compress_targets(recs)
    else:
        student = build_student(job["cfg"], device, dropout=0.0)
        student.load_state_dict(torch.load(job["student_path"], map_location="cpu"))
        result = eval_raw(student, teacher, shard, device, job["steps"])
    torch.save(result, os.path.join(out_dir, f"{rank}.pt"))


def run_workers(job, n):
    out_dir = tempfile.mkdtemp(prefix="apt_legacy_work_")
    torch.multiprocessing.spawn(_worker_main, args=(job, out_dir), nprocs=n, join=True)
    return [torch.load(os.path.join(out_dir, f"{r}.pt"), weights_only=False) for r in range(n)]


def evaluate(student, teacher, prompts, device, steps, par=None):
    """par=None: 本进程串行; 否则 par 为 (公共 job 字段, 进程数), 分片并行。"""
    if par is None:
        return summarize_eval(eval_raw(student, teacher, prompts, device, steps))
    base, n = par
    n = min(n, len(prompts))
    path = os.path.join(tempfile.mkdtemp(prefix="apt_legacy_student_"), "student.pt")
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, path)
    job = dict(base, kind="eval", steps=steps, student_path=path, shards=[prompts[r::n] for r in range(n)])
    return summarize_eval([row for part in run_workers(job, n) for row in part])


def main():
    ap = argparse.ArgumentParser(description="旧版 HLBD APT checkpoint → 当前架构 (权重映射 + 自映射校准)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--legacy-rev", default="ae8c5e3", help="训练该 checkpoint 时的代码版本 (git rev)")
    ap.add_argument("--legacy-file", default=None,
                    help="直接指定旧版 apt_model.py 源码文件 (浅克隆仓库取不到 --legacy-rev 时用)")
    ap.add_argument("--workers", type=int, default=1,
                    help="教师前向的并行进程数 (旧版教师是 CPU 单核瓶颈; 多核机器上设为 CPU 核数量级)")
    ap.add_argument("--worker-device", default="cpu", help="并行工作进程上教师/学生的设备 (默认 cpu, 见 _worker_main 注释)")
    ap.add_argument("--hlbd-data", default=os.path.join(REPO_ROOT, "apt_model", "分层语言启蒙数据集.txt"))
    ap.add_argument("--steps-gen", type=int, default=24, help="教师续写步数")
    ap.add_argument("--n-random", type=int, default=400, help="词表随机字符串 prompt 数")
    ap.add_argument("--n-eval", type=int, default=60, help="留出评估 prompt 数")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map-only", action="store_true", help="只做直接映射, 跳过校准 (仅用于对比)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("apt", "apt_model", "apt.model"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    trng = torch.Generator(device=device).manual_seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.input, map_location="cpu", weights_only=False)
    if "tokenizer_char_to_id" not in ckpt or "config" not in ckpt:
        raise ValueError("不是 HLBD 单文件 checkpoint (缺 tokenizer_char_to_id / config)")
    old_sd = ckpt["model_state_dict"]
    if not any(k.endswith("self_attn.q_proj.weight") for k in old_sd):
        raise ValueError("checkpoint 已经是当前架构的键布局 (无 q_proj), 不需要转换")
    char_to_id = ckpt["tokenizer_char_to_id"]
    max_len = ckpt["config"]["max_seq_len"]

    # ---- 1. 直接映射 ----
    cfg_dict = converted_config_dict(ckpt)
    student = build_student(cfg_dict, device, dropout=0.0)
    new_sd, unused = map_legacy_state_dict(old_sd, student.state_dict())
    student.load_state_dict(new_sd, strict=True)
    logger.info(f"直接映射: 新模型 {len(new_sd)} 个张量全部赋值; 旧 checkpoint 中无对应的键 {len(unused)} 个: "
                f"{sorted({k.split('.')[-2] for k in unused})}")

    legacy_path = extract_legacy_source(args.legacy_rev, args.legacy_file)
    teacher = build_teacher(load_legacy_module(legacy_path), ckpt, device)
    par = None
    if args.workers > 1:
        par = (dict(device=args.worker_device, input=os.path.abspath(args.input), legacy_path=legacy_path,
                    cfg=cfg_dict, seed=args.seed, batch_size=args.batch_size), args.workers)

    # ---- 校准 / 评估 prompt ----
    pairs, chinese = load_hlbd_texts(args.hlbd_data)
    max_chars = max_len - 2 - args.steps_gen
    texts = sorted({s for s, _ in pairs} | set(chinese))
    vocab_chars = [ch for ch, i in char_to_id.items() if i > EOS and not (ch.startswith("[") and ch.endswith("]"))]
    for _ in range(args.n_random):
        texts.append("".join(rng.choice(vocab_chars) for _ in range(rng.randint(1, 12))))
    rng.shuffle(texts)
    eval_texts, train_texts = texts[:args.n_eval], texts[args.n_eval:]
    eval_set = set(eval_texts)
    to_prompt = lambda t: [BOS] + encode_chars(t, char_to_id, max_chars) + [EOS]

    t0 = time.time()
    before, _ = evaluate(student, teacher, [to_prompt(t) for t in eval_texts], device, args.steps_gen, par)
    logger.info(f"直接映射后 (未校准) 与旧代码对比: top-1 一致 {before['top1']:.1%}  KL {before['kl']:.3f}  "
                f"贪心续写完全相同 {before['same_seq']:.1%}  相同前缀 {before['prefix']:.1%}   ({time.time() - t0:.0f}s)")
    if args.map_only:
        after = before
    else:
        # ---- 2. 教师目标 ----
        t0 = time.time()
        train_prompts = [to_prompt(t) for t in train_texts]
        gold_pairs = [(s, z) for s, z in pairs if s not in eval_set]
        gp = [to_prompt(s) for s, _ in gold_pairs]
        gt = [encode_chars(z, char_to_id, max_chars) + [EOS] for _, z in gold_pairs]
        if par is None:
            recs = teacher_rollouts(teacher, train_prompts, args.steps_gen, device, "greedy", args.batch_size, trng)
            recs += teacher_rollouts(teacher, train_prompts, args.steps_gen, device, "sample", args.batch_size, trng)
            recs += teacher_rollouts(teacher, gp, 0, device, ("gold", gt), args.batch_size, trng)
            data = compress_targets(recs)
        else:
            base, n = par
            shards = [[("greedy", train_prompts[r::n], None), ("sample", train_prompts[r::n], None),
                       ("gold", gp[r::n], gt[r::n])] for r in range(n)]
            job = dict(base, kind="rollout", steps=args.steps_gen, shards=shards)
            data = [rec for part in run_workers(job, n) for rec in part]
        logger.info(f"教师目标: {len(data)} 条序列, {sum(len(d[1]) for d in data)} 个位置  ({time.time() - t0:.0f}s)")

        # ---- 3. 自映射校准 ----
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)
        n_batches = len(make_batches(data, args.batch_size, False))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * n_batches,
                                                    pct_start=0.1)
        for ep in range(args.epochs):
            student.train()
            tl = ta = nb = 0
            for ids in make_batches(data, args.batch_size, True, rng):
                loss, top1 = batch_loss(student, data, ids, device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step(); sched.step()
                tl += loss.item(); ta += top1.item(); nb += 1
            msg = f"校准 epoch {ep + 1}/{args.epochs}: KL {tl / nb:.4f}  训练集 top-1 一致 {ta / nb:.1%}"
            if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
                m, _ = evaluate(student, teacher, [to_prompt(t) for t in eval_texts], device, args.steps_gen, par)
                msg += f"  | 留出: top-1 {m['top1']:.1%} KL {m['kl']:.3f} 续写相同 {m['same_seq']:.1%} 相同前缀 {m['prefix']:.1%}"
            logger.info(msg)
        after, examples = evaluate(student, teacher, [to_prompt(t) for t in eval_texts], device, args.steps_gen, par)
        id_to_char = ckpt["tokenizer_id_to_char"]
        dec = lambda ids: "".join(id_to_char.get(i, "?") for i in ids if i > EOS)
        logger.info("留出 prompt 示例 (旧代码 ▸ 转换后):")
        for p, a, b in examples[:12]:
            logger.info(f"   {dec(p)!r:24s} ▸ {dec(a)!r}  |  {dec(b)!r}")

    # ---- 保存 ----
    sd = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    out = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    out["model_state_dict"] = sd
    out["config"] = cfg_dict
    out["conversion_info"] = {
        "source": os.path.abspath(args.input), "legacy_rev": args.legacy_rev, "legacy_file": args.legacy_file,
        "method": "direct-map" if args.map_only else "direct-map + self-mapping distillation",
        "eval_before": before, "eval_after": after,
    }
    torch.save(out, args.output)
    logger.info(f"已保存: {args.output}   留出评估: top-1 一致 {after['top1']:.1%}  KL {after['kl']:.3f}  "
                f"贪心续写完全相同 {after['same_seq']:.1%}  相同前缀 {after['prefix']:.1%}")


if __name__ == "__main__":
    main()
