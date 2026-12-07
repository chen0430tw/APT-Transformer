#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quickcook 训练结果的 3D loss 地形图（Li et al. 2018, "Visualizing the Loss Landscape of Neural Nets"）

输入：quickcook 的输出目录（tokenizer.json、tokenizer_corpus.txt.gz）+ 一组按步数命名的 checkpoint
     （quickcook 只保留最新一个 checkpoint，训练时需另行把每个 checkpoint 硬链接/复制出来）。

计算两张曲面，都以最终参数 θ* 为中心，L(α, β) = loss(θ* + α·d1 + β·d2)，在固定探针 batch 上逐点前向：

  1. random     —— d1、d2 为 filter-normalized 随机方向（论文第 4 节的经典图），坐标单位 = 1 倍权重范数
  2. trajectory —— d1、d2 为训练轨迹 {θ_i − θ*} 的前两个主成分（论文第 7 节），
                   并把每个 checkpoint 投影到该平面、在探针 batch 上真实求出它的 loss，画出下降路径

loss 的计算直接调用 QuickCookTrainer._forward（与训练完全相同的前向与损失），
混合精度与训练一致（bf16 autocast）。

输出：<out>.json（网格与轨迹数据），可用 --render 生成 PNG 与可交互的 HTML（plotly，CDN 加载）。

用法（在 GPU 机器上）：
  python tools/visualization/quickcook_landscape.py \
      --run-dir /workspace/qc_apt --ckpt-dir /workspace/qc_apt_traj --out /workspace/landscape/apt
本地渲染：
  python tools/visualization/quickcook_landscape.py --render landscape/apt.json
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import random
import re
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # 仓库根目录


# ============================================================================
# 计算（需要 torch）
# ============================================================================

def _step_of(path: str) -> int:
    m = re.search(r"checkpoint_step_(\d+)\.pt", os.path.basename(path))
    return int(m.group(1)) if m else -1


def _load_state(path: str):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    # quickcook 用 torch.compile 时保存的是包装后模型的键（_orig_mod. 前缀）
    sd = ck.get("model_state_dict")
    if isinstance(sd, dict):
        ck["model_state_dict"] = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    return ck


def filter_normalized_direction(params, generator):
    """Li et al. 2018 filter normalization：随机方向按 dim 0（filter / 输出通道）缩放到与该 filter 权重同范数；
    一维参数（bias、norm 权重）方向置零。generator(device) 返回该设备上的随机数生成器。"""
    import torch
    dirs = []
    for p in params:
        if p.dim() <= 1:
            dirs.append(torch.zeros_like(p, dtype=torch.float32))
            continue
        d = torch.randn(p.shape, generator=generator(p.device), dtype=torch.float32, device=p.device)
        scale = p.detach().float().flatten(1).norm(dim=1) / d.flatten(1).norm(dim=1).clamp_min(1e-12)
        dirs.append(d * scale.view(-1, *([1] * (p.dim() - 1))))
    return dirs


def _probe_lines(run_dir: str, hlbd_path: Optional[str], sample_size: int):
    """探针文本：优先用 run_dir 里的语料样本；分词器复用缓存时该文件不存在，
    则用 quickcook 自己的 collect_tokenizer_corpus 现采（同样的 C4/中文/FineWeb + HLBD 混合）。"""
    for name in ("tokenizer_corpus.txt.gz", "tokenizer_corpus.txt"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            opener = gzip.open if p.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8") as f:
                return [ln.strip() for ln in f if ln.strip()]
    from apt.trainops.scripts.pretrain_quickcook import collect_tokenizer_corpus
    print(f"[landscape] {run_dir} 无语料样本，用 collect_tokenizer_corpus 现采 {sample_size} 条")
    lines = [t.strip() for t in collect_tokenizer_corpus(hlbd_path=hlbd_path, sample_size=sample_size) if t.strip()]
    random.Random(0).shuffle(lines)   # HLBD 全量排在前面，打乱以混合各来源
    return lines


def _probe_batch(run_dir: str, seq_len: int, n_seq: int, device, hlbd_path: Optional[str] = None,
                 sample_size: int = 1500):
    """从训练语料样本切出 n_seq 条长度 seq_len 的序列，格式同 quickcook。"""
    import torch
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer
    tok = AdaptiveBPETokenizer.load(os.path.join(run_dir, "tokenizer.json"))
    ids: List[int] = []
    for line in _probe_lines(run_dir, hlbd_path, sample_size):
        ids.extend(tok.encode(line))
        if len(ids) >= seq_len * n_seq * 2:
            break
    chunks = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)][:n_seq]
    if len(chunks) < n_seq:
        raise RuntimeError(f"语料不足：只切出 {len(chunks)} 条序列")
    t = torch.tensor(chunks, dtype=torch.long, device=device)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def compute(args) -> Dict:
    import torch
    from apt.trainops.scripts.pretrain_quickcook import QuickCookTrainer, create_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "checkpoint_step_*.pt")), key=_step_of)
    if len(paths) < 3:
        raise RuntimeError(f"{args.ckpt_dir} 里只有 {len(paths)} 个 checkpoint，轨迹 PCA 至少需要 3 个")
    steps = [_step_of(p) for p in paths]
    print(f"[landscape] {len(paths)} 个 checkpoint：step {steps[0]} … {steps[-1]}")

    final = _load_state(paths[-1])
    mc = final["model_config"]
    model = create_model(mc["arch"], mc["vocab_size"], mc["d_model"], mc["num_heads"],
                         mc["num_layers"], mc["max_seq_len"]).to(device)
    if mc.get("covariance_structure"):   # 协变改过结构的检查点: 先改造再加载
        from apt.model.layers.covariance import apply_structure
        apply_structure(model, mc["covariance_structure"])
    model.load_state_dict(final["model_state_dict"])
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"[landscape] arch={mc['arch']} d_model={mc['d_model']} layers={mc['num_layers']} "
          f"参数 {n_params / 1e6:.1f}M")

    inp, lab = _probe_batch(args.run_dir, mc["max_seq_len"], args.probe_seqs, device,
                            hlbd_path=args.hlbd_path, sample_size=args.corpus_samples)
    trainer_ns = SimpleNamespace(model=model, model_config=mc,
                                 _ARCH_TEXT_IDS=QuickCookTrainer._ARCH_TEXT_IDS,
                                 _ARCH_INPUT_IDS=QuickCookTrainer._ARCH_INPUT_IDS)
    amp = device.type == "cuda" and not args.fp32

    @torch.no_grad()
    def loss_now() -> float:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = QuickCookTrainer._forward(trainer_ns, inp, lab)
        v = float(out["loss"].float().item())
        return v if math.isfinite(v) else float("nan")

    center = [p.detach().clone() for p in params]

    @torch.no_grad()
    def set_point(a: float, b: float, d1, d2):
        for p, c, x, y in zip(params, center, d1, d2):
            p.copy_(c + a * x.to(p.dtype) + b * y.to(p.dtype))

    def grid(d1, d2, a_rng, b_rng, res, label):
        A = [a_rng[0] + (a_rng[1] - a_rng[0]) * i / (res - 1) for i in range(res)]
        B = [b_rng[0] + (b_rng[1] - b_rng[0]) * j / (res - 1) for j in range(res)]
        Z = []
        t0 = time.time()
        for j, b in enumerate(B):
            row = []
            for a in A:
                set_point(a, b, d1, d2)
                row.append(loss_now())
            Z.append(row)
            if j == 0:
                eta = (time.time() - t0) * res
                print(f"[landscape] {label}: {res}×{res} 网格，预计 {eta:.0f}s")
        set_point(0.0, 0.0, d1, d2)
        return A, B, Z

    def dot(a, b):
        return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))

    result = {"arch": mc["arch"], "model_config": mc, "n_params": n_params, "steps": steps,
              "probe": {"seqs": args.probe_seqs, "seq_len": mc["max_seq_len"] - 1,
                        "source": "tokenizer_corpus.txt.gz", "bf16_autocast": amp},
              "final_loss": loss_now()}
    print(f"[landscape] θ* 在探针 batch 上的 loss = {result['final_loss']:.4f}")

    # ── 1. filter-normalized 随机方向 ──
    gens: Dict[str, torch.Generator] = {}

    def gen(dev):
        k = str(dev)
        if k not in gens:
            gens[k] = torch.Generator(device=dev).manual_seed(args.seed)
        return gens[k]

    r1 = filter_normalized_direction(params, gen)
    r2 = filter_normalized_direction(params, gen)
    A, B, Z = grid(r1, r2, (-args.span, args.span), (-args.span, args.span), args.res, "random")
    result["random"] = {"alpha": A, "beta": B, "loss": Z,
                        "note": "filter-normalized 随机方向，坐标 1.0 = 每个 filter 移动其自身范数"}
    del r1, r2

    # ── 2. 轨迹 PCA 平面 ──
    diffs = []  # θ_i − θ*（不含最终点）
    for p in paths[:-1]:
        sd = _load_state(p)["model_state_dict"]
        diffs.append([(sd[n].to(device).float() - c.float()) for n, c in zip(names, center)])
        del sd
    k = len(diffs)
    G = torch.zeros(k, k, dtype=torch.float64)
    for i in range(k):
        for j in range(i, k):
            G[i, j] = G[j, i] = dot(diffs[i], diffs[j])
    # 中心化后的 Gram 矩阵 → 主成分（以系数形式表示，避免显式构造 n_params×k 矩阵）
    H = torch.eye(k, dtype=torch.float64) - 1.0 / k
    evals, evecs = torch.linalg.eigh(H @ G @ H)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    total_var = float(evals.clamp(min=0).sum())
    pcs = []
    for c in range(2):
        coef = (H @ evecs[:, c]).tolist()
        v = [sum(coef[i] * diffs[i][t] for i in range(k)) for t in range(len(params))]
        nv = math.sqrt(max(dot(v, v), 1e-30))
        pcs.append([x / nv for x in v])
    d1, d2 = pcs
    explained = [float(evals[c].clamp(min=0)) / total_var if total_var > 0 else 0.0 for c in range(2)]
    print(f"[landscape] 轨迹 PCA 解释方差: PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}")

    traj = []
    for p, dlist in zip(paths[:-1], diffs):
        traj.append({"step": _step_of(p), "alpha": dot(dlist, d1), "beta": dot(dlist, d2)})
    traj.append({"step": steps[-1], "alpha": 0.0, "beta": 0.0})
    del diffs

    # 轨迹点的真实 loss（加载该 checkpoint 的完整参数）
    for t, p in zip(traj, paths):
        sd = _load_state(p)["model_state_dict"]
        with torch.no_grad():
            for prm, n in zip(params, names):
                prm.copy_(sd[n].to(device))
        t["loss"] = loss_now()
        del sd
    with torch.no_grad():
        for prm, c in zip(params, center):
            prm.copy_(c)

    al = [t["alpha"] for t in traj]
    be = [t["beta"] for t in traj]
    pad_a = 0.2 * (max(al) - min(al) or 1.0)
    pad_b = 0.2 * (max(be) - min(be) or 1.0)
    A, B, Z = grid(d1, d2, (min(al) - pad_a, max(al) + pad_a), (min(be) - pad_b, max(be) + pad_b),
                   args.res, "trajectory")
    result["trajectory"] = {"alpha": A, "beta": B, "loss": Z, "path": traj,
                            "explained_variance": explained,
                            "note": "训练轨迹前两个主成分（单位向量），坐标为参数空间中的欧氏距离"}
    return result


# ============================================================================
# 渲染（只需要 matplotlib / 标准库）
# ============================================================================

def render(json_path: str, font: str = None) -> List[str]:
    """font: 中文字体文件（.ttf）。给了就用中文标注，否则用英文（GPU 机器上通常没有中文字体）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    zh = False
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
        plt.rcParams["axes.unicode_minus"] = False
        zh = True
    L = {
        "path": ("训练轨迹", "training path"),
        "traj": ("训练轨迹 PCA 平面（PC1 {:.0%} / PC2 {:.0%} 方差）",
                 "Training-trajectory PCA plane (PC1 {:.0%} / PC2 {:.0%} var)"),
        "rand": ("filter-normalized 随机方向（中心 = 最终参数）",
                 "Filter-normalized random directions (centre = final params)"),
        "params": ("参数", "params"),
        "steps": ("步", "steps"),
    }
    t = {k: v[0] if zh else v[1] for k, v in L.items()}

    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    base = os.path.splitext(json_path)[0]
    title = (f"{d['arch'].upper()} quickcook  d_model={d['model_config']['d_model']}  "
             f"layers={d['model_config']['num_layers']}  {d['n_params'] / 1e6:.0f}M {t['params']}  "
             f"{t['steps']} {d['steps'][0]}–{d['steps'][-1]}")

    fig = plt.figure(figsize=(16, 7.5))
    for k, key in enumerate(("random", "trajectory")):
        s = d[key]
        A, B = np.meshgrid(np.array(s["alpha"]), np.array(s["beta"]))
        Z = np.array(s["loss"], dtype=float)
        Zc = np.minimum(Z, np.nanpercentile(Z, 98))   # 截掉极端值，避免一个尖峰压扁整张图
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot_surface(A, B, Zc, cmap="viridis", linewidth=0, antialiased=True, alpha=0.85)
        ax.contour(A, B, Zc, zdir="z", offset=float(np.nanmin(Zc)), levels=20, cmap="viridis", alpha=0.6)
        if key == "trajectory":
            P = s["path"]
            ax.plot([p["alpha"] for p in P], [p["beta"] for p in P], [p["loss"] for p in P],
                    color="red", marker="o", markersize=3, linewidth=2, label=t["path"])
            ev = s["explained_variance"]
            ax.set_title(t["traj"].format(ev[0], ev[1]))
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        else:
            ax.scatter([0], [0], [d["final_loss"]], color="red", s=40)
            ax.set_title(t["rand"])
            ax.set_xlabel("α")
            ax.set_ylabel("β")
        ax.set_zlabel("loss")
        ax.view_init(elev=32, azim=-60)
    fig.suptitle(title)
    fig.tight_layout()
    png = base + ".png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    html = base + ".html"
    with open(html, "w", encoding="utf-8") as f:
        f.write(_HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(d)))
    return [png, html]


_HTML = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{font-family:system-ui,sans-serif;margin:16px}.row{display:flex;gap:12px;flex-wrap:wrap}
.cell{flex:1 1 600px;height:640px}</style></head><body>
<h3>__TITLE__</h3>
<p>左：filter-normalized 随机方向（中心 = 最终参数）。右：训练轨迹前两个主成分平面，红线为各 checkpoint 的真实位置与 loss。可拖动旋转、滚轮缩放。</p>
<div class="row"><div id="r" class="cell"></div><div id="t" class="cell"></div></div>
<script>
const D = __DATA__;
function clip(Z){const v=Z.flat().filter(Number.isFinite).sort((a,b)=>a-b);const c=v[Math.floor(v.length*0.98)];
  return Z.map(r=>r.map(x=>Number.isFinite(x)?Math.min(x,c):null));}
function surf(s){return {type:'surface',x:s.alpha,y:s.beta,z:clip(s.loss),colorscale:'Viridis',
  contours:{z:{show:true,usecolormap:true,project:{z:true}}},opacity:0.9,showscale:false};}
const lay=(t,x,y)=>({title:t,scene:{xaxis:{title:x},yaxis:{title:y},zaxis:{title:'loss'}},margin:{l:0,r:0,t:40,b:0}});
Plotly.newPlot('r',[surf(D.random),{type:'scatter3d',mode:'markers',x:[0],y:[0],z:[D.final_loss],
  marker:{color:'red',size:5},name:'最终参数'}],lay('随机方向','α','β'));
const P=D.trajectory.path, ev=D.trajectory.explained_variance;
Plotly.newPlot('t',[surf(D.trajectory),{type:'scatter3d',mode:'lines+markers',x:P.map(p=>p.alpha),
  y:P.map(p=>p.beta),z:P.map(p=>p.loss),text:P.map(p=>'step '+p.step),line:{color:'red',width:6},
  marker:{size:3,color:'red'},name:'训练轨迹'}],lay(`轨迹 PCA 平面 (PC1 ${(ev[0]*100).toFixed(0)}% / PC2 ${(ev[1]*100).toFixed(0)}%)`,'PC1','PC2'));
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", help="quickcook --output-dir（含 tokenizer.json、tokenizer_corpus.txt.gz）")
    ap.add_argument("--ckpt-dir", help="按步数命名的 checkpoint 目录（checkpoint_step_N.pt）")
    ap.add_argument("--out", help="输出前缀（写 <out>.json）")
    ap.add_argument("--res", type=int, default=31, help="网格边长（奇数，中心为最终参数）")
    ap.add_argument("--span", type=float, default=1.0, help="随机方向图的范围 ±span")
    ap.add_argument("--probe-seqs", type=int, default=32, help="探针 batch 的序列数")
    ap.add_argument("--hlbd-path", help="run_dir 无语料样本时现采用的 HLBD 文件（同 quickcook --hlbd-path）")
    ap.add_argument("--corpus-samples", type=int, default=1500, help="现采语料条数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32", action="store_true", help="不用 bf16 autocast")
    ap.add_argument("--render", metavar="JSON", help="只渲染已有 JSON 为 PNG + HTML")
    ap.add_argument("--font", help="PNG 用的中文字体文件（.ttf）；不给则 PNG 用英文标注")
    args = ap.parse_args()

    if args.render:
        for p in render(args.render, args.font):
            print(f"[landscape] 已写出 {p}")
        return
    if not (args.run_dir and args.ckpt_dir and args.out):
        ap.error("计算模式需要 --run-dir、--ckpt-dir、--out")
    args.res = int(args.res) | 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    data = compute(args)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"[landscape] 已写出 {args.out}.json（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
