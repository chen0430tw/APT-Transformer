#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quickcook 训练过程中实时更新的 3D loss 地形图（与 quickcook_landscape.py 同一套方法，边训边算）

在 GPU 机器上与 quickcook 并行运行：
  * 盯住 quickcook 的 --output-dir：每出现新 checkpoint 立刻硬链接到 --keep-dir
    （quickcook 只保留最新一个），载入后在探针 batch 上求真实 loss，参数以扁平向量缓存在显存里；
  * 对最新的 checkpoint 生成一帧：
      1. random     —— 以当前参数 θ_t 为中心的 filter-normalized 随机方向切面（固定随机种子，帧间可比）
      2. trajectory —— 到目前为止的轨迹 {θ_i − θ_t} 的前两个主成分平面，
                       每个已保存 checkpoint 投影到平面上并标出真实 loss（需 ≥ 3 个 checkpoint）
    计算期间又出现的 checkpoint 只记录轨迹点，下一帧直接跳到最新的那个；
  * 帧写入 <out-dir>/live.json（原子替换），并在 127.0.0.1:<port> 提供
    <out-dir>/index.html（tools/visualization/landscape_live.html）与本地 plotly.min.js，
    本地机器用 ssh -L 隧道访问，页面每 2 秒轮询。

用法：
  python tools/visualization/quickcook_landscape_live.py --run-dir /workspace/qc_apt \\
      --keep-dir /workspace/qc_apt_traj --out-dir /workspace/landscape_live --hlbd-path data/HLBD_Full_V2.json
  本地：ssh -N -L 8765:127.0.0.1:8765 -p <port> root@<host>，然后打开 http://localhost:8765/
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import os
import shutil
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # 仓库根目录
sys.path.insert(0, HERE)

from quickcook_landscape import _load_state, _probe_batch, _step_of, filter_normalized_direction  # noqa: E402


def _r(x: float) -> float:
    return round(x, 4) if math.isfinite(x) else None


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):  # 轮询请求太多，不打日志
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def _serve(out_dir: str, port: int) -> None:
    handler = functools.partial(_Quiet, directory=out_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[live] HTTP 服务: http://127.0.0.1:{port}/ （目录 {out_dir}）", flush=True)


def _install_viewer(out_dir: str) -> None:
    shutil.copyfile(os.path.join(HERE, "landscape_live.html"), os.path.join(out_dir, "index.html"))
    dst = os.path.join(out_dir, "plotly.min.js")
    if os.path.exists(dst):
        return
    try:
        import plotly
        src = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
        shutil.copyfile(src, dst)
        print(f"[live] plotly.min.js 来自 plotly {plotly.__version__}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[live] ⚠ 找不到 plotly.min.js（{e}）；请 pip install plotly，页面将无法绘图", flush=True)


class Linker(threading.Thread):
    """quickcook 只保留最新 checkpoint：每秒把新出现的硬链接（跨设备时复制）到 keep_dir。"""

    def __init__(self, run_dir: str, keep_dir: str):
        super().__init__(daemon=True)
        self.run_dir, self.keep_dir = run_dir, keep_dir

    def run(self):
        while True:
            for f in glob.glob(os.path.join(self.run_dir, "checkpoint_step_*.pt")):
                dst = os.path.join(self.keep_dir, os.path.basename(f))
                if os.path.exists(dst):
                    continue
                try:
                    os.link(f, dst)
                except OSError:
                    try:
                        shutil.copyfile(f, dst + ".tmp")
                        os.replace(dst + ".tmp", dst)
                    except OSError:
                        pass  # 已被 quickcook 删除，错过这一个
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="quickcook --output-dir")
    ap.add_argument("--keep-dir", required=True, help="保存每个 checkpoint 的目录（硬链接）")
    ap.add_argument("--out-dir", required=True, help="live.json 与查看页面所在目录")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--res", type=int, default=21, help="每张曲面的网格边长（奇数）")
    ap.add_argument("--span", type=float, default=1.0, help="随机方向图范围 ±span")
    ap.add_argument("--probe-seqs", type=int, default=16)
    ap.add_argument("--hlbd-path", help="run_dir 无语料样本时现采用的 HLBD 文件")
    ap.add_argument("--corpus-samples", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poll", type=float, default=1.0)
    args = ap.parse_args()
    args.res = int(args.res) | 1
    os.makedirs(args.keep_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    live_path = os.path.join(args.out_dir, "live.json")
    state: Dict = {"status": "等待 quickcook 写出第一个 checkpoint…", "meta": None, "curve": [], "frames": []}
    _write_json(live_path, state)
    _install_viewer(args.out_dir)
    _serve(args.out_dir, args.port)
    Linker(args.run_dir, args.keep_dir).start()

    import torch
    from apt.trainops.scripts.pretrain_quickcook import QuickCookTrainer, create_model_from_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    def kept_paths() -> List[str]:
        return sorted(glob.glob(os.path.join(args.keep_dir, "checkpoint_step_*.pt")), key=_step_of)

    while not kept_paths():
        time.sleep(args.poll)

    # ── 用第一个 checkpoint 建模型与探针 batch ──
    first = _load_state(kept_paths()[0])
    mc = first["model_config"]
    model = create_model_from_config(mc).to(device)
    if mc.get("covariance_structure"):   # 协变改过结构的检查点: 先改造再加载
        from apt.model.layers.covariance import apply_structure
        apply_structure(model, mc["covariance_structure"])
    model.load_state_dict(first["model_state_dict"])
    model.eval()
    del first
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, _ in named]
    params = [p for _, p in named]
    n_params = sum(p.numel() for p in params)
    inp, lab = _probe_batch(args.run_dir, mc["max_seq_len"], args.probe_seqs, device,
                            hlbd_path=args.hlbd_path, sample_size=args.corpus_samples)
    trainer_ns = SimpleNamespace(model=model, model_config=mc,
                                 _ARCH_TEXT_IDS=QuickCookTrainer._ARCH_TEXT_IDS,
                                 _ARCH_INPUT_IDS=QuickCookTrainer._ARCH_INPUT_IDS)
    state["meta"] = {"arch": mc["arch"], "d_model": mc["d_model"], "num_layers": mc["num_layers"],
                     "n_params": n_params, "res": args.res, "span": args.span,
                     "probe_seqs": args.probe_seqs, "seq_len": mc["max_seq_len"] - 1}
    print(f"[live] arch={mc['arch']} 参数 {n_params / 1e6:.1f}M，探针 {args.probe_seqs}×{mc['max_seq_len'] - 1}",
          flush=True)

    @torch.no_grad()
    def loss_now() -> float:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = QuickCookTrainer._forward(trainer_ns, inp, lab)
        return float(out["loss"].float().item())

    @torch.no_grad()
    def set_flat(v: torch.Tensor) -> None:
        o = 0
        for p in params:
            n = p.numel()
            p.copy_(v[o:o + n].view_as(p))
            o += n

    def flat_of(sd) -> torch.Tensor:
        return torch.cat([sd[n].to(device=device, dtype=torch.float32).reshape(-1) for n in names])

    vecs: Dict[int, torch.Tensor] = {}      # step → 扁平参数（显存）
    losses: Dict[int, float] = {}            # step → 探针 loss
    buf = torch.empty(n_params, device=device, dtype=torch.float32)

    @torch.no_grad()
    def grid(center, d1, d2, a_rng, b_rng):
        res = args.res
        A = [a_rng[0] + (a_rng[1] - a_rng[0]) * i / (res - 1) for i in range(res)]
        B = [b_rng[0] + (b_rng[1] - b_rng[0]) * j / (res - 1) for j in range(res)]
        Z = []
        for b in B:
            row = []
            for a in A:
                torch.add(center, d1, alpha=a, out=buf)
                buf.add_(d2, alpha=b)
                set_flat(buf)
                row.append(_r(loss_now()))
            Z.append(row)
        set_flat(center)
        return {"alpha": [_r(a) for a in A], "beta": [_r(b) for b in B], "loss": Z}

    def ingest_new() -> List[int]:
        new = []
        for p in kept_paths():
            s = _step_of(p)
            if s in vecs:
                continue
            try:
                sd = _load_state(p)["model_state_dict"]
            except Exception as e:  # noqa: BLE001  可能仍在写入
                print(f"[live] 读取 {os.path.basename(p)} 失败，稍后重试: {e}", flush=True)
                break
            vecs[s] = flat_of(sd)
            del sd
            set_flat(vecs[s])
            losses[s] = loss_now()
            new.append(s)
        if new:
            state["curve"] = [{"step": s, "loss": _r(losses[s])} for s in sorted(losses)]
        return new

    last_frame_step = None
    while True:
        new = ingest_new()
        if not vecs or max(vecs) == last_frame_step:
            if new:
                _write_json(live_path, state)
            time.sleep(args.poll)
            continue

        step = max(vecs)
        t0 = time.time()
        state["status"] = f"正在计算 step {step} 的地形…"
        _write_json(live_path, state)
        center = vecs[step]
        set_flat(center)

        # 1. 以当前参数为中心的 filter-normalized 随机方向（同一种子，每帧按当前权重归一化）
        gens: Dict[str, torch.Generator] = {}

        def gen(dev):
            k = str(dev)
            if k not in gens:
                gens[k] = torch.Generator(device=dev).manual_seed(args.seed)
            return gens[k]

        r1 = torch.cat([t.float().reshape(-1) for t in filter_normalized_direction(params, gen)])
        r2 = torch.cat([t.float().reshape(-1) for t in filter_normalized_direction(params, gen)])
        rnd = grid(center, r1, r2, (-args.span, args.span), (-args.span, args.span))
        del r1, r2

        # 2. 到目前为止的轨迹 PCA 平面（以当前参数为原点）
        traj = None
        prev = [s for s in sorted(vecs) if s < step]
        if len(prev) >= 2:
            X = torch.stack([vecs[s] - center for s in prev])                # k × N
            G = (X @ X.T).double().cpu()
            k = len(prev)
            H = torch.eye(k, dtype=torch.float64) - 1.0 / k
            ev, evec = torch.linalg.eigh(H @ G @ H)
            order = torch.argsort(ev, descending=True)
            ev, evec = ev[order].clamp(min=0), evec[:, order]
            pcs = []
            for c in range(2):
                coef = (H @ evec[:, c]).to(device=device, dtype=torch.float32)
                v = coef @ X
                pcs.append(v / v.norm().clamp(min=1e-12))
            d1, d2 = pcs
            tot = float(ev.sum())
            explained = [float(ev[c]) / tot if tot > 0 else 0.0 for c in range(2)]
            al = (X @ d1).tolist() + [0.0]
            be = (X @ d2).tolist() + [0.0]
            del X
            path = [{"step": s, "alpha": _r(a), "beta": _r(b), "loss": _r(losses[s])}
                    for s, a, b in zip(prev + [step], al, be)]
            pa = 0.2 * (max(al) - min(al) or 1.0)
            pb = 0.2 * (max(be) - min(be) or 1.0)
            traj = grid(center, d1, d2, (min(al) - pa, max(al) + pa), (min(be) - pb, max(be) + pb))
            traj.update({"path": path, "explained_variance": [_r(e) for e in explained]})
            del d1, d2

        state["frames"].append({"step": step, "loss": _r(losses[step]), "wall": round(time.time(), 1),
                                "secs": round(time.time() - t0, 1), "random": rnd, "trajectory": traj})
        state["status"] = f"step {step} 完成（{time.time() - t0:.0f}s），等待新 checkpoint…"
        last_frame_step = step
        _write_json(live_path, state)
        print(f"[live] 帧 step={step} loss={losses[step]:.4f} 用时 {time.time() - t0:.1f}s "
              f"（已保存 {len(vecs)} 个 checkpoint）", flush=True)


if __name__ == "__main__":
    main()
