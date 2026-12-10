#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss 地形探针 —— 在真实参数附近采样 2D loss 曲面

方法（Li et al. 2018, "Visualizing the Loss Landscape of Neural Nets"）：
  L(α, β) = loss(θ* + α·d1 + β·d2)，在固定探针 batch 上逐点前向求值。

方向选择：
  - 首次探针：d1、d2 都是 filter-normalized 随机方向
    （对每个权重的每个 filter（dim 0 的切片）把随机向量缩放到与该 filter 同范数；
     一维参数（bias / LayerNorm）方向置零，与论文一致）。
  - 之后：d1 = θ_now − θ_prev（两次探针之间参数的真实位移），
    d2 = filter-normalized 随机方向，对 d1 做 Gram-Schmidt 正交化后缩放到 ||d1||。
    这样上一次探针的位置恰好落在 (α, β) = (−1, 0)，曲面展示的就是
    “从哪里来、往哪里去”方向上的真实地形。

轨迹（trail）：保留最近 trail 次探针的参数快照（CPU），把 θ_old − θ_now 投影到
(d1, d2) 平面上，并在探针 batch 上真实求出该快照的 loss。

开销：resolution² 次前向 + trail 次前向（eval 模式、no_grad），
显存额外 3 份参数（中心备份 + 两个方向），CPU 内存 trail 份参数。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

__all__ = ["LossLandscapeProbe", "filter_normalized_direction"]


def _params(model: nn.Module) -> List[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def filter_normalized_direction(params: List[torch.Tensor],
                                generator: Callable[[Any], torch.Generator]) -> List[torch.Tensor]:
    """Li et al. 2018 filter normalization：每个 filter 的方向范数 = 该 filter 权重范数

    generator(device) 返回该设备上的随机数生成器（直接在参数所在设备上生成，
    不经过 CPU 中转）。
    """
    dirs = []
    for p in params:
        if p.dim() <= 1:
            dirs.append(torch.zeros_like(p, dtype=torch.float32))
            continue
        d = torch.randn(p.shape, generator=generator(p.device), dtype=torch.float32,
                        device=p.device)
        w = p.detach().float()
        # 按 dim 0（filter / 输出通道）归一化
        d_norm = d.flatten(1).norm(dim=1).clamp_min(1e-12)
        w_norm = w.flatten(1).norm(dim=1)
        scale = (w_norm / d_norm).view(-1, *([1] * (p.dim() - 1)))
        dirs.append(d * scale)
    return dirs


def _dot(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))


class LossLandscapeProbe:
    """
    用法：
        probe = LossLandscapeProbe(model, loss_fn, probe_batch, resolution=15)
        data = probe.probe(epoch)     # 返回可直接 json.dump 的 dict

    loss_fn(model, batch) -> 标量 loss tensor（调用方负责 autocast 等前向细节）
    """

    def __init__(self, model: nn.Module,
                 loss_fn: Callable[[nn.Module, Any], torch.Tensor],
                 probe_batch: Any,
                 resolution: int = 15,
                 span: float = 1.5,
                 trail: int = 4,
                 seed: int = 0,
                 snapshot_device: Optional[Any] = None):
        """
        snapshot_device: 轨迹快照存放位置。None = 与参数同设备（默认；Windows 上
            CUDA 进程的内存提交量紧张时 CPU 快照容易分配失败），大模型可传 "cpu"。
        """
        if resolution < 3:
            raise ValueError("resolution 至少为 3")
        self.model = model
        self.loss_fn = loss_fn
        self.probe_batch = probe_batch
        # 奇数分辨率保证网格中心正好是 (0, 0) = 当前参数
        self.resolution = int(resolution) | 1
        self.span = float(span)
        self.trail = max(int(trail), 0)
        self.snapshot_device = snapshot_device
        self._seed = seed
        self._gens: Dict[str, torch.Generator] = {}
        self._history: List[Dict[str, Any]] = []   # [{'epoch', 'params': [cpu tensors]}]

    # ---- 内部工具 ----
    def _gen(self, device) -> torch.Generator:
        key = str(device)
        g = self._gens.get(key)
        if g is None:
            g = torch.Generator(device=device).manual_seed(self._seed)
            self._gens[key] = g
        return g

    def _snapshot(self, params) -> List[torch.Tensor]:
        dev = self.snapshot_device
        return [p.detach().float().to(dev if dev is not None else p.device, copy=True)
                for p in params]

    @torch.no_grad()
    def _eval_loss(self) -> float:
        loss = self.loss_fn(self.model, self.probe_batch)
        v = float(loss.detach().float().item())
        return v if math.isfinite(v) else float("nan")

    def _directions(self, params, center) -> (List[torch.Tensor], List[torch.Tensor], str):
        d2 = filter_normalized_direction(params, self._gen)
        if not self._history:
            d1 = filter_normalized_direction(params, self._gen)
            return d1, d2, "random"
        prev = self._history[-1]["params"]
        d1 = [c.float() - pv.to(c.device) for c, pv in zip(center, prev)]
        n1 = math.sqrt(max(_dot(d1, d1), 0.0))
        if n1 < 1e-12:
            # 参数没有移动（如 lr=0），退回随机方向
            d1 = filter_normalized_direction(params, self._gen)
            return d1, d2, "random"
        # Gram-Schmidt：d2 ⟂ d1，并缩放到与 d1 同范数
        proj = _dot(d2, d1) / (n1 * n1)
        d2 = [y - proj * x for x, y in zip(d1, d2)]
        n2 = math.sqrt(max(_dot(d2, d2), 0.0))
        if n2 > 1e-12:
            d2 = [y * (n1 / n2) for y in d2]
        return d1, d2, "trajectory"

    # ---- 主入口 ----
    @torch.no_grad()
    def probe(self, epoch: float) -> Dict[str, Any]:
        model = self.model
        params = _params(model)
        was_training = model.training
        model.eval()  # 关闭 dropout，保证同一点重复求值结果一致

        center = [p.detach().clone() for p in params]
        try:
            d1, d2, mode = self._directions(params, center)
            n1sq = max(_dot(d1, d1), 1e-30)
            n2sq = max(_dot(d2, d2), 1e-30)

            center_loss = self._eval_loss()

            # 轨迹：历史快照投影到 (d1, d2) 平面（先算投影，用来决定网格范围）
            trail = []
            for h in self._history[-self.trail:] if self.trail else []:
                v = [hp.to(c.device) - c.float() for hp, c in zip(h["params"], center)]
                alpha = _dot(v, d1) / n1sq
                beta = _dot(v, d2) / n2sq
                # 平面外残差占比：快照不一定落在 (d1, d2) 平面上，标出偏离程度
                vsq = _dot(v, v)
                resid_sq = max(vsq - alpha * alpha * n1sq - beta * beta * n2sq, 0.0)
                off_plane = math.sqrt(resid_sq / vsq) if vsq > 0 else 0.0
                trail.append({"epoch": h["epoch"], "alpha": alpha, "beta": beta,
                              "off_plane": off_plane, "_params": h["params"]})

            # 网格范围至少为 span，并扩展到能覆盖所有轨迹点（保持以 (0,0) 为中心）
            reach = max([abs(t["alpha"]) for t in trail] + [abs(t["beta"]) for t in trail] + [0.0])
            span = max(self.span, 1.05 * reach)

            coords = torch.linspace(-span, span, self.resolution).tolist()
            grid: List[List[float]] = []
            for b in coords:            # 行 = β
                row = []
                for a in coords:        # 列 = α
                    for p, c, x, y in zip(params, center, d1, d2):
                        p.copy_(c)
                        p.add_(x.to(p.dtype), alpha=a)
                        p.add_(y.to(p.dtype), alpha=b)
                    row.append(self._eval_loss())
                grid.append(row)

            # 轨迹点的真实 loss：加载历史快照在探针 batch 上求值
            for t in trail:
                for p, hp in zip(params, t.pop("_params")):
                    p.copy_(hp.to(device=p.device, dtype=p.dtype))
                t["loss"] = self._eval_loss()
        finally:
            for p, c in zip(params, center):
                p.copy_(c)
            model.train(was_training)

        self._history.append({"epoch": epoch, "params": self._snapshot(center)})
        if len(self._history) > max(self.trail, 1):
            self._history = self._history[-max(self.trail, 1):]

        return {
            "epoch": epoch,
            "mode": mode,                    # random | trajectory
            "alphas": coords,
            "betas": coords,
            "loss_grid": grid,               # loss_grid[i][j] = L(alpha=alphas[j], beta=betas[i])
            "center_loss": center_loss,      # = L(0, 0)，当前参数在探针 batch 上的 loss
            "trail": trail,                  # 历史探针位置：alpha/beta 投影、真实 loss、off_plane
            "resolution": self.resolution,
            "span": span,                    # 实际网格半宽（可能为覆盖轨迹而扩大）
        }
