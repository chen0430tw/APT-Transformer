"""
协变 (Covariance): 反思驱动的可重组模块化机制
===========================================

"协变" 是 430 理论框架里的自定义术语 (与数学 / 物理中描述变换规律的 "协变" 无关):
智能主体通过反思自身状态、行为结果与环境变化, 对功能模块的内部规则、连接接口及分工边界做协调重组,
并用重组后的运行反馈继续修正。形式化为

    S_t = (M_t, K_t, B_t),   r_t = R(S_t, e_t),   S_{t+1} = C(S_t, r_t)

本模块把它落到 APT 的真实结构上:

    M_t  模块:      每个解码层的注意力核心、自生成分支、FFN (dense 或若干专家)
    K_t  接口:      CovariantLinks —— 第 i 层的输入 = Σ_j c[i,j]·h_j (h_0 = 嵌入, h_j = 第 j 层输出),
                    mask[i,j] 决定哪条连接存在, c 是可学习系数
    B_t  分工边界:  每层 FFN 分成几个专家、谁负责哪些 token (路由器); 自生成分支是否保留

    R    反思:      Reflector —— 在固定探针批次上做一次前向 + 反向 (torch.autograd.grad, 不碰参数的 .grad),
                    得到每个模块输出 y 的一阶 Taylor 重要度 |<y, ∂L/∂y>| (去掉该模块时损失的一阶变化,
                    Molchanov et al. 2019)、每条连接的 ∂L/∂c、专家路由份额 / 重要度 / 两两输出相似度
    C    协变算子:  CovarianceOperator —— 三个层次
                    · 模块内: 路由器噪声强度随路由份额的熵调整 (每次反思都做, 连续参数, 只记录)
                    · 模块间: 开启 ∂L/∂c 大的连接 (系数从 0 开始, 不改变函数); 关闭系数和贡献都接近 0 的连接
                    · 边界:   dense FFN 拆成 2 个专家 (sparse upcycling); 过载专家拆分; 输出几乎相同的专家合并;
                              路由份额接近 0 的专家裁剪; 贡献可以忽略的自生成分支关闭
    复评与回退:     CovarianceController —— 一次只挂起一个结构改动:
                    1. 立刻复评: 改动前后在同一探针上的损失差 > immediate_tol → 立即回退
                    2. 延迟复评: review_steps 步后与 "不改动时按最近趋势应有的损失" 比较,
                       增加计算量的改动还要求收益 ≥ cost_coef × 相对计算量增量;
                       略差 → 延长观察一次 (继续修正), 明显差 → 回退; 被回退的改动进入冷却 (tabu)
                    每次反思、改动、复评都写入 covariance_log.jsonl。

改动后的结构 (get_structure) 写进检查点的 model_config["covariance_structure"];
加载这类检查点前先 apply_structure, 否则形状对不上 (见 load_covariant_state)。

与自生成的关系: 自生成分支 (AutopoieticAttention 的低秩门控旁路) 是 M_t 中受评估的模块之一,
协变依据它的实测贡献决定保留或关闭; 新开启的跨层连接则让新的处理路径进入网络结构。
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# K_t: 层间连接
# ============================================================================

class CovariantLinks(nn.Module):
    """可重组的层间连接 (K_t)。

    共 n = L + 1 行: 第 i 行 (i < L) 是第 i 个解码层的输入, 第 L 行是最终 norm 的输入。
    第 i 行可以读 h_0 .. h_i (h_0 = 嵌入 + 位置编码, h_j = 第 j 层输出)。
    初始只开对角线且系数为 1, 与没有 CovariantLinks 的模型逐位相同。
    """

    def __init__(self, num_layers: int):
        super().__init__()
        n = num_layers + 1
        self.num_layers = num_layers
        self.coef = nn.Parameter(torch.eye(n))
        self.register_buffer("mask", torch.eye(n))
        self.active: List[List[int]] = [[i] for i in range(n)]
        self._capture = False
        self.last_c: Optional[torch.Tensor] = None

    def refresh(self) -> None:
        """mask 改动后重算每行的活跃来源 (python 列表, 前向时不需要 GPU→CPU 同步)"""
        m = self.mask.detach().cpu()
        n = m.size(0)
        self.active = [[j for j in range(i + 1) if m[i, j] > 0] for i in range(n)]
        for i, row in enumerate(self.active):
            if not row:
                raise ValueError(f"CovariantLinks 第 {i} 行没有任何输入连接")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.refresh()

    def effective(self) -> torch.Tensor:
        c = self.coef * self.mask
        if self._capture:
            self.last_c = c
        return c

    def mix(self, i: int, hs: List[torch.Tensor], c: torch.Tensor) -> torch.Tensor:
        # 反思探针时把关闭的来源 (mask=0, c=0) 也接进计算图: 输出不变 (0·h_j), 但 ∂L/∂c[i,j] = Σ<∂L/∂x_i, h_j>
        # 不再恒为 0, "开启连接" 才有依据。训练前向只走活跃来源, 不多算。
        src = list(range(i + 1)) if self._capture else self.active[i]
        out = c[i, src[0]].to(hs[src[0]].dtype) * hs[src[0]]
        for j in src[1:]:
            out = out + c[i, j].to(hs[j].dtype) * hs[j]
        return out

    def enable(self, i: int, j: int) -> None:
        with torch.no_grad():
            self.mask[i, j] = 1.0
            self.coef[i, j] = 0.0  # 从 0 开始: 开启连接不改变函数, 由训练决定用多少
        self.refresh()

    def disable(self, i: int, j: int) -> None:
        if i == j:
            raise ValueError("对角连接 (上一层 → 本层) 不能关闭")
        with torch.no_grad():
            self.mask[i, j] = 0.0
        self.refresh()


def enable_links(model: nn.Module) -> CovariantLinks:
    """给 APTModel 装上 CovariantLinks (要在创建优化器、torch.compile 之前调用)"""
    links = getattr(model, "covariant_links", None)
    if links is None:
        dev = next(model.parameters()).device
        links = CovariantLinks(len(model.decoder_layers)).to(dev)
        model.covariant_links = links
    return links


# ============================================================================
# B_t: FFN 专家的拆分 / 合并 / 裁剪
# ============================================================================

def _ffn_dims(ffn: nn.Module) -> Tuple[int, int, float]:
    """(d_model, hidden, dropout) —— 只支持 SwiGLU 专家 (APT 默认)"""
    from apt.model.architectures.apt_model import SwiGLU
    proto = ffn.dense_ffn if not ffn.use_moe else ffn.experts[0]
    if not isinstance(proto, SwiGLU):
        raise NotImplementedError("协变的专家操作只支持 SwiGLU FFN (use_swiglu=True)")
    return proto.w12.in_features, proto.w12.out_features // 2, float(proto.dropout.p)


def build_moe(old: nn.Module, experts: List[nn.Module], gate_w: torch.Tensor,
              noise_w: Optional[torch.Tensor], top_k: int, noise_std: float) -> nn.Module:
    """用给定的专家对象 (直接复用, 保留其优化器状态) 和路由器权重组装一个 MoEFFN (不带 shared expert)"""
    from apt.model.architectures.apt_model import MoEFFN
    d, hidden, dropout = _ffn_dims(old)
    n = len(experts)
    new = MoEFFN(d, hidden, dropout=dropout, use_swiglu=True, use_moe=True, num_experts=1,
                 top_k=1, shared_expert=False, noisy_gating=noise_w is not None)
    new.experts = nn.ModuleList(experts)
    # 容量沿用原 MoE 层; dense 升级来的不限容量 (丢分配会破坏升级 / 拆分的保函数性, 也会扭曲反思看到的路由份额)
    new.capacity_factor = old.capacity_factor if getattr(old, "use_moe", False) else 0.0
    new.top_k = min(top_k, n)
    router = new.router
    router.num_experts = n
    router.top_k = new.top_k
    router.noise_std = noise_std
    dev, dt = gate_w.device, gate_w.dtype
    router.gate = nn.Linear(d, n, bias=False).to(dev, dt)
    with torch.no_grad():
        router.gate.weight.copy_(gate_w)
    if noise_w is not None:
        router.noise_linear = nn.Linear(d, n, bias=False).to(dev, dt)
        with torch.no_grad():
            router.noise_linear.weight.copy_(noise_w)
    return new.to(dev)


def _perturb_pair(a: nn.Module, b: nn.Module, rel: float, gen: torch.Generator) -> None:
    """a += ε, b -= ε (ε ∝ 参数尺度): 两者平均仍是原函数 (误差 O(ε²)), 同时打破对称"""
    with torch.no_grad():
        for pa, pb in zip(a.parameters(), b.parameters()):
            scale = float(pa.detach().float().std().clamp_min(1e-8)) * rel
            eps = (torch.randn(pa.shape, generator=gen) * scale).to(pa.device, pa.dtype)  # gen 在 CPU 上
            pa.add_(eps)
            pb.sub_(eps)


def upcycle_dense(ffn: nn.Module, noise_std: float, gen: torch.Generator, rel: float = 1e-3) -> nn.Module:
    """dense FFN → 2 个专家 (top-2, 路由权重在 2 个专家上归一化)。

    原 dense 对象作为专家 0 (保留优化器状态), 专家 1 是它的拷贝; 加 ±ε 扰动打破对称。
    路由器权重为 0: 两个专家各占 1/2, 输出 = (f(W+ε) + f(W−ε))/2 ≈ f(W)。
    """
    if ffn.use_moe:
        raise ValueError("已经是 MoE")
    e0 = ffn.dense_ffn
    e1 = copy.deepcopy(e0)
    _perturb_pair(e0, e1, rel, gen)
    d = e0.w12.in_features
    ref = e0.w12.weight
    gate_w = torch.zeros(2, d, device=ref.device, dtype=ref.dtype)
    noise_w = torch.zeros(2, d, device=ref.device, dtype=ref.dtype)
    nn.init.normal_(noise_w, std=0.02)
    return build_moe(ffn, [e0, e1], gate_w, noise_w, top_k=2, noise_std=noise_std)


def _router_rows(ffn: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    r = ffn.router
    nw = r.noise_linear.weight.detach().clone() if getattr(r, "noisy_gating", False) and hasattr(r, "noise_linear") else None
    return r.gate.weight.detach().clone(), nw


def split_expert(ffn: nn.Module, k: int, gen: torch.Generator, rel: float = 1e-3) -> nn.Module:
    """专家 k 拆成两个 (路由行复制), 其余专家原样复用"""
    gw, nw = _router_rows(ffn)
    experts = list(ffn.experts)
    twin = copy.deepcopy(experts[k])
    _perturb_pair(experts[k], twin, rel, gen)
    experts.insert(k + 1, twin)
    gw = torch.cat([gw[:k + 1], gw[k:k + 1], gw[k + 1:]])
    if nw is not None:
        nw = torch.cat([nw[:k + 1], nw[k:k + 1], nw[k + 1:]])
    return build_moe(ffn, experts, gw, nw, ffn.top_k, ffn.router.noise_std)


def merge_experts(ffn: nn.Module, a: int, b: int, wa: float, wb: float) -> nn.Module:
    """专家 a、b 按路由份额加权平均成一个新专家 (新对象, 优化器状态从零开始), 路由行同样加权平均"""
    if a > b:
        a, b, wa, wb = b, a, wb, wa
    s = max(wa + wb, 1e-8)
    wa, wb = wa / s, wb / s
    gw, nw = _router_rows(ffn)
    experts = list(ffn.experts)
    merged = copy.deepcopy(experts[a])
    with torch.no_grad():
        for pm, pa, pb in zip(merged.parameters(), experts[a].parameters(), experts[b].parameters()):
            pm.copy_(wa * pa + wb * pb)
    experts[a] = merged
    del experts[b]
    gw[a] = wa * gw[a] + wb * gw[b]
    gw = torch.cat([gw[:b], gw[b + 1:]])
    if nw is not None:
        nw[a] = wa * nw[a] + wb * nw[b]
        nw = torch.cat([nw[:b], nw[b + 1:]])
    return build_moe(ffn, experts, gw, nw, ffn.top_k, ffn.router.noise_std)


def prune_expert(ffn: nn.Module, k: int) -> nn.Module:
    gw, nw = _router_rows(ffn)
    experts = [e for i, e in enumerate(ffn.experts) if i != k]
    if len(experts) < 2:
        raise ValueError("专家数不能少于 2")
    gw = torch.cat([gw[:k], gw[k + 1:]])
    if nw is not None:
        nw = torch.cat([nw[:k], nw[k + 1:]])
    return build_moe(ffn, experts, gw, nw, ffn.top_k, ffn.router.noise_std)


# ============================================================================
# 结构描述: 保存 / 恢复
# ============================================================================

def get_structure(model: nn.Module) -> Dict[str, Any]:
    links = getattr(model, "covariant_links", None)
    layers = []
    for layer in model.decoder_layers:
        f = layer.ffn
        if f.use_moe:
            spec = {"ffn": "moe", "num_experts": len(f.experts), "top_k": int(f.top_k),
                    "shared_expert": bool(f.use_shared_expert),
                    "noisy_gating": bool(getattr(f.router, "noisy_gating", False)),
                    "noise_std": float(f.router.noise_std)}
        else:
            spec = {"ffn": "dense"}
        spec["autopoietic"] = bool(layer.self_attn.use_autopoietic)
        layers.append(spec)
    return {"version": 1,
            "links": links.mask.detach().cpu().tolist() if links is not None else None,
            "layers": layers}


def apply_structure(model: nn.Module, spec: Dict[str, Any]) -> None:
    """按结构描述改造一个默认结构的 APTModel (权重随后用 load_state_dict 加载)"""
    if not spec:
        return
    if spec.get("links") is not None:
        links = enable_links(model)
        with torch.no_grad():
            links.mask.copy_(torch.tensor(spec["links"], dtype=links.mask.dtype))
        links.refresh()
    for layer, ls in zip(model.decoder_layers, spec["layers"]):
        layer.self_attn.use_autopoietic = bool(ls.get("autopoietic", True))
        if ls["ffn"] == "moe" and not layer.ffn.use_moe:
            if ls.get("shared_expert"):
                raise NotImplementedError("协变结构里不会出现 shared expert")
            d, hidden, dropout = _ffn_dims(layer.ffn)
            from apt.model.architectures.apt_model import SwiGLU
            dev = next(layer.ffn.parameters()).device
            experts = [SwiGLU(d, hidden, d, dropout=dropout).to(dev) for _ in range(ls["num_experts"])]
            n = ls["num_experts"]
            noise_w = torch.zeros(n, d, device=dev) if ls.get("noisy_gating", True) else None
            layer.ffn = build_moe(layer.ffn, experts, torch.zeros(n, d, device=dev), noise_w,
                                  ls["top_k"], ls.get("noise_std", 1.0))


def load_covariant_state(model: nn.Module, ckpt: Dict[str, Any], strict: bool = True):
    """加载可能经过协变改造的检查点: 先按 model_config["covariance_structure"] 改结构, 再加载权重"""
    spec = (ckpt.get("model_config") or {}).get("covariance_structure")
    if spec:
        apply_structure(model, spec)
    sd = {}
    for k, v in ckpt["model_state_dict"].items():
        while k.startswith(("_orig_mod.", "module.")):
            k = k.split(".", 1)[1]
        sd[k] = v
    return model.load_state_dict(sd, strict=strict)


# ============================================================================
# 优化器同步: 模块替换后增删参数 (保持参数组数量不变, 学习率调度不受影响)
# ============================================================================

def sync_optimizer(optimizer: torch.optim.Optimizer, model: nn.Module,
                   group_for: Callable[[str], int]) -> Tuple[int, int]:
    """让优化器的参数集合与模型当前的可训练参数一致; 返回 (新增, 移除) 个数。

    复用的参数对象保留 AdamW 状态; 被移除的参数连同状态一起删掉; 新参数加入 group_for(name) 指定的组。
    """
    current = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}
    present = set()
    removed = 0
    for g in optimizer.param_groups:
        keep = []
        for p in g["params"]:
            if id(p) in current:
                keep.append(p)
                present.add(id(p))
            else:
                optimizer.state.pop(p, None)
                removed += 1
        g["params"] = keep
    added = 0
    for pid, (n, p) in current.items():
        if pid not in present:
            idx = min(group_for(n), len(optimizer.param_groups) - 1)
            optimizer.param_groups[idx]["params"].append(p)
            added += 1
    # 组内按 model.named_parameters() 排序: 与按恢复后的结构新建优化器时的顺序一致,
    # 否则保存的 optimizer state (按位置编号) 续训时会对到错误的参数上
    order = {pid: k for k, pid in enumerate(current)}
    for g in optimizer.param_groups:
        g["params"].sort(key=lambda p: order[id(p)])
    return added, removed


# ============================================================================
# R: 反思
# ============================================================================

@dataclass
class CovarianceConfig:
    interval: int = 1000           # 每多少步反思一次
    warmup_steps: int = 1000       # 前多少步不做结构改动 (仍然反思、记录)
    probe_batches: int = 4         # 探针批次数 (从训练流开头取出, 不参与训练)
    probe_micro_batch: int = 0     # 反思 / 探针损失时每次前向的序列数, 0 = 整批。反思走 eager 前向 + 反向, 大模型上
                                   # 整批的激活和 fp32 logits 很占显存 (1B、batch 32×1024 时比训练多约 70 GB); 切小批后
                                   # 损失、连接梯度、专家统计不变, Taylor 重要度的绝对值改在每个小批上取
    review_steps: int = 1000       # 延迟复评的间隔步数
    immediate_tol: float = 0.02    # 立刻复评: 损失上升超过此值 (nats) 就回退
    review_tol: float = 0.01       # 延迟复评: 比预期差不超过此值时延长观察一次
    cost_coef: float = 0.02        # 每 +100% 计算量要求的额外损失下降 (nats)
    max_experts: int = 8           # 单层专家上限
    max_total_experts: int = 16    # 全模型专家总数上限 (dense 层按 1 计)
    split_load: float = 1.6        # 专家路由份额 > split_load / E 视为过载
    prune_load: float = 0.15       # 专家路由份额 < prune_load / E 视为闲置
    merge_sim: float = 0.95        # 两个专家输出平均余弦相似度 > 此值视为冗余
    enable_ratio: float = 0.5      # 关闭的连接 |∂L/∂c| ≥ 对角连接中位数 × 此值时开启
    enable_min_abs: float = 1e-6   # 且 |∂L/∂c| 不低于此绝对值: 梯度消失时对角中位数接近 0 (1B 曾为 1e-14),
                                   # 只看比例的话任何连接都会过关
    vanish_alarm: float = 1e-6     # 梯度消失报警: 各层输入 (第 1 ~ L-1 行) 对角 |∂L/∂c| 的中位数低于此值, 0 = 不检查。
                                   # 正常训练为 1e-3 ~ 1e-1; 1B stage1 在第 2000 步跌到 1e-11, 之后底层再也学不到东西
    vanish_patience: int = 2       # 连续几次反思都低于阈值才报警 (排除单次波动)
    vanish_stop: bool = True       # 报警后训练循环存检查点并停止; False = 只记录
    prune_coef: float = 0.02       # 非对角连接 |c| 与 |c·∂L/∂c| 都很小时关闭
    auto_off_ratio: float = 0.01   # 自生成分支重要度 < 本层注意力重要度 × 此值时关闭
    tabu_reflections: int = 3      # 被回退的改动在之后多少次反思内不再提出
    min_history: int = 3           # 当前结构下至少有几次反思的探针损失才提改动 (复评的预期要靠这段趋势外推)
    upcycle: bool = True           # 允许把 dense FFN 拆成专家
    seed: int = 430


def _token_count(labels: torch.Tensor) -> int:
    return int((labels != -100).sum().item())


@contextmanager
def _probe_mode(model: nn.Module):
    """eval 模式 (无 dropout / 路由噪声), 打开捕获开关; 结束时恢复训练模式和左旋平滑的历史缓冲"""
    was_training = model.training
    saved = {}
    for name, m in model.named_modules():
        if type(m).__name__ == "LeftSpinResidual":
            saved[name] = {k: b.detach().clone() for k, b in m.named_buffers(recurse=False)}
    model.eval()
    for layer in model.decoder_layers:
        layer.self_attn._cov_capture = True
    links = getattr(model, "covariant_links", None)
    if links is not None:
        links._capture = True
    try:
        yield
    finally:
        for layer in model.decoder_layers:
            layer.self_attn._cov_capture = False
            layer.self_attn._cov_auto = None
        if links is not None:
            links._capture = False
            links.last_c = None
        mods = dict(model.named_modules())
        with torch.no_grad():
            for name, bufs in saved.items():
                for k, v in bufs.items():
                    getattr(mods[name], k).copy_(v)
        model.train(was_training)


def _micro_batches(batches: List[Dict[str, torch.Tensor]], micro_batch: int = 0):
    """把每个探针批次按序列切成至多 micro_batch 条的小批 (0 = 不切)"""
    for b in batches:
        n = b["input_ids"].size(0)
        if micro_batch <= 0 or micro_batch >= n:
            yield b
            continue
        for s in range(0, n, micro_batch):
            yield {k: v[s:s + micro_batch] for k, v in b.items()}


def probe_loss(model: nn.Module, batches: List[Dict[str, torch.Tensor]], device, micro_batch: int = 0) -> float:
    """只算探针损失 (复评用); micro_batch > 0 时分小批前向, 结果相同"""
    tot, n = 0.0, 0
    with _probe_mode(model), torch.no_grad():
        for b in _micro_batches(batches, micro_batch):
            ids, lab = b["input_ids"].to(device), b["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model.forward_lm(ids)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), lab.view(-1),
                                   ignore_index=-100, reduction="sum")
            tot += float(loss)
            n += _token_count(lab)
    return tot / max(n, 1)


class Reflector:
    """R(S_t, e_t): 在探针上量出各模块、连接、专家的实际作用"""

    def __init__(self, sim_tokens: int = 1024, micro_batch: int = 0):
        self.sim_tokens = sim_tokens
        self.micro_batch = micro_batch   # 每次前向 + 反向的序列数, 0 = 整批 (见 CovarianceConfig.probe_micro_batch)

    def reflect(self, model: nn.Module, batches: List[Dict[str, torch.Tensor]], device) -> Dict[str, Any]:
        L = len(model.decoder_layers)
        links = getattr(model, "covariant_links", None)
        acc = {"loss": 0.0, "tokens": 0,
               "attn": [0.0] * L, "auto": [0.0] * L, "ffn": [0.0] * L,
               "experts": [None] * L, "link_g": None, "link_c": None}
        with _probe_mode(model):
            for b in _micro_batches(batches, self.micro_batch):
                ids, lab = b["input_ids"].to(device), b["labels"].to(device)
                ntok = _token_count(lab)
                if ntok == 0:
                    continue
                attn_out, ffn_io = [None] * L, [None] * L
                hooks = []
                for i, layer in enumerate(model.decoder_layers):
                    hooks.append(layer.self_attn.register_forward_hook(
                        lambda m, a, o, i=i: attn_out.__setitem__(i, o[0])))
                    hooks.append(layer.ffn.register_forward_hook(
                        lambda m, a, o, i=i: ffn_io.__setitem__(i, (a[0], o[0]))))
                try:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        logits = model.forward_lm(ids)
                    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), lab.view(-1),
                                           ignore_index=-100, reduction="sum") / max(ntok, 1)
                finally:
                    for h in hooks:
                        h.remove()
                autos = [layer.self_attn._cov_auto if layer.self_attn.use_autopoietic else None
                         for layer in model.decoder_layers]
                targets = attn_out + [a for a in autos if a is not None] + [io[1] for io in ffn_io]
                if links is not None and links.last_c is not None:
                    targets.append(links.last_c)
                grads = torch.autograd.grad(loss, targets, allow_unused=True)
                gi = iter(grads)
                w = ntok
                for i in range(L):
                    acc["attn"][i] += w * _taylor(attn_out[i], next(gi))
                for i in range(L):
                    if autos[i] is not None:
                        acc["auto"][i] += w * _taylor(autos[i], next(gi))
                ffn_grads = []
                for i in range(L):
                    g = next(gi)
                    ffn_grads.append(g)
                    acc["ffn"][i] += w * _taylor(ffn_io[i][1], g)
                if links is not None and links.last_c is not None:
                    g = next(gi)
                    g = torch.zeros_like(links.last_c) if g is None else g
                    acc["link_g"] = (acc["link_g"] if acc["link_g"] is not None else 0) + w * g.detach().float().cpu()
                    acc["link_c"] = links.last_c.detach().float().cpu()
                for i, layer in enumerate(model.decoder_layers):
                    if layer.ffn.use_moe and ffn_grads[i] is not None:
                        st = self._expert_stats(layer.ffn, ffn_io[i][0].detach(), ffn_grads[i].detach())
                        prev = acc["experts"][i]
                        acc["experts"][i] = st if prev is None else _merge_stats(prev, st)
                acc["loss"] += float(loss.detach()) * w
                acc["tokens"] += w
        n = max(acc["tokens"], 1)
        ev = {"loss": acc["loss"] / n,
              "attn": [v / n for v in acc["attn"]],
              "auto": [v / n for v in acc["auto"]],
              "ffn": [v / n for v in acc["ffn"]],
              "experts": acc["experts"],
              "autopoietic": [bool(l.self_attn.use_autopoietic) for l in model.decoder_layers]}
        if acc["link_g"] is not None:
            ev["link_g"] = (acc["link_g"] / n).tolist()
            ev["link_c"] = acc["link_c"].tolist()
            ev["link_mask"] = links.mask.detach().cpu().tolist()
        return ev

    @torch.no_grad()
    def _expert_stats(self, ffn: nn.Module, x: torch.Tensor, g: torch.Tensor) -> Dict[str, Any]:
        """负载 (选中次数)、路由份额、路由概率、一阶 Taylor 重要度、两两输出余弦相似度"""
        D = x.size(-1)
        xf = x.reshape(-1, D).float()  # 专家权重是 fp32, 探针前向在 bf16 autocast 下
        gf = g.reshape(-1, D).float()
        N = xf.size(0)
        r = ffn.router
        logits = r.gate(xf).float()
        probs = logits.softmax(-1)
        k = ffn.top_k
        topv, topi = logits.topk(k, dim=-1)
        w = topv.softmax(-1)
        E = len(ffn.experts)
        load, share, imp = [], [], []
        for e in range(E):
            sel = (topi == e)
            rows = sel.any(-1)
            load.append(float(sel.sum()) / (N * k))
            # 路由权重份额: 专家 e 实际承担的输出比例 (Σ 份额 = 1)。top_k ≥ E 时每个专家都被选中,
            # 选中次数 (load) 恒为 1/E, 只有份额能反映路由器的偏好
            share.append(float((w * sel).sum()) / N)
            if rows.any():
                we = (w * sel).sum(-1)[rows]
                out = ffn.experts[e](xf[rows]).float()
                imp.append(abs(float((we.unsqueeze(-1) * out * gf[rows]).sum())) / N)
            else:
                imp.append(0.0)
        m = min(self.sim_tokens, N)
        idx = torch.linspace(0, N - 1, m, device=xf.device).long()
        outs = torch.stack([F.normalize(ffn.experts[e](xf[idx]).float(), dim=-1) for e in range(E)])
        sim = torch.einsum("aid,bid->ab", outs, outs) / m
        sh = torch.tensor(share).clamp_min(1e-9)
        ent = float(-(sh * sh.log()).sum()) / math.log(E)
        return {"n": N, "load": load, "share": share, "prob": probs.mean(0).tolist(), "imp": imp,
                "sim": sim.cpu().tolist(), "load_entropy": ent}


def _taylor(y: Optional[torch.Tensor], g: Optional[torch.Tensor]) -> float:
    if y is None or g is None:
        return 0.0
    return abs(float((y.detach().float() * g.detach().float()).sum()))


def _merge_stats(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    na, nb = a["n"], b["n"]
    f = lambda x, y: [(na * u + nb * v) / (na + nb) for u, v in zip(x, y)]
    return {"n": na + nb, "load": f(a["load"], b["load"]), "share": f(a["share"], b["share"]),
            "prob": f(a["prob"], b["prob"]),
            "imp": f(a["imp"], b["imp"]),
            "sim": [f(ra, rb) for ra, rb in zip(a["sim"], b["sim"])],
            "load_entropy": (na * a["load_entropy"] + nb * b["load_entropy"]) / (na + nb)}


# ============================================================================
# C: 协变算子
# ============================================================================

@dataclass
class Change:
    level: str            # "inter" (模块间) / "boundary" (边界)
    op: str
    target: Tuple
    reason: str
    preserving: bool      # 是否 (近似) 不改变函数
    cost: float           # 相对计算量增量 (负数 = 减少)
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.op}:{self.target}"


def _ffn_share(model: nn.Module) -> float:
    """一个 dense FFN 占全模型每 token 计算量 (按参与计算的非嵌入参数) 的比例"""
    layer = model.decoder_layers[0]
    attn = sum(p.numel() for n, p in layer.self_attn.named_parameters() if not n.startswith("auto_"))
    d, hidden, _ = _ffn_dims(layer.ffn)
    ffn = 3 * d * hidden
    return ffn / ((attn + ffn) * len(model.decoder_layers))


class CovarianceOperator:
    """依据反思结果提出结构改动 (按优先级排好, 控制器取第一个不在冷却期的执行)"""

    def __init__(self, cfg: CovarianceConfig):
        self.cfg = cfg

    def intra(self, model: nn.Module, ev: Dict[str, Any]) -> List[Dict[str, Any]]:
        """模块内协变: 路由器噪声随路由份额的熵调整 (份额集中 → 加噪声探索; 已很均匀 → 减噪声)"""
        out = []
        for i, layer in enumerate(model.decoder_layers):
            st = ev["experts"][i]
            if not layer.ffn.use_moe or st is None or not getattr(layer.ffn.router, "noisy_gating", False):
                continue
            r = layer.ffn.router
            old = float(r.noise_std)
            if st["load_entropy"] < 0.6:
                new = min(old * 1.5, 2.0)
            elif st["load_entropy"] > 0.95:
                new = max(old * 0.8, 0.1)
            else:
                continue
            if abs(new - old) > 1e-9:
                r.noise_std = new
                out.append({"layer": i, "noise_std": [old, new], "load_entropy": st["load_entropy"]})
        return out

    def propose(self, model: nn.Module, ev: Dict[str, Any]) -> List[Change]:
        cfg = self.cfg
        L = len(model.decoder_layers)
        props: List[Change] = []
        share = _ffn_share(model)
        total_experts = sum(len(l.ffn.experts) if l.ffn.use_moe else 1 for l in model.decoder_layers)

        # 1. 边界·合并: 输出几乎相同的专家
        for i, layer in enumerate(model.decoder_layers):
            st = ev["experts"][i]
            if not layer.ffn.use_moe or st is None:
                continue
            E = len(st["share"])
            best = None
            for a in range(E):
                for b in range(a + 1, E):
                    s = st["sim"][a][b]
                    if s > cfg.merge_sim and (best is None or s > best[0]):
                        best = (s, a, b)
            if best and E > 2:
                s, a, b = best
                # top_k 不变, 每 token 计算量不变 (cost=0), 只减参数
                props.append(Change("boundary", "merge", (i, a, b),
                                    f"第{i}层专家{a}/{b}输出余弦 {s:.3f} > {cfg.merge_sim}", False, 0.0,
                                    {"share": [st["share"][a], st["share"][b]]}))

        # 2. 边界·裁剪: 闲置专家
        for i, layer in enumerate(model.decoder_layers):
            st = ev["experts"][i]
            if not layer.ffn.use_moe or st is None:
                continue
            E = len(st["share"])
            if E <= 2:
                continue
            e = min(range(E), key=lambda k: st["share"][k])
            if st["share"][e] < cfg.prune_load / E:
                props.append(Change("boundary", "prune", (i, e),
                                    f"第{i}层专家{e}份额 {st['share'][e]:.4f} < {cfg.prune_load}/{E}", False, 0.0))

        # 3. 模块间·开启连接: ∂L/∂c 大的关闭连接 (系数从 0 开始, 不改变函数)
        if "link_g" in ev:
            g, mask = ev["link_g"], ev["link_mask"]
            diag = sorted(abs(g[k][k]) for k in range(L + 1))
            ref = diag[len(diag) // 2]
            best = None
            floor = max(cfg.enable_ratio * ref, cfg.enable_min_abs)
            for r in range(L + 1):
                for c in range(r):
                    if mask[r][c] == 0 and abs(g[r][c]) >= floor:
                        if best is None or abs(g[r][c]) > best[0]:
                            best = (abs(g[r][c]), r, c)
            if best:
                v, r, c = best
                props.append(Change("inter", "link_on", (r, c),
                                    f"连接 h{c}→第{r}行 |∂L/∂c|={v:.3e} ≥ {cfg.enable_ratio}×对角中位数 {ref:.3e}",
                                    True, 0.0))
            # 4. 模块间·关闭连接
            cc = ev["link_c"]
            for r in range(L + 1):
                for c in range(r):
                    if mask[r][c] == 1 and abs(cc[r][c]) < cfg.prune_coef and abs(cc[r][c] * g[r][c]) < 1e-4:
                        props.append(Change("inter", "link_off", (r, c),
                                            f"连接 h{c}→第{r}行 系数 {cc[r][c]:+.4f} 与贡献都接近 0", False, 0.0))

        # 5. 边界·拆分: 过载专家 / 最被依赖的 dense FFN
        if total_experts < cfg.max_total_experts:
            for i, layer in enumerate(model.decoder_layers):
                st = ev["experts"][i]
                if layer.ffn.use_moe and st is not None:
                    E = len(st["share"])
                    if E >= cfg.max_experts:
                        continue
                    e = max(range(E), key=lambda k: st["share"][k])
                    if st["share"][e] > cfg.split_load / E:
                        props.append(Change("boundary", "split", (i, e),
                                            f"第{i}层专家{e}份额 {st['share'][e]:.3f} > {cfg.split_load}/{E}",
                                            False, 0.0))  # top_k 不变, 计算量不变
            if cfg.upcycle:
                dense = [i for i, l in enumerate(model.decoder_layers) if not l.ffn.use_moe]
                if dense:
                    i = max(dense, key=lambda k: ev["ffn"][k])
                    others = [ev["attn"][i]] + ([ev["auto"][i]] if ev["autopoietic"][i] else [])
                    if ev["ffn"][i] >= max(others):
                        # top-2 / 2 专家: 这一层 FFN 计算量翻倍
                        props.append(Change("boundary", "upcycle", (i,),
                                            f"第{i}层 FFN 重要度 {ev['ffn'][i]:.3e} 在 dense 层中最高且高于本层注意力",
                                            True, share))

        # 6. 边界·关闭自生成分支
        for i in range(L):
            if ev["autopoietic"][i] and ev["auto"][i] < cfg.auto_off_ratio * ev["attn"][i]:
                props.append(Change("boundary", "auto_off", (i,),
                                    f"第{i}层自生成分支重要度 {ev['auto'][i]:.3e} < {cfg.auto_off_ratio}×注意力 {ev['attn'][i]:.3e}",
                                    False, 0.0))
        return props


# ============================================================================
# 控制器: 反思 → 协变 → 复评 → 接受 / 继续观察 / 回退
# ============================================================================

@dataclass
class _Pending:
    change: Change
    step: int
    review_at: int
    loss_before: float
    loss_after: float
    tau: float                     # 改动时的累计学习率 Στ
    trend: Tuple[float, float]     # 改动前趋势: (∂L/∂τ, ∂L/∂lnτ), 见 _trend
    undo: Callable[[], None]
    extended: bool = False


def _lin_slope(xs: List[float], ys: List[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


class CovarianceController:
    def __init__(self, model: nn.Module, cfg: CovarianceConfig, output_dir: str,
                 group_for: Callable[[str], int], device, logger=None,
                 on_structure_change: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.group_for = group_for
        self.logger = logger
        self.on_structure_change = on_structure_change
        self.reflector = Reflector(micro_batch=cfg.probe_micro_batch)
        self.operator = CovarianceOperator(cfg)
        self.probes: List[Dict[str, torch.Tensor]] = []
        self.history: List[Tuple[int, float, float]] = []   # (step, 累计学习率 τ, 探针损失), 当前结构下的反思
        self.tau = 0.0                                       # 累计学习率 τ = Σ lr (每个优化器步累加)
        self.pending: Optional[_Pending] = None
        self.tabu: Dict[str, int] = {}               # change.key → 解禁的反思序号
        self.n_reflect = 0
        self.n_vanish = 0                            # 连续几次反思梯度消失
        self.alarm: Optional[Dict[str, Any]] = None  # 报警后由训练循环决定停不停
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.log_path = os.path.join(output_dir, "covariance_log.jsonl")
        os.makedirs(output_dir, exist_ok=True)

    # ---- 探针 ----
    def want_probe(self) -> bool:
        return len(self.probes) < self.cfg.probe_batches

    def add_probe(self, batch: Dict[str, torch.Tensor]) -> None:
        self.probes.append({"input_ids": batch["input_ids"].detach().cpu().clone(),
                            "labels": batch["labels"].detach().cpu().clone()})

    # ---- 记录 ----
    def _log(self, rec: Dict[str, Any]) -> None:
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.logger is not None and rec.get("event") != "reflect":
            self.logger.info(f"[协变] {json.dumps({k: v for k, v in rec.items() if k != 'evidence'}, ensure_ascii=False)}")

    def _structure_changed(self) -> None:
        if self.on_structure_change is not None:
            spec = get_structure(self.model)
            if self.pending is not None:
                # 检查点在观察期内保存时, 续训会把这个改动当作既成结构 (旧模块已不在检查点里, 无法回退)
                spec["pending"] = {"op": self.pending.change.op, "target": list(self.pending.change.target),
                                   "step": self.pending.step, "review_at": self.pending.review_at}
            self.on_structure_change(spec)

    def _trend(self) -> Tuple[float, float]:
        """不做改动时探针损失的趋势: 用当前结构最近 3 次反思, 分别对 τ 和 ln τ 做线性拟合 (上升视为 0)。

        τ = 累计学习率。按步数直线外推忽略了学习率衰减和损失越降越慢, 会系统性地高估 "不改结构时" 的下降,
        使复评偏向回退 (B200 stage1 回测: 预测 500 步后的偏差 +0.12 nats)。对 τ 线性仍不计减速, 偏乐观;
        对 ln τ 线性减速过快, 偏悲观; 复评取两者的中点 (同一回测偏差 −0.002, RMSE 0.06)。
        """
        h = self.history[-3:]
        if len(h) < 2:
            return 0.0, 0.0
        ys = [l for _, _, l in h]
        return (min(0.0, _lin_slope([t for _, t, _ in h], ys)),
                min(0.0, _lin_slope([math.log(max(t, 1e-12)) for _, t, _ in h], ys)))

    def _expected(self, p: "_Pending") -> Tuple[float, float, float]:
        """不改结构时, 此刻探针损失的预期: (中点, 对 τ 线性外推, 对 ln τ 线性外推)"""
        b_tau, b_ln = p.trend
        e_tau = p.loss_before + b_tau * (self.tau - p.tau)
        e_ln = p.loss_before + b_ln * (math.log(max(self.tau, 1e-12)) - math.log(max(p.tau, 1e-12)))
        return 0.5 * (e_tau + e_ln), e_tau, e_ln

    # ---- 主入口: 每个优化器步之后调用 ----
    def on_step(self, step: int, optimizer: torch.optim.Optimizer) -> None:
        self.tau += float(optimizer.param_groups[0]["lr"])
        if not self.probes:
            return
        if self.pending is not None:
            if step >= self.pending.review_at:
                self._review(step, optimizer)
            return
        if step % self.cfg.interval != 0:
            return
        self._reflect_and_act(step, optimizer)

    def _reflect_and_act(self, step: int, optimizer) -> None:
        self.n_reflect += 1
        ev = self.reflector.reflect(self.model, self.probes, self.device)
        self.history.append((step, self.tau, ev["loss"]))
        intra = self.operator.intra(self.model, ev)
        self._log({"event": "reflect", "step": step, "loss": ev["loss"], "evidence": ev, "intra": intra})
        self._check_vanish(step, ev)
        if intra:
            self._log({"event": "intra", "step": step, "level": "intra", "changes": intra})
            self._structure_changed()
        if step < self.cfg.warmup_steps or len(self.history) < self.cfg.min_history:
            return
        for ch in self.operator.propose(self.model, ev):
            if self.tabu.get(ch.key, 0) > self.n_reflect:
                continue
            self._apply(step, ch, ev["loss"], optimizer)
            break

    def _check_vanish(self, step: int, ev: Dict[str, Any]) -> None:
        """各层输入的对角 |∂L/∂c| = |<∂L/∂x_i, x_i>|: 中位数接近 0 说明梯度传不到这些层。
        不看第 0 行 (词嵌入) 和最后一行 (输出前有归一化, 对缩放不敏感, 恒接近 0)。"""
        g = ev.get("link_g")
        if self.cfg.vanish_alarm <= 0 or g is None or len(g) < 3:
            return
        diag = sorted(abs(g[i][i]) for i in range(1, len(g) - 1))
        med = diag[len(diag) // 2]
        self.n_vanish = self.n_vanish + 1 if med < self.cfg.vanish_alarm else 0
        if self.n_vanish >= self.cfg.vanish_patience and self.alarm is None:
            self.alarm = {"event": "alarm", "step": step, "kind": "gradient_vanish", "median_diag_grad": med,
                          "threshold": self.cfg.vanish_alarm, "consecutive": self.n_vanish,
                          "diag": [abs(g[i][i]) for i in range(len(g))]}
            self._log(self.alarm)
            if self.logger is not None:
                self.logger.error(f"[协变] 梯度消失: 连续 {self.n_vanish} 次反思, 各层输入的对角 |∂L/∂c| 中位数 "
                                  f"{med:.1e} < {self.cfg.vanish_alarm:.0e}, 底层基本学不到东西")

    def _apply(self, step: int, ch: Change, loss_before: float, optimizer) -> None:
        model = self.model
        undo = self._execute(ch)
        sync_optimizer(optimizer, model, self.group_for)
        self._structure_changed()
        loss_after = probe_loss(model, self.probes, self.device, self.cfg.probe_micro_batch)
        rec = {"event": "apply", "step": step, "level": ch.level, "op": ch.op, "target": list(ch.target),
               "reason": ch.reason, "loss_before": loss_before, "loss_after": loss_after,
               "cost": ch.cost, "structure": get_structure(model)}
        if loss_after - loss_before > self.cfg.immediate_tol:
            undo()
            sync_optimizer(optimizer, model, self.group_for)
            self._structure_changed()
            self.tabu[ch.key] = self.n_reflect + self.cfg.tabu_reflections + 1
            rec["decision"] = "rollback_immediate"
            self._log(rec)
            return
        rec["decision"] = "pending"
        self._log(rec)
        self.pending = _Pending(ch, step, step + self.cfg.review_steps, loss_before, loss_after,
                                self.tau, self._trend(), undo)
        self._structure_changed()

    def _review(self, step: int, optimizer) -> None:
        p = self.pending
        loss_now = probe_loss(self.model, self.probes, self.device, self.cfg.probe_micro_batch)
        expected, e_tau, e_ln = self._expected(p)
        required = self.cfg.cost_coef * max(p.change.cost, 0.0)
        margin = loss_now - (expected - required)
        rec = {"event": "review", "step": step, "op": p.change.op, "target": list(p.change.target),
               "loss_before": p.loss_before, "loss_now": loss_now, "expected": expected,
               "expected_tau": e_tau, "expected_ln_tau": e_ln, "trend": list(p.trend),
               "required_gain": required, "margin": margin}
        if margin <= 0:
            rec["decision"] = "accept"
            self.pending = None
            self._structure_changed()
            self.history = [(step, self.tau, loss_now)]  # 结构变了, 趋势从新结构重新估计
        elif margin <= self.cfg.review_tol and not p.extended:
            rec["decision"] = "extend"
            p.extended = True
            p.review_at = step + self.cfg.review_steps
        else:
            p.undo()
            self.pending = None
            sync_optimizer(optimizer, self.model, self.group_for)
            self._structure_changed()
            self.tabu[p.change.key] = self.n_reflect + self.cfg.tabu_reflections + 1
            rec["decision"] = "rollback"
            rec["loss_after_rollback"] = probe_loss(self.model, self.probes, self.device, self.cfg.probe_micro_batch)
            self.history = [(step, self.tau, rec["loss_after_rollback"])]
        self._log(rec)

    # ---- 执行一个改动, 返回撤销函数 ----
    def _execute(self, ch: Change) -> Callable[[], None]:
        model = self.model
        if ch.op in ("link_on", "link_off"):
            links = model.covariant_links
            r, c = ch.target
            old_mask = links.mask.detach().clone()
            old_coef = links.coef.detach().clone()
            (links.enable if ch.op == "link_on" else links.disable)(r, c)

            def undo():
                with torch.no_grad():
                    links.mask.copy_(old_mask)
                    links.coef.copy_(old_coef)
                links.refresh()
            return undo
        if ch.op == "auto_off":
            attn = model.decoder_layers[ch.target[0]].self_attn
            attn.use_autopoietic = False

            def undo():
                attn.use_autopoietic = True
            return undo
        layer = model.decoder_layers[ch.target[0]]
        old = layer.ffn
        if ch.op == "upcycle":
            new = upcycle_dense(old, noise_std=1.0, gen=self.gen)
        elif ch.op == "split":
            new = split_expert(old, ch.target[1], self.gen)
        elif ch.op == "merge":
            wa, wb = ch.info.get("share", [1.0, 1.0])
            new = merge_experts(old, ch.target[1], ch.target[2], wa, wb)
        elif ch.op == "prune":
            new = prune_expert(old, ch.target[1])
        else:
            raise ValueError(f"未知协变操作: {ch.op}")
        layer.ffn = new

        def undo():
            layer.ffn = old
        return undo
