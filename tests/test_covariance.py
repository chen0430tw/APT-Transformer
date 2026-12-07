"""协变 (apt/model/layers/covariance.py) 的单元测试: 用一个很小的 APT 模型在 CPU 上跑。

覆盖:
  - 层间连接 (K): 只开对角时与原模型逐位相同; 新开的连接从 0 开始不改变函数, 但有梯度
  - 边界 (B): dense→MoE 升级 / 拆分 / 合并 / 裁剪 后的形状与函数近似保持
  - 结构保存 → 新模型按结构恢复 → 权重严格加载, 输出逐位相同
  - 优化器同步: 复用参数保留 AdamW 状态, 被替换的参数连同状态删除, 参数组数不变
  - 反思 (R): 证据字段齐全且有限; 探针模式结束后恢复训练状态和左旋平滑缓冲
  - 控制器: 改动 → 立刻复评回退 / 延迟复评接受, 记录写入 covariance_log.jsonl
"""
import json
import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from apt.model.layers.covariance import (  # noqa: E402
    Change, CovarianceConfig, CovarianceController, Reflector, apply_structure, enable_links,
    get_structure, load_covariant_state, merge_experts, probe_loss, prune_expert, split_expert,
    sync_optimizer, upcycle_dense,
)
from apt.trainops.scripts.pretrain_quickcook import create_model  # noqa: E402

V, D, H, L, T = 97, 64, 4, 3, 24
CPU = torch.device("cpu")


def _model(seed=0):
    torch.manual_seed(seed)
    m = create_model("apt", V, D, H, L, 64)
    m.eval()
    return m


def _batch(seed=1, b=2):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (b, T), generator=g)
    return {"input_ids": ids, "labels": ids.clone()}


def _logits(m, ids):
    with torch.no_grad():
        return m.forward_lm(ids).float()


def _lm_loss(m, batch):
    logits = m.forward_lm(batch["input_ids"])
    loss = F.cross_entropy(logits.float().view(-1, V), batch["labels"].view(-1))
    aux = getattr(m, "last_aux_loss", None)
    if isinstance(aux, torch.Tensor) and aux.requires_grad:
        loss = loss + aux
    return loss


def _trainable(m):
    return [p for p in m.parameters() if p.requires_grad]


def _groups(model):
    """与 QuickCookTrainer 相同: 只收 requires_grad 的参数 (APT 的左旋 α/τ 是冻结的), 分 decay / no_decay 两组"""
    return [{"params": [p for n, p in model.named_parameters() if "bias" not in n and p.requires_grad]},
            {"params": [p for n, p in model.named_parameters() if "bias" in n and p.requires_grad],
             "weight_decay": 0.0}]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


# ---------------------------------------------------------------- K: 层间连接

def test_identity_links_bit_exact():
    m = _model()
    ids = _batch()["input_ids"]
    ref = _logits(m, ids)
    links = enable_links(m)
    assert links.coef.shape == (L + 1, L + 1)
    assert torch.equal(_logits(m, ids), ref)


def test_link_on_preserves_function_and_gets_grad():
    m = _model()
    b = _batch()
    ref = _logits(m, b["input_ids"])
    links = enable_links(m)
    links.enable(2, 0)          # 第 2 层输入额外读嵌入 h0
    links.enable(L, 1)          # 最终 norm 额外读第 1 层输出
    assert links.active[2] == [0, 2] and links.active[L] == [1, L]
    assert torch.equal(_logits(m, b["input_ids"]), ref)
    m.train()
    _lm_loss(m, b).backward()
    g = links.coef.grad
    assert g[2, 0].abs() > 0 and g[L, 1].abs() > 0
    # mask=0 的位置不参与前向, 梯度为 0
    assert g[2, 1] == 0
    with pytest.raises(ValueError):
        links.disable(1, 1)
    links.disable(2, 0)
    assert links.active[2] == [2]


def test_closed_links_get_probe_gradient_and_propose_link_on():
    """真实反思 → propose 的整条链: 关闭连接在探针里有梯度, 探针前向输出不变, propose 能给出 link_on"""
    from apt.model.layers.covariance import CovarianceOperator, _probe_mode
    m = _model()
    ids = _batch()["input_ids"]
    links = enable_links(m)
    ref = _logits(m, ids)
    with _probe_mode(m):
        assert torch.equal(_logits(m, ids), ref)       # 关闭的来源以 c=0 接入, 函数不变
    ev = Reflector().reflect(m, [_batch(1), _batch(2)], CPU)
    props = CovarianceOperator(CovarianceConfig(enable_ratio=0.0)).propose(m, ev)
    on = [p for p in props if p.op == "link_on"]
    assert on, [p.op for p in props]
    r, c = on[0].target
    assert c < r and ev["link_mask"][r][c] == 0
    assert abs(ev["link_g"][r][c]) == max(abs(ev["link_g"][i][j]) for i in range(L + 1) for j in range(i))
    links.enable(r, c)
    assert torch.equal(_logits(m, ids), ref)


# ---------------------------------------------------------------- B: 边界操作

def test_upcycle_split_merge_prune():
    m = _model()
    ids = _batch()["input_ids"]
    ref = _logits(m, ids)
    gen = torch.Generator().manual_seed(0)
    layer = m.decoder_layers[1]

    layer.ffn = upcycle_dense(layer.ffn, noise_std=1.0, gen=gen)
    m.eval()
    assert layer.ffn.use_moe and len(layer.ffn.experts) == 2 and layer.ffn.top_k == 2
    assert _rel(_logits(m, ids), ref) < 1e-3          # (f(W+ε)+f(W−ε))/2 ≈ f(W)

    before = _logits(m, ids)
    layer.ffn = split_expert(layer.ffn, 0, gen)
    m.eval()
    assert len(layer.ffn.experts) == 3
    assert layer.ffn.router.gate.weight.shape == (3, D)
    assert layer.ffn.router.noise_linear.weight.shape == (3, D)
    # 路由行复制 → 专家 0 与新专家同分, top-2 选出的组合变了, 只要求输出量级接近
    assert _rel(_logits(m, ids), before) < 0.05

    # 合并两个完全相同的专家 = 原专家, 函数不变 (top-2 在 2 个专家上时)
    ffn = layer.ffn
    ffn.experts[2].load_state_dict(ffn.experts[1].state_dict())
    with torch.no_grad():
        ffn.router.gate.weight[2] = ffn.router.gate.weight[1]
    merged = merge_experts(ffn, 1, 2, 0.3, 0.7)
    assert len(merged.experts) == 2
    for p, q in zip(merged.experts[1].parameters(), ffn.experts[1].parameters()):
        assert torch.allclose(p, q, atol=1e-6)
    assert merged.experts[1] is not ffn.experts[1]    # 合并产生新对象
    assert merged.experts[0] is ffn.experts[0]        # 其余专家原样复用

    pruned = prune_expert(ffn, 2)
    assert len(pruned.experts) == 2 and pruned.router.gate.weight.shape == (2, D)
    with pytest.raises(ValueError):
        prune_expert(pruned, 0)                       # 最少 2 个专家


# ---------------------------------------------------------------- 结构保存 / 恢复

def _mutated_model():
    m = _model()
    gen = torch.Generator().manual_seed(3)
    links = enable_links(m)
    links.enable(2, 0)
    with torch.no_grad():
        links.coef[2, 0] = 0.25
    m.decoder_layers[0].ffn = upcycle_dense(m.decoder_layers[0].ffn, 1.0, gen)
    m.decoder_layers[0].ffn = split_expert(m.decoder_layers[0].ffn, 1, gen)
    m.decoder_layers[0].ffn.router.noise_std = 0.7
    m.decoder_layers[2].self_attn.use_autopoietic = False
    m.eval()
    return m


def test_structure_roundtrip_strict():
    m = _mutated_model()
    spec = get_structure(m)
    assert spec["layers"][0] == {"ffn": "moe", "num_experts": 3, "top_k": 2, "shared_expert": False,
                                 "noisy_gating": True, "noise_std": 0.7, "autopoietic": True}
    assert spec["layers"][2]["autopoietic"] is False and spec["links"][2][0] == 1.0
    ckpt = {"model_config": {"covariance_structure": json.loads(json.dumps(spec))},
            "model_state_dict": {"_orig_mod." + k: v.clone() for k, v in m.state_dict().items()}}
    fresh = _model(seed=123)
    load_covariant_state(fresh, ckpt, strict=True)
    fresh.eval()
    assert get_structure(fresh) == spec
    assert fresh.covariant_links.active == m.covariant_links.active
    ids = _batch()["input_ids"]
    assert torch.equal(_logits(fresh, ids), _logits(m, ids))


def test_apply_structure_empty_is_noop():
    m = _model()
    apply_structure(m, None)
    assert not hasattr(m, "covariant_links") or m.covariant_links is None


# ---------------------------------------------------------------- 优化器同步

def test_sync_optimizer_keeps_state_of_reused_params():
    m = _model()
    m.train()
    opt = torch.optim.AdamW(_groups(m), lr=1e-3)
    _lm_loss(m, _batch()).backward()
    opt.step()
    opt.zero_grad()
    layer = m.decoder_layers[1]
    old_w = layer.ffn.dense_ffn.w12.weight
    old_exp_avg = opt.state[old_w]["exp_avg"].clone()
    n_groups = len(opt.param_groups)

    layer.ffn = upcycle_dense(layer.ffn, 1.0, torch.Generator().manual_seed(0))
    added, removed = sync_optimizer(opt, m, lambda n: 1 if "bias" in n else 0)
    assert len(opt.param_groups) == n_groups
    # 专家 0 就是原 dense 对象: 状态保留; 新增 = 专家 1 的参数 + 路由器 gate / noise
    assert layer.ffn.experts[0].w12.weight is old_w
    assert torch.equal(opt.state[old_w]["exp_avg"], old_exp_avg)
    n_expert = sum(1 for _ in layer.ffn.experts[1].parameters())
    assert added == n_expert + 2 and removed == 0
    ids_in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert {id(p) for p in _trainable(m)} == ids_in_opt

    _lm_loss(m, _batch(2)).backward()
    opt.step()                                    # 新结构能继续训练

    # 合并 → 被合并掉的专家参数连同状态一起删除
    m.decoder_layers[1].ffn = split_expert(layer.ffn, 0, torch.Generator().manual_seed(1))
    sync_optimizer(opt, m, lambda n: 0)
    gone = list(m.decoder_layers[1].ffn.experts[2].parameters())
    m.decoder_layers[1].ffn = merge_experts(m.decoder_layers[1].ffn, 1, 2, 0.5, 0.5)
    _, removed = sync_optimizer(opt, m, lambda n: 0)
    assert removed > 0
    assert all(p not in opt.state for p in gone)


# ---------------------------------------------------------------- R: 反思

def test_reflect_evidence_and_probe_mode_restores_state():
    m = _model()
    enable_links(m)
    m.decoder_layers[1].ffn = upcycle_dense(m.decoder_layers[1].ffn, 1.0, torch.Generator().manual_seed(0))
    m.train()
    bufs = {n: b.clone() for n, b in m.named_buffers()}
    ev = Reflector().reflect(m, [_batch(1), _batch(2)], CPU)
    assert m.training
    for n, b in m.named_buffers():
        assert torch.equal(b, bufs[n]), n
    assert math.isfinite(ev["loss"]) and ev["loss"] > 0
    for k in ("attn", "auto", "ffn"):
        assert len(ev[k]) == L and all(math.isfinite(v) and v >= 0 for v in ev[k])
    assert all(v > 0 for v in ev["attn"]) and all(v > 0 for v in ev["ffn"])
    assert ev["experts"][0] is None and ev["experts"][2] is None
    st = ev["experts"][1]
    assert len(st["load"]) == 2 and abs(sum(st["load"]) - 1) < 1e-6
    assert abs(sum(st["share"]) - 1) < 1e-5 and 0 <= st["load_entropy"] <= 1 + 1e-6
    assert len(st["sim"]) == 2 and st["sim"][0][1] > 0.99   # 刚升级的两个专家几乎相同
    assert len(ev["link_g"]) == L + 1 and ev["link_g"][L][L] != 0
    # 关闭的连接也要有梯度 (否则 propose 的 "开启连接" 永远不会触发); 上三角 (读未来层) 仍为 0
    assert all(ev["link_g"][r][c] != 0 for r in range(L + 1) for c in range(r))
    assert all(ev["link_g"][r][c] == 0 for r in range(L + 1) for c in range(r + 1, L + 1))
    assert ev["link_mask"][2][0] == 0 and ev["link_c"][2][0] == 0
    for layer in m.decoder_layers:
        assert layer.self_attn._cov_auto is None and not layer.self_attn._cov_capture
    assert m.covariant_links.last_c is None
    # 探针损失与反思的损失一致
    assert abs(probe_loss(m, [_batch(1), _batch(2)], CPU) - ev["loss"]) < 1e-4


def test_reflect_micro_batch_keeps_loss_and_link_grad(tmp_path):
    """反思分小批 (省显存): 损失、连接梯度、专家路由份额与整批相同; Taylor 重要度改为逐小批取绝对值, 仍有限且为正"""
    m = _model()
    enable_links(m)
    m.decoder_layers[1].ffn = upcycle_dense(m.decoder_layers[1].ffn, 1.0, torch.Generator().manual_seed(0))
    probes = [_batch(1, b=4), _batch(2, b=4)]
    full = Reflector().reflect(m, probes, CPU)
    for mb in (1, 3):                                       # 3: 最后一个小批不满
        ev = Reflector(micro_batch=mb).reflect(m, probes, CPU)
        assert abs(ev["loss"] - full["loss"]) < 1e-5
        assert torch.allclose(torch.tensor(ev["link_g"]), torch.tensor(full["link_g"]), rtol=1e-4, atol=1e-7)
        assert torch.allclose(torch.tensor(ev["experts"][1]["share"]), torch.tensor(full["experts"][1]["share"]),
                              atol=1e-5)
        for k in ("attn", "ffn"):
            assert all(math.isfinite(v) and v > 0 for v in ev[k])
        assert abs(probe_loss(m, probes, CPU, micro_batch=mb) - full["loss"]) < 1e-5
    # 控制器把配置传到反思
    ctrl = CovarianceController(m, CovarianceConfig(probe_micro_batch=2), str(tmp_path), lambda n: 0, CPU)
    assert ctrl.reflector.micro_batch == 2


# ---------------------------------------------------------------- 控制器

def _train_loop(m, ctrl, opt, steps, start=0):
    for s in range(start + 1, start + steps + 1):
        m.train()
        loss = _lm_loss(m, _batch(100 + s % 3))
        loss.backward()
        opt.step()
        opt.zero_grad()
        ctrl.on_step(s, opt)


def _controller(tmp_path, m, **kw):
    kw.setdefault("min_history", 1)   # 这些测试要在第一次反思就提改动
    cfg = CovarianceConfig(interval=2, warmup_steps=0, probe_batches=2, review_steps=2, **kw)
    opt = torch.optim.AdamW(_trainable(m), lr=1e-3)
    ctrl = CovarianceController(m, cfg, str(tmp_path), group_for=lambda n: 0, device=CPU)
    for i in range(cfg.probe_batches):
        assert ctrl.want_probe()
        ctrl.add_probe(_batch(50 + i))
    assert not ctrl.want_probe()
    return ctrl, opt


def _events(tmp_path):
    with open(tmp_path / "covariance_log.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_controller_immediate_rollback(tmp_path):
    m = _model()
    enable_links(m)
    ctrl, opt = _controller(tmp_path, m, immediate_tol=-1.0)   # 任何改动都判为变差 → 回退
    spec0 = get_structure(m)
    ctrl.operator.propose = lambda model, ev: [Change("boundary", "upcycle", (1,), "test", True, 0.1)]
    _train_loop(m, ctrl, opt, 2)
    assert get_structure(m) == spec0
    ev = [e for e in _events(tmp_path) if e["event"] == "apply"]
    assert ev and ev[0]["decision"] == "rollback_immediate"
    assert ev[0]["structure"]["layers"][1]["ffn"] == "moe"
    assert ctrl.tabu["upcycle:(1,)"] > ctrl.n_reflect
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in _trainable(m)}
    _train_loop(m, ctrl, opt, 2, start=2)                       # 冷却期内不再提出同一改动
    assert len([e for e in _events(tmp_path) if e["event"] == "apply"]) == 1


def test_controller_delayed_review_accept_and_rollback(tmp_path):
    changes = []
    m = _model()
    enable_links(m)
    ctrl, opt = _controller(tmp_path, m, cost_coef=0.0)
    ctrl.operator.propose = lambda model, ev: [Change("inter", "link_on", (2, 0), "test", True, 0.0)]
    ctrl.on_structure_change = changes.append
    _train_loop(m, ctrl, opt, 4)
    evs = _events(tmp_path)
    apply = [e for e in evs if e["event"] == "apply"]
    review = [e for e in evs if e["event"] == "review"]
    assert apply[0]["decision"] == "pending" and review
    assert review[0]["decision"] in ("accept", "extend", "rollback")
    assert changes and changes[0]["links"][2][0] == 1.0
    # 观察期内的结构描述带 pending (检查点此时保存, 续训会得到警告); 复评后清掉
    assert changes[1]["pending"]["op"] == "link_on" and changes[1]["pending"]["target"] == [2, 0]
    if review[0]["decision"] != "extend":
        assert "pending" not in changes[-1]
    # 训练损失在下降: 开连接不改变函数, 期望斜率 0, 复评应接受
    if review[0]["decision"] == "accept":
        assert m.covariant_links.mask[2, 0] == 1

    # 强制延迟复评失败: 要求很大的收益 → 回退, 连接关回去, 系数恢复
    m2 = _model()
    enable_links(m2)
    ctrl2, opt2 = _controller(tmp_path / "b", m2, cost_coef=100.0)
    ctrl2.operator.propose = lambda model, ev: [Change("inter", "link_on", (3, 1), "test", True, 1.0)]
    _train_loop(m2, ctrl2, opt2, 6)
    review2 = [e for e in _events(tmp_path / "b") if e["event"] == "review"]
    assert review2[-1]["decision"] == "rollback"
    assert m2.covariant_links.mask[3, 1] == 0 and m2.covariant_links.active[3] == [3]


def test_optimizer_state_roundtrip_after_structure_change():
    """改结构 + sync_optimizer 之后保存的 optimizer state, 在按结构恢复的新模型上加载后逐参数对得上"""
    m = _model()
    m.train()
    opt = torch.optim.AdamW(_groups(m), lr=1e-3)
    _lm_loss(m, _batch()).backward(); opt.step(); opt.zero_grad()
    gen = torch.Generator().manual_seed(0)
    enable_links(m)
    m.decoder_layers[0].ffn = upcycle_dense(m.decoder_layers[0].ffn, 1.0, gen)
    sync_optimizer(opt, m, lambda n: 1 if "bias" in n else 0)
    _lm_loss(m, _batch(2)).backward(); opt.step(); opt.zero_grad()
    ckpt = {"model_config": {"covariance_structure": get_structure(m)},
            "model_state_dict": m.state_dict(), "optimizer_state_dict": opt.state_dict()}

    fresh = _model(seed=9)
    load_covariant_state(fresh, ckpt, strict=True)
    opt2 = torch.optim.AdamW(_groups(fresh), lr=1e-3)
    opt2.load_state_dict(ckpt["optimizer_state_dict"])
    src = dict(m.named_parameters())
    hit = 0
    for n, p in fresh.named_parameters():
        if not p.requires_grad:
            continue
        a, b = opt2.state.get(p, {}), opt.state.get(src[n], {})
        assert a.keys() == b.keys(), n          # forward_lm 不用编码器和 cross-attention, 这些参数两边都没有状态
        if b:
            assert torch.equal(a["exp_avg"], b["exp_avg"]) and torch.equal(a["exp_avg_sq"], b["exp_avg_sq"]), n
            hit += 1
    assert hit > 0


def test_controller_waits_for_min_history(tmp_path):
    """当前结构下反思不到 min_history 次时不提改动 (复评的预期要有趋势可外推); τ 每步累加学习率"""
    m = _model()
    enable_links(m)
    ctrl, opt = _controller(tmp_path, m, min_history=3)
    calls = []
    ctrl.operator.propose = lambda model, ev: calls.append(1) or []
    _train_loop(m, ctrl, opt, 4)                  # 反思 2 次 (step 2, 4)
    assert not calls and len(ctrl.history) == 2
    _train_loop(m, ctrl, opt, 2, start=4)         # 第 3 次反思 (step 6) 才提
    assert calls == [1]
    assert abs(ctrl.tau - 6 * 1e-3) < 1e-12
    assert [round(t, 6) for _, t, _ in ctrl.history] == [0.002, 0.004, 0.006]


def test_review_expectation_tau_and_ln_tau(tmp_path):
    """复评的预期 = 对 τ 线性外推与对 ln τ 线性外推的中点; 损失上升的趋势按 0 计"""
    from apt.model.layers.covariance import _Pending
    m = _model()
    ctrl, _ = _controller(tmp_path, m)
    # L = 5 − 0.5·ln τ 的三个点: 对 ln τ 斜率 −0.5, 对 τ 斜率为这三点的最小二乘
    ctrl.history = [(s, t, 5 - 0.5 * math.log(t)) for s, t in ((100, 0.1), (200, 0.2), (300, 0.4))]
    b_tau, b_ln = ctrl._trend()
    assert abs(b_ln + 0.5) < 1e-9 and b_tau < 0
    p = _Pending(Change("inter", "link_on", (2, 0), "t", True, 0.0), 300, 400,
                 ctrl.history[-1][2], ctrl.history[-1][2], 0.4, (b_tau, b_ln), lambda: None)
    ctrl.tau = 0.8
    mid, e_tau, e_ln = ctrl._expected(p)
    assert abs(e_ln - (5 - 0.5 * math.log(0.8))) < 1e-9          # ln τ 模型在自己的曲线上外推准确
    assert abs(e_tau - (p.loss_before + b_tau * 0.4)) < 1e-9
    assert e_tau < e_ln and abs(mid - (e_tau + e_ln) / 2) < 1e-12  # 对 τ 线性不计减速, 预期下降更多
    ctrl.history = [(100, 0.1, 3.0), (200, 0.2, 3.1), (300, 0.3, 3.2)]
    assert ctrl._trend() == (0.0, 0.0)
