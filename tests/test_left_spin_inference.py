"""左旋平滑: 推理时也做平滑 (之前推理跳过, 和训练不是同一个模型); 历史状态推理时冻结、随检查点保存。"""
import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration  # noqa: E402
from apt.model.layers.left_spin_smooth import LeftSpinResidual, LeftSpinStep  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=0, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0, decoder_only_weights=True, use_cross_attn=False,
            use_autopoietic=False)


def warm(m, steps=3, seed=1):
    """训练模式跑几步前向, 让历史状态有值"""
    m.train()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _ in range(steps):
            m.forward_lm(torch.randint(3, 60, (2, 16), generator=g))


def build(seed=0):
    torch.manual_seed(seed)
    return APTModel(APTModelConfiguration(**BASE))


def states(m):
    return {k: v.clone() for k, v in m.state_dict().items() if k.endswith(("phi_prev", "delta_prev"))}


def test_inference_matches_training_path():
    """同样的历史状态下, eval 输出 = train 输出 (dropout=0): 推理不再跳过平滑"""
    m = build()
    warm(m)
    x = torch.randint(3, 60, (2, 20))
    m.eval()
    with torch.no_grad():
        ev = m.forward_lm(x)
    m.train()
    with torch.no_grad():
        tr = m.forward_lm(x)  # 用更新前的状态计算, 和 eval 相同
    assert torch.allclose(ev, tr, atol=1e-6)


def test_smoothing_actually_applied_at_inference():
    """把缓冲强度调大, eval 输出要和普通残差 (u + Δu) 不同"""
    step = LeftSpinStep(alpha=2.0, tau=0.0, beta=1.0).eval()
    u, du = torch.randn(2, 5, 8), torch.randn(2, 5, 8) * 3
    out, stats = step(u, du)
    assert stats["smoothed"] and (out - (u + du)).abs().max() > 1e-3


def test_eval_does_not_change_state_or_depend_on_order():
    m = build()
    warm(m)
    m.eval()
    before = states(m)
    counts = [int(r.total_steps) for r in m.modules() if isinstance(r, LeftSpinResidual)]
    a, b = torch.randint(3, 60, (2, 20)), torch.randint(3, 60, (2, 20))
    with torch.no_grad():
        oa1 = m.forward_lm(a)
        m.forward_lm(b)
        oa2 = m.forward_lm(a)
    assert torch.equal(oa1, oa2)
    after = states(m)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert counts == [int(r.total_steps) for r in m.modules() if isinstance(r, LeftSpinResidual)]


def test_state_saved_and_restored():
    m = build()
    warm(m)
    sd = m.state_dict()
    assert any(k.endswith("delta_prev") and float(v) > 0 for k, v in sd.items())
    m2 = build(seed=5)
    m2.load_state_dict(sd)  # strict
    m.eval(); m2.eval()
    x = torch.randint(3, 60, (1, 12))
    with torch.no_grad():
        assert torch.equal(m.forward_lm(x), m2.forward_lm(x))


def test_old_checkpoint_without_state_loads():
    """2026-02 之后到这次修复之前的检查点不存这两个状态: strict 加载不报错, 状态为 0, 推理不计加速度项"""
    m = build()
    warm(m)
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith(("phi_prev", "delta_prev"))}
    m2 = build(seed=5)
    m2.load_state_dict(sd)
    assert all(float(v) == 0 for v in states(m2).values())
    m2.eval()
    with torch.no_grad():
        assert torch.isfinite(m2.forward_lm(torch.randint(3, 60, (1, 12)))).all()


def test_old_checkpoint_with_high_dim_state_is_folded():
    step = LeftSpinStep()
    step.load_state_dict({"alpha": torch.tensor(0.5), "tau": torch.tensor(0.3),
                          "phi_prev": torch.full((2, 7), 0.25), "delta_prev": torch.full((2, 7, 4), 2.0)})
    assert step.phi_prev.shape == () and float(step.phi_prev) == pytest.approx(0.25)
    assert float(step.delta_prev) == pytest.approx(2.0)


def test_no_history_means_no_acceleration_term_at_inference():
    step = LeftSpinStep().eval()
    u, du = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    s0 = step.compute_spike_strength(u, du, step.delta_prev)
    d = du.norm(dim=-1) / (step.eps + u.norm(dim=-1))
    assert torch.allclose(s0, step.w1 * d)  # delta_prev=0 → a 不计入
