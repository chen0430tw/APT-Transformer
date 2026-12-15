"""左旋平滑用自己的 left_spin_alpha / left_spin_tau (之前误用注意力的 alpha / init_tau, 这两个配置项无效)。"""
import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=0, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0, decoder_only_weights=True, use_cross_attn=False)


def build(seed=0, **kw):
    torch.manual_seed(seed)
    return APTModel(APTModelConfiguration(**{**BASE, **kw}))


def spin_params(m):
    """(alpha, tau) 列表, 每个左旋平滑模块一项"""
    return [(float(mod.alpha), float(mod.tau)) for name, mod in m.named_modules()
            if name.endswith("left_spin") and hasattr(mod, "alpha")]


def test_left_spin_uses_own_params():
    m = build(alpha=0.05, init_tau=1.3, left_spin_alpha=0.2, left_spin_tau=0.7)
    ps = spin_params(m)
    assert len(ps) == 4  # 2 层 × (注意力 + FFN)
    assert all(a == pytest.approx(0.2) and t == pytest.approx(0.7) for a, t in ps)
    # 注意力的温度仍取 init_tau
    assert float(m.decoder_layers[0].self_attn.tau) == pytest.approx(1.3)


def test_attention_alpha_no_longer_leaks_into_left_spin():
    """改注意力的 alpha / init_tau 不再改变左旋平滑 (修复前这两个才是左旋真正用到的值)"""
    ps = spin_params(build(alpha=0.0008, init_tau=1.3))
    assert all(a == pytest.approx(0.1) and t == pytest.approx(1.0) for a, t in ps)


def test_default_config_unchanged():
    """默认配置下两组参数本来就相等 (0.1, 1.0), 前向逐位不变"""
    assert all(a == pytest.approx(0.1) and t == pytest.approx(1.0) for a, t in spin_params(build()))


def test_old_checkpoint_keeps_saved_values():
    """左旋的 alpha / tau 是不训练的 Parameter, 随 state_dict 保存。
    修复前按 alpha=0.0008 / init_tau=1.3 (CLI 的 APTConfig) 训练的检查点, 加载后仍用 0.0008 / 1.3, 输出不变"""
    old = build(alpha=0.0008, init_tau=1.3)
    for name, mod in old.named_modules():  # 模拟修复前: 左旋拿的是注意力的参数
        if name.endswith("left_spin") and hasattr(mod, "alpha"):
            mod.alpha.data.fill_(0.0008)
            mod.tau.data.fill_(1.3)
    sd = old.state_dict()
    new = build(seed=1, alpha=0.0008, init_tau=1.3)
    new.load_state_dict(sd)
    assert all(a == pytest.approx(0.0008) and t == pytest.approx(1.3) for a, t in spin_params(new))
    x = torch.randint(3, 60, (2, 16))
    old.eval(); new.eval()
    with torch.no_grad():
        assert torch.equal(old.forward_lm(x), new.forward_lm(x))
