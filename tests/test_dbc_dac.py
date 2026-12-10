"""DBC-DAC 梯度稳定器: 不能放大梯度 (2026-12 1B 主干塌缩的原因), 并且默认关闭。

旧实现两处出错: 低秩重构多乘了一次奇异值; 宽矩阵走左投影, 行缩放 D 抵消不掉。合起来会把梯度放大 10²~10⁴ 倍,
经全局裁剪后其余所有层几乎不更新; 大矩阵越多每步中招的概率越高 (24 层 > 99%)。
"""
import importlib

import pytest

torch = pytest.importorskip("torch")

MODULES = ["apt.model.architectures.apt_model", "apt.model.architectures.apt_model_lite", "apt_model.modeling.apt_model"]


@pytest.fixture(params=MODULES)
def mod(request):
    return importlib.import_module(request.param)


@pytest.mark.parametrize("shape", [(512, 1536), (1536, 512), (700, 600)])
def test_stabilizer_never_amplifies(mod, shape):
    torch.manual_seed(0)
    opt = mod.DBCDAC_Optimizer()
    for _ in range(5):
        g = torch.randn(*shape) * 1e-3
        out = opt.stabilize_matrix_fast(g)
        assert out.shape == g.shape and torch.isfinite(out).all()
        assert 0 < out.norm() <= g.norm() * 1.001
        assert (out * g).sum() > 0                                  # 仍是下降方向
        assert 0 < opt.stabilize_matrix(g).norm() <= g.norm() * 1.11  # 另加 0.1 倍残差投影


@pytest.mark.parametrize("shape", [(400, 600), (600, 400)])
@pytest.mark.parametrize("side", ["auto", "right"])
def test_low_rank_approx_is_a_projection(mod, shape, side):
    torch.manual_seed(1)
    a = torch.randn(shape[0], 20) @ torch.randn(20, shape[1])
    b, _ = mod.DBCDAC_Optimizer().low_rank_approx(a, 0.1, side=side)
    assert b.norm() <= a.norm() * 1.001
    # 正交投影: <A-B, B> = 0; 多乘奇异值时不成立
    assert abs(((a - b) * b).sum()) < 1e-3 * a.norm() ** 2


def test_off_by_default_and_gradients_deterministic():
    from apt.trainops.scripts.pretrain_quickcook import create_model
    torch.manual_seed(0)
    m = create_model("apt", 500, 256, 4, 2, 64, decoder_only_weights=True).eval()
    assert m.gradient_hooks == [] and m.dbc_dac_optimizer is None
    x = torch.randint(4, 500, (2, 32))

    def total():
        m.zero_grad()
        torch.nn.functional.cross_entropy(m.forward_lm(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).backward()
        return sum(p.grad.square().sum().item() for p in m.parameters() if p.grad is not None)
    first = total()
    assert all(total() == pytest.approx(first, rel=1e-6) for _ in range(20))


def test_hooks_still_available_when_enabled():
    from apt.model.architectures.apt_model import APTModel, APTModelConfiguration
    cfg = dict(vocab_size=100, d_model=32, num_heads=2, num_encoder_layers=1, num_decoder_layers=1, d_ff=64, max_seq_len=32)
    assert APTModelConfiguration(**cfg).use_dbc_dac is False
    assert len(APTModel(APTModelConfiguration(**cfg, use_dbc_dac=True)).gradient_hooks) > 0
