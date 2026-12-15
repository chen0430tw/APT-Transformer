"""FFT token 混合层 (config.token_mixer="fft"): 因果、与直接卷积一致、配置随检查点保存。"""
import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration  # noqa: E402
from apt.model.layers.fft_mixer import FFTTokenMixer, causal_fft_conv  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=1, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0, token_mixer="fft")


def direct_causal_conv(u, k):
    """y[b,t,c] = Σ_{s<=t} k[c,t-s]·u[b,s,c], 逐项求和 (O(T²) 参考实现)"""
    B, T, C = u.shape
    y = torch.zeros_like(u)
    for t in range(T):
        for s in range(t + 1):
            y[:, t] += k[:, t - s] * u[:, s]
    return y


@pytest.mark.parametrize("T", [1, 5, 16, 33])
def test_fft_conv_equals_direct(T):
    torch.manual_seed(0)
    u = torch.randn(2, T, 6, dtype=torch.float64)
    k = torch.randn(6, 40, dtype=torch.float64)
    y = causal_fft_conv(u.float(), k.float()).double()
    assert torch.allclose(y, direct_causal_conv(u, k), atol=1e-4)


def test_fft_conv_rejects_too_long():
    with pytest.raises(ValueError):
        causal_fft_conv(torch.randn(1, 10, 4), torch.randn(4, 8))


def build(seed=0, **kw):
    torch.manual_seed(seed)
    return APTModel(APTModelConfiguration(**{**BASE, **kw})).eval()


def test_layers_use_fft_mixer():
    m = build()
    assert all(isinstance(l.self_attn, FFTTokenMixer) for l in m.decoder_layers)
    m_attn = build(token_mixer="attention")
    assert not any(isinstance(l.self_attn, FFTTokenMixer) for l in m_attn.decoder_layers)


@pytest.mark.parametrize("norm_position", ["post", "pre"])
def test_causal(norm_position):
    """改掉后半段 token, 前半段 logits 不变"""
    m = build(norm_position=norm_position)
    torch.manual_seed(1)
    x = torch.randint(3, 60, (2, 20))
    y = x.clone()
    y[:, 10:] = torch.randint(3, 60, (2, 10))
    with torch.no_grad():
        a, b = m.forward_lm(x), m.forward_lm(y)
    assert (a[:, :10] - b[:, :10]).abs().max() < 1e-5
    assert (a[:, 10:] - b[:, 10:]).abs().max() > 1e-3  # 后半段确实变了 (检查不是恒等)


def test_padding_masked():
    """被 attention_mask 标成 pad 的位置 (这里是左侧 4 个) 不影响其它位置: 混合层在每层都把它们的值分支清零"""
    m = build()
    x = torch.randint(3, 60, (1, 12))
    keep = torch.ones(1, 12, dtype=torch.long)
    keep[:, :4] = 0
    x2 = x.clone()
    x2[:, :4] = torch.randint(3, 60, (1, 4))  # 只改被 mask 的位置
    with torch.no_grad():
        a = m.forward_lm(x, attention_mask=keep)
        b = m.forward_lm(x2, attention_mask=keep)
    assert (a[:, 4:] - b[:, 4:]).abs().max() < 1e-5


def test_backward_and_bf16():
    m = build().train()
    x = torch.randint(3, 60, (2, 24))
    logits = m.forward_lm(x)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 60), x[:, 1:].reshape(-1))
    loss.backward()
    k = m.decoder_layers[0].self_attn.kernel
    assert k.grad is not None and k.grad.abs().sum() > 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m.forward_lm(x)
    assert torch.isfinite(out.float()).all()


def test_too_long_sequence_errors():
    m = build(max_seq_len=16)
    with pytest.raises(ValueError):
        m.forward_lm(torch.randint(3, 60, (1, 17)))


def test_seq2seq_rejected():
    with pytest.raises(ValueError):
        build(decoder_only=False, use_cross_attn=True)


def test_generate():
    m = build()
    out = m.generate_lm(torch.randint(3, 60, (1, 5)), max_new_tokens=6) if hasattr(m, "generate_lm") \
        else m.generate(torch.randint(3, 60, (1, 5)), max_new_tokens=6)
    ids = out[0] if isinstance(out, tuple) else out
    assert ids.shape[-1] >= 5


def test_config_roundtrip(tmp_path):
    """token_mixer 随 config 保存; 按保存的 config 重建出同样的结构, 权重可直接加载"""
    from apt.core.config.apt_config import APTConfig
    cfg = APTConfig(vocab_size=60, d_model=32, d_ff=64, num_heads=4, num_encoder_layers=1,
                    num_decoder_layers=2, max_seq_len=64, dropout=0.0, token_mixer="fft")
    d = cfg.to_dict()
    assert d["token_mixer"] == "fft"
    m = APTModel(cfg).eval()
    m2 = APTModel(APTConfig.from_dict(d)).eval()
    assert isinstance(m2.decoder_layers[0].self_attn, FFTTokenMixer)
    m2.load_state_dict(m.state_dict())
    x = torch.randint(3, 60, (1, 10))
    with torch.no_grad():
        assert torch.allclose(m.forward_lm(x), m2.forward_lm(x))
