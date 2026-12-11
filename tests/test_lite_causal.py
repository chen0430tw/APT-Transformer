"""apt_model_lite: 语言模型不能看到后文, padding 不影响结果; 旧检查点沿用旧算法。

背景: forward_lm 传的是 bool 掩码 (True=遮掉), 旧注意力把它当数值加到分数上, 未来位置反而 +1 分;
自生成变换的统计量又取自整个注意力矩阵。
"""
import warnings

import pytest

torch = pytest.importorskip("torch")

import apt.model.architectures.apt_model_lite as L  # noqa: E402

AUTO = [dict(), dict(use_autopoietic=False), dict(model_variant="lite")]
SEQ2SEQ = dict(decoder_only=False, use_cross_attn=True)


def build(seed=0, **kw):
    torch.manual_seed(seed)
    base = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=1, num_decoder_layers=2,
                num_heads=4, d_ff=64, dropout=0.0)
    return L.APTModel(L.APTModelConfiguration(**{**base, **kw})).eval()


def ids(n=16, b=2, seed=1):
    return torch.randint(3, 60, (b, n), generator=torch.Generator().manual_seed(seed))


def lm(m, x, mask=None):
    with torch.no_grad():
        return m.forward_lm(x, attention_mask=mask)


def s2s(m, x, src=None, kpm=None):
    with torch.no_grad():
        o = m.forward_seq2seq(src_tokens=ids(6, x.size(0), 9) if src is None else src, tgt_tokens=x,
                              src_key_padding_mask=kpm)
    return o["logits"] if isinstance(o, dict) else o


def leak(run, m):
    x, y = ids(), ids()
    y[:, 8:] = ids(8, seed=2)
    return (run(m, x) - run(m, y))[:, :8].abs().max().item()


@pytest.mark.parametrize("kw", AUTO)
def test_no_future_leak(kw):
    assert leak(lm, build(**kw)) < 1e-5
    assert leak(s2s, build(**kw, **SEQ2SEQ)) < 1e-5


@pytest.mark.parametrize("kw", AUTO[:2])
def test_old_algorithm_leaks(kw):
    assert leak(lm, build(**kw, autopoietic_gate="mean")) > 1e-3       # 说明上面的测试测得出来


@pytest.mark.parametrize("kw", AUTO)
def test_prefix_and_right_padding(kw):
    m, x = build(**kw), ids()
    full = lm(m, x)
    pad = torch.cat([x, torch.zeros(2, 20, dtype=torch.long)], 1)
    assert torch.allclose(lm(m, pad)[:, :16], full, atol=1e-5)
    assert torch.allclose(lm(m, pad, (pad != 0).long())[:, :16], full, atol=1e-5)
    for t in (1, 2, 9):
        assert torch.allclose(lm(m, x[:, :t])[:, -1], full[:, t - 1], atol=1e-5)


def test_encoder_ignores_padding():
    """旧算法丢掉 key_padding_mask, 源序列补齐多长会改变结果"""
    src, x = ids(6, seed=9), ids()
    pad = torch.cat([src, torch.zeros(2, 10, dtype=torch.long)], 1)

    def diff(**kw):
        m = build(**kw, **SEQ2SEQ)
        return (s2s(m, x, src, src == 0) - s2s(m, x, pad, pad == 0)).abs().max().item()
    assert diff() < 1e-5
    assert diff(autopoietic_gate="mean") > 1e-5


def test_masked_positions_get_zero_weight():
    att = build().decoder_layers[0].self_attn
    h = torch.randn(2, 8, 32)
    causal = torch.triu(torch.ones(8, 8, dtype=torch.bool), 1)
    kpm = torch.zeros(2, 8, dtype=torch.bool)
    kpm[:, :3] = True                                                   # 左侧补齐: 前 3 行没有任何可见位置
    for mask in (causal, torch.zeros(8, 8).masked_fill(causal, float("-inf"))):
        out, w = att(h, h, h, attn_mask=mask, key_padding_mask=kpm)
        assert w[:, causal].abs().max() == 0 and w[:, :, :3].abs().max() == 0
        assert torch.allclose(w[:, 3:].sum(-1), torch.ones(2, 5), atol=1e-5)
        assert out.isfinite().all()


def test_gradients_finite_with_left_padding():
    m = build().train()
    x = ids()
    x[:, :4] = 0
    m.forward_lm(x, attention_mask=(x != 0).long())[:, 4:].float().logsumexp(-1).mean().backward()
    for l in m.decoder_layers:
        for n in ("sr_conv1", "sr_conv2", "q_proj", "out_proj"):
            g = getattr(l.self_attn, n).weight.grad
            assert g is not None and g.isfinite().all() and g.abs().sum() > 0
        assert l.self_attn.tau.grad.isfinite().all()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())


def test_old_checkpoint_keeps_old_algorithm():
    old, new, x = build(autopoietic_gate="mean"), build(seed=5), ids()
    sd = {k: v for k, v in old.state_dict().items() if not k.endswith("causal_gate_flag")}
    with pytest.warns(UserWarning, match="causal_gate_flag"):
        new.load_state_dict(sd, strict=True)
    assert torch.equal(lm(new, x), lm(old, x)) and new.config.autopoietic_gate == "mean"


@pytest.mark.parametrize("kw", AUTO)
def test_new_checkpoint_roundtrip(kw):
    m, other, x = build(**kw), build(seed=5, **kw), ids()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other.load_state_dict(m.state_dict(), strict=True)
    assert torch.equal(lm(other, x), lm(m, x)) and other.config.autopoietic_gate == "causal"


def test_generate_matches_teacher_forcing():
    m, p = build(), ids(6, 1)
    out = m.generate_lm(p, max_new_tokens=8, do_sample=False, eos_token_id=None)
    out = out[:, -8:]
    assert torch.equal(lm(m, torch.cat([p, out], 1))[0, 5:-1].argmax(-1), out[0])
