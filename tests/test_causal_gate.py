"""自生成门控 / MoE shared_expert 门控只看当前位置及之前; 旧检查点沿用整段均值。

背景: 门控原先对整段序列取均值, 训练时前面的位置能看到后面的 token (答案泄漏), 生成时看不到。
"""
import warnings

import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=1, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0)
MOE = dict(use_moe=True, moe_num_experts=2, moe_top_k=1, moe_shared_expert=True, moe_noisy_gating=False)
SEQ2SEQ = dict(decoder_only=False, use_cross_attn=True)


def build(seed=0, **kw):
    torch.manual_seed(seed)
    m = APTModel(APTModelConfiguration(**{**BASE, **kw})).eval()
    with torch.no_grad():   # 放大门控权重, 让泄漏 (如果有) 明显超过浮点误差
        for n, p in m.named_parameters():
            if n.endswith(("auto_gate.weight", "shared_gate.weight", "auto_v.weight")):
                p.mul_(20)
    return m


def lm(m, x):
    with torch.no_grad():
        return m.forward_lm(x)


def s2s(m, x):
    src = torch.arange(5, 11).expand(x.size(0), -1)
    with torch.no_grad():
        o = m.forward_seq2seq(src_tokens=src, tgt_tokens=x)
    return o["logits"] if isinstance(o, dict) else o


def leak(m, run):
    """改掉后半段 token, 前半段 logits 的最大变化"""
    torch.manual_seed(1)
    x = torch.randint(3, 60, (2, 20))
    y = x.clone()
    y[:, 10:] = torch.randint(3, 60, (2, 10))
    return (run(m, x) - run(m, y))[:, :10].abs().max().item()


CASES = [({}, lm), (MOE, lm), (SEQ2SEQ, s2s), ({**SEQ2SEQ, **MOE}, s2s)]


@pytest.mark.parametrize("kw,run", CASES)
def test_default_gate_does_not_see_future(kw, run):
    assert leak(build(**kw), run) < 1e-5
    assert leak(build(**kw, autopoietic_gate="mean"), run) > 1e-4     # 旧算法确实泄漏, 说明这个测试测得出来


def test_moe_gate_alone():
    """关掉自生成分支, 单独验证 shared_expert 门控"""
    assert leak(build(**MOE, use_autopoietic=False), lm) < 1e-5
    assert leak(build(**MOE, use_autopoietic=False, autopoietic_gate="mean"), lm) > 1e-4


def test_full_sequence_equals_prefix_and_padding():
    m = build()
    x = torch.randint(3, 60, (1, 20))
    full = lm(m, x)
    padded = lm(m, torch.cat([x, torch.zeros(1, 30, dtype=torch.long)], 1))[:, :20]
    assert torch.allclose(full, padded, atol=1e-4)                     # 右侧补齐多长都不影响
    for t in (1, 7, 19):
        assert torch.allclose(lm(m, x[:, :t])[:, -1], full[:, t - 1], atol=1e-4)


def strip(sd):
    return {k: v for k, v in sd.items() if not k.endswith("causal_gate_flag")}


@pytest.mark.parametrize("kw,run", CASES)
def test_old_checkpoint_keeps_mean_gate(kw, run):
    old = build(**kw, autopoietic_gate="mean")
    new = build(seed=5, **kw)
    x = torch.randint(3, 60, (2, 20))
    with pytest.warns(UserWarning, match="causal_gate_flag"):
        new.load_state_dict(strip(old.state_dict()), strict=True)       # 旧检查点没有标记, 严格加载也通过
    assert torch.equal(run(new, x), run(old, x))
    assert new.config.autopoietic_gate == "mean"
    again = build(seed=6, **kw)                                         # 再存一次, 标记要跟着走
    again.load_state_dict(new.state_dict(), strict=True)
    assert torch.equal(run(again, x), run(old, x))


def test_new_checkpoint_roundtrip():
    m = build()
    other = build(seed=5, autopoietic_gate="mean")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other.load_state_dict(m.state_dict(), strict=True)
    x = torch.randint(3, 60, (2, 20))
    assert torch.equal(lm(other, x), lm(m, x))
    assert other.config.autopoietic_gate == "causal"


def test_unrelated_partial_load_does_not_switch_gate():
    m = build()
    m.load_state_dict({"token_embedding.weight": m.token_embedding.weight.detach().clone()}, strict=False)
    assert all(l.self_attn.causal_gate for l in m.decoder_layers)


def test_invalid_mode():
    with pytest.raises(ValueError):
        build(autopoietic_gate="avg")


def test_generate_matches_teacher_forcing():
    m = build()
    p = torch.randint(3, 60, (1, 6))
    out = m.generate_lm(p, max_new_tokens=8, do_sample=False, eos_token_id=None)
    pred = lm(m, torch.cat([p, out], 1))[0, 5:-1].argmax(-1)
    assert torch.equal(pred, out[0])


def test_hf_roundtrip_and_old_config(tmp_path):
    import json
    pytest.importorskip("transformers")
    from apt.model.hf_compat.configs import APTConfig
    from apt.model.hf_compat.modeling_apt import APTForCausalLM
    kw = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=1, num_decoder_layers=2,
              num_heads=4, d_ff=64, dropout=0.0)
    x = torch.randint(4, 60, (2, 20))
    for mode in ("causal", "mean"):
        torch.manual_seed(0)
        m = APTForCausalLM(APTConfig(**kw, autopoietic_gate=mode)).eval()
        d = tmp_path / mode
        m.save_pretrained(d)
        if mode == "mean":                                              # 旧模型的 config.json 没有这一项
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            assert c.pop("autopoietic_gate") == "mean"
            (d / "config.json").write_text(json.dumps(c), encoding="utf-8")
        r = APTForCausalLM.from_pretrained(d).eval()
        assert {l.self_attn.causal_gate for l in r.model.decoder_layers} == {mode == "causal"}
        with torch.no_grad():
            assert torch.allclose(r(x).logits, m(x).logits, atol=1e-5)


def test_plugin_gate(tmp_path):
    import json
    from apt.model.hf_compat.autopoietic_plugin import AutopoieticPerturbation, AutopoieticPlugin
    torch.manual_seed(0)
    q = torch.randn(1, 8, 16)
    q2 = q.clone()
    q2[:, 4:] += 3
    z = torch.zeros_like(q)

    def diff(causal):
        torch.manual_seed(0)
        p = AutopoieticPerturbation(16, 4, causal_gate=causal)
        return (p(z, q) - p(z, q2))[:, :4].abs().max().item()
    assert diff(True) < 1e-6 < diff(False)

    AutopoieticPlugin(16, 4, num_layers=1).save_pretrained(str(tmp_path))
    assert AutopoieticPlugin.from_pretrained(str(tmp_path)).perturbations[0].causal_gate
    f = tmp_path / "autopoietic_config.json"
    c = json.loads(f.read_text())
    c.pop("causal_gate")
    f.write_text(json.dumps(c))
    assert not AutopoieticPlugin.from_pretrained(str(tmp_path)).perturbations[0].causal_gate
