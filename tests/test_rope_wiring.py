"""config.use_rope 要真的传到解码器自注意力 (之前 APTModel 不传, 开关无效); quickcook 检查点记录 use_rope。"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apt" / "trainops" / "scripts"))
from pretrain_quickcook import create_model, create_model_from_config  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=0, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0, decoder_only_weights=True, use_cross_attn=False)


def build(**kw):
    torch.manual_seed(0)
    return APTModel(APTModelConfiguration(**{**BASE, **kw})).eval()


def test_use_rope_reaches_layers():
    assert all(l.self_attn.use_rope for l in build(use_rope=True).decoder_layers)
    assert not any(l.self_attn.use_rope for l in build().decoder_layers)


def test_rope_changes_output_and_stays_causal():
    a, b = build(), build(use_rope=True)
    b.load_state_dict(a.state_dict())  # 同一组权重, 只差 RoPE
    x = torch.randint(3, 60, (2, 20))
    with torch.no_grad():
        la, lb = a.forward_lm(x), b.forward_lm(x)
    assert (la - lb).abs().max() > 1e-4
    y = x.clone()
    y[:, 10:] = torch.randint(3, 60, (2, 10))
    with torch.no_grad():
        assert (b.forward_lm(y)[:, :10] - lb[:, :10]).abs().max() < 1e-5


def test_quickcook_records_rope():
    m = create_model("apt", 60, 32, 4, 2, 64, decoder_only_weights=True, use_rope=True)
    assert m.decoder_layers[0].self_attn.use_rope
    mc = {"arch": "apt", "vocab_size": 60, "d_model": 32, "num_heads": 4, "num_layers": 2,
          "max_seq_len": 64, "decoder_only_weights": True, "use_rope": True}
    assert create_model_from_config(mc).decoder_layers[0].self_attn.use_rope
    mc.pop("use_rope")  # 旧检查点没有这一项 = 不用 RoPE
    assert not create_model_from_config(mc).decoder_layers[0].self_attn.use_rope
    with pytest.raises(ValueError):
        create_model("apt-lite", 60, 32, 4, 2, 64, use_rope=True)
