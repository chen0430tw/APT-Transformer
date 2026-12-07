"""APT decoder_only_weights: 只建 decoder-only 前向用到的权重 (不建 encoder 层 / encoder_norm / cross-attn / norm2)。

覆盖:
  - 精简结构的参数 = 旧结构里 LM 前向真正用到的那部分; 把旧模型的权重 (去掉不用的键) 严格加载进精简模型, forward_lm 逐位相同
  - 精简模型不能走 encoder; 非 APT 架构不接受这个开关
  - create_model_from_config 按 model_config 里的开关建模; load_model 能读精简检查点 (含协变结构)
  - 精简模型上协变的连接 / 升级照常工作, 结构保存后能严格恢复
"""
import pytest

torch = pytest.importorskip("torch")

from apt.trainops.scripts.pretrain_quickcook import create_model, create_model_from_config  # noqa: E402

CFG = {"arch": "apt", "vocab_size": 300, "d_model": 64, "num_heads": 4, "num_layers": 2, "max_seq_len": 64}
UNUSED = ("encoder_layers.", "encoder_norm.", ".multihead_attn.", ".left_spin_cross_attn.", ".norm2.")


def _unused(name):
    return name.startswith(UNUSED[:2]) or any(u in name for u in UNUSED[2:])


def test_lean_equals_used_part_of_legacy():
    torch.manual_seed(0)
    legacy = create_model(**CFG).eval()
    lean = create_model(**CFG, decoder_only_weights=True).eval()
    lean_keys = set(lean.state_dict())
    used = {k: v for k, v in legacy.state_dict().items() if not _unused(k)}
    assert lean_keys == set(used)                                   # 恰好少了不用的那些
    assert not any(_unused(k) for k in lean_keys)
    assert sum(p.numel() for p in lean.parameters()) == sum(
        p.numel() for n, p in legacy.named_parameters() if not _unused(n))
    lean.load_state_dict(used, strict=True)
    ids = torch.randint(4, 300, (2, 16))
    with torch.no_grad():
        assert torch.equal(lean(ids), legacy(ids))                   # 前向逐位相同: 去掉的权重确实没参与 LM
        out = lean.generate_lm(ids[:1, :4], max_new_tokens=5, do_sample=False)
    assert out.shape == (1, 5)


def test_lean_guards():
    lean = create_model(**CFG, decoder_only_weights=True)
    assert len(lean.encoder_layers) == 0 and lean.encoder_norm is None
    assert all(l.multihead_attn is None and l.norm2 is None for l in lean.decoder_layers)
    with pytest.raises(RuntimeError, match="没有 encoder"):
        lean.encode(torch.randint(4, 300, (1, 8)))
    with pytest.raises(ValueError, match="只支持"):
        create_model(**dict(CFG, arch="apt-lite"), decoder_only_weights=True)


def test_create_from_config_and_load_model(tmp_path):
    from apt.model.layers.covariance import enable_links, get_structure, upcycle_dense
    from apt.trainops.checkpoints.checkpoint import load_model
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer

    assert len(create_model_from_config(CFG).encoder_layers) == CFG["num_layers"]       # 旧检查点没有开关 = 旧结构
    cfg = dict(CFG, decoder_only_weights=True)
    assert len(create_model_from_config(cfg).encoder_layers) == 0

    AdaptiveBPETokenizer.train_from_iterator(iter(["协变把自生成整合进结构。", "the quick brown fox"] * 50),
                                             vocab_size=300, show_progress=False).save(str(tmp_path / "tokenizer.json"))
    torch.manual_seed(0)
    src = create_model_from_config(cfg)
    links = enable_links(src)                                   # 精简模型上照常做协变改动
    links.enable(2, 0)
    with torch.no_grad():
        links.coef[2, 0] = 0.2
    src.decoder_layers[1].ffn = upcycle_dense(src.decoder_layers[1].ffn, 1.0, torch.Generator().manual_seed(0))
    src.eval()
    cfg = dict(cfg, covariance_structure=get_structure(src))
    ck = tmp_path / "checkpoint_step_3.pt"
    torch.save({"model_state_dict": {"_orig_mod." + k: v for k, v in src.state_dict().items()},
                "model_config": cfg, "global_step": 3}, ck)

    model, _, config = load_model(str(ck), device="cpu")
    model.eval()
    assert config["decoder_only_weights"] is True and len(model.encoder_layers) == 0
    assert get_structure(model) == cfg["covariance_structure"]
    ids = torch.randint(4, 300, (1, 16))
    with torch.no_grad():
        assert torch.allclose(model(ids), src(ids), atol=1e-5)
