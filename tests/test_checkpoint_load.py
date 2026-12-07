"""checkpoint.load_model 读取 QuickCook 检查点的测试。

覆盖:
  - strip_wrapper_prefixes: 去掉 torch.compile 的 "_orig_mod." 和 DDP 的 "module." (含嵌套)
  - find_quickcook_tokenizer: tokenizer.json 优先, 其次唯一的 tokenizer*.json, 多个/没有时报错
  - load_model: 键名带 "_orig_mod." 的检查点 + 旁边的 tokenizer_<N>.json 能严格加载, 权重一致,
    分词器的 eos/bos/pad 取 QuickCook 的 <eos>/<bos>/<pad>
"""
import pytest

torch = pytest.importorskip("torch")

from apt.trainops.checkpoints.checkpoint import (  # noqa: E402
    find_quickcook_tokenizer, load_model, strip_wrapper_prefixes,
)

CFG = {"arch": "apt", "vocab_size": 300, "d_model": 64, "num_heads": 4, "num_layers": 2, "max_seq_len": 64}


def test_strip_wrapper_prefixes():
    sd = {"_orig_mod.a.w": 1, "module.b": 2, "module._orig_mod.c": 3, "_orig_mod.module.d": 4, "e": 5,
          "x._orig_mod.y": 6}
    assert strip_wrapper_prefixes(sd) == {"a.w": 1, "b": 2, "c": 3, "d": 4, "e": 5, "x._orig_mod.y": 6}


def test_find_quickcook_tokenizer(tmp_path):
    ck = tmp_path / "checkpoint_step_1.pt"
    with pytest.raises(FileNotFoundError, match="找到 0 个"):
        find_quickcook_tokenizer(str(ck))
    (tmp_path / "tokenizer_65536.json").write_text("{}")
    assert find_quickcook_tokenizer(str(ck)).endswith("tokenizer_65536.json")
    (tmp_path / "tokenizer_1000.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="找到 2 个"):
        find_quickcook_tokenizer(str(ck))
    (tmp_path / "tokenizer.json").write_text("{}")
    assert find_quickcook_tokenizer(str(ck)) == str(tmp_path / "tokenizer.json")


def test_load_compiled_quickcook_checkpoint(tmp_path):
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer, create_model
    corpus = ["协变把自生成整合进结构。", "用户：你是谁？助手：我是 APT。", "the quick brown fox"] * 50
    tok = AdaptiveBPETokenizer.train_from_iterator(iter(corpus), vocab_size=300, show_progress=False)
    tok.save(str(tmp_path / "tokenizer_300.json"))

    torch.manual_seed(0)
    src = create_model(**CFG)
    compiled_sd = {"_orig_mod." + k: v for k, v in src.state_dict().items()}   # torch.compile 保存时的键名
    ck = tmp_path / "checkpoint_step_7.pt"
    torch.save({"model_state_dict": compiled_sd, "model_config": CFG, "global_step": 7,
                "tokenizer_vocab_size": 300}, ck)

    model, tokenizer, config = load_model(str(ck), device="cpu")
    assert config == CFG
    for k, v in src.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k
    assert (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id) == (0, 2, 3)
    ids = tokenizer.encode("你是谁？")
    assert ids and tokenizer.decode(ids).replace(" ", "") == "你是谁？"


def test_load_covariant_quickcook_checkpoint(tmp_path):
    """协变改过结构 (层间连接 + 第 0 层 FFN 升级成 MoE + 关掉一层自生成) 的检查点, load_model 要先按
    model_config["covariance_structure"] 改造再严格加载; 不改造时 covariant_links / experts 的键对不上"""
    from apt.model.layers.covariance import enable_links, get_structure, upcycle_dense
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer, create_model
    corpus = ["协变把自生成整合进结构。", "the quick brown fox"] * 50
    AdaptiveBPETokenizer.train_from_iterator(iter(corpus), vocab_size=300, show_progress=False).save(
        str(tmp_path / "tokenizer_300.json"))

    torch.manual_seed(0)
    src = create_model(**CFG)
    links = enable_links(src)
    links.enable(1, 0)
    with torch.no_grad():
        links.coef[1, 0] = 0.3
    src.decoder_layers[0].ffn = upcycle_dense(src.decoder_layers[0].ffn, 1.0, torch.Generator().manual_seed(0))
    src.decoder_layers[1].self_attn.use_autopoietic = False
    src.eval()
    cfg = dict(CFG, covariance_structure=get_structure(src))
    ck = tmp_path / "checkpoint_step_9.pt"
    torch.save({"model_state_dict": {"_orig_mod." + k: v for k, v in src.state_dict().items()},
                "model_config": cfg, "global_step": 9}, ck)

    model, _, _ = load_model(str(ck), device="cpu")
    model.eval()
    assert get_structure(model) == cfg["covariance_structure"]
    for k, v in src.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k
    ids = torch.randint(4, 300, (1, 16))
    with torch.no_grad():
        assert torch.allclose(model(ids), src(ids), atol=1e-5)
