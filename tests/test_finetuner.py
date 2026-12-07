"""finetuner (quickcook 续训封装) 的测试。

覆盖:
  - 数据规格按类型拆分 (.json/.jsonl → SFT, 其余 → 纯文本), "*N" 保留, 转绝对路径
  - 从检查点读 model_config、在检查点旁找分词器 (含报错情形)
  - epochs → 步数: 单一数据 / 混合 (按纯文本遍数), 用真实分词器编码统计
  - 拼出的参数能被 pretrain_quickcook 的 parse_args 原样接受, 关键取值正确
  - FineTuner.fine_tune(dry_run=True) 端到端拼命令; CLI 对不支持的旧选项报错
"""
import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")

from apt.trainops.engine import finetuner as ft  # noqa: E402

CFG = {"arch": "apt", "vocab_size": 300, "d_model": 64, "num_heads": 4, "num_layers": 2, "max_seq_len": 64}


def _ckpt(tmp_path, cfg=CFG, name="ckpt.pt"):
    p = tmp_path / name
    torch.save({"model_state_dict": {}, "model_config": cfg, "global_step": 1}, p)
    return str(p)


@pytest.fixture(scope="module")
def tokenizer_file(tmp_path_factory):
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer
    corpus = ["协变把自生成整合进结构。", "用户：你是谁？助手：我是 APT。", "the quick brown fox"] * 50
    tok = AdaptiveBPETokenizer.train_from_iterator(iter(corpus), vocab_size=300, show_progress=False)
    p = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(p))
    return str(p)


def test_split_and_abs_spec(tmp_path):
    sft, text = ft.split_data_spec("a.json*3, b.jsonl ,book.md*2,dir/,c.txt")
    assert sft == "a.json*3,b.jsonl"
    assert text == "book.md*2,dir/,c.txt"
    assert ft.split_data_spec("x.JSON") == ("x.JSON", None)
    assert ft.split_data_spec("x.md") == (None, "x.md")
    out = ft.abs_data_spec("rel/book.md*4,other.txt").split(",")
    assert out[0] == os.path.abspath("rel/book.md") + "*4"
    assert out[1] == os.path.abspath("other.txt")
    assert ft.abs_data_spec(None) is None


def test_read_model_config_and_find_tokenizer(tmp_path):
    ck = _ckpt(tmp_path)
    assert ft.read_model_config(ck) == CFG
    with pytest.raises(ValueError, match="model_config"):
        ft.read_model_config(_ckpt(tmp_path, cfg={"arch": "apt"}, name="old.pt"))
    with pytest.raises(FileNotFoundError):
        ft.read_model_config(str(tmp_path / "missing.pt"))
    # 分词器: 没有 → 报错; 唯一的 tokenizer*.json → 用它; 有 tokenizer.json → 优先; 多个候选 → 报错
    with pytest.raises(FileNotFoundError, match="--tokenizer-path"):
        ft.find_tokenizer(ck)
    (tmp_path / "tokenizer_65536.json").write_text("{}")
    assert ft.find_tokenizer(ck).endswith("tokenizer_65536.json")
    (tmp_path / "tokenizer_32000.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="找到 2 个"):
        ft.find_tokenizer(ck)
    (tmp_path / "tokenizer.json").write_text("{}")
    assert ft.find_tokenizer(ck).endswith(os.sep + "tokenizer.json")
    assert ft.find_tokenizer(ck, str(tmp_path / "tokenizer_32000.json")).endswith("tokenizer_32000.json")
    with pytest.raises(FileNotFoundError):
        ft.find_tokenizer(ck, str(tmp_path / "nope.json"))


def test_steps_for_epochs():
    assert ft.steps_for_epochs(2, 4, sft_chunks=100, text_chunks=0, text_ratio=0.5) == 50
    assert ft.steps_for_epochs(1, 8, sft_chunks=0, text_chunks=20, text_ratio=0.5) == 3      # ceil(20/8)
    # 混合: 纯文本 40 块 × 3 遍 / 0.25 = 480 个块 / batch 8 = 60 步 (其中 3/4 是 SFT 回放)
    assert ft.steps_for_epochs(3, 8, sft_chunks=10**6, text_chunks=40, text_ratio=0.25) == 60
    with pytest.raises(ValueError):
        ft.steps_for_epochs(0, 8, 10, 0, 0.5)


def test_count_epoch_chunks_with_real_tokenizer(tmp_path, tokenizer_file):
    from apt.trainops.scripts.pretrain_quickcook import AdaptiveBPETokenizer
    tok = AdaptiveBPETokenizer.load(tokenizer_file)
    book = tmp_path / "book.md"
    book.write_text("\n\n".join("协变把自生成整合进结构。" * 8 for _ in range(30)), encoding="utf-8")
    sft = tmp_path / "chat.json"
    sft.write_text(json.dumps([{"prompt": "你是谁？", "response": "我是 APT。"}] * 40, ensure_ascii=False),
                   encoding="utf-8")
    sft_c, text_c = ft.count_epoch_chunks(tokenizer_file, 64, str(sft), str(book))
    n_text = len(tok.encode(book.read_text(encoding="utf-8")))
    assert sft_c > 0
    # 纯文本块数 ≈ token 数 / 64 (按文档向上取整, 不会少于下限)
    assert n_text // 65 <= text_c <= n_text // 65 + 10
    assert ft.count_epoch_chunks(tokenizer_file, 64, None, str(book)) == (0, text_c)


def _parse_quickcook(args, monkeypatch):
    from apt.trainops.scripts import pretrain_quickcook as qc
    monkeypatch.setattr(sys, "argv", ["pretrain_quickcook"] + args)
    return qc.parse_args()


def test_build_args_accepted_by_quickcook(tmp_path, monkeypatch):
    common = dict(checkpoint_path="/x/ck.pt", tokenizer_path="/x/tok.json", model_config=CFG,
                  output_dir=str(tmp_path / "out"), max_steps=123, batch_size=4, learning_rate=5e-5)
    # 只有纯文本: 关掉网络数据源, 本地文本是唯一来源
    a = _parse_quickcook(ft.build_quickcook_args(text_path="/x/book.md", **common), monkeypatch)
    assert (a.text_path, a.weight_text, a.no_c4, a.no_mc4, a.no_fineweb) == ("/x/book.md", 1.0, True, True, True)
    assert a.sft_data is None
    assert (a.resume, a.resume_weights_only, a.max_steps, a.lr, a.batch_size) == ("/x/ck.pt", True, 123, 5e-5, 4)
    assert (a.d_model, a.num_heads, a.num_layers, a.max_seq_len, a.model_arch) == (64, 4, 2, 64, "apt")
    assert a.save_interval == 123 and a.tokenizer_path == "/x/tok.json"
    # 只有 SFT
    a = _parse_quickcook(ft.build_quickcook_args(sft_data="/x/c.json*2", **common), monkeypatch)
    assert a.sft_data == "/x/c.json*2" and a.text_path is None
    # 混合
    a = _parse_quickcook(ft.build_quickcook_args(sft_data="/x/c.json", text_path="/x/b.md", text_ratio=0.3,
                                                 save_steps=50, extra_args=["--dataloader-num-workers", "2"],
                                                 **common), monkeypatch)
    assert (a.sft_data, a.text_path, a.weight_text, a.save_interval, a.dataloader_num_workers) == \
        ("/x/c.json", "/x/b.md", 0.3, 50, 2)
    # 协变: 默认不开, covariance=True 时传 --covariance
    assert a.covariance is False
    a = _parse_quickcook(ft.build_quickcook_args(sft_data="/x/c.json", covariance=True, **common), monkeypatch)
    assert a.covariance is True and a.sft_data == "/x/c.json"
    # 梯度累积显式为 1 (Blackwell 档位只改未显式给出的值), 每步 = 一个 batch, 与 epochs 换算一致; extra_args 可覆盖
    assert a.gradient_accumulation == 1 and "--gradient-accumulation" in ft.build_quickcook_args(
        sft_data="/x/c.json", **common)
    a = _parse_quickcook(ft.build_quickcook_args(sft_data="/x/c.json", extra_args=["--gradient-accumulation", "4"],
                                                 **common), monkeypatch)
    assert a.gradient_accumulation == 4
    with pytest.raises(ValueError, match="text_ratio"):
        ft.build_quickcook_args(sft_data="/x/c.json", text_path="/x/b.md", text_ratio=1.0, **common)
    with pytest.raises(ValueError, match="没有训练数据"):
        ft.build_quickcook_args(**common)


def test_fine_tune_dry_run(tmp_path, tokenizer_file, monkeypatch):
    ck = _ckpt(tmp_path)
    book = tmp_path / "book.md"
    book.write_text("\n\n".join("协变把自生成整合进结构。" * 8 for _ in range(30)), encoding="utf-8")
    sft = tmp_path / "chat.json"
    sft.write_text(json.dumps([{"prompt": "你是谁？", "response": "我是 APT。"}] * 40, ensure_ascii=False),
                   encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # 相对路径应被转成绝对路径
    t = ft.FineTuner("ckpt.pt", tokenizer_path=tokenizer_file)
    cmd = t.fine_tune("book.md*2,chat.json", epochs=1, batch_size=4, text_ratio=0.5,
                      save_path="out", dry_run=True)
    assert "apt.trainops.scripts.pretrain_quickcook" in cmd
    assert f"--text-path {book}*2" in cmd and f"--sft-data {sft}" in cmd
    assert f"--resume {ck}" in cmd and f"--output-dir {tmp_path / 'out'}" in cmd
    _, text_c = ft.count_epoch_chunks(tokenizer_file, 64, None, f"{book}*2")
    assert f"--max-steps {ft.steps_for_epochs(1, 4, 1, text_c, 0.5)} " in cmd
    with pytest.raises(ValueError, match="max_steps 或 epochs"):
        t.fine_tune("book.md", dry_run=True)


@pytest.mark.parametrize("cli_mod", ["apt.apps.cli.commands", "apt_model.cli.commands"])
def test_cli_rejects_unsupported_options(cli_mod, monkeypatch):
    import importlib
    import types
    mod = importlib.import_module(cli_mod)
    monkeypatch.setattr(mod, "_initialize_common", lambda a: (types.SimpleNamespace(
        info=lambda *x: None, error=lambda *x: None), None, "cpu"))
    called = []
    monkeypatch.setattr(ft, "fine_tune_model", lambda **kw: called.append(kw) or "/x/ckpt.pt")
    base = dict(model_path=["m.pt"], data_path="b.md", epochs=2, batch_size=4, learning_rate=5e-5,
                save_path="o", max_steps=None, tokenizer_path=None, text_ratio=0.5, save_steps=500,
                val_data_path=None, freeze_embeddings=False, freeze_encoder_layers=None,
                freeze_decoder_layers=None, max_samples=None)
    assert mod.run_fine_tune_command(types.SimpleNamespace(**{**base, "freeze_embeddings": True})) == 1
    assert mod.run_fine_tune_command(types.SimpleNamespace(**{**base, "val_data_path": "v.txt"})) == 1
    assert not called
    monkeypatch.setattr(mod, "_setup_resource_monitor", lambda a, l: None)
    monkeypatch.setattr(mod, "_start_monitor", lambda m: None)
    monkeypatch.setattr(mod, "_stop_monitor", lambda m: None)
    assert mod.run_fine_tune_command(types.SimpleNamespace(**base)) == 0
    kw = called[0]
    assert kw["pretrained_model_path"] == "m.pt" and kw["epochs"] == 2 and kw["max_steps"] is None
    assert mod.run_fine_tune_command(types.SimpleNamespace(**{**base, "max_steps": 300})) == 0
    assert called[1]["epochs"] is None and called[1]["max_steps"] == 300
    assert called[1]["covariance"] is False
    assert mod.run_fine_tune_command(types.SimpleNamespace(**{**base, "max_steps": 300, "covariance": True})) == 0
    assert called[2]["covariance"] is True
