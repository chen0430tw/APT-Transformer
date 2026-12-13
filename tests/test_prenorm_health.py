"""1B 失控排查后加的三项改动的测试。

覆盖:
  - pre-norm 选项: 前向与 post-norm 不同且有限; 归一化位置随权重保存 (pre_norm_flag), 加载时以权重为准;
    没有该标记的旧检查点按 post-norm 加载, 输出与改动前的 post-norm 逐位相同; create_model_from_config 往返
  - 协变梯度消失报警: 连续两次反思低于阈值才报警, 一次不报; 正常梯度不报;
    开启连接要求 |∂L/∂c| 不低于绝对下限, 对角中位数接近 0 时不再乱开连接
  - 数据源: 有配比的数据源连不上时默认报错, --allow-missing-sources 时跳过
"""
import warnings

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from apt.model.layers.covariance import (  # noqa: E402
    CovarianceConfig, CovarianceController, CovarianceOperator, Reflector, enable_links,
)
from apt.trainops.scripts.pretrain_quickcook import (  # noqa: E402
    InterleavedStreamDataset, create_model, create_model_from_config,
)

V, D, H, L, T = 97, 64, 4, 3, 24


def _model(norm="post", seed=0, layers=L, d=D):
    torch.manual_seed(seed)
    return create_model("apt", V, d, H, layers, 64, decoder_only_weights=True, norm_position=norm).eval()


def _ids(seed=1, b=2):
    return torch.randint(0, V, (b, T), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- pre-norm
def test_prenorm_forward_differs_and_flag_saved():
    post, pre = _model("post"), _model("pre")
    assert post.config.norm_position == "post" and pre.config.norm_position == "pre"
    assert all(l.pre_norm for l in pre.decoder_layers) and not any(l.pre_norm for l in post.decoder_layers)
    x = _ids()
    with torch.no_grad():
        a, b = post.forward_lm(x), pre.forward_lm(x)
    assert torch.isfinite(b).all()
    assert (a - b).abs().max() > 1e-3                     # 同样的权重, 归一化位置不同, 函数不同
    sd = pre.state_dict()
    assert int(sd["decoder_layers.0.pre_norm_flag"]) == 1
    assert int(post.state_dict()["decoder_layers.0.pre_norm_flag"]) == 0


def test_flag_in_weights_wins_over_constructor():
    pre = _model("pre")
    post = _model("post", seed=5)
    post.load_state_dict(pre.state_dict(), strict=True)   # 按 post 建, 权重是 pre
    assert all(l.pre_norm for l in post.decoder_layers) and post.config.norm_position == "pre"
    x = _ids()
    with torch.no_grad():
        assert torch.equal(post.forward_lm(x), pre.forward_lm(x))


def test_old_checkpoint_without_flag_loads_as_post():
    ref = _model("post")
    old = {k: v for k, v in ref.state_dict().items() if not k.endswith("pre_norm_flag")}
    m = _model("pre", seed=7)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.load_state_dict(old, strict=True)
    assert any("pre_norm_flag" in str(x.message) for x in w)
    assert not any(l.pre_norm for l in m.decoder_layers) and m.config.norm_position == "post"
    x = _ids()
    with torch.no_grad():
        assert torch.equal(m.forward_lm(x), ref.forward_lm(x))
    # 按 post 建的模型加载旧检查点: 不报警
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _model("post", seed=3).load_state_dict(old, strict=True)
    assert not any("pre_norm_flag" in str(x.message) for x in w)


def test_create_model_from_config_roundtrip():
    mc = dict(arch="apt", vocab_size=V, d_model=D, num_heads=H, num_layers=L, max_seq_len=64,
              decoder_only_weights=True, norm_position="pre")
    m = create_model_from_config(mc)
    assert all(l.pre_norm for l in m.decoder_layers)
    with pytest.raises(ValueError):
        create_model("apt-lite", V, D, H, L, 64, norm_position="pre")
    with pytest.raises(ValueError):
        create_model("apt", V, D, H, L, 64, norm_position="middle")


def test_encoder_layers_follow_norm_position():
    torch.manual_seed(0)
    m = create_model("apt", V, D, H, L, 64, norm_position="pre").eval()   # 旧结构: 含 encoder
    assert all(l.pre_norm for l in m.encoder_layers)
    src = _ids()
    with torch.no_grad():
        out = m(src_tokens=src, tgt_tokens=src) if "src_tokens" in m.forward.__code__.co_varnames else m(src, src)
    out = out[0] if isinstance(out, tuple) else out
    assert torch.isfinite(out if torch.is_tensor(out) else out["logits"]).all()


# ---------------------------------------------------------------- 协变报警
def _controller(tmp_path, **kw):
    m = _model("post")
    enable_links(m)
    cfg = CovarianceConfig(interval=1, warmup_steps=10 ** 9, **kw)
    return CovarianceController(m, cfg, str(tmp_path), group_for=lambda n: 0, device=torch.device("cpu"))


def _ev(diag_value, n=L + 1):
    g = [[0.0] * n for _ in range(n)]
    for i in range(n):
        g[i][i] = diag_value
    return {"link_g": g}


def test_vanish_alarm_needs_consecutive_reflections(tmp_path):
    c = _controller(tmp_path)
    c._check_vanish(1000, _ev(1e-2))
    c._check_vanish(2000, _ev(1e-11))
    assert c.alarm is None                                # 只一次: 不报
    c._check_vanish(3000, _ev(1e-2))
    c._check_vanish(4000, _ev(1e-11))
    assert c.alarm is None                                # 中间恢复过: 计数清零
    c._check_vanish(5000, _ev(1e-12))
    assert c.alarm is not None and c.alarm["step"] == 5000 and c.alarm["kind"] == "gradient_vanish"
    log = (tmp_path / "covariance_log.jsonl").read_text(encoding="utf-8")
    assert '"event": "alarm"' in log


def test_vanish_alarm_ignores_embedding_and_output_rows(tmp_path):
    c = _controller(tmp_path)
    for s in (1, 2, 3):
        ev = _ev(1e-2)
        ev["link_g"][-1][-1] = 1e-12                      # 输出行恒接近 0 (输出前有归一化), 不算
        ev["link_g"][0][0] = 1e-12
        c._check_vanish(s, ev)
    assert c.alarm is None
    off = _controller(tmp_path / "off", vanish_alarm=0.0)
    for s in (1, 2, 3):
        off._check_vanish(s, _ev(1e-20))
    assert off.alarm is None


def test_link_on_respects_absolute_floor():
    m = _model("post")
    enable_links(m)
    b = {"input_ids": _ids(), "labels": _ids()}
    ev = Reflector().reflect(m, [b], torch.device("cpu"))
    n = len(ev["link_g"])
    tiny = [[1e-14 if r == c else (3e-13 if c < r else 0.0) for c in range(n)] for r in range(n)]
    ev["link_g"] = tiny                                   # 对角中位数 1e-14: 只看比例时 3e-13 也会过关
    ops = [ch for ch in CovarianceOperator(CovarianceConfig()).propose(m, ev) if ch.op == "link_on"]
    assert ops == []
    ev["link_g"] = [[1e-14 if r == c else (1e-3 if c < r else 0.0) for c in range(n)] for r in range(n)]
    ops = [ch for ch in CovarianceOperator(CovarianceConfig()).propose(m, ev) if ch.op == "link_on"]
    assert len(ops) == 1


# ---------------------------------------------------------------- 数据源
class _Tok:
    vocab_size, eos_token_id, pad_token_id = 300, 1, 0

    def encode(self, s):
        return [2 + (ord(ch) % 290) for ch in s]


def _boom():
    raise ValueError("Compression type zstd not supported")


def test_missing_weighted_source_raises_by_default():
    ds = InterleavedStreamDataset(_Tok(), max_seq_len=32, weights={"text": 1.0},
                                  use_c4=False, use_mc4_zh=False, use_fineweb=False)
    with pytest.raises(RuntimeError, match="allow-missing-sources"):
        ds._init_source("mc4_zh", _boom, 0.4, {}, [], [], "Chinese-C4")


def test_missing_source_skipped_when_allowed():
    ds = InterleavedStreamDataset(_Tok(), max_seq_len=32, weights={"text": 1.0},
                                  use_c4=False, use_mc4_zh=False, use_fineweb=False, allow_missing_sources=True)
    d, names, ws = {}, [], []
    ds._init_source("mc4_zh", _boom, 0.4, d, names, ws, "Chinese-C4")
    assert d == {} and names == [] and ws == []
