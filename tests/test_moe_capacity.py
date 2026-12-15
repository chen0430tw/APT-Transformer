"""MoE 容量因子 (moe_capacity_factor): 之前只存属性不起作用; 现在按序列、按前缀限制每个专家的分配数, 保持因果。"""
import warnings

import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import APTModel, APTModelConfiguration, MoEFFN  # noqa: E402
from apt.model.layers.covariance import split_expert, upcycle_dense  # noqa: E402

BASE = dict(vocab_size=60, d_model=32, max_seq_len=64, num_encoder_layers=0, num_decoder_layers=2,
            num_heads=4, d_ff=64, dropout=0.0, decoder_only_weights=True, use_cross_attn=False,
            use_moe=True, moe_num_experts=4, moe_top_k=1, moe_shared_expert=False, moe_noisy_gating=False)


def build(seed=0, **kw):
    torch.manual_seed(seed)
    m = APTModel(APTModelConfiguration(**{**BASE, **kw}))
    return m.eval()


def moe_layers(m):
    return [mod for mod in m.modules() if isinstance(mod, MoEFFN) and mod.use_moe]


def lm(m, x):
    with torch.no_grad():
        return m.forward_lm(x)


def test_keep_rule_by_hand():
    """E=2, k=1, f=1: 位置 t 的容量 ceil((t+1)/2) = 1,1,2,2; 全选专家 0 时名次 1,2,3,4 → 只留第一个"""
    ffn = MoEFFN(8, 16, use_moe=True, num_experts=2, top_k=1, capacity_factor=1.0, shared_expert=False)
    keep = ffn._capacity_keep(torch.zeros(1, 4, 1, dtype=torch.long))
    assert keep.view(-1).tolist() == [True, False, False, False]
    # 两个专家交替: 名次 1,1,2,2 都在容量内
    keep = ffn._capacity_keep(torch.tensor([0, 1, 0, 1]).view(1, 4, 1))
    assert keep.all()


def test_capacity_changes_output_and_none_means_unlimited():
    on = build(moe_capacity_factor=0.5)      # 容量小到必然丢分配
    off = build(moe_capacity_factor=None)    # 不限
    assert all(l.capacity_factor == 0.5 for l in moe_layers(on))
    assert all(l.capacity_factor == 0.0 for l in moe_layers(off))
    x = torch.randint(3, 60, (2, 24))
    assert not torch.allclose(lm(on, x), lm(off, x))
    # 容量足够大时与不限逐位相同
    big = build(moe_capacity_factor=100.0)
    assert torch.equal(lm(big, x), lm(off, x))


def test_capacity_is_causal_and_batch_independent():
    m = build(moe_capacity_factor=0.5)
    x = torch.randint(3, 60, (1, 24))
    full = lm(m, x)
    # 改后半段, 前半段 logits 不变
    y = x.clone()
    y[:, 12:] = torch.randint(3, 60, (1, 12))
    assert torch.allclose(lm(m, y)[:, :12], full[:, :12], atol=1e-6)
    # 整段前向 = 逐前缀前向 (生成时的算法)
    for s in (0, 5, 17, 23):
        assert torch.allclose(lm(m, x[:, :s + 1])[:, -1], full[:, s], atol=1e-5)
    # 与别的序列同批, 结果不变
    other = torch.randint(3, 60, (3, 24))
    assert torch.allclose(lm(m, torch.cat([x, other]))[:1], full, atol=1e-6)


def test_capacity_saved_and_old_checkpoint_unlimited():
    m = build(moe_capacity_factor=0.5)
    for l in moe_layers(m):
        l.capacity_factor = 0.75  # 回调退火改过的值也要随权重保存
    sd = m.state_dict()
    n = build(seed=1, moe_capacity_factor=1.25)
    n.load_state_dict(sd)
    assert all(l.capacity_factor == 0.75 for l in moe_layers(n))
    x = torch.randint(3, 60, (2, 20))
    assert torch.equal(lm(m, x), lm(n, x))

    # 修复前的检查点没有 moe_capacity: 当时不限容量, 加载后也不限
    old_sd = {k: v for k, v in sd.items() if not k.endswith("moe_capacity")}
    ref = build(seed=1, moe_capacity_factor=None)
    ref.load_state_dict({**old_sd, **{k: torch.zeros(()) for k in sd if k.endswith("moe_capacity")}})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        k = build(seed=2, moe_capacity_factor=1.25)
        k.load_state_dict(old_sd)
    assert any("moe_capacity" in str(i.message) for i in w)
    assert all(l.capacity_factor == 0.0 for l in moe_layers(k))
    assert torch.equal(lm(k, x), lm(ref, x))


def test_setter_normalizes():
    ffn = MoEFFN(8, 16, use_moe=True, num_experts=2, capacity_factor=1.25, shared_expert=False)
    ffn.capacity_factor = None
    assert ffn.capacity_factor == 0.0
    ffn.capacity_factor = -1
    assert ffn.capacity_factor == 0.0
    ffn.capacity_factor = 2
    assert ffn.capacity_factor == 2.0


def test_covariance_keeps_capacity_semantics():
    """dense 升级来的 MoE 不限容量 (保函数); 从有容量的 MoE 拆分出来的沿用原容量"""
    g = torch.Generator().manual_seed(0)
    dense = MoEFFN(8, 16, use_moe=False)
    up = upcycle_dense(dense, noise_std=1.0, gen=g)
    assert up.capacity_factor == 0.0
    moe = MoEFFN(8, 16, use_moe=True, num_experts=3, top_k=1, capacity_factor=0.9, shared_expert=False)
    sp = split_expert(moe, 0, g)
    assert len(sp.experts) == 4 and sp.capacity_factor == pytest.approx(0.9)
