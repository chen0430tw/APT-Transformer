"""generate_lm 的 no_repeat_ngram_size: 禁止生成部分里重复的 n-gram (不看 prompt)。

覆盖:
  - _ban_repeated_ngrams 按 n=1/2/3 禁掉的 token 正确, 生成不足 n 个时不禁
  - 真实的小 APT 模型 + 被替换成 "循环 a→b→c→a" 的 forward_lm: 不开时贪心会一直循环, 开 n=3 后生成部分没有重复的三元组
  - prompt 里已经出现的 n-gram 不受限制 (对话要能照抄题目里的名字)
  - generate() 路由把参数传到 generate_lm
"""
import pytest

torch = pytest.importorskip("torch")

from apt.model.architectures.apt_model import _ban_repeated_ngrams  # noqa: E402
from apt.trainops.scripts.pretrain_quickcook import create_model  # noqa: E402

V = 50


def _banned(gen, n):
    logits = torch.zeros(1, V)
    _ban_repeated_ngrams(logits, torch.tensor([gen]), n)
    return sorted(torch.nonzero(torch.isinf(logits[0])).flatten().tolist())


def test_ban_helper():
    gen = [5, 6, 7, 5, 6]
    assert _banned(gen, 3) == [7]          # 末尾 (5,6) 之前后面跟过 7
    assert _banned(gen, 2) == [7]          # 末尾 (6,) 之前后面跟过 7
    assert _banned(gen, 1) == [5, 6, 7]    # n=1: 出现过的都禁
    assert _banned(gen, 4) == []           # (7,5,6) 之前没出现过
    assert _banned([5, 6], 3) == []        # 生成不足 n 个
    assert _banned(gen, 0) == []           # 关闭


def _cycling_model(monkeypatch):
    """真实 APT 模型, forward_lm 换成: 最后一个 token t → 最可能 t+1 (在 10,11,12 之间循环), 次选依次往后。"""
    torch.manual_seed(0)
    m = create_model("apt", V, 32, 4, 2, 64)
    nxt = {10: 11, 11: 12, 12: 10}

    def fake_forward_lm(ids):
        logits = torch.zeros(ids.size(0), ids.size(1), V)
        for i in range(ids.size(0)):
            last = int(ids[i, -1])
            top = nxt.get(last, 10)
            logits[i, -1] = -torch.arange(V, dtype=torch.float) * 0.01   # 次选: id 越小越优先
            logits[i, -1, top] = 10.0
        return logits

    monkeypatch.setattr(m, "forward_lm", fake_forward_lm)
    return m


def _trigrams(seq):
    return [tuple(seq[j:j + 3]) for j in range(len(seq) - 2)]


def test_generate_lm_breaks_loop(monkeypatch):
    m = _cycling_model(monkeypatch)
    prompt = torch.tensor([[20, 21]])
    kw = dict(max_new_tokens=12, do_sample=False, eos_token_id=49, pad_token_id=0)
    loop = m.generate_lm(prompt, **kw)[0].tolist()
    assert loop == [10, 11, 12] * 4                        # 不开: 一直循环
    out = m.generate_lm(prompt, no_repeat_ngram_size=3, **kw)[0].tolist()
    assert len(out) == 12
    tri = _trigrams(out)
    assert len(tri) == len(set(tri))                       # 没有重复的三元组
    assert out[:4] == [10, 11, 12, 10]                     # 第一次出现的不受影响


def test_prompt_ngrams_not_banned(monkeypatch):
    m = _cycling_model(monkeypatch)
    # prompt 里已有 (10,11,12): 生成部分照样可以写出它
    out = m.generate_lm(torch.tensor([[10, 11, 12, 10, 11, 12]]), max_new_tokens=3, do_sample=False,
                        eos_token_id=49, pad_token_id=0, no_repeat_ngram_size=3)[0].tolist()
    assert out == [10, 11, 12]


def test_generate_router_passes_param(monkeypatch):
    m = _cycling_model(monkeypatch)
    m.decoder_only = True
    out = m.generate(torch.tensor([[20]]), max_length=12, do_sample=False, eos_token_id=49, pad_token_id=0,
                     no_repeat_ngram_size=3)[0].tolist()
    tri = _trigrams(out)
    assert len(tri) == len(set(tri))


# ---- frequency_penalty: 按出现次数惩罚 ----

from apt.model.architectures.apt_model import _apply_frequency_penalty  # noqa: E402


def test_frequency_penalty_helper():
    logits = torch.zeros(2, V)
    gen = torch.tensor([[5, 5, 5, 7], [1, 2, 3, 4]])
    _apply_frequency_penalty(logits, gen, 0.5)
    assert logits[0, 5] == -1.5 and logits[0, 7] == -0.5 and logits[0, 6] == 0
    assert logits[1, 1] == -0.5 and logits[1, 5] == 0
    same = torch.zeros(1, V)
    _apply_frequency_penalty(same, torch.tensor([[5, 5]]), 0.0)    # 关闭
    _apply_frequency_penalty(same, torch.empty(1, 0, dtype=torch.long), 0.5)  # 还没生成
    assert torch.all(same == 0)


def _sticky_model(monkeypatch):
    """forward_lm: 永远最想写 token 10 (比次选高 1.0), 次选按 id 从小到大 —— 模拟 "序列序列序列…" 的周期 1 循环。"""
    torch.manual_seed(0)
    m = create_model("apt", V, 32, 4, 2, 64)

    def fake_forward_lm(ids):
        logits = torch.zeros(ids.size(0), ids.size(1), V)
        logits[:, -1] = -torch.arange(V, dtype=torch.float) * 0.01
        logits[:, -1, 10] = 1.0
        return logits

    monkeypatch.setattr(m, "forward_lm", fake_forward_lm)
    return m


def test_frequency_penalty_breaks_period_one_loop(monkeypatch):
    m = _sticky_model(monkeypatch)
    kw = dict(max_new_tokens=20, do_sample=False, eos_token_id=49, pad_token_id=0)
    p = torch.tensor([[20, 21]])
    assert m.generate_lm(p, **kw)[0].tolist() == [10] * 20                       # 不开: 一直写 10
    # n-gram 禁止 (n=8) 拦不住: 每 8 个里只禁一次, 10 仍占绝大多数
    assert m.generate_lm(p, no_repeat_ngram_size=8, **kw)[0].tolist().count(10) >= 15
    out = m.generate_lm(p, frequency_penalty=0.5, **kw)[0].tolist()
    assert out.count(10) <= 3                                                     # 出现 2~3 次后就让位
    # generate() 路由也传过去
    m.decoder_only = True
    out = m.generate(p, max_length=20, do_sample=False, eos_token_id=49, pad_token_id=0,
                     frequency_penalty=0.5)[0].tolist()
    assert out.count(10) <= 3
