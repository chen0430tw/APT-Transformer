"""quickcook 本地纯文本数据源 (--text-path) 的测试。

覆盖:
  - resolve_text_files: 文件 / 目录递归 / 通配符 / *N 上采样; 不存在、空文件、非 UTF-8 报错
  - iter_text_documents: 按空行分段并合并成约 doc_chars 的文档, 不丢文字, 不跨文件; 超长单段硬切; 分片互斥且完整
  - InterleavedStreamDataset: 只开本地文本时产出的训练块能解码回原文的连续片段, 读完一遍后循环
"""
import itertools
import re

import pytest

torch = pytest.importorskip("torch")

from apt.trainops.scripts.pretrain_quickcook import (  # noqa: E402
    InterleavedStreamDataset, iter_text_documents, resolve_text_files,
)


def _write(p, text, enc="utf-8"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode(enc))
    return str(p)


def _norm(s):
    return re.sub(r"\s+", "", s)


def test_resolve_files_dirs_globs_and_repeat(tmp_path):
    a = _write(tmp_path / "a.md", "甲\n")
    _write(tmp_path / "d" / "x.txt", "乙\n")
    _write(tmp_path / "d" / "sub" / "y.md", "丙\n")
    _write(tmp_path / "d" / "skip.json", "{}")
    got = resolve_text_files(f"{a}*3, {tmp_path / 'd'}")
    assert got[0] == (a, 3)
    assert [p.replace("\\", "/").split("/d/")[-1] for p, _ in got[1:]] == ["sub/y.md", "x.txt"]
    assert all(r == 1 for _, r in got[1:])
    got = resolve_text_files(str(tmp_path / "d" / "**" / "*.md"))
    assert len(got) == 1 and got[0][0].endswith("y.md")


def test_resolve_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_text_files(str(tmp_path / "nope.txt"))
    with pytest.raises(ValueError, match="为空"):
        resolve_text_files(_write(tmp_path / "e.txt", ""))
    with pytest.raises(ValueError, match="UTF-8"):
        resolve_text_files(_write(tmp_path / "g.txt", "中文内容" * 10, enc="gbk"))
    (tmp_path / "only_json").mkdir()
    _write(tmp_path / "only_json" / "a.json", "{}")
    with pytest.raises(FileNotFoundError, match="没有文本文件"):
        resolve_text_files(str(tmp_path / "only_json"))


def test_documents_merge_paragraphs_without_losing_text(tmp_path):
    paras = [f"第{i}段。" + "内容" * (i % 7 + 1) for i in range(300)]
    text = "﻿" + "\n\n".join(paras) + "\n"          # 带 BOM
    f = _write(tmp_path / "book.md", text)
    docs = list(iter_text_documents([(f, 1)], doc_chars=200))
    assert len(docs) > 5
    assert all(len(d) <= 400 for d in docs)
    assert all(len(d) >= 198 for d in docs[:-1])          # 除最后一篇外都合并到 ≈ doc_chars (计数含末尾分隔)
    assert "﻿" not in docs[0]
    assert _norm("".join(docs)) == _norm(text.lstrip("﻿"))
    # 段落边界保留为空行
    assert "\n\n第" in docs[0]
    # *2: 整个文件过两遍
    docs2 = list(iter_text_documents([(f, 2)], doc_chars=200))
    assert docs2 == docs + docs


def test_long_single_paragraph_is_split_and_files_not_merged(tmp_path):
    long = "长" * 1050
    f1 = _write(tmp_path / "a.txt", long)               # 没有空行, 也没有结尾换行
    f2 = _write(tmp_path / "b.txt", "短文件\n")
    docs = list(iter_text_documents([(f1, 1), (f2, 1)], doc_chars=100))
    assert all(len(d) <= 200 for d in docs)
    assert "".join(docs[:-1]) == long
    assert docs[-1] == "短文件"                           # 不和上一个文件拼在一起


def test_shards_disjoint_and_complete(tmp_path):
    f = _write(tmp_path / "c.txt", "\n\n".join(f"段落{i}" * 20 for i in range(200)))
    full = list(iter_text_documents([(f, 1)], doc_chars=150))
    parts = [list(iter_text_documents([(f, 1)], 150, s, 3)) for s in range(3)]
    assert sorted(itertools.chain(*parts)) == sorted(full)
    assert all(parts)


class _CharTok:
    """按字符编码的最小分词器 (InterleavedStreamDataset 只用 encode / eos_token_id)"""
    eos_token_id = 0

    def __init__(self, text):
        self.vocab = {c: i + 1 for i, c in enumerate(sorted(set(text)))}
        self.inv = {i: c for c, i in self.vocab.items()}

    def encode(self, s):
        return [self.vocab[c] for c in s]

    def decode(self, ids):
        return "".join(self.inv.get(int(i), "") for i in ids)


def test_dataset_text_only_yields_contiguous_chunks_and_cycles(tmp_path):
    text = "\n\n".join(f"第{i}节：" + "协变把自生成整合进结构。" * 3 for i in range(60))
    f = _write(tmp_path / "book.md", text)
    tok = _CharTok(text)
    ds = InterleavedStreamDataset(
        tok, max_seq_len=64, weights={"text": 1.0}, text_path=f, text_doc_chars=500,
        use_c4=False, use_mc4_zh=False, use_fineweb=False,
    )
    total_tokens = len(_norm(text))
    seen = 0
    for k, item in enumerate(ds):
        ids, lab = item["input_ids"], item["labels"]
        assert torch.equal(ids[1:], lab[:-1])              # labels 是右移一位
        piece = tok.decode(torch.cat([ids, lab[-1:]]).tolist())
        assert piece in text                               # 连续原文片段
        seen += len(ids) + 1
        if seen > total_tokens * 2.2:                      # 读完两遍以上: 说明会循环
            break
    else:
        pytest.fail("本地文本流提前结束 (应当循环)")


def test_dataset_bad_path_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        InterleavedStreamDataset(_CharTok("a"), max_seq_len=64, weights={"text": 1.0},
                                 text_path=str(tmp_path / "missing.md"),
                                 use_c4=False, use_mc4_zh=False, use_fineweb=False)


def test_sft_text_mix_ratio_and_labels(tmp_path):
    import json
    from apt.trainops.scripts.pretrain_quickcook import SFTPackedDataset, SFTTextMixDataset
    text = "\n\n".join(f"第{i}节：" + "协变把自生成整合进结构。" * 3 for i in range(60))
    book = _write(tmp_path / "book.md", text)
    convs = [{"prompt": f"问题{i}", "response": f"回答{i}。"} for i in range(50)]
    sft = tmp_path / "sft.json"
    sft.write_text(json.dumps(convs, ensure_ascii=False), encoding="utf-8")
    tok = _CharTok(text + "".join(c["prompt"] + c["response"] for c in convs) + "用户：助手：\n")
    sft_ds = SFTPackedDataset(tok, max_seq_len=64, sft_spec=str(sft))
    text_ds = InterleavedStreamDataset(tok, max_seq_len=64, weights={"text": 1.0}, text_path=book,
                                       text_doc_chars=500, use_c4=False, use_mc4_zh=False, use_fineweb=False)
    mix = SFTTextMixDataset(sft_ds, text_ds, text_ratio=0.3)
    n_text = n = 0
    for item in itertools.islice(mix, 2000):
        n += 1
        lab = item["labels"]
        if (lab == -100).any():                     # SFT 块: 提问部分不算 loss
            assert "用户" in tok.decode(item["input_ids"].tolist())
        else:                                       # 纯文本块: 整块算 loss, 是原文连续片段
            n_text += 1
            assert tok.decode(torch.cat([item["input_ids"], lab[-1:]]).tolist()) in text
    assert abs(n_text / n - 0.3) < 0.05
    with pytest.raises(ValueError):
        SFTTextMixDataset(sft_ds, text_ds, text_ratio=1.0)
