#!/usr/bin/env python3
"""Read-only APT QuickCook checkpoint audit. Run --help or --self-test.
Requires PyTorch >=2.2, tokenizers, matplotlib, and the APT checkout.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F


REQUIRED = {"arch", "vocab_size", "d_model", "num_heads", "num_layers", "max_seq_len"}
VARIANTS = ("stock", "output-off", "all-offdiag-off", "auto-off")
PROMPTS = (
    ("river_en", "The longest river in Africa is"),
    ("river_zh", "中国最长的河流是"),
    ("qa_zh", "问题: 中国的首都是哪里？ -> 答案:"),
    ("chat_zh", "用户：中国的首都是哪里？\n助手："),
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected JSON object")
                except ValueError as e:
                    raise ValueError(f"{path}:{i}: {e}") from e
                yield i, row


def clean_json(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def js(x):
    return json.dumps(clean_json(x), ensure_ascii=False, allow_nan=False)


def write_csv(path, rows, base=()):
    cols = list(dict.fromkeys((*base, *(k for r in rows for k in r))))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: js(v) if isinstance(v, (list, tuple, dict)) else v for k, v in r.items()})


def strip_keys(raw):
    out = {}
    for key, value in raw.items():
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if key in out or not isinstance(value, torch.Tensor):
            raise ValueError(f"Duplicate normalized key or non-tensor state entry: {key}")
        out[key] = value
    return out


def tied_equivalent(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.data_ptr() == b.data_ptr() and a.stride() == b.stride():
        return True
    return all(torch.equal(x, y) for x, y in zip(a.reshape(-1).split(1 << 20),
                                                 b.reshape(-1).split(1 << 20)))


def open_checkpoint(path, tok, mmap=True, with_hash=False):
    from apt.trainops.scripts.pretrain_quickcook import create_model_from_config
    from apt.model.layers.covariance import apply_structure, get_structure

    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except RuntimeError as e:
        if mmap and ("mmap" in str(e).lower() or "memory map" in str(e).lower()):
            raise RuntimeError(f"{path}: mmap failed. For an older, uncompressed, trusted-format "
                               "PyTorch checkpoint, retry --no-mmap (more host RAM).") from e
        raise
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_config"), dict):
        raise ValueError(f"{path}: expected QuickCook dict with model_config")
    cfg = ckpt["model_config"]
    if REQUIRED - cfg.keys() or cfg["arch"] != "apt":
        raise ValueError(f"{path}: expected arch=apt and model_config fields {sorted(REQUIRED)}")
    if not isinstance(ckpt.get("model_state_dict"), dict):
        raise ValueError(f"{path}: model_state_dict not found")
    vocab = cfg["vocab_size"]
    if len(tok.get_vocab()) != vocab or ckpt.get("tokenizer_vocab_size", vocab) != vocab:
        raise ValueError(f"{path}: tokenizer vocabulary does not match checkpoint ({vocab})")
    sd = strip_keys(ckpt["model_state_dict"])
    emb = "token_embedding.weight"
    head = "output_projection.weight"
    if emb not in sd or head not in sd or not tied_equivalent(sd[emb], sd[head]):
        raise ValueError(f"{path}: missing or unequal tied embedding/head entries")
    # CPU construction is deliberate. Stock apply_structure.refresh reads the real mask.
    model = create_model_from_config(cfg)
    spec = cfg.get("covariance_structure")
    if spec:
        if spec.get("version", 1) != 1 or len(spec.get("layers", [])) != cfg["num_layers"]:
            raise ValueError(f"{path}: unsupported or incomplete covariance spec")
        apply_structure(model, spec)
    model.load_state_dict(sd, strict=True, assign=True)
    model.output_projection.weight = model.token_embedding.weight
    model.eval().requires_grad_(False)
    structure = get_structure(model)
    if spec and structure["links"] != spec.get("links"):
        raise ValueError(f"{path}: checkpoint link mask differs from model_config")
    s = ckpt.get("scheduler_state_dict") or {}
    o = ckpt.get("optimizer_state_dict") or {}
    meta = dict(path=str(path.resolve()), file_bytes=path.stat().st_size,
                checkpoint_sha256=sha256(path) if with_hash else None,
                step=ckpt.get("global_step"), config=cfg, structure=structure,
                metrics=ckpt.get("metrics"), scheduler_last_epoch=s.get("last_epoch"),
                scheduler_lr_last=s.get("_last_lr"), scheduler_lr_base=s.get("base_lrs"),
                optimizer_state_present="optimizer_state_dict" in ckpt,
                optimizer_group_lr=[g.get("lr") for g in o.get("param_groups", [])],
                unique_parameter_count=sum(p.numel() for p in model.parameters()),
                saved_parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
                weights_tied=True)
    return model, meta


def tensor_stats(x, chunk=1 << 20):
    # Float64 sum of squares avoids single-reduction float32 error on wide embeddings.
    total = [0, 0, 0, 0.0, 0.0, 0.0]
    for z in x.detach().reshape(-1).split(chunk):
        a = z.to(torch.float64)
        nan, inf = a.isnan(), a.isinf()
        b = torch.where(nan | inf, 0.0, a)
        v = [a.numel(), int(nan.sum()), int(inf.sum()), float(b.sum()),
             float(b.square().sum()), float(b.abs().max()) if b.numel() else 0.0]
        total[:5] = [u + t for u, t in zip(total[:5], v[:5])]
        total[5] = max(total[5], v[5])
    n, nan, inf, s, ss, mx = total
    k = n - nan - inf
    return dict(elements=n, nan=nan, inf=inf, mean_finite=s/k if k else None,
                l2_finite=math.sqrt(ss) if k else None,
                rms_finite=math.sqrt(ss/k) if k else None, absmax_finite=mx if k else None)


def weight_rows(model, label, freq, tok):
    rows, groups, embed = [], defaultdict(list), []
    for name, p in model.named_parameters():
        m = re.match(r"(decoder_layers|encoder_layers)\.(\d+)\.([^.]*)", name)
        block = f"{m[1]}.{m[2]}.{m[3]}" if m else name.split(".")[0]
        d = tensor_stats(p)
        rows.append(dict(model=label, parameter=name, block=block,
                         shape=list(p.shape), dtype=str(p.dtype), **d))
        groups[block].append(d)
    blocks = []
    for block, ds in groups.items():
        n, nan, inf = (sum(d[k] for d in ds) for k in ("elements", "nan", "inf"))
        ss = math.fsum((d["l2_finite"] or 0)**2 for d in ds)
        k = n - nan - inf
        blocks.append(dict(model=label, block=block, elements=n, nan=nan, inf=inf,
                           l2_finite=math.sqrt(ss) if k else None,
                           rms_finite=math.sqrt(ss/k) if k else None))
    w = model.token_embedding.weight.detach()
    if freq:
        row_l2 = torch.cat([x.to(torch.float64).square().sum(-1).sqrt()
                            for x in w.split(max(1, (1 << 20)//w.size(1)))])
        good = row_l2.isfinite()
        order = torch.argsort(torch.where(good, row_l2, -torch.inf), descending=True, stable=True)
        ids = list(dict.fromkeys([*freq, *order[:min(32, int(good.sum()))].tolist()]))
        rank = {idx: j+1 for j, idx in enumerate(order.tolist()) if bool(good[idx])}
        for idx in ids:
            embed.append(dict(model=label, token_id=idx, token=tok.id_to_token(idx),
                              reference_count=freq.get(idx, 0), embedding_row_l2=float(row_l2[idx]),
                              embedding_row_rms=float(row_l2[idx])/math.sqrt(w.size(1)),
                              embedding_row_l2_rank=rank.get(idx)))
    return rows, blocks, embed


@dataclass
class Sample:
    sid: str
    group: str
    ids: list
    labels: list
    batch_id: str = ""

    def check(self, vocab):
        if not self.ids or len(self.ids) != len(self.labels):
            raise ValueError("input_ids and labels must be nonempty and equally long")
        if any(type(t) is not int or not 0 <= t < vocab for t in self.ids):
            raise ValueError("invalid input token ID")
        if any(type(t) is not int or not (t == -100 or 0 <= t < vocab) for t in self.labels):
            raise ValueError("invalid label ID")
        if not any(t != -100 for t in self.labels):
            raise ValueError("sample has no supervised labels")
        return self


def read_samples(path, tok, vocab, max_seq, limit, require_exact):
    samples, seen, truncated, mismatches = [], set(), 0, 0
    for line, row in jsonl(path):
        try:
            sid, group = str(row.get("id", line)), str(row.get("group", "eval"))
            if sid in seen:
                raise ValueError(f"duplicate id {sid!r}")
            seen.add(sid)
            batch_id = str(row.get("batch_id", ""))
            if "input_ids" in row or "labels" in row:
                ids, labels = row["input_ids"], row["labels"]
                Sample(sid, group, ids, labels).check(vocab)
                # The last real label can be the token just outside input_ids;
                # right padding may follow it in the collated checkpoint probe.
                last_scored = max(j for j, t in enumerate(labels) if t != -100)
                mismatches += sum(t != -100 and t != b
                                  for t, b in zip(labels[:last_scored], ids[1:]))
            elif require_exact:
                raise ValueError("--exact-probe requires input_ids and already shifted labels")
            elif "text" in row:
                tokens = tok.encode(row["text"]).ids
                ids, labels = tokens[:-1], tokens[1:]
            else:
                prompt = row["prompt"]
                p = tok.encode(prompt).ids
                full = tok.encode(prompt + row["completion"]).ids
                if not p or full[:len(p)] != p:
                    raise ValueError("BPE prompt boundary changed on concatenation. Include the "
                                     "separator in completion or provide explicit token IDs/labels.")
                ids, labels = full[:-1], [-100]*(len(p)-1) + full[len(p):]
            if len(ids) > max_seq:
                if require_exact:
                    raise ValueError("--max-seq would truncate an exact probe")
                truncated += 1
                ids, labels = ids[:max_seq], labels[:max_seq]
            samples.append(Sample(sid, group, ids, labels, batch_id).check(vocab))
        except (ValueError, TypeError, KeyError) as e:
            raise ValueError(f"{path}:{line}: {e}") from e
        if limit and len(samples) >= limit:
            break
    if not samples:
        raise ValueError("No evaluation samples")
    return samples, dict(truncated_samples=truncated, internal_shift_mismatches=mismatches,
                         source_rows=len(samples), exact_probe_declared=require_exact,
                         sample_ids=[s.sid for s in samples])


def reference_freq(path, samples, tok, specials):
    freq = Counter()
    if path:
        for _, row in jsonl(path):
            freq.update(tok.encode(row["text"]).ids)
    else:
        for x in samples:
            freq.update(t for t in x.labels if t != -100)
    for t in specials:
        freq.pop(t, None)
    return freq


def batches(samples, n):
    batch = []
    for s in samples:
        if batch and (len(batch) == n or len(s.ids) != len(batch[0].ids)
                      or s.batch_id != batch[0].batch_id):
            yield batch
            batch = []
        batch.append(s)
    if batch:
        yield batch


def amp_for(device, dtype):
    return (torch.autocast(device_type=device.type, dtype=dtype, cache_enabled=False)
            if dtype is not None else nullcontext())


@contextmanager
def ablate(model, variant):
    links = getattr(model, "covariant_links", None)
    mask = None
    flags = []
    try:
        if links is not None and variant in ("output-off", "all-offdiag-off"):
            mask = links.mask.clone()
            if variant == "output-off":
                links.mask[-1, :-1] = 0
            else:
                links.mask.copy_(links.mask.diag().diag())
            links.refresh()
        if variant == "auto-off":
            flags = [(l.self_attn, l.self_attn.use_autopoietic) for l in model.decoder_layers]
            for mod, _ in flags:
                mod.use_autopoietic = False
        yield
    finally:
        if mask is not None:
            links.mask.copy_(mask)
            links.refresh()
        for mod, old in flags:
            mod.use_autopoietic = old


@contextmanager
def snapshot_eval_buffers(model):
    # LeftSpinResidual increments counters even in eval. Keep mapped CPU state unchanged
    # between report branches, without copying the model or exposing any weight edits.
    bufs = [(b, b.clone()) for m in model.modules() if type(m).__name__ == "LeftSpinResidual"
            for b in m.buffers()]
    try:
        yield
    finally:
        for b, old in bufs:
            b.copy_(old)


def hidden(model, ids):
    with patch.object(model.output_projection, "forward", lambda x: x):
        return model.forward_lm(ids, return_hidden=True)[1]


def project(model, x, device, amp):
    with amp_for(device, amp):
        return model.output_projection(x).float()


class Activations:
    def __init__(self, model, enabled):
        self.model, self.enabled = model, enabled
        self.data, self.handles = {}, []
        self.keep = None

    def collect(self, name, dim, value, eps=None):
        x = value[0] if isinstance(value, tuple) else value
        x = x.detach()
        if x.ndim != 3 or tuple(x.shape[:2]) != tuple(self.keep.shape):
            raise ValueError(f"{name}: expected [batch,seq,channels]")
        chunks = (("q", "k", "v"), x.chunk(3, dim=-1)) if dim == "qkv" else ((dim,), (x,))
        for kind, x in zip(*chunks):
            a = x[self.keep].float()
            if not a.numel():
                continue
            ok = a.isfinite()
            z = torch.where(ok, a, 0.0)
            vals = [a.numel(), ok.sum(), a.isnan().sum(), a.isinf().sum(),
                    z.sum(dtype=torch.float64), z.square().sum(dtype=torch.float64), z.abs().max()]
            v = torch.stack([torch.as_tensor(t, device=a.device, dtype=torch.float64)
                             for t in vals]).tolist()
            key = (name, kind, str(x.dtype), eps)
            prev = self.data.get(key, [0.]*7)
            self.data[key] = [a+b for a, b in zip(prev[:6], v[:6])] + [max(prev[6], v[6])]

    def watch(self, name, mod, kind="out", pre=False):
        if mod is None:
            return
        eps = getattr(mod, "eps", None)
        if pre:
            def pre_hook(m, args, kwargs):
                self.collect(name, "in", args[0] if args else kwargs["tgt"], eps)
            self.handles.append(mod.register_forward_pre_hook(pre_hook, with_kwargs=True))
        else:
            def post_hook(m, args, output):
                self.collect(name, kind, output, eps)
            self.handles.append(mod.register_forward_hook(post_hook))

    def __enter__(self):
        if self.enabled:
            self.watch("position_plus_embedding", self.model.positional_encoding)
            self.watch("decoder_norm", self.model.decoder_norm, pre=True)
            self.watch("decoder_norm", self.model.decoder_norm)
            for i, layer in enumerate(self.model.decoder_layers):
                self.watch(f"decoder_layers.{i}", layer, pre=True)
                self.watch(f"decoder_layers.{i}", layer)
                for n in ("self_attn", "ffn", "norm1", "norm3"):
                    mod = getattr(layer, n)
                    if n.startswith("norm"):
                        self.watch(f"decoder_layers.{i}.{n}", mod, pre=True)
                    self.watch(f"decoder_layers.{i}.{n}", mod)
                sa = layer.self_attn
                if sa.qkv_proj is not None:
                    self.watch(f"decoder_layers.{i}.self_attn.qkv_proj", sa.qkv_proj, "qkv")
                else:
                    for name, kind in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
                        self.watch(f"decoder_layers.{i}.self_attn.{name}", getattr(sa, name), kind)
        return self

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()

    def rows(self, tag):
        return [dict(**tag, module=name, signal=kind, dtype=dt, eps=eps, elements=int(n),
                     nan=int(nan), inf=int(inf), mean_finite=s/k if k else None,
                     rms_finite=math.sqrt(ss/k) if k else None, absmax_finite=mx if k else None)
                for (name, kind, dt, eps), (n,k,nan,inf,s,ss,mx) in self.data.items()]


METRIC_FIELDS = ("ce", "entropy", "entropy_over_log_vocab", "top1_prob", "topk_mass",
                 "top1_minus_top2_logit", "target_top1", "target_in_topk", "highfreq_mass",
                 "highfreq_target_rate", "highfreq_argmax_rate", "logit_mean", "logit_row_std",
                 "logit_row_rms", "logit_row_absmax", "ce_half_logits")
COUNT_FIELDS = ("positions", "finite_positions", "nonfinite_logit_elements", "nan_logits", "inf_logits")


class Metrics:
    def __init__(self):
        self.vals = Counter()
        self.n = Counter()
        self.preds = Counter()
        self.logit_min = None
        self.logit_max = None

    def add(self, sums, n, counts, extrema, predictions):
        self.vals.update(sums)
        self.n.update(counts)
        self.n["finite_positions"] += n
        self.preds.update(predictions)
        if extrema is not None:
            lo, hi = extrema
            self.logit_min = lo if self.logit_min is None else min(lo, self.logit_min)
            self.logit_max = hi if self.logit_max is None else max(hi, self.logit_max)

    def row(self):
        n = self.n["finite_positions"]
        d = {k: self.n[k] for k in COUNT_FIELDS}
        d.update({k: self.vals[k]/n if n else None for k in METRIC_FIELDS})
        ce = d["ce"]
        token_entropy = -math.fsum((c/n)*math.log(c/n) for c in self.preds.values()) if n else None
        if n:
            mode, repeats = min(self.preds.items(), key=lambda x: (-x[1], x[0]))
        else:
            mode, repeats = None, 0
        return dict(**d, perplexity=math.exp(ce) if ce is not None and ce < 700 else None,
                    logit_min=self.logit_min, logit_max=self.logit_max,
                    argmax_distinct=len(self.preds), argmax_mode_id=mode,
                    argmax_mode_share=repeats/n if n else None, argmax_token_entropy=token_entropy)


def score(z, labels, hi_ids, k):
    """Compute summaries over finite rows only, explicitly counting all rejected rows."""
    n = z.shape[0]
    nan, inf = z.isnan(), z.isinf()
    good = ~(nan | inf).any(-1)
    counts = dict(positions=n, nan_logits=int(nan.sum()), inf_logits=int(inf.sum()))
    counts["nonfinite_logit_elements"] = counts["nan_logits"] + counts["inf_logits"]
    if not bool(good.any()):
        return {}, 0, counts, None, Counter()
    a, y = z[good], labels[good]
    # log_softmax gives a stable entropy even when logits are large.
    logp = F.log_softmax(a, -1)
    p = logp.exp()
    guess = a.argmax(-1)
    top = a.topk(max(2, k), dim=-1)
    top_y = top.indices[:, :k]
    yy = y[:, None]
    probs = p.gather(-1, top_y)
    lp = logp.gather(-1, yy).squeeze(-1)
    ent = -torch.xlogy(p, p).sum(-1)
    hi = hi_ids if len(hi_ids) else torch.empty(0, device=a.device, dtype=torch.long)
    values = (-lp, ent, ent/math.log(a.shape[-1]), p.gather(-1, guess[:, None]).squeeze(-1),
              probs.sum(-1), top.values[:, 0] - top.values[:, 1], guess == y, (top_y == yy).any(-1),
              p.index_select(-1, hi).sum(-1), torch.isin(y, hi), torch.isin(guess, hi),
              a.mean(-1), a.std(-1, correction=0), a.square().mean(-1).sqrt(),
              a.abs().amax(-1), F.cross_entropy(a*0.5, y, reduction="none"))
    vals = torch.stack([v.sum(dtype=torch.float64) for v in values]).tolist()
    return (dict(zip(METRIC_FIELDS, vals)), a.shape[0], counts,
            (float(a.min()), float(a.max())), Counter(guess.tolist()))


def evaluate(model, samples, a, device, amp, tag, hi, tok):
    total = Metrics()
    by_group = defaultdict(Metrics)
    rows = []
    n_vocab = model.config.vocab_size
    high = torch.tensor(hi, device=device, dtype=torch.long)
    with Activations(model, not a.no_activations) as acts:
        for block in batches(samples, a.micro_batch):
            ids = torch.tensor([s.ids for s in block], device=device, dtype=torch.long)
            labels = torch.tensor([s.labels for s in block], device=device, dtype=torch.long)
            # No mask is passed in QuickCook. Only trailing, non-scored padding is
            # excluded from hook stats; it is left in the actual forward unchanged.
            last = labels.ne(-100).flip(-1).to(torch.int32).argmax(-1)
            acts.keep = torch.arange(ids.shape[1], device=device)[None] < ids.shape[1] - last[:, None]
            with amp_for(device, amp):
                x = model.forward_lm(ids) if a.native_head else hidden(model, ids)
            for i, sample in enumerate(block):
                part = Metrics()
                take = labels[i].ne(-100).nonzero().flatten()
                for ix in take.split(a.logit_chunk):
                    xx = x[i].index_select(0, ix)
                    z = xx.float() if a.native_head else project(model, xx, device, amp)
                    summary = score(z, labels[i].index_select(0, ix), high, min(a.topk, n_vocab))
                    for aggregate in (part, by_group[sample.group], total):
                        aggregate.add(*summary)
                rows.append(dict(**tag, sample_id=sample.sid, group=sample.group,
                                 input_positions=len(sample.ids), **part.row()))
    group_rows = [dict(**tag, group=key, **m.row()) for key, m in sorted(by_group.items())]
    tokens = [dict(**tag, token_id=t, token=tok.id_to_token(t), argmax_count=c,
                   argmax_share=c/total.n["finite_positions"], highfreq_reference=t in hi)
              for t,c in sorted(total.preds.items(), key=lambda tc: (-tc[1], tc[0]))]
    return dict(**tag, **total.row()), rows, group_rows, tokens, acts.rows(tag)


def diff_vectors(x, y):
    d = x - y
    if not (bool(x.isfinite().all()) and bool(y.isfinite().all())):
        return dict(max_abs=None, rms=None, centered_rms=None, argmax_changed=None)
    return dict(max_abs=float(d.abs().max()), rms=float(d.square().mean().sqrt()),
                centered_rms=float((d-d.mean(-1, keepdim=True)).square().mean().sqrt()),
                argmax_changed=bool((x.argmax(-1) != y.argmax(-1)).any()))


def audit_prefix(model, samples, a, device, amp, tag):
    rows = []
    pick = [s for s in samples if len(s.ids) >= 4][:a.prefix_checks] if a.prefix_checks else []
    for s in pick:
        k = min(len(s.ids), a.max_seq, a.prefix_length)
        ids = torch.tensor([s.ids[:k]], device=device, dtype=torch.long)
        # Prefer a scored position near the middle so both paths can report the
        # same target's loss, including for completion-only samples.
        valid = [j for j in range(k-1) if s.labels[j] != -100]
        split = min(valid, key=lambda j: abs(j+1-k//2))+1 if valid else k//2
        cut = ids[:, :split]
        changed = ids.clone()
        changed[:, split:] = (changed[:, split:] + 1) % model.config.vocab_size
        with amp_for(device, amp):
            # Stock and streamed heads are compared on identical IDs and warm runtime.
            stock = model.forward_lm(ids)[0, split-1].float()
            full_h = hidden(model, ids)[0, split-1:split]
            cut_h = hidden(model, cut)[0, -1:]
            alt_h = hidden(model, changed)[0, split-1:split]
        full = project(model, full_h, device, amp)[0]
        target = s.labels[split-1]
        nll = lambda v: float(-v.log_softmax(-1)[target]) if target != -100 and bool(v.isfinite().all()) else None
        nll_full = nll(full)
        for kind, b in (("stock_vs_chunk", stock),
                        ("truncate_suffix", project(model, cut_h, device, amp)[0]),
                        ("replace_suffix_same_length", project(model, alt_h, device, amp)[0])):
            nll_other = nll(b)
            rows.append(dict(**tag, sample_id=s.sid, check=kind, prefix_tokens=split,
                             full_tokens=k, target_id=target if target != -100 else None,
                             nll_full=nll_full, nll_compared=nll_other,
                             delta_nll=(nll_other-nll_full if nll_other is not None and nll_full is not None else None),
                             **diff_vectors(full, b)))
    return rows


def generation(model, tok, prompts, a, device, amp, tag, specials):
    rows = []
    for pid, prompt in prompts:
        if not a.generate:
            break
        seq = tok.encode(prompt).ids
        if not seq or len(seq) + a.generate > a.max_seq:
            rows.append(dict(**tag, prompt_id=pid, prompt=prompt, mode="skipped",
                             note="empty encoding or exceeds --max-seq including generation budget"))
            continue
        init = torch.tensor([seq], device=device, dtype=torch.long)
        eos, pad = specials.get("eos"), specials.get("pad")
        # Raw argmax intentionally does not mask pad/unk. It uses the native full
        # output projection like generate_lm, so first-token differences are meaningful.
        raw, raw_fail = [], False
        ids = init
        with amp_for(device, amp):
            for _ in range(a.generate):
                z = model.forward_lm(ids)[0, -1, :]
                if not bool(z.isfinite().all()):
                    raw_fail = True
                    break
                t = int(z.argmax())
                raw.append(t)
                if t == eos:
                    break
                ids = torch.cat((ids, ids.new_tensor([[t]])), dim=1)
            if raw_fail:
                repo = None
            else:
                repo = model.generate_lm(init, max_new_tokens=a.generate, do_sample=False,
                                         temperature=1.0, repetition_penalty=1.0,
                                         eos_token_id=eos, pad_token_id=pad,
                                         no_repeat_ngram_size=0, frequency_penalty=0.0)[0].tolist()
        for mode, arr in (("raw_argmax", raw), ("repo_greedy", repo)):
            if arr is None:
                rows.append(dict(**tag, prompt_id=pid, prompt=prompt, mode=mode,
                                 note="skipped because raw path had nonfinite logits"))
                continue
            count = Counter(arr)
            rows.append(dict(**tag, prompt_id=pid, prompt=prompt, mode=mode, prompt_ids=seq,
                             generated_ids=arr, continuation=tok.decode(arr, skip_special_tokens=False),
                             first_id=arr[0] if arr else None, emitted=len(arr),
                             eos_stopped=bool(arr and arr[-1] == eos), distinct_ids=len(count),
                             mode_share=max(count.values())/len(arr) if arr else None,
                             consecutive_repeat_rate=(sum(x==y for x,y in zip(arr,arr[1:]))/(len(arr)-1)
                                                      if len(arr)>1 else None),
                             note="nonfinite raw logits" if raw_fail else ""))
    return rows


def link_rows(model, label, cfg):
    links = getattr(model, "covariant_links", None)
    if links is None:
        return []
    m, c = links.mask.cpu(), links.coef.detach().cpu()
    if not bool((m.triu(1) == 0).all()) or not bool((m.diag() == 1).all()):
        raise ValueError("Invalid covariance mask: expected causal lower triangle and unit diagonal mask")
    pending = (cfg.get("covariance_structure") or {}).get("pending")
    return [dict(model=label, row=i, source=j, output_row=i==m.shape[0]-1, active=bool(m[i,j]),
                 saved_coef=float(c[i,j]), effective_coef=float(m[i,j]*c[i,j]),
                 checkpoint_pending=bool(pending))
            for i in range(m.shape[0]) for j in range(i+1)]


def read_logs(path):
    cov, progress, warnings = [], [], []
    if not path:
        return cov, progress, warnings
    candidates = {"covariance_log.jsonl", "progress.log", "training_trace.jsonl"}
    byte_cap = 128 << 20
    json_fields = ("time", "event", "step", "decision", "level", "op", "target", "loss",
                   "loss_before", "loss_after", "loss_now", "expected", "margin", "reason",
                   "loss_after_rollback", "train_loss", "train_loss_kind", "val_metric",
                   "val_metric_observed", "grad_norm", "post_clip_grad_norm", "lr")
    with tarfile.open(path, mode="r|*") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in candidates:
                continue
            if member.size > byte_cap:
                warnings.append(f"Skipped oversized log: {member.name}")
                continue
            f = tar.extractfile(member)
            n = rejected = 0
            for i, line in enumerate(f, 1):
                txt = line.decode("utf-8", errors="replace").strip()
                if not txt:
                    continue
                if name.endswith(".jsonl"):
                    try:
                        row = json.loads(txt)
                        step = row.get("step")
                        if type(step) is not int:
                            raise ValueError()
                    except (ValueError, AttributeError):
                        rejected += 1
                        continue
                    target = cov if name.startswith("covariance") else progress
                    d = {k: row[k] for k in json_fields if k in row}
                    target.append(dict(member=member.name, line=i, **d))
                else:
                    # QuickCook writes Step current/total | loss … | lr …
                    step = re.search(r"\bstep\s*[=:]?\s*(\d+)", txt, re.I)
                    loss = re.search(r"\bloss\s*[=:]?\s*([-+0-9.eE]+|nan|inf)\b", txt, re.I)
                    lr = re.search(r"\blr\s*[=:]?\s*([-+0-9.eE]+|nan|inf)\b", txt, re.I)
                    if not step or not (loss or lr):
                        continue
                    try:
                        progress.append(dict(member=member.name, line=i, step=int(step[1]),
                                             train_loss=float(loss[1]) if loss else None,
                                             train_loss_kind="display_smoothed",
                                             lr=float(lr[1]) if lr else None))
                    except ValueError:
                        rejected += 1
                        continue
                n += 1
            if not n or rejected:
                warnings.append(f"{member.name}: parsed {n}, rejected {rejected} lines")
    if not cov and not progress:
        warnings.append("No recognized progress or covariance rows in the log archive.")
    return cov, progress, warnings


def paired_rows(rows, base):
    index = {(r["model"], r["variant"], r["sample_id"]): r for r in rows}
    out = []
    for r in rows:
        for kind, ref in (("cross_checkpoint_stock", index.get((base, "stock", r["sample_id"]))),
                          ("within_checkpoint_ablation", index.get((r["model"], "stock", r["sample_id"])))):
            if kind == "cross_checkpoint_stock" and (r["variant"] != "stock" or r["model"] == base):
                continue
            if kind == "within_checkpoint_ablation" and r["variant"] == "stock":
                continue
            if ref is None:
                continue
            full = (r["finite_positions"] == r["positions"] == ref["positions"] == ref["finite_positions"])
            d = {f"delta_{k}": r[k]-ref[k] if full else None
                 for k in ("ce", "entropy", "logit_row_std", "highfreq_mass", "highfreq_argmax_rate")}
            out.append(dict(comparison=kind, model=r["model"], variant=r["variant"],
                            reference=ref["model"], reference_variant=ref["variant"],
                            sample_id=r["sample_id"], positions=r["positions"], comparable=full, **d))
    return out


def make_plots(out, tabs, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    prefix = "SYNTHETIC SELF-TEST — " if synthetic else ""
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)

    rows = tabs["summary"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    labels = [f'{r["model"]}\n{r["variant"]}' for r in rows]
    for ax, metric in zip(axs.flat, ("ce", "entropy", "logit_row_std", "highfreq_mass")):
        ax.bar(range(len(rows)), [r[metric] if r[metric] is not None else float("nan") for r in rows])
        ax.set_title(metric)
        ax.set_xticks(range(len(rows)), labels, rotation=30, ha="right", fontsize=8)
    fig.suptitle(prefix + "Fixed-input checkpoint audit")
    save(fig, "summary.png")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    series = defaultdict(list)
    for r in tabs["activations"]:
        if r["variant"] != "stock":
            continue
        m = re.fullmatch(r"decoder_layers\.(\d+)(?:\.(norm1|norm3))?", r["module"])
        if m and r["rms_finite"] is not None:
            axis = 0 if m[2] is None else 1
            series[axis,r["model"],m[2] or "block",r["signal"]].append((int(m[1]), r["rms_finite"]))
    for (i,model,kind,signal), points in series.items():
        axs[i].plot(*zip(*sorted(points)), marker=".", label=f"{model} {kind} {signal}")
    if series:
        for i, ax in enumerate(axs):
            ax.set(xlabel="Decoder layer (zero-based)", ylabel="RMS",
                   title=("Block input/output" if i==0 else "Norm1/Norm3 before and after"))
            if ax.has_data():
                ax.legend(fontsize=7)
        fig.suptitle(prefix + "Layer activation profiles (stock)")
        save(fig, "activations.png")
    else:
        plt.close(fig)

    series = defaultdict(list)
    for r in tabs["weight_groups"]:
        m = re.fullmatch(r"decoder_layers\.(\d+)\.(self_attn|ffn|norm1|norm3)", r["block"])
        if m and r["rms_finite"] is not None:
            series[r["model"],m[2]].append((int(m[1]),r["rms_finite"]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for (model, part), points in series.items():
        axs[0 if part in ("self_attn", "ffn") else 1].plot(*zip(*sorted(points)), marker=".",
                                                          label=f"{model} {part}")
    for ax in axs:
        ax.set(xlabel="Decoder layer (zero-based)", ylabel="Parameter RMS")
        if ax.has_data():
            ax.legend(fontsize=8)
    fig.suptitle(prefix + "Stored weights before device/dtype conversion")
    save(fig, "weights.png")

    pt = defaultdict(list)
    for r in tabs["covariance_events"]:
        loss = r.get("loss") if r.get("event") == "reflect" else None
        if isinstance(loss, (int,float)) and math.isfinite(loss):
            pt[r["member"]].append((r["step"], loss))
    train = defaultdict(list)
    for r in tabs["training_log"]:
        loss = r.get("train_loss")
        if isinstance(loss, (int,float)) and math.isfinite(loss):
            train[r["member"]].append((r["step"], loss))
    if pt or train:
        fig, axs = plt.subplots(2, 1, figsize=(11, 7.5))
        for ax, data, ylabel in zip(axs, (pt, train), ("Fixed reflection CE", "Training loss")):
            for member, points in data.items():
                ax.plot(*zip(*points), label=member, linewidth=1)
                if data is pt:
                    for r in tabs["covariance_events"]:
                        if r["member"] == member and r.get("event") == "apply":
                            ax.axvline(r["step"], linewidth=0.45, alpha=0.3, color="gray")
            ax.set(xlabel="Stage-local step (not concatenated)", ylabel=ylabel)
            if data:
                ax.legend(fontsize=6)
        fig.suptitle(prefix + "Archived logs (not current checkpoint evaluations)")
        save(fig, "archive_logs.png")


def resolution(a):
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else "cpu" if a.device == "auto" else a.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("--device must be auto, cpu, cuda or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu or check your PyTorch installation")
        cap = torch.cuda.get_device_capability(device)
        if cap[0] < 8 and (a.amp in ("auto", "bf16") or a.weights_dtype == "bf16"):
            raise ValueError("This device is not Ampere or newer. Use --amp off --weights-dtype saved.")
    amp = (torch.bfloat16 if a.amp == "bf16" or a.amp == "auto" and device.type == "cuda"
           else None)
    return device, amp


def run(a, synthetic=False):
    from tokenizers import Tokenizer
    from apt.model.layers.covariance import _probe_mode
    device, amp = resolution(a)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    torch.set_num_threads(a.cpu_threads)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Output directory is not empty: {out}")
    tok = Tokenizer.from_file(str(a.tokenizer))
    # A saved tokenizer can carry persistent padding/truncation settings. Don't let it
    # silently modify raw probe text. Keep the normal tokenizer postprocessor.
    tok.no_padding()
    tok.no_truncation()
    vocab = tok.get_vocab_size()
    if vocab < 2:
        raise ValueError("Tokenizer needs at least two IDs")
    specials = {}
    for key, names in {"pad": ("<pad>",), "unk": ("<unk>",), "bos": ("<bos>", "<s>"),
                       "eos": ("<eos>", "</s>")}.items():
        specials[key] = next((v for n in names if (v := tok.token_to_id(n)) is not None), None)
    special_ids = {t for t in specials.values() if t is not None}
    samples, data_meta = read_samples(a.eval_jsonl, tok, vocab, a.max_seq,
                                     a.max_samples, a.exact_probe)
    ref = reference_freq(a.frequency_jsonl, samples, tok, special_ids)
    if not ref:
        raise ValueError("No non-special tokens for frequency reference")
    hi = sorted(ref, key=lambda t: (-ref[t],t))[:a.highfreq_top]
    if a.prompts_jsonl:
        prompts = [(str(r.get("id", line)), r["prompt"]) for line, r in jsonl(a.prompts_jsonl)]
    else:
        prompts = PROMPTS
    cov_events, train_log, errors = read_logs(a.logs)
    warnings = errors.copy()
    if not a.frequency_jsonl:
        warnings.append("High-frequency IDs are from scored labels, not an independent training corpus.")
    if not a.exact_probe:
        warnings.append("This is an audit set, not established as the original four historical batches.")
    if data_meta["internal_shift_mismatches"]:
        warnings.append("Explicit labels differ from input_ids[t+1] at some nonignored internal positions.")
    tabs = defaultdict(list, covariance_events=cov_events, training_log=train_log)
    tabs["reference_tokens"] = [dict(token_id=t, token=tok.id_to_token(t), count=ref[t],
                                     reference_share=ref[t]/ref.total(), rank=i)
                                for i,t in enumerate(hi, 1)]
    metas = {}
    seen_labels = set()
    for raw in a.ckpt:
        label, sep, raw_path = raw.partition("=")
        if not sep or not label or not raw_path or label in seen_labels or label == "stock":
            raise ValueError(f"Use distinct --ckpt LABEL=PATH entries: {raw!r}")
        seen_labels.add(label)
        print(f"[audit] Loading {label} on CPU", flush=True)
        t0 = time.monotonic()
        model, meta = open_checkpoint(Path(raw_path), tok, not a.no_mmap, a.hash_checkpoints)
        if a.max_seq > model.config.max_seq_len:
            raise ValueError(f"{label}: --max-seq exceeds saved context ({model.config.max_seq_len})")
        cfg = model.config
        meta["model_special_ids"] = {k: getattr(cfg, f"{k}_token_id", None) for k in specials}
        meta["special_id_mismatches"] = {k: [specials[k], meta["model_special_ids"][k]]
                                         for k in specials if specials[k] != meta["model_special_ids"][k]}
        if meta["special_id_mismatches"]:
            warnings.append(f"{label}: tokenizer vs model special IDs differ; see manifest. "
                            "The repository greedy call takes pad/eos from tokenizer; unk from config.")
        p, g, e = weight_rows(model, label, {t:ref[t] for t in hi}, tok)
        for key, rows in (("weights",p),("weight_groups",g),("embedding_rows",e)):
            tabs[key].extend(rows)
        tabs["covariance_links"].extend(link_rows(model, label, meta["config"]))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            mb = torch.cuda.mem_get_info(device)[0] / (1 << 20)
            meta["cuda_available_before_transfer_mib"] = mb
        # Avoid a second embedding allocation when Module.to visits a tied head.
        model.output_projection.register_parameter("weight", None)
        if a.weights_dtype == "bf16":
            model.to(device=device, dtype=torch.bfloat16)
        else:
            model.to(device=device)
        model.output_projection.weight = model.token_embedding.weight
        meta["runtime_parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
        layers = meta["structure"]["layers"]
        links = meta["structure"]["links"]
        meta["variant_structural_changes"] = dict(
            stock=0, **{"output-off": sum(t > 0 for t in links[-1][:-1]) if links else 0,
                        "all-offdiag-off": sum(t > 0 for i,row in enumerate(links) for t in row[:i]) if links else 0,
                        "auto-off": sum(row["autopoietic"] for row in layers)})
        if amp is None and a.weights_dtype == "saved" and len(meta["runtime_parameter_dtypes"]) > 1:
            warnings.append(f"{label}: mixed saved dtypes without autocast may not share an operator dtype.")
        for variant in a.variants:
            print(f"[audit] {label} / {variant}", flush=True)
            tag = dict(model=label, variant=variant)
            with torch.inference_mode(), snapshot_eval_buffers(model), ablate(model, variant):
                with _probe_mode(model) if a.exact_probe else nullcontext():
                    report = evaluate(model, samples, a, device, amp, tag, hi, tok)
                tabs["summary"].append(report[0])
                for name, rows in zip(("samples", "groups", "argmax_tokens", "activations"), report[1:]):
                    tabs[name].extend(rows)
                tabs["prefix_checks"].extend(audit_prefix(model, samples, a, device, amp, tag))
                tabs["generation"].extend(generation(model, tok, prompts, a, device, amp, tag, specials))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            meta["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / (1 << 20)
            meta["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / (1 << 20)
        meta["seconds"] = time.monotonic() - t0
        metas[label] = meta
        del model, cfg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    base = a.baseline or next(iter(metas))
    if base not in metas:
        raise ValueError(f"--baseline {base!r} is not a checkpoint label")
    tabs["paired_deltas"] = paired_rows(tabs["samples"], base)
    schema = {
        "summary": ("model","variant"), "samples": ("model","variant","sample_id"),
        "groups": ("model","variant","group"), "argmax_tokens": ("model","variant","token_id"),
        "activations": ("model","variant","module","signal"), "weights": ("model","parameter"),
        "weight_groups": ("model","block"), "embedding_rows": ("model","token_id"),
        "covariance_links": ("model","row","source"), "reference_tokens": ("token_id","rank"),
        "prefix_checks": ("model","variant","sample_id","check"),
        "generation": ("model","variant","prompt_id","mode"),
        "covariance_events": ("member","line","step","event"),
        "training_log": ("member","line","step"), "paired_deltas": ("comparison","model","sample_id"),
    }
    for name, cols in schema.items():
        rows = tabs[name]
        if synthetic:
            cols = ("synthetic_self_test", *cols)
            rows = [dict(synthetic_self_test=True, **r) for r in rows]
        write_csv(out / f"{name}.csv", rows, cols)
    try:
        revision = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(a.repo), "status", "--porcelain",
                                              "--untracked-files=no"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    from apt.trainops.scripts import pretrain_quickcook
    mf = dict(synthetic_self_test=synthetic, python=sys.version.split()[0], torch=str(torch.__version__),
              cuda_build=torch.version.cuda, device=str(device),
              gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
              repo_git_revision=revision, repo_tracked_files_modified=dirty,
              quickcook_source=str(Path(pretrain_quickcook.__file__).resolve()),
              tokenizer_sha256=sha256(a.tokenizer), tokenizer_special_ids=specials,
              eval_sha256=sha256(a.eval_jsonl), frequency_sha256=sha256(a.frequency_jsonl) if a.frequency_jsonl else None,
              prompts_sha256=sha256(a.prompts_jsonl) if a.prompts_jsonl else None,
              amp=str(amp), weights_dtype=a.weights_dtype, baseline=base,
              data=data_meta, reference_non_special_tokens=ref.total(), highfreq_ids=hi,
              measurements=dict(attention_mask="none (stock QuickCook)", aux_loss="excluded",
                                ce_path="original full sequence; not asserted strictly causal",
                                output_head="native" if a.native_head else "chunked",
                                covariance_capture=a.exact_probe,
                                micro_batch=a.micro_batch, logit_chunk=a.logit_chunk,
                                topk=min(a.topk,vocab), max_seq=a.max_seq,
                                activation_positions="all input through last supervised label in each row"),
              checkpoints=metas, warnings=warnings, argv=sys.argv[1:])
    (out / "manifest.json").write_text(json.dumps(clean_json(mf), indent=2, ensure_ascii=False)+"\n",
                                      encoding="utf-8")
    if not a.no_plots:
        make_plots(out, tabs, synthetic)
    for w in warnings:
        print(f"[note] {w}", file=sys.stderr)
    print(f"[done] {out}", flush=True)
    return tabs, mf


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=Path.cwd(), help="APT checkout (default: current directory)")
    p.add_argument("--ckpt", action="append", default=[], metavar="LABEL=PATH",
                   help="Repeat for 57M stage1, 1B stage1, 1B ft430, etc.")
    p.add_argument("--baseline", help="Stock reference label for paired deltas (default: first model)")
    p.add_argument("--tokenizer", type=Path, help="Exact shared QuickCook tokenizer.json")
    p.add_argument("--eval-jsonl", type=Path, help="Repeated {text}, {prompt,completion}, or {input_ids,labels}")
    p.add_argument("--frequency-jsonl", type=Path, help="Independent {text} JSONL to define high-frequency IDs")
    p.add_argument("--prompts-jsonl", type=Path, help="Optional {id,prompt} generation prompts")
    p.add_argument("--logs", type=Path, help="Optional .tgz with covariance/progress logs (read without extracting)")
    p.add_argument("--out", type=Path, help="New or empty results directory")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    p.add_argument("--amp", choices=("auto","off","bf16"), default="auto", help="Auto: CUDA BF16, CPU off")
    p.add_argument("--weights-dtype", choices=("saved","bf16"), default="saved")
    p.add_argument("--micro-batch", type=int, default=1, help="Keep matching sequence lengths and batch_id together")
    p.add_argument("--max-seq", type=int, default=128, help="Max input tokens; exact probes must fit untruncated")
    p.add_argument("--max-samples", type=int, help="0 = no limit; default 32 sampled rows, all for --exact-probe")
    p.add_argument("--exact-probe", action="store_true",
                   help="Assert input is the original collated probes; all rows, explicit labels, no truncation")
    p.add_argument("--logit-chunk", type=int, default=16, help="Number of scored positions per vocab projection")
    p.add_argument("--native-head", action="store_true", help="Keep full [B,T,V] logits for numeric parity checks")
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--highfreq-top", type=int, default=32, help="Non-special corpus frequency set size")
    p.add_argument("--variants", default="stock,output-off", metavar="LIST",
                   help="Comma-separated: stock,output-off,all-offdiag-off,auto-off")
    p.add_argument("--prefix-checks", type=int, default=2, help="Number of rows for suffix/causal audit (0 skips)")
    p.add_argument("--prefix-length", type=int, default=64)
    p.add_argument("--generate", type=int, default=8, help="Max greedy new tokens per prompt (0 skips)")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--hash-checkpoints", action="store_true", help="Read checkpoint file again for SHA-256")
    p.add_argument("--no-mmap", action="store_true", help="Use more host RAM for legacy PyTorch serialization")
    p.add_argument("--no-activations", action="store_true", help="Skip layer hooks; useful to speed up the audit")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--self-test", action="store_true", help="CPU-only tiny APT end-to-end self-test")
    return p


def self_test(a):
    import io
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from apt.model.layers.covariance import (enable_links, get_structure, probe_loss, upcycle_dense)
    from apt.trainops.scripts.pretrain_quickcook import create_model_from_config

    torch.manual_seed(100)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="apt_audit_synthetic_") as tmp:
        tmp = Path(tmp)
        a.out = a.out or tmp / "audit"
        ts = ["<pad>","<unk>","<bos>","<eos>","red","blue","moon","sun","green","star"]
        tok = Tokenizer(WordLevel({s:i for i,s in enumerate(ts)}, unk_token="<unk>"))
        tok.pre_tokenizer = Whitespace()
        a.tokenizer = tmp / "tokenizer.json"
        tok.save(str(a.tokenizer))
        a.eval_jsonl = tmp / "probes.jsonl"
        a.frequency_jsonl = tmp / "frequency.jsonl"
        a.prompts_jsonl = tmp / "prompts.jsonl"
        a.logs = tmp / "synthetic_logs.tgz"
        a.eval_jsonl.write_text('{"id":"a","group":"text","text":"blue sun red moon green star moon"}\n'
                               '{"id":"b","group":"text","text":"moon red blue sun star moon green"}\n'
                               '{"id":"c","group":"qa","prompt":"blue moon","completion":" red sun"}\n'
                               '{"id":"d","group":"exact","input_ids":[4,5,6,7],"labels":[5,-100,7,6]}\n',
                               encoding="utf-8")
        a.frequency_jsonl.write_text('{"text":"moon moon moon blue red sun green red"}\n', encoding="utf-8")
        a.prompts_jsonl.write_text('{"id":"toy","prompt":"blue moon"}\n', encoding="utf-8")
        with tarfile.open(a.logs, "w:gz") as tf:
            for name, body in {
                "toy/stage1/covariance_log.jsonl": '{"event":"reflect","step":5,"loss":2.8}\n'
                                                     '{"event":"apply","step":6,"decision":"pending","op":"link_on","target":[2,0]}\n'
                                                     '{"event":"reflect","step":10,"loss":2.9}\n',
                "toy/stage1/progress.log": "12:00 | Step 5/10 | loss=3.0 | lr=1.2e-4\n"
                                           "12:01 | Step 10/10 | loss=2.9 | lr=1.0e-4\n",
            }.items():
                b = body.encode()
                member = tarfile.TarInfo(name)
                member.size = len(b)
                tf.addfile(member, io.BytesIO(b))
        a.ckpt, a.baseline = [], "tiny_legacy_moe"
        labels = ["tiny_legacy_moe", "tiny_decoder_only"]
        for i, label in enumerate(labels):
            cfg = dict(arch="apt", vocab_size=len(ts), d_model=16+8*i, num_heads=4,
                       num_layers=2+i, max_seq_len=32, decoder_only_weights=bool(i))
            model = create_model_from_config(cfg).eval()
            links = enable_links(model)
            n = cfg["num_layers"]
            links.enable(n, 0)
            if i==0:
                f = model.decoder_layers[0].ffn
                model.decoder_layers[0].ffn = upcycle_dense(f, 1.0, torch.Generator().manual_seed(50))
            with torch.no_grad():
                links.coef[n, 0] = 0.7 + 0.3*i
                # Guarantee measurable future sensitivity in toy stock, not in auto-off.
                for block in model.decoder_layers:
                    block.self_attn.tau.fill_(1)
                    block.self_attn.auto_gate.weight.mul_(4)
            cfg["covariance_structure"] = get_structure(model)
            state = {"module._orig_mod."+k:v for k,v in model.state_dict().items()}
            dest = tmp / (label+".pt")
            torch.save(dict(format="quickcook", model_config=cfg, model_state_dict=state,
                            tokenizer_vocab_size=len(ts), global_step=10+i,
                            scheduler_state_dict={"base_lrs":[3e-4], "_last_lr":[1.2e-4], "last_epoch":10}),
                       dest)
            a.ckpt.append(label+"="+str(dest))
        a.variants = list(VARIANTS)
        a.device, a.amp, a.weights_dtype = "cpu", "off", "saved"
        a.max_seq, a.max_samples, a.exact_probe = 32, 0, False
        a.micro_batch, a.logit_chunk, a.highfreq_top, a.topk = 2, 2, 3, 2
        a.generate, a.prefix_checks, a.cpu_threads = 3, 2, 1
        tabs, mf = run(a, synthetic=True)
        for label in labels:
            _, path = next(x.split("=", 1) for x in a.ckpt if x.startswith(label+"="))
            restored, _ = open_checkpoint(Path(path), tok)
            assert restored.output_projection.weight is restored.token_embedding.weight
            raw, _ = read_samples(a.eval_jsonl, tok, len(ts), a.max_seq, 0, False)
            assert raw[2].labels[0] == -100 and raw[2].labels[1:] == [4,7]
            probe = [{"input_ids":torch.tensor([r.ids]), "labels":torch.tensor([r.labels])} for r in raw]
            stock = next(r for r in tabs["summary"] if r["model"]==label and r["variant"]=="stock")
            real = probe_loss(restored, probe, torch.device("cpu"), 1)
            assert abs(stock["ce"] - real) < 5e-6, (stock["ce"], real)
            assert stock["positions"] == 17 and stock["positions"] == stock["finite_positions"]
            assert 0 <= stock["highfreq_mass"] <= 1+1e-6
            off = next(r for r in tabs["summary"] if r["model"]==label and r["variant"]=="output-off")
            assert abs(off["ce"]-stock["ce"]) > 1e-6
            checks = [r for r in tabs["prefix_checks"] if r["model"]==label
                      and r["check"]=="replace_suffix_same_length"]
            assert max(r["centered_rms"] for r in checks if r["variant"]=="stock") > 1e-7, checks
            assert max(r["max_abs"] for r in checks if r["variant"]=="auto-off") < 1e-5, checks
        assert all(r["max_abs"] < 1e-5 for r in tabs["prefix_checks"] if r["check"]=="stock_vs_chunk")
        assert len(tabs["covariance_events"]) == 3 and len(tabs["training_log"]) == 2
        assert tabs["paired_deltas"] and len(tabs["generation"]) == 16
        assert len(tabs["summary"]) == 8 and mf["synthetic_self_test"]
        bad = score(torch.tensor([[0.,1.],[0.,float("nan")],[0.,float("inf")]]),
                    torch.tensor([1,1,1]), torch.tensor([1]), 2)
        assert bad[1] == bad[2]["nan_logits"] == bad[2]["inf_logits"] == 1
        assert abs(tensor_stats(torch.tensor([3.,4.,float("nan")]))["l2_finite"]-5) < 1e-12
        try:
            read_samples(a.eval_jsonl, tok, len(ts), 32, 0, True)
        except ValueError as e:
            assert "--exact-probe" in str(e)
        else:
            raise AssertionError("exact-probe must reject text-only inputs")
        assert all((a.out / n).stat().st_size > 0 for n in
                   ("manifest.json", "summary.csv", "weights.csv", "activations.csv", "generation.csv"))
        if not a.no_plots:
            assert all((a.out / n).stat().st_size > 0 for n in
                       ("summary.png","activations.png","weights.png","archive_logs.png"))
        print("[PASS] synthetic CPU: both APT layouts, MoE/links restore, tied weights, historical "
              "probe CE parity, suffix audit, ablation, nonfinite counts, CSV and optional plots.")


def main():
    p = parser()
    a = p.parse_args()
    a.repo = a.repo.resolve()
    if not (a.repo / "apt/trainops/scripts/pretrain_quickcook.py").is_file():
        p.error("--repo must point to an APT-Transformer checkout")
    sys.path.insert(0, str(a.repo))
    from apt.trainops.scripts import pretrain_quickcook
    if not Path(pretrain_quickcook.__file__).resolve().is_relative_to(a.repo):
        raise RuntimeError("Imported apt from a different checkout. Check PYTHONPATH.")
    if a.self_test:
        self_test(a)
        return
    if not a.ckpt or a.tokenizer is None or a.eval_jsonl is None or a.out is None:
        p.error("required for a real audit: --ckpt, --tokenizer, --eval-jsonl, --out")
    if any(getattr(a,k) < 1 for k in ("micro_batch","max_seq","logit_chunk","topk","highfreq_top","cpu_threads")):
        p.error("micro-batch, max-seq, logit-chunk, topk, highfreq-top, cpu-threads must be >=1")
    if a.prefix_length < 4 or min(a.prefix_checks,a.generate) < 0:
        p.error("prefix-length >=4, prefix-checks and generate >=0")
    if a.max_samples is None:
        a.max_samples = 0 if a.exact_probe else 32
    if a.max_samples < 0 or a.exact_probe and a.max_samples:
        p.error("max-samples must be nonnegative and 0 for an exact probe")
    a.variants = list(dict.fromkeys(v.strip() for v in a.variants.split(",") if v.strip()))
    if "stock" not in a.variants or set(a.variants)-set(VARIANTS):
        p.error("variants must include stock and use supported names")
    run(a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, KeyError, FileNotFoundError, ImportError, tarfile.TarError) as e:
        sys.exit(f"[audit error] {e}")
