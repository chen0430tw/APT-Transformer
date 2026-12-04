#!/usr/bin/env python3
"""
架构性能基准测试（统一入口）

合并了原 test_apt / test_claude4 / test_gpt4o / test_gpt5 / test_gpto3 / test_pure_transformer
六个脚本（旧脚本已归档至 archived/arch_tests/）。

用法:
    python -m apt.trainops.scripts.bench_arch --arch claude4 --use-lecac --use-virtual-vram
    python -m apt.trainops.scripts.bench_arch --arch pure --model-name gpt2-medium

--arch 可选: apt, claude4, gpt4o, gpt5, gpto3, pure
优化开关: --use-virtual-blackwell / --use-lecac [--lecac-bits N] / --use-virtual-vram

与旧脚本的差异:
  * claude4 / gpt4o 现在默认跑真实模型（apt.model.architectures.*）。旧脚本默认跑
    SimpleClaude4 / SimpleGPT4o 替身，且 --use-real-* 路径因构造参数名错误
    (n_layers / vein_rank) 与返回值解包错误从未成功运行过。
    --use-real-claude4 / --use-real-gpt4o 仍被接受（无作用），以兼容旧命令行。
  * pure 仍使用本文件内的 SimpleTransformer —— 它就是“纯 Transformer 基线”本身。
  * Virtual VRAM 上下文统一按“每步 forward+backward”包裹（旧 apt/gpt5/gpto3 的做法）。
"""
import argparse
import contextlib
import time
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn


ARCH_CHOICES = ("apt", "claude4", "gpt4o", "gpt5", "gpto3", "pure")


@dataclass
class BenchConfig:
    """基准模型通用尺寸（GPT-2 small 量级）"""
    vocab_size: int = 50257
    seq_len: int = 1024
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    rank: int = 4


# ---------------------------------------------------------------------------
# 纯 Transformer 基线（原 test_pure_transformer.SimpleTransformer）
# ---------------------------------------------------------------------------

class SimpleTransformer(nn.Module):
    """简单的 GPT-style Transformer（nn.TransformerEncoder，pre-norm）"""

    def __init__(self, cfg: BenchConfig, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, input_ids):
        x = self.dropout(self.token_embedding(input_ids))
        x = self.transformer(x)
        return self.lm_head(self.ln_f(x))


# ---------------------------------------------------------------------------
# 架构注册表：每个 builder 返回 (model, forward_fn, 描述)
# forward_fn(model, input_ids) -> logits
# ---------------------------------------------------------------------------

ForwardFn = Callable[[nn.Module, torch.Tensor], torch.Tensor]


def _build_apt(cfg: BenchConfig, args) -> Tuple[nn.Module, ForwardFn, str]:
    from apt.model.architectures.apt_model import APTModel, APTModelConfiguration
    config = APTModelConfiguration(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        max_seq_len=cfg.seq_len,
        num_encoder_layers=0,  # decoder-only
        num_decoder_layers=cfg.n_layers,
        num_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        use_rmsnorm=True,
        use_swiglu=True,
        decoder_only=True,
        use_left_spin=True,
        use_autopoietic=True,
    )
    return (APTModel(config), lambda m, ids: m(ids),
            "APT (RMSNorm + SwiGLU + AutopoieticAttention + LeftSpin)")


def _build_claude4(cfg: BenchConfig, args):
    from apt.model.architectures.claude4_model import Claude4Model
    model = Claude4Model(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_layers=cfg.n_layers,
        max_seq_len=cfg.seq_len,
        use_rope=args.use_rope,
    )
    return model, lambda m, ids: m(ids), "Claude4 (Reflection layers)"


def _build_gpt4o(cfg: BenchConfig, args):
    from apt.model.architectures.gpt4o_model import GPT4oModel
    model = GPT4oModel(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        num_layers=cfg.n_layers,
        rank=cfg.rank,
        max_seq_len=cfg.seq_len,
        use_rope=args.use_rope,
    )
    return model, lambda m, ids: m(text_ids=ids), "GPT-4o (TriVein attention)"


def _build_gpt5(cfg: BenchConfig, args):
    from apt.model.architectures.gpt5_model import GPT5Model
    model = GPT5Model(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        num_skills=32,
        d_route=64,
        top_k=2,
        rank=cfg.rank,
        enable_multimodal=False,
        n_heads=cfg.n_heads,
        use_rope_embed=False,
        use_rope_attn=False,
    )
    return (model, lambda m, ids: m(input_ids=ids),
            "GPT5 (RMSNorm + SwiGLU + Codebook MoE + VeinProjector), skills=32 top_k=2")


def _build_gpto3(cfg: BenchConfig, args):
    from apt.model.architectures.gpto3_model import GPTo3Model
    model = GPTo3Model(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        rank=cfg.rank,
        max_seq_len=cfg.seq_len,
        use_rope=args.use_rope,
    )
    return (model, lambda m, ids: m(text_ids=ids),
            "GPTo3 (RMSNorm + SwiGLU + TriVein + Structured Reasoning)")


def _build_pure(cfg: BenchConfig, args):
    return SimpleTransformer(cfg), lambda m, ids: m(ids), f"纯 Transformer ({args.model_name})"


ARCH_BUILDERS: Dict[str, Callable] = {
    "apt": _build_apt,
    "claude4": _build_claude4,
    "gpt4o": _build_gpt4o,
    "gpt5": _build_gpt5,
    "gpto3": _build_gpto3,
    "pure": _build_pure,
}


# ---------------------------------------------------------------------------
# 优化开关（vgpu runtime）
# ---------------------------------------------------------------------------

def apply_virtual_blackwell(model):
    """应用 Virtual Blackwell（FP8 GEMM）；不可用时明确告警并保持原模型"""
    try:
        from apt.vgpu.runtime.vb_integration import VBConfigV64, apply_virtual_blackwell_v64
        config = VBConfigV64(pulse_interval=20, use_fake_int8=False, gate_projected_mode=True)
        model, adapter = apply_virtual_blackwell_v64(model, config)
        model._vb_adapter = adapter
        print(f"✅ Virtual Blackwell 已启用（包装 {model._vb_replaced_linears} 层，FP8 GEMM: "
              f"{'可用' if adapter.fp8_enabled else '不可用，按原精度计算'}）")
    except Exception as e:
        print(f"⚠️ Virtual Blackwell 不可用，本次测试未启用: {e}")
    return model


def apply_lecac(model, bits: int = 2):
    """把 nn.Linear 替换为 LECaC 量化层；不可用时明确告警"""
    try:
        from apt.vgpu.runtime.lecac import replace_linear_with_lecac
        model = replace_linear_with_lecac(model, bits=bits)
        print(f"✅ LECaC INT{bits} 已启用")
    except Exception as e:
        print(f"⚠️ LECaC 不可用，本次测试未启用: {e}")
    return model


def make_virtual_vram_config():
    """创建 Virtual VRAM 配置（context manager 参数，不修改模型）"""
    try:
        from apt.vgpu.runtime.virtual_vram import VirtualVRAMConfig
        config = VirtualVRAMConfig(enabled=True, enable_nested_v16=True, enable_prefetch=True)
        print("✅ Virtual VRAM 已启用")
        return config
    except Exception as e:
        print(f"⚠️ Virtual VRAM 不可用，本次测试未启用: {e}")
        return None


# ---------------------------------------------------------------------------
# 基准循环
# ---------------------------------------------------------------------------

def generate_dummy_data(vocab_size, seq_len, batch_size, num_batches):
    """生成随机 token 训练数据"""
    for _ in range(num_batches):
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        yield input_ids, input_ids.clone()


def benchmark(model, forward_fn: ForwardFn, dataloader, device, num_steps=100, vram_config=None):
    """训练 num_steps 步并统计 loss / 吞吐"""
    if vram_config is not None:
        from apt.vgpu.runtime.virtual_vram import virtual_vram

        def step_ctx():
            return virtual_vram(vram_config)
    else:
        step_ctx = contextlib.nullcontext

    model.train()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
    is_cuda = device.type == "cuda"
    peak_total = 0
    act_peak = 0
    fwd_act = 0
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated()

    total_loss = 0.0
    total_tokens = 0
    steps_done = 0
    # 稳态吞吐：去掉前 warmup 步（cuDNN/cuBLAS 选算法、torch.compile 编译等一次性开销）
    warmup = max(1, min(10, num_steps // 5)) if num_steps > 1 else 0
    warm_time = warm_tokens = None
    start_time = time.time()

    print(f"\n{'=' * 60}")
    print(f"开始训练 ({num_steps} 步)")
    print(f"{'=' * 60}")

    for step, (input_ids, labels) in enumerate(dataloader):
        if step >= num_steps:
            break
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        if is_cuda:
            peak_total = max(peak_total, torch.cuda.max_memory_allocated())
            step_base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        with step_ctx():
            logits = forward_fn(model, input_ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-1
            )
            if is_cuda:
                # forward 结束时为 backward 保留的激活（Virtual VRAM / LECaC 压缩的就是这部分）
                fwd_act = max(fwd_act, torch.cuda.memory_allocated() - step_base)
            loss.backward()
        if is_cuda:
            # forward+backward 期间相对步起点的显存增量（激活 + 梯度），不含 optimizer.step
            act_peak = max(act_peak, torch.cuda.max_memory_allocated() - step_base)
        optimizer.step()

        total_loss += loss.item()   # .item() 同步，计时准确
        total_tokens += input_ids.numel()
        steps_done = step + 1
        if steps_done == warmup:
            warm_time, warm_tokens = time.time(), total_tokens

        if steps_done % 10 == 0 or step == 0:
            elapsed = time.time() - start_time
            print(f"Step {steps_done:3d}/{num_steps} | Loss: {total_loss / steps_done:.4f} "
                  f"| Tok/s: {total_tokens / elapsed:,.0f}")

    total_time = time.time() - start_time
    avg_loss = total_loss / max(steps_done, 1)
    avg_tok_s = total_tokens / total_time if total_time > 0 else 0.0

    print(f"{'=' * 60}")
    print("训练完成!")
    print(f"总时间: {total_time:.1f}秒")
    print(f"平均 Loss: {avg_loss:.4f}")
    print(f"平均速度: {avg_tok_s:,.0f} tok/s")
    steady_tok_s = None
    if warm_time is not None and steps_done > warmup:
        steady_tok_s = (total_tokens - warm_tokens) / (time.time() - warm_time)
        print(f"稳态速度: {steady_tok_s:,.0f} tok/s（不含前 {warmup} 步预热）")
    peak_mb = act_mb = None
    if is_cuda:
        peak_mb = max(peak_total, torch.cuda.max_memory_allocated()) / 2**20
        act_mb = act_peak / 2**20
        print(f"峰值显存: {peak_mb:,.0f} MB（训练开始前已占用 {mem_before / 2**20:,.0f} MB）")
        print(f"fwd+bwd 显存峰值增量: {act_mb:,.0f} MB（激活 + 梯度，不含优化器）")
        print(f"forward 结束保留激活: {fwd_act / 2**20:,.0f} MB")
    if vram_config is not None:
        from apt.vgpu.runtime.virtual_vram import get_vram_perf_stats
        vs = get_vram_perf_stats()
        print(f"Virtual VRAM: offload {int(vs['pack_n'])} 个 {vs['pack_bytes'] / 2**20:,.0f} MB，跳过 {int(vs['skip_n'])}，"
              f"预取命中 {int(vs['prefetch_hit'])} / 未命中 {int(vs['prefetch_miss'])}")
    print(f"{'=' * 60}\n")

    # LECaC 激活时打印细粒度诊断
    try:
        from apt.vgpu.runtime.lecac import get_lecac_perf_stats, lecac_diag_report
        if get_lecac_perf_stats()["fwd_n"] > 0:
            print(lecac_diag_report(steps=steps_done))
    except ImportError:
        pass

    return {"total_time": total_time, "avg_loss": avg_loss, "avg_tok_s": avg_tok_s,
            "total_tokens": total_tokens, "steady_tok_s": steady_tok_s, "peak_mb": peak_mb, "act_peak_mb": act_mb,
            "fwd_act_mb": fwd_act / 2**20 if is_cuda else None}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="架构性能基准测试")
    parser.add_argument("--arch", required=True, choices=ARCH_CHOICES, help="模型架构")
    parser.add_argument("--batch-size", type=int, default=4, help="批次大小")
    parser.add_argument("--seq-len", type=int, default=1024, help="序列长度")
    parser.add_argument("--num-steps", type=int, default=100, help="训练步数")
    parser.add_argument("--model-name", default="gpt2-small", choices=["gpt2-small", "gpt2-medium"],
                        help="仅 --arch pure：模型尺寸")
    parser.add_argument("--use-rope", action="store_true", help="claude4 / gpt4o / gpto3：启用 RoPE")

    parser.add_argument("--use-virtual-blackwell", action="store_true", help="启用 Virtual Blackwell")
    parser.add_argument("--use-lecac", action="store_true", help="启用 LECaC 量化")
    parser.add_argument("--lecac-bits", type=int, default=2, help="LECaC 量化位数")
    parser.add_argument("--use-virtual-vram", action="store_true", help="启用 Virtual VRAM")

    # 旧脚本参数，保留以兼容旧命令行（无作用）
    parser.add_argument("--use-real-claude4", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--use-real-gpt4o", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-distributed", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ 使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("⚠️ 使用 CPU")

    cfg = BenchConfig()
    if args.model_name == "gpt2-medium":   # 对所有架构生效
        cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff = 1024, 16, 24, 4096
    model, forward_fn, desc = ARCH_BUILDERS[args.arch](cfg, args)

    print(f"\n{'=' * 60}")
    print(f"{args.arch} 架构性能测试")
    print(f"{'=' * 60}")
    print(f"模型: {desc}")
    print(f"配置: d_model={cfg.d_model}, layers={cfg.n_layers}, heads={cfg.n_heads}")
    print(f"批次大小: {args.batch_size}")
    print(f"序列长度: {args.seq_len}")
    print(f"训练步数: {args.num_steps}")
    print(f"{'=' * 60}\n")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    print("\n优化配置:")
    if args.use_lecac:
        model = apply_lecac(model, bits=args.lecac_bits)
    vram_config = make_virtual_vram_config() if args.use_virtual_vram else None
    if args.use_virtual_blackwell:
        model = apply_virtual_blackwell(model)
    if not (args.use_lecac or args.use_virtual_vram or args.use_virtual_blackwell):
        print("无优化（纯训练）")
    print()

    dataloader = generate_dummy_data(cfg.vocab_size, args.seq_len, args.batch_size, args.num_steps + 10)
    results = benchmark(model, forward_fn, dataloader, device,
                        num_steps=args.num_steps, vram_config=vram_config)
    if getattr(model, "_vb_adapter", None) is not None:
        from apt.vgpu.runtime.vb_integration import vb_stats_summary
        print("[Virtual Blackwell] " + vb_stats_summary(model._vb_adapter, top_k=0))

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    return results


if __name__ == "__main__":
    main()
