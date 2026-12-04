# -*- coding: utf-8 -*-
"""
FP8 加速路径检查（需 sm89+ GPU，如 H100/H200）：
  1. 环境与 fp8_supported()
  2. torch._scaled_mm 在 out_dtype=float32 / bfloat16 下是否可用
  3. accel_linear(FP8) 前向/梯度与精确 F.linear 的误差
  4. GEMM 速度：原精度 F.linear vs FP8 accel_linear（前向、前向+反向）
  5. Virtual Blackwell 包装的小模型：统计里 FP8 调用数必须 > 0

用法: python tests/manual/fp8_accel_check.py
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # 仓库根目录

import torch
import torch.nn as nn
import torch.nn.functional as F

from apt.vgpu.runtime.accel_linear import (FP8State, QuantSpec, accel_linear, fp8_supported,
                                           get_accel_perf_stats, reset_accel_perf_stats)
from apt.vgpu.runtime.vb_integration import VBConfigV64, apply_virtual_blackwell_v64, vb_stats_summary


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def section(t):
    print(f"\n{'=' * 60}\n{t}\n{'=' * 60}")


def main():
    section("1. 环境")
    print(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("无 CUDA，退出")
        return 1
    print(f"GPU: {torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}")
    ok = fp8_supported()
    print(f"fp8_supported() = {ok}")
    if not ok:
        print("不支持 FP8，退出")
        return 1
    dev = "cuda"
    torch.manual_seed(0)

    section("2. torch._scaled_mm 输出精度")
    a = torch.randn(64, 128, device=dev).to(torch.float8_e4m3fn)
    b = torch.randn(32, 128, device=dev).to(torch.float8_e4m3fn)
    one = torch.tensor(1.0, device=dev)
    for od in (torch.float32, torch.bfloat16, torch.float16):
        try:
            r = torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=od)
            r = r[0] if isinstance(r, tuple) else r
            ref = a.float() @ b.float().t()
            print(f"  out_dtype={od}: OK, rel_err={rel(r, ref):.2e}")
        except Exception as e:  # noqa: BLE001
            print(f"  out_dtype={od}: 失败 {type(e).__name__}: {e}")

    section("3. accel_linear(FP8) 数值误差（vs 精确 F.linear）")
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(4, 512, 1024, device=dev, dtype=dt, requires_grad=True)
        w = (torch.randn(2048, 1024, device=dev, dtype=dt) * 0.02).requires_grad_()
        bias = torch.zeros(2048, device=dev, dtype=dt, requires_grad=True)
        g = torch.randn(4, 512, 2048, device=dev, dtype=dt)

        y_ref = F.linear(x, w, bias)
        gx_ref, gw_ref = torch.autograd.grad(y_ref, (x, w), g)

        for qname, quant in (("FP8", None), ("FP8+INT8", QuantSpec(bits=8)), ("FP8+INT4", QuantSpec(bits=4))):
            st = FP8State(margin=1.0, min_mnk=0)
            y = accel_linear(x, w, bias, quant=quant, fp8=st, fp8_refresh=True)
            gx, gw = torch.autograd.grad(y, (x, w), g)
            print(f"  [{str(dt).split('.')[-1]:8s}] {qname:9s} y rel={rel(y, y_ref):.2e} cos={cos(y, y_ref):.5f} | "
                  f"grad_x rel={rel(gx, gx_ref):.2e} | grad_w cos={cos(gw, gw_ref):.5f}")

        # 延迟缩放：激活变大 2 倍、不刷新 scale → 截断误差（说明 pulse_interval 的代价）
        st = FP8State(margin=1.0, min_mnk=0)
        accel_linear(x, w, bias, fp8=st, fp8_refresh=True)
        x2 = (x.detach() * 2).requires_grad_()
        y_stale = accel_linear(x2, w, bias, fp8=st, fp8_refresh=False)
        print(f"  [{str(dt).split('.')[-1]:8s}] 激活放大 2 倍且未刷新 scale: y rel={rel(y_stale, F.linear(x2, w, bias)):.2e}")

    section("4. 速度：单个 Linear（每项 30 次取平均；FP8 门限设为 0 以测全部形状）")

    def bench(fn, n=30):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e3

    shapes = [(4096, 768, 768), (4096, 768, 3072), (8192, 1024, 4096), (4096, 4096, 4096),
              (8192, 4096, 4096), (8192, 4096, 16384), (16384, 8192, 8192)]
    print(f"  {'dtype':8s} {'M×K×N':>18s} {'MKN':>9s} | {'fwd 原':>8s} {'fwd FP8':>8s} | "
          f"{'f+b 原':>8s} {'f+b FP8前向':>11s} {'f+b 全FP8':>9s} | 全FP8 加速")
    for dt in (torch.bfloat16, torch.float32):
        for (M, K, N) in shapes:
            x = torch.randn(M, K, device=dev, dtype=dt, requires_grad=True)
            w = (torch.randn(N, K, device=dev, dtype=dt) * 0.02).requires_grad_()
            g = torch.randn(M, N, device=dev, dtype=dt)
            st_f = FP8State(min_mnk=0, backward=False)
            st_a = FP8State(min_mnk=0, backward=True)

            with torch.no_grad():
                t_ref = bench(lambda: F.linear(x, w))
                t_f8 = bench(lambda: accel_linear(x, w, None, fp8=st_a, fp8_refresh=False))

            def fb(fn):
                return lambda: torch.autograd.grad(fn(), (x, w), g)

            tb_ref = bench(fb(lambda: F.linear(x, w)))
            tb_fwd8 = bench(fb(lambda: accel_linear(x, w, None, fp8=st_f, fp8_refresh=False)))
            tb_all8 = bench(fb(lambda: accel_linear(x, w, None, fp8=st_a, fp8_refresh=False)))
            mnk = M * K * N
            print(f"  {str(dt).split('.')[-1]:8s} {f'{M}×{K}×{N}':>18s} 2^{math.log2(mnk):5.1f} | "
                  f"{t_ref:8.3f} {t_f8:8.3f} | {tb_ref:8.3f} {tb_fwd8:11.3f} {tb_all8:9.3f} | "
                  f"{tb_ref / tb_all8:.2f}x")
            del x, w, g, st_f, st_a
            torch.cuda.empty_cache()

    section("5. Virtual Blackwell 包装模型")
    model = nn.Sequential(nn.Linear(768, 3072), nn.GELU(), nn.Linear(3072, 768), nn.Linear(768, 50257)).to(dev)
    ref = nn.Sequential(*[m for m in model]).to(dev)  # 同一批参数，用于对照
    x = torch.randn(8, 128, 768, device=dev)
    y_ref = ref(x).detach()
    model, adapter = apply_virtual_blackwell_v64(model, VBConfigV64(pulse_interval=4, fp8_min_mnk=0))
    reset_accel_perf_stats()
    for _ in range(8):
        y = model(x)
        y.float().pow(2).mean().backward()
    print(f"  包装层数: {model._vb_replaced_linears}（lm_head 50257 输出被跳过）")
    print(f"  输出 rel_err vs 原精度: {rel(model(x), y_ref):.2e}")
    print("  " + vb_stats_summary(adapter, top_k=4).replace("\n", "\n  "))
    s = get_accel_perf_stats()
    print(f"  accel stats: fp8_calls={int(s['fp8_calls'])} fallback={int(s['fp8_fallback_calls'])} "
          f"fp8_bwd_calls={int(s['fp8_bwd_calls'])} fwd_n={int(s['fwd_n'])} bwd_n={int(s['bwd_n'])}")
    if adapter.export_stats()["fp8_calls"] == 0:
        print("  ❌ FP8 调用数为 0")
        return 1
    print("\n全部检查完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
