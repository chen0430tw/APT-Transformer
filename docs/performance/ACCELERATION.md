# 训练加速：LECaC / Virtual VRAM / Virtual Blackwell（2026-12-04 重写版）

三种加速都在 `apt/vgpu/runtime/` 中，共用一个核心 `accel_linear.py`：

| 文件 | 作用 |
|------|------|
| `accel_linear.py` | 统一的 Linear autograd Function：前向 GEMM 可走 FP8，为反向保存的输入可分组量化；带 CUDA event 计时统计 |
| `lecac.py` | LECaC：把 `nn.Linear` 换成 `LECACLinear`，为反向保存的激活以 INT8/INT4/INT2 分组量化存储，反向时反量化并加补偿噪声 |
| `virtual_vram.py` | Virtual VRAM：`saved_tensors_hooks` 把为反向保存的激活异步拷到 pinned CPU 内存，反向时按倒序预取回 GPU |
| `vb_integration.py` | Virtual Blackwell：把 `nn.Linear` 包成 `VBOptimizedLinearV64`，前向矩阵乘用 `torch._scaled_mm` 在 float8_e4m3fn 上算 |
| `lecac_warmup.py` | LECaC alpha 预热调度（未改动） |

旧实现（vb_global、vb_autopatch、vgpu_stack、real_blackwell*、lecac_triton、compact_tiered_storage 等）已归档到 `archived/vgpu_legacy/`。
`docs/performance/` 下 `ENABLE_VIRTUAL_BLACKWELL.md`、`VIRTUAL_BLACKWELL_COMPLETE*.md`、`VGPU_*.md` 和 `docs/notes/VB_OPTIMIZATIONS.md` 描述的是归档代码，仅供参考。

## 1. LECaC（激活量化）

```python
from apt.vgpu.runtime import replace_linear_with_lecac
replace_linear_with_lecac(model, bits=4)          # 2 / 4 / 8
```

- 只压缩 **为反向保存的 Linear 输入**；前向结果、`grad_input` 是精确的，只有 `grad_weight` 用的是反量化后的输入。
- 分组对称量化（默认每 64 个元素一组），真实位打包：INT4 每字节 2 个，INT2 每字节 4 个。
- 权重梯度与精确梯度的余弦相似度（本地 claude4 小模型实测）：INT8 1.000，INT4 0.99，INT2 0.89。
  旧实现为 INT4 0.93 / INT2 0.36。**INT2 会打印一次警告**，建议用 INT4。
- `alpha` > 0 时反向会加 `randn * error_std * alpha / log(numel + e)` 的补偿噪声（原 LECaC 设计）；实测对梯度保真度没有改善，默认 `alpha = 4/e` 只为兼容旧行为。
- 注意：attention、norm、激活函数等非 Linear 部分保存的张量不压缩，所以整体激活显存只降一部分（见下表）。

## 2. Virtual VRAM（激活 offload）

```python
from apt.vgpu.runtime import VirtualVRAMConfig, virtual_vram
cfg = VirtualVRAMConfig(enabled=True, enable_prefetch=True)
with virtual_vram(cfg):
    loss = model(x).loss
    loss.backward()
```

- 参数、参数的视图、`requires_grad` 的叶子张量不 offload（它们本来就常驻）；太小的张量跳过。
- D2H 在独立 stream 上进 pinned buffer；同一张量被多次保存时去重；反向时按保存顺序倒序预取。
- 代价是 PCIe 带宽：吞吐会明显下降，用于显存不够时换 batch/seq。
- `VirtualVRAMConfig` 的旧字段（block_offload、quantization、arc、weak_refs、paged 等）照收但不实现，启用时会警告一次。

## 3. Virtual Blackwell（FP8 GEMM）

```python
from apt.vgpu.runtime import VBConfigV64, apply_virtual_blackwell_v64, vb_stats_summary
model, adapter = apply_virtual_blackwell_v64(model, VBConfigV64(pulse_interval=20))
...
print(vb_stats_summary(adapter))
```

- **需要 sm89+（H100/H200/RTX 40 系）**。不支持时启动告警，包装层按原精度计算，不伪装加速。
- 三个 GEMM 都走 FP8（tensorwise 配方）：前向 `x8(e4m3) @ W8ᵀ`，反向 `grad_x = g8(e5m2) @ W8`、
  `grad_w = g8ᵀ @ x8`。为反向保存的是 FP8 的 xᵀ（1 字节/值），所以 VB 同时省激活显存。
  `VBConfigV64(fp8_backward=False)` 可只让前向走 FP8。
- 缩放：权重与梯度每次现算 amax；激活是延迟缩放，每层只在 `step % pulse_interval == 相位` 步刷新 amax，
  其余步沿用，超出部分截断到 ±448。
- amax / scale / cast / 转置由 `torch.compile` 融合（每个调用点一个固定签名入口）；编译不可用时告警并退回逐算子实现。
  环境变量 `APT_FP8_COMPILE=0` 可关闭融合。权重的 FP8 副本按 `weight._version` 缓存，权重未变时不重复转换。
- **大小门限**：单次调用 M·K·N 低于门限时直接走 `F.linear`（不进自定义 autograd Function，零额外开销）。
  默认 fp32 输入 2^36.5、bf16/fp16 输入 2^39（B200 实测盈亏点），可用 `VBConfigV64(fp8_min_mnk=...)` 改。
  小矩阵上每次 FP8 调用约 0.2 ms 的 CPU 开销远大于 GEMM 本身，且 `_scaled_mm` 在小矩阵上也不比 `F.linear` 快。
- K、N 不是 16 的倍数、输出维 ≥ 20000（lm_head）的层不走 FP8；M 不是 16 的倍数时反向退回原精度。
- 包装层把原模块存为 `.base`，state_dict 键名（`xxx.base.weight`）与旧版相同；与 LECaC 组合时 `.base` 是 `LECACLinear`，两者同时生效。
- 旧版 v6.4 在数学上是恒等变换（脉冲步统计 scale 后仍然 `F.linear`），没有任何低精度计算。

## 4. 统计

```python
from apt.vgpu.runtime.accel_linear import get_accel_perf_stats   # fwd/bwd/quant/dequant/fp8_cast 次数与耗时、saved_bytes、fp8_calls
from apt.vgpu.runtime.virtual_vram import get_vram_perf_stats    # pack/unpack/skip/dedup/prefetch 命中
from apt.vgpu.runtime.lecac import lecac_diag_report
```

## 5. 测试与基准

```bash
python tests/manual/fp8_accel_check.py                                   # FP8 数值误差与 GEMM 速度（需 sm89+）
python -m apt.trainops.scripts.bench_arch --arch claude4 --use-lecac --lecac-bits 4 --use-virtual-vram
sbatch --job-name=claude4_full slurm/arch_test.sh claude4 full            # pure | vb | lv | full
sbatch slurm/fp8_check.sh
```

`bench_arch` 会输出吞吐、峰值显存、fwd+bwd 显存增量、forward 结束时保留的激活量，以及 Virtual VRAM 的 offload/预取统计。

本地 RTX 3070（claude4，batch 2，seq 256，fp32，10 步），forward 结束时保留的激活：

| 模式 | 保留激活 | 吞吐 |
|------|---------|------|
| 无优化 | 1101 MB | 2001 tok/s |
| LECaC INT4 | 917 MB | 1726 tok/s |
| Virtual VRAM | 514 MB | 553 tok/s |
| LECaC INT4 + Virtual VRAM | 475 MB | 903 tok/s |

H200 结果见下节。

## 6. H200 实测（2026-12-04，nano5 normal2，torch 2.6.0+cu124）

### claude4 训练（`slurm/arch_test.sh`，batch 4，seq 1024，fp32，100 步）

| 模式 | 平均 loss | 吞吐 | 峰值显存 | forward 结束保留激活 |
|------|----------|------|---------|-------------------|
| pure | 10.2385 | 21,115 tok/s | 14,259 MB | 9,133 MB |
| vb（FP8，9600/9600 次调用走 FP8） | 10.2435 | 23,619 tok/s（+12%） | 14,260 MB | 9,133 MB |
| lv（LECaC INT2 + VRAM） | 10.3246 | 11,226 tok/s | 6,877 MB | 1,768 MB |
| full（VB + LECaC INT2 + VRAM） | 10.3241 | 11,627 tok/s | 6,874 MB | 1,768 MB |

- 旧实现 lv：约 10k tok/s，100 步 loss 10.99→10.90，且实际没有 offload 任何张量。
- lv 的 loss 偏高来自 INT2（权重梯度失真）；需要质量时用 `--lecac-bits 4`。
- VRAM 每步经 PCIe 往返约 5.8 GB，吞吐减半是 offload 的固有代价。

### FP8 GEMM 本身（`tests/manual/fp8_accel_check.py`）

数值：FP8 前向相对误差 3.7e-2（余弦 0.9993）；`grad_input` 精确；`grad_weight` 余弦 1.0000（叠加 INT4 时 0.994）。
激活变大 2 倍而 scale 未刷新时误差升到 5–7e-2，这是 `pulse_interval` 的代价。
`_scaled_mm` 的 `out_dtype` 支持 float32 / bfloat16 / float16。

速度（单个 Linear，50 次平均）：

| 输入精度 | M×K×N | 前向：原精度 → FP8 | 前向+反向 |
|---------|-------|------------------|----------|
| fp32 | 8192×4096×4096 | 5.46 → 0.64 ms（8.5x） | 16.0 → 11.3 ms（1.42x） |
| fp32 | 8192×4096×16384 | 21.3 → 1.78 ms（12x） | 63.1 → 43.5 ms（1.45x） |
| fp32 | 4096×768×3072 | 0.39 → 0.19 ms（2.1x） | 1.21 → 0.95 ms（1.27x） |
| bf16 | 8192×4096×4096 | 0.35 → 0.77 ms（**0.45x**） | 1.17 → 1.66 ms（**0.70x**） |
| bf16 | 8192×4096×16384 | 1.55 → 1.96 ms（**0.79x**） | 4.76 → 5.54 ms（**0.86x**） |
| bf16 | 4096×768×3072 | 0.04 → 0.21 ms（**0.20x**） | 0.13 → 0.38 ms（**0.34x**） |

结论：**FP8 只对 fp32 训练有加速；bf16 训练开 VB 会变慢**。原因是 amax 统计与 e4m3 转换是未融合的逐元素
kernel，在 bf16 tensor core 已经很快时开销超过 GEMM 节省。bf16 训练不要开 `--use-virtual-blackwell`。

### quickcook 冒烟（claude4 d256 L4，seq 256，batch 16，40 步，LECaC INT4 + VRAM + VB）

40 步跑完，loss 降到 8.61；VB 1280/1280 次调用走 FP8；PerfTrack 的 D2H/H2D/LECaC fwd/bwd 统计均非零。
进程退出时报 `Fatal Python error: PyGILState_Release` 并 core dump——**与加速无关**：不加任何加速 flag 的
quickcook 在同一环境下同样崩溃（job 516935–516938），训练和 checkpoint 均已完成。

## 7. B200 实测（2026-12-04，vast.ai，NGC torch 2.14.0a0 nv26.08，CUDA 13.4，sm100）

注意：NGC 镜像默认开启 TF32（`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`，`allow_tf32=True`），
所以这里的 “fp32” 基线已经走 tensor core。H200 那组 (torch 2.6) 是严格 fp32（TF32 关闭）。

claude4（batch 4，seq 1024，100 步）：

| 模式 | 平均 loss | 吞吐 | 峰值显存 | forward 结束保留激活 |
|------|----------|------|---------|-------------------|
| pure | 10.2395 | 76,556 tok/s | 13,671 MB | 8,545 MB |
| vb（9600/9600 FP8） | 10.2335 | 49,035 tok/s（**-36%**） | 13,668 MB | 8,545 MB |
| lv（LECaC INT2 + VRAM） | 10.3228 | 16,601 tok/s | 6,872 MB | 1,768 MB |
| full | 10.3220 | 16,585 tok/s | 6,877 MB | 1,768 MB |

单个 Linear（fp32 即 TF32）：8192×4096×16384 前向 1.30 → 1.16 ms（1.13x）是唯一更快的一项；
8192×4096×4096 为 0.86x，768/3072 级别的小矩阵 0.16x；bf16 全部更慢（0.07–0.80x）。

**修正结论**：H200 上 vb 的 +12% 只是相对严格 fp32 的结果。只要基线用 TF32 或 bf16（正常训练都会），
这一版（只有前向 FP8、转换未融合）在 claude4 这种规模下是净负收益。

## 8. FP8 优化版（同日，B200）

改动：三个 GEMM 全 FP8、torch.compile 融合转换、权重 FP8 缓存、按 dtype 的大小门限、门限外完全绕过自定义 Function。
数值：前向相对误差 3.7e-2；FP8 反向 grad_x 相对误差 5.9e-2、grad_w 余弦 0.998（e5m2 梯度量化的正常水平）。

单个 Linear，前向+反向，全 FP8 相对原精度（`fp8_accel_check.py` 第 4 节）：

| M·K·N | fp32(TF32) | bf16 |
|------|-----------|------|
| 2^31–2^35 | 0.15–0.43x | 0.15–0.22x |
| 2^36 (4096×4096×4096) | 0.86x | 0.43x |
| 2^37 (8192×4096×4096) | **1.41x** | 0.82x |
| 2^39 (8192×4096×16384) | **2.08x** | **1.03x** |
| 2^40 (16384×8192×8192) | **2.50x** | **1.43x** |

端到端（稳态吞吐，不含预热步）：

| 模型 | tokens/步 | pure | vb | 显存峰值 |
|------|----------|------|----|---------|
| claude4 d768 L12（全部低于门限） | 4,096 | 76,672 | 77,190（持平） | 13.7 → 13.7 GB |
| claude4 d1024 L24（FFN 一半层走 FP8） | 24,576 | 42,398 | 40,679（-4%） | 140.2 → **124.1 GB** |
| 标准 Transformer d1024 L24（全部层 FP8） | 32,768 | 53,943 | 53,062（-1.6%） | 87.0 → **75.9 GB** |

结论：
- 不再拖慢小模型（门限外零开销），中等模型显存省 11–16 GB（反向保存 FP8 激活）。
- 端到端吞吐没有提升：这两个模型远不是 GEMM 瓶颈（350M 参数 54k tok/s ≈ 113 TFLOPS，约为 B200 TF32 能力的十分之一），
  时间主要花在 attention 与逐元素运算上，GEMM 提速被转换 kernel 抵消。
  FP8 的吞吐收益要在 GEMM 占主导的大模型（d_model ≥ 4096 量级）或先优化 attention（flash attention、bf16）之后才会显现。
- 想省显存可以开 VB；想提速先看 profile 里 GEMM 占比。
