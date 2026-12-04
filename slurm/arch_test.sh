#!/bin/bash
#SBATCH --job-name=arch_test
#SBATCH --account=ENT114035
#SBATCH --partition=normal2
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#
# 架构性能测试（合并原 18 个 slurm/arch_test_<arch>_<mode>.sh，旧脚本见 archived/slurm_old/）
#
# 用法:
#   sbatch --job-name=<arch>_<mode> slurm/arch_test.sh <arch> <mode> [额外参数...]
#     arch: apt | claude4 | gpt4o | gpt5 | gpto3 | pure
#     mode: pure  无优化
#           vb    Virtual Blackwell
#           lv    LECaC INT2 + Virtual VRAM
#           full  全栈 (VB + LECaC + VRAM)
#   例: sbatch --job-name=claude4_lv slurm/arch_test.sh claude4 lv
#       sbatch --job-name=pure_full  slurm/arch_test.sh pure full --model-name gpt2-medium
#
# 批量提交原来的 18 个组合:
#   for a in apt claude4 gpt4o pure; do for m in pure vb lv full; do
#     sbatch --job-name=${a}_${m} slurm/arch_test.sh $a $m; done; done
#   for a in gpt5 gpto3; do sbatch --job-name=${a}_pure slurm/arch_test.sh $a pure; done

set -euo pipefail

ARCH="${1:?用法: sbatch slurm/arch_test.sh <arch> <mode> [额外参数...]}"
MODE="${2:?用法: sbatch slurm/arch_test.sh <arch> <mode> [额外参数...]}"
shift 2

case "$ARCH" in
    apt|claude4|gpt4o|gpt5|gpto3|pure) ;;
    *) echo "未知 arch: $ARCH (可选 apt|claude4|gpt4o|gpt5|gpto3|pure)" >&2; exit 2 ;;
esac

case "$MODE" in
    pure) OPT_FLAGS=();                                                   DESC="无优化" ;;
    vb)   OPT_FLAGS=(--use-virtual-blackwell);                            DESC="Virtual Blackwell" ;;
    lv)   OPT_FLAGS=(--use-lecac --lecac-bits 2 --use-virtual-vram);      DESC="LECaC + Virtual VRAM" ;;
    full) OPT_FLAGS=(--use-virtual-blackwell --use-lecac --lecac-bits 2 --use-virtual-vram)
          DESC="全栈 (VB + LECaC + VRAM)" ;;
    *) echo "未知 mode: $MODE (可选 pure|vb|lv|full)" >&2; exit 2 ;;
esac

module load miniconda3/24.11.1
cd /work/twsuday816/APT-Transformer

echo "============================================"
echo "$ARCH - $DESC"
echo "============================================"

srun python -m apt.trainops.scripts.bench_arch \
    --arch "$ARCH" \
    --batch-size 4 \
    --seq-len 1024 \
    --num-steps 100 \
    ${OPT_FLAGS[@]+"${OPT_FLAGS[@]}"} \
    "$@"

echo "============================================"
echo "完成时间: $(date)"
echo "============================================"
