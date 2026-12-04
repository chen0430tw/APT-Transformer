#!/bin/bash
#SBATCH --job-name=fp8_check
#SBATCH --account=ENT114035
#SBATCH --partition=normal2
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:15:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#
# FP8 加速路径检查（Virtual Blackwell / accel_linear），见 tests/manual/fp8_accel_check.py
# 用法: sbatch slurm/fp8_check.sh
set -euo pipefail
module load miniconda3/24.11.1
cd /work/twsuday816/APT-Transformer
srun python tests/manual/fp8_accel_check.py
