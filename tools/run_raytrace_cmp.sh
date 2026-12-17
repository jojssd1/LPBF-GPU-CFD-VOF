#!/bin/bash
#SBATCH --job-name=raytrace_cmp
#SBATCH --partition=Nvidia_A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00
#SBATCH --output=logs/raytrace_cmp_%j.out
#SBATCH --error=logs/raytrace_cmp_%j.err

set -euo pipefail
PY=/public/home/yaojianhang/envs/lpbf/bin/python3
export PATH="/public/home/yaojianhang/envs/lpbf/bin:$PATH"
export PYTHONPATH=src:.
$PY -u tools/compare_cpu_gpu_raytrace.py
