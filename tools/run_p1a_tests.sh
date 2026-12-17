#!/bin/bash
#SBATCH --job-name=lpbf_p1a_test
#SBATCH --partition=Nvidia_A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/p1a_test_%j.out
#SBATCH --error=logs/p1a_test_%j.err

set -euo pipefail
PY=/public/home/yaojianhang/envs/lpbf/bin/python3
export PATH="/public/home/yaojianhang/envs/lpbf/bin:$PATH"
export PYTHONPATH=src:.
nvidia-smi -L

for t in \
  tools/compare_cpu_gpu_raytrace.py \
  tests/test_half_y_raytrace_equivalence.py \
  tests/test_temp_optics_raytrace.py \
  tests/test_raytrace_coupled_warp.py \
  tests/test_p0_advection_and_kclamp.py \
  tests/test_gpu_resident_parity.py
do
  echo "=== RUN $t ==="
  $PY -u "$t"
  echo "=== PASS $t ==="
done
echo "ALL_P1A_REGRESSION_PASSED"
