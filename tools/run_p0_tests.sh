#!/bin/bash
#SBATCH --job-name=lpbf_p0_test
#SBATCH --partition=Nvidia_A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/p0_test_%j.out
#SBATCH --error=logs/p0_test_%j.err

set -euo pipefail
PY=/public/home/yaojianhang/envs/lpbf/bin/python3
export PATH="/public/home/yaojianhang/envs/lpbf/bin:$PATH"
export PYTHONPATH=src:.
nvidia-smi -L

for t in \
  tests/test_p0_advection_and_kclamp.py \
  tests/test_gpu_resident_parity.py \
  tests/test_warp_thermal_parity.py \
  tests/test_hybrid_3d_curvature.py \
  tests/test_temp_optics_raytrace.py
do
  echo "=== RUN $t ==="
  $PY -u "$t"
  echo "=== PASS $t ==="
done
echo "ALL_P0_REGRESSION_PASSED"
