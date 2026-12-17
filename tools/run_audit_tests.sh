#!/bin/bash
#SBATCH --job-name=lpbf_audit_tests
#SBATCH --partition=Nvidia_A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
#SBATCH --output=logs/audit_tests_%j.out
#SBATCH --error=logs/audit_tests_%j.err

set -uo pipefail
PY=/public/home/yaojianhang/envs/lpbf/bin/python3
export PATH="/public/home/yaojianhang/envs/lpbf/bin:$PATH"
export PYTHONPATH=src:.
nvidia-smi -L

TESTS=(
  tests/test_warp_thermal_parity.py
  tests/test_warp_viscous_parity.py
  tests/test_warp_vof_parity.py
  tests/test_warp_projection_parity.py
  tests/test_warp_forces_parity.py
  tests/test_gpu_resident_parity.py
  tests/test_raytrace_coupled_warp.py
  tests/test_half_y_raytrace_equivalence.py
  tests/test_marangoni_csf.py
  tests/test_optical_recoil.py
  tests/test_solid_pin.py
  tests/test_hybrid_3d_curvature.py
  tests/test_temp_optics_raytrace.py
)

PASS=0
FAIL=0
for t in "${TESTS[@]}"; do
  echo "=== RUN $t ==="
  if $PY -u "$t"; then
    echo "=== PASS $t ==="
    PASS=$((PASS+1))
  else
    echo "=== FAIL $t ==="
    FAIL=$((FAIL+1))
  fi
done
echo "SUMMARY: PASS=$PASS FAIL=$FAIL TOTAL=${#TESTS[@]}"
