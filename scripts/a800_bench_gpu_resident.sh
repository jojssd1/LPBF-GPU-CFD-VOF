#!/bin/bash
#SBATCH --job-name=lpbf_gpures_bench
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=runs/bench_gpu_resident_%j.log
#SBATCH --error=runs/bench_gpu_resident_%j.err

set -euo pipefail

source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201

mkdir -p runs
export PYTHONPATH=src:${PYTHONPATH:-}

echo "=== NODE & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== 1. KERNEL-LEVEL PARITY TEST (CUDA) ==="
python3 -u tests/test_gpu_resident_parity.py

echo "=== 2. P50_V500 (128x40x64) 80-STEP BENCHMARK ==="
(
  source scripts/env_d15_frozen.sh

  echo "--- [A] Legacy Warp-Orchestrated (fp64 MG) ---"
  python3 -u run_coupled_case.py \
    --config configs/P50_V500.json \
    --physics-from-config \
    --laser-mode raytrace \
    --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
    --k-solid 5.15 --T-boil 3560 \
    --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
    --half-y --steps 80 --dt 5e-8 \
    --beam-x0-um 60 --no-beam-clamp --bottom-T 300.0 \
    --capillary-theta 0.25 --no-recoil-in-gfm \
    --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
    --graph-block 4 --viscous-rtol 1e-7 --warp-fields \
    --audit-stride 40 \
    --diag-csv runs/_bench_p50_legacy_diag.csv

  echo "--- [B] GPU-Resident Scheme C (fp64 MG) ---"
  python3 -u run_coupled_case.py \
    --config configs/P50_V500.json \
    --physics-from-config \
    --laser-mode raytrace \
    --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
    --k-solid 5.15 --T-boil 3560 \
    --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
    --half-y --steps 80 --dt 5e-8 \
    --beam-x0-um 60 --no-beam-clamp --bottom-T 300.0 \
    --capillary-theta 0.25 --no-recoil-in-gfm \
    --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
    --graph-block 4 --viscous-rtol 1e-7 --warp-fields \
    --gpu-resident --audit-stride 40 \
    --diag-csv runs/_bench_p50_gpures_fp64_diag.csv

  echo "--- [C] GPU-Resident Scheme C (fp32 MG) ---"
  python3 -u run_coupled_case.py \
    --config configs/P50_V500.json \
    --physics-from-config \
    --laser-mode raytrace \
    --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
    --k-solid 5.15 --T-boil 3560 \
    --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
    --half-y --steps 80 --dt 5e-8 \
    --beam-x0-um 60 --no-beam-clamp --bottom-T 300.0 \
    --capillary-theta 0.25 --no-recoil-in-gfm \
    --projection warp --precond mg --mg-precision fp32 --projection-rtol 1e-12 \
    --graph-block 4 --viscous-rtol 1e-7 --warp-fields \
    --gpu-resident --audit-stride 40 \
    --diag-csv runs/_bench_p50_gpures_fp32_diag.csv
)

echo "=== 3. IN625 NIST AMB2018 CaseB (128x40x64) 60-STEP CHECK ==="
(
  source scripts/env_in625_amb2018.sh

  echo "--- [D] IN625 Legacy (fp64 MG) ---"
  python3 -u run_coupled_case.py \
    --config configs/NIST_AMB2018_02_AMMT_CaseB.json \
    --physics-from-config \
    --laser-mode raytrace \
    --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
    --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
    --half-y --steps 60 --dt 5e-8 \
    --beam-x0-um 60 --no-beam-clamp \
    --capillary-theta 0.25 --no-recoil-in-gfm \
    --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
    --graph-block 4 --viscous-rtol 1e-7 --warp-fields \
    --audit-stride 30 \
    --diag-csv runs/_bench_in625_legacy_diag.csv

  echo "--- [E] IN625 GPU-Resident (fp64 MG) ---"
  python3 -u run_coupled_case.py \
    --config configs/NIST_AMB2018_02_AMMT_CaseB.json \
    --physics-from-config \
    --laser-mode raytrace \
    --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
    --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
    --half-y --steps 60 --dt 5e-8 \
    --beam-x0-um 60 --no-beam-clamp \
    --capillary-theta 0.25 --no-recoil-in-gfm \
    --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
    --graph-block 4 --viscous-rtol 1e-7 --warp-fields \
    --gpu-resident --audit-stride 30 \
    --diag-csv runs/_bench_in625_gpures_diag.csv
)

echo "=== 4. CSV SUMMARY & PARITY ==="
python3 - <<'PY'
import csv, math
from pathlib import Path

def last_row(path):
    rows = list(csv.DictReader(Path(path).open()))
    return rows[-1]

for label, leg_p, gpu_p in [
    ("P50_V500 (fp64 MG)", "runs/_bench_p50_legacy_diag.csv", "runs/_bench_p50_gpures_fp64_diag.csv"),
    ("P50_V500 (fp32 MG)", "runs/_bench_p50_legacy_diag.csv", "runs/_bench_p50_gpures_fp32_diag.csv"),
    ("IN625_CaseB (fp64 MG)", "runs/_bench_in625_legacy_diag.csv", "runs/_bench_in625_gpures_diag.csv"),
]:
    rl = last_row(leg_p)
    rg = last_row(gpu_p)
    tl = float(rl["t_step_s"])
    tg = float(rg["t_step_s"])
    print(f"\n[{label}] t_step legacy={tl*1e3:.2f} ms vs gpures={tg*1e3:.2f} ms -> {tl/tg:.2f}x step speedup")
    for k in ("t_laser_s", "t_forces_s", "t_momentum_s", "t_viscous_s", "t_projection_s", "t_vof_s", "t_thermal_s"):
        print(f"  {k:15s}: legacy={float(rl[k])*1e3:7.2f} ms | gpures={float(rg[k])*1e3:7.2f} ms")
    for k in ("T_max_K", "u_max_m_s", "melt_depth_um", "melt_width_um", "keyhole_depth_um", "eta_eff", "div_linf", "dV_V"):
        vl, vg = float(rl[k]), float(rg[k])
        print(f"  {k:17s}: legacy={vl:.8g} | gpures={vg:.8g} | diff={abs(vl-vg):.2e}")
PY
