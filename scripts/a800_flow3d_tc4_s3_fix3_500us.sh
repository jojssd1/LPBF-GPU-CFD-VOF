#!/bin/bash
#SBATCH --job-name=f3d_fix3
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/flow3d_tc4_s3_fix3_500us/slurm_%j.out
#SBATCH --error=runs/flow3d_tc4_s3_fix3_500us/slurm_%j.err

set -eo pipefail
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
set -u

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
source scripts/env_d15_frozen.sh
export LPBF_GPU_RESIDENT=1
export LPBF_EVAP_MODEL=single
export LPBF_RHO_GAS=1.6
export LPBF_RECOIL_IFACE_WEIGHT=1
export LPBF_CURVATURE_MODE=psd
export LPBF_HYBRID_3D_CURV=1
export LPBF_SPATTER_GUARD_MIN_VOL=7.0
export LPBF_MARANGONI_3D=1
export LPBF_MU_OF_T=1
export LPBF_OPT_TEMP_DRUDE=0
export LPBF_PLUME_ATTEN_M=0.0
export LPBF_RAY_SMOOTH_PASSES=1
export LPBF_POWDER_FREEZE_MODE=1
export LPBF_NO_SUBSTRATE_REFILL=1

# === The 3 targeted fixes ===
export LPBF_ADVECT_RHO_GATE=1
export LPBF_GFM_LOWPHI_GATE=1
export LPBF_MUSHY_C=1e8

OUTDIR="runs/flow3d_tc4_s3_fix3_500us"
mkdir -p "$OUTDIR/vtk"

echo "=== FLOW-3D S3 Powder 500 us Verification (Fix1: rho-advect, Fix2: GFM low-phi gate, Fix3: mushy_C=1e8 + rtol=1e-9) ==="
nvidia-smi -L || true

set +e
python -u run_coupled_case.py \
  --config configs/FLOW3D_TC4_S3_P300_V1230.json \
  --card data/tc4_lpbf_thermal_v1.json \
  --physics-from-config \
  --nx 176 --ny 80 --nz 48 --n-metal 30 --dx-um 6.0 \
  --powder-json data/flow3d_s3_benchmark/powder_flow3d_s3.json \
  --scan-path-json data/flow3d_s3_benchmark/scan_path_flow3d_s3.json \
  --laser-mode raytrace --rays-per-axis 24 --max-bounces 16 --raytrace-ell-um 2.0 \
  --capillary gfm --capillary-theta 0.25 --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --warp-precision fp64 \
  --projection-rtol 1e-9 --graph-block 4 --viscous-rtol 1e-7 \
  --warp-fields --gpu-resident \
  --bottom-T 300.0 \
  --adaptive-dt --target-time-us 500.0 --dt 1.2e-7 --dt-min 2.0e-8 --dt-max 2.5e-7 --cfl-target 0.35 \
  --audit-stride 50 --vtk-stride 1000 \
  --diag-csv "$OUTDIR/fix3_500us_diag.csv" \
  --vtk-dir "$OUTDIR/vtk"
SIM_RC=$?
set -e
echo "=== Solver exited with code $SIM_RC ==="

# Print direct A/B comparison vs baseline 2269174 (0 -> 500 us) + max |p| in final VTK
python -u -c '
import csv, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, "tools")
from audit_flow3d_benchmark import load_legacy_vtk_structured_points

def summarize(csv_p, label, t_cap=500.0):
    rows = [r for r in csv.DictReader(open(csv_p)) if float(r["t_us"]) <= t_cap + 1e-6]
    c = lambda k: np.array([float(r[k]) for r in rows])
    print(f"[{label}] rows={len(rows)} steps={int(c(\"step\")[-1])} t_end={c(\"t_us\")[-1]:.1f} us")
    print(f"  dt_mean={c(\"dt_s\").mean()*1e9:.1f} ns | u_max_mean={c(\"u_max_m_s\").mean():.2f} (peak={c(\"u_max_m_s\").max():.2f}) m/s | u_liq_peak={c(\"u_liquid_max_m_s\").max():.2f} m/s")
    print(f"  pcg_it_mean={c(\"pcg_iterations\").mean():.1f} | t_step_mean={c(\"t_step_s\").mean()*1e3:.1f} ms (proj={c(\"t_projection_s\").mean()*1e3:.1f} ms)")
    print(f"  eta_mean={c(\"eta_eff\").mean()*100:.2f}% | melt_D_max={c(\"melt_depth_um\").max():.1f} um | div_max={c(\"div_linf\").max():.2e} | dV_V_max={c(\"dV_V\").max():.2e}")

summarize("runs/flow3d_tc4_s3_6um/flow3d_tc4_s3_6um_diag.csv", "BASELINE 2269174 (0-500us)")
summarize("runs/flow3d_tc4_s3_fix3_500us/fix3_500us_diag.csv", "FIX3 (0-500us)")

vtks = sorted(Path("runs/flow3d_tc4_s3_fix3_500us/vtk").glob("frame_*.vtk"))
if vtks:
    d = load_legacy_vtk_structured_points(vtks[-1])
    p = d["scalars"]["pressure_Pa"]
    u = d["scalars"]["speed_m_s"]
    print(f"[FINAL VTK {vtks[-1].name}] P_min={p.min()/1e3:.1f} kPa, P_max={p.max()/1e3:.1f} kPa | speed_max={u.max():.2f} m/s")
'
exit "$SIM_RC"
