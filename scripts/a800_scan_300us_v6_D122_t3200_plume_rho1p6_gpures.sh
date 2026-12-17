#!/bin/bash
#SBATCH --job-name=ti64_v6_rho1p6
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/nist_amb2022_scan_300us_v6_D122_t3200_plume_rho1p6_%j.log
#SBATCH --error=runs/nist_amb2022_scan_300us_v6_D122_t3200_plume_rho1p6_%j.err

set -euo pipefail
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201

export OUTDIR=runs/nist_amb2022_scan_300us_v6_D122_t3200_plume_rho1p6
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:${PYTHONPATH:-}

source scripts/env_d15_frozen.sh
# Single-factor P1 ablation: lower gas density 15.0 -> 1.6 kg/m^3 (1 atm Ar)
export LPBF_RHO_GAS=1.6
export LPBF_RECOIL_IFACE_WEIGHT=1
export LPBF_CURVATURE_MODE=psd
export LPBF_HYBRID_3D_CURV=1
export LPBF_SPATTER_GUARD_MIN_VOL=7.0
export LPBF_MARANGONI_3D=1
export LPBF_MU_OF_T=1
export LPBF_OPT_TEMP_DRUDE=1
export LPBF_OPT_T_SOLID=3200.0
export LPBF_OPT_T_HOT=4200.0
export LPBF_OPT_K_SOLID=5.2
export LPBF_OPT_K_HOT=3.0
export LPBF_PLUME_ATTEN_M=2500.0
export LPBF_PLUME_T_MIN=3000.0
export DIAG_CSV="$OUTDIR/v6_D122_t3200_plume_rho1p6_diag.csv"

echo "=== NODE & GPU ==="
hostname; nvidia-smi -L
python3 -u -c 'import warp as wp, os; print("WARP", wp.__version__, "CUDA", wp.is_cuda_available(), flush=True); print("V6_D122_T3200_PLUME_RHO1P6_ENV", {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("LPBF_")}, flush=True)'

python3 -u run_coupled_case.py \
  --config configs/NIST_AMB2022_Ti64_Scan.json \
  --physics-from-config \
  --laser-mode raytrace \
  --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
  --power-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
  --beam-tilt-deg 7.0 \
  --k-solid 5.15 \
  --T-boil 3560 \
  --nx 128 --ny 40 --nz 80 --n-metal 64 --dx-um 3.0 \
  --half-y --adaptive-dt --target-time-us 300.0 \
  --dt 5e-8 --dt-min 2e-9 --dt-max 5.0e-8 --cfl-target 0.25 \
  --beam-x0-um 60 --no-beam-clamp \
  --bottom-T 300.0 \
  --capillary-theta 0.25 \
  --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
  --graph-block 4 \
  --viscous-rtol 1e-7 --warp-fields --gpu-resident \
  --audit-stride 30 \
  --vtk-dir "$OUTDIR/vtk" --vtk-stride 500 \
  --diag-csv "$DIAG_CSV" &
SOLVER_PID=$!

if [ -f tools/watch_d10_fuse.py ]; then
  python3 -u tools/watch_d10_fuse.py --pid "$SOLVER_PID" --csv "$DIAG_CSV" \
    --out-json "$OUTDIR/v6_D122_t3200_plume_rho1p6_fuse_status.json" \
    --u-liq-max 150.0 --u-max 600.0 --cfl-max 0.8 --div-max 1e-5 --streak 10 --poll-s 15 &
  WATCH_PID=$!
fi
wait "$SOLVER_PID"; SOLVER_RC=$?
[ -n "${WATCH_PID:-}" ] && wait "$WATCH_PID" || true
echo "[V6_D122_T3200_PLUME_RHO1P6] solver exit code = $SOLVER_RC"

python3 tools/compare_nist_amb2022.py --sim-csv "$DIAG_CSV" \
  --nist-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
  --out-png "$OUTDIR/v6_D122_t3200_plume_rho1p6_nist_cmp.png"
python3 tools/audit_fragmentation.py --vtk-dir "$OUTDIR/vtk" --n-metal 64 \
  --out-json "$OUTDIR/v6_D122_t3200_plume_rho1p6_fragmentation_metrics.json"
LAST_VTK=$(ls -1 "$OUTDIR"/vtk/frame_*.vtk | sort | tail -n 1)
python3 tools/plot_meltpool_morphology.py "$LAST_VTK" -o "$OUTDIR/v6_D122_t3200_plume_rho1p6_final.png"
python3 tools/plot_meltpool_morphology.py "$OUTDIR/vtk" --n-frames 4 -o "$OUTDIR/v6_D122_t3200_plume_rho1p6_strip.png"
