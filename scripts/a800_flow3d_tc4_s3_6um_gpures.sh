#!/bin/bash
#SBATCH --job-name=f3d_tc4_s3
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=runs/flow3d_tc4_s3_6um/slurm_%j.out
#SBATCH --error=runs/flow3d_tc4_s3_6um/slurm_%j.err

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
# Production Golden Parameters (verified 2026-12-17)
export LPBF_ADVECT_RHO_GATE=1
export LPBF_GFM_LOWPHI_GATE=1
export LPBF_MUSHY_C=1e9

OUTDIR="runs/flow3d_tc4_s3_6um"
mkdir -p "$OUTDIR/vtk"

echo "=== FLOW-3D AM 2025R1 S-Track 3-Track TC4 Benchmark (dx=6 um, 3.8 ms, Golden Params) ==="
nvidia-smi -L || true

# Run 0 -> 3800 us (0-1991.22 us 3-track S-scan + 1991.22-3800 us cooling past FLOW-3D 3.43 ms full solidification)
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
  --projection-rtol 1e-11 --graph-block 4 --viscous-rtol 1e-7 \
  --warp-fields --gpu-resident \
  --bottom-T 300.0 \
  --adaptive-dt --target-time-us 3800.0 --dt 1.2e-7 --dt-min 2.0e-8 --dt-max 2.5e-7 --cfl-target 0.35 \
  --audit-stride 100 --vtk-stride 600 \
  --diag-csv "$OUTDIR/flow3d_tc4_s3_6um_diag.csv" \
  --vtk-dir "$OUTDIR/vtk"
SIM_RC=$?
set -e
echo "=== Solver exited with code $SIM_RC ==="

# Run 6-connectivity ROI pore & energy audit on the final frame (always run if VTK exists)
FINAL_VTK=$(ls -1 "$OUTDIR/vtk"/frame_*.vtk 2>/dev/null | sort | tail -n 1 || true)
if [ -n "$FINAL_VTK" ]; then
  echo "=== Running FLOW-3D 6-Connectivity ROI Pore & Energy Audit on $FINAL_VTK ==="
  python -u tools/audit_flow3d_benchmark.py \
    --vtk "$FINAL_VTK" \
    --diag-csv "$OUTDIR/flow3d_tc4_s3_6um_diag.csv" \
    --out-json "$OUTDIR/flow3d_tc4_s3_6um_audit_summary.json"
fi
exit "$SIM_RC"
