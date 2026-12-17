#!/bin/bash
#SBATCH --job-name=in625_caseB_p1b
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=runs/nist_amb2018_in625_caseB_p1b_%j.log
#SBATCH --error=runs/nist_amb2018_in625_caseB_p1b_%j.err

set -euo pipefail

source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201

export OUTDIR=runs/nist_amb2018_in625_caseB_p1b
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:${PYTHONPATH:-}

source scripts/env_in625_amb2018.sh
export LPBF_CURVATURE_MODE=psd
export LPBF_HYBRID_3D_CURV=1
export LPBF_SPATTER_GUARD_MIN_VOL=7.0
export LPBF_MARANGONI_3D=1
export DIAG_CSV="$OUTDIR/in625_caseB_p1b_diag.csv"

echo "=== NODE & GPU ==="
hostname
nvidia-smi -L
python3 -u -c 'import warp as wp, os; print("WARP", wp.__version__, "CUDA", wp.is_cuda_available(), flush=True); print("IN625_P1B_ENV", {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("LPBF_")}, flush=True)'

python3 -u run_coupled_case.py \
  --config configs/NIST_AMB2018_02_AMMT_CaseB.json \
  --physics-from-config \
  --laser-mode raytrace \
  --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
  --nx 256 --ny 48 --nz 64 --n-metal 48 --dx-um 3.0 \
  --half-y --adaptive-dt --target-time-us 600.0 \
  --dt 5e-8 --dt-min 2e-9 --dt-max 5.0e-8 --cfl-target 0.25 \
  --beam-x0-um 150.0 --no-beam-clamp \
  --bottom-T 298.15 \
  --capillary-theta 0.25 \
  --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
  --graph-block 4 \
  --viscous-rtol 1e-7 --warp-fields --gpu-resident \
  --audit-stride 50 \
  --vtk-dir "$OUTDIR/vtk" --vtk-stride 2000 \
  --diag-csv "$DIAG_CSV" &
SOLVER_PID=$!

if [ -f tools/watch_d10_fuse.py ]; then
  python3 -u tools/watch_d10_fuse.py \
    --pid "$SOLVER_PID" \
    --csv "$DIAG_CSV" \
    --out-json "$OUTDIR/in625_caseB_p1b_fuse_status.json" \
    --u-liq-max 150.0 --u-max 250.0 --cfl-max 0.8 --div-max 1e-5 \
    --streak 10 --poll-s 15 &
  WATCH_PID=$!
fi

wait "$SOLVER_PID"
SOLVER_RC=$?
if [ -n "${WATCH_PID:-}" ]; then
  wait "$WATCH_PID" || true
fi
echo "[IN625_CaseB_P1B] solver exit code = $SOLVER_RC"

if [ -f tools/audit_fragmentation.py ]; then
  python3 tools/audit_fragmentation.py \
    --vtk-dir "$OUTDIR/vtk" \
    --n-metal 48 \
    --out-json "$OUTDIR/in625_caseB_p1b_fragmentation_metrics.json"
fi

LAST_VTK=$(ls -1 "$OUTDIR"/vtk/frame_*.vtk | sort | tail -n 1)
python3 tools/plot_meltpool_morphology.py "$LAST_VTK" -o "$OUTDIR/in625_caseB_p1b_final.png"
