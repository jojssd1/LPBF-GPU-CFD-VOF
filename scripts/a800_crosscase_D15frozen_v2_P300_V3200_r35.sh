#!/bin/bash
#SBATCH --job-name=lpbf_v2_P300_r35
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=lpbf_v2_P300_V3200_r35_%j.log
#SBATCH --error=lpbf_v2_P300_V3200_r35_%j.err

source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_TC4card_20261104

export OUTDIR=runs/crosscase_D15frozen_v2_P300_V3200_r35
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:$PYTHONPATH

source scripts/env_d15_frozen.sh
export DIAG_CSV="$OUTDIR/crosscase_D15frozen_v2_P300_V3200_r35_diag.csv"

python3 -u -c 'import warp as wp, os; print("WARP",wp.__version__,"CUDA",wp.is_cuda_available(),flush=True); print("FROZEN_V2_ENV", {k:os.environ.get(k) for k in sorted(os.environ) if k.startswith("LPBF_")},flush=True)'

python3 -u run_coupled_case.py \
  --config configs/P300_V3200.json \
  --physics-from-config \
  --laser-mode raytrace \
  --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
  --k-solid 5.15 \
  --T-boil 3560 \
  --nx 192 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
  --half-y --adaptive-dt --target-time-us 120.0 \
  --dt 5e-8 --dt-min 2e-9 --dt-max 5.0e-8 --cfl-target 0.25 \
  --beam-x0-um 60 --no-beam-clamp \
  --bottom-T 300.0 \
  --capillary-theta 0.25 \
  --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
  --graph-block 4 \
  --viscous-rtol 1e-7 --warp-fields \
  --audit-stride 30 \
  --vtk-dir "$OUTDIR/vtk" --vtk-stride 400 \
  --diag-csv "$DIAG_CSV" &
SOLVER_PID=$!

if [ -f tools/watch_d10_fuse.py ]; then
  python3 -u tools/watch_d10_fuse.py \
    --pid "$SOLVER_PID" \
    --csv "$DIAG_CSV" \
    --out-json "$OUTDIR/P300_V3200_v2_fuse_status.json" \
    --u-liq-max 150.0 --u-max 250.0 --cfl-max 0.8 --div-max 1e-5 \
    --streak 10 --poll-s 15 &
  WATCH_PID=$!
fi

wait "$SOLVER_PID"
SOLVER_RC=$?
if [ -n "${WATCH_PID:-}" ]; then
  wait "$WATCH_PID" || true
fi
echo "[P300_V3200_v2] solver exit code = $SOLVER_RC"

if [ -f tools/audit_fragmentation.py ]; then
  python3 tools/audit_fragmentation.py \
    --vtk-dir "$OUTDIR/vtk" \
    --n-metal 48 \
    --out-json "$OUTDIR/P300_V3200_v2_fragmentation_metrics.json"
fi
