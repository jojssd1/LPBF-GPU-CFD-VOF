#!/bin/bash
#SBATCH --job-name=lpbf_scan_300us_v5fast_D12
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=lpbf_scan_300us_v5fast_D12_%j.log
#SBATCH --error=lpbf_scan_300us_v5fast_D12_%j.err

source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_TC4card_20261104
export OUTDIR=runs/nist_amb2022_scan_300us_v5fast_D12_mushy1e8_a029_vs_D11
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:$PYTHONPATH

# --- Verified zero-fitting physics baseline ---
export LPBF_EVAP_MODEL=tc4_3comp
export LPBF_K_LIQUID_CLAMP=34.02
export LPBF_SIGMA_OF_T=1
export LPBF_CSF_RECOIL_LIT=1
export LPBF_RECOIL_NET=1
export LPBF_SPATTER_GUARD=1
export LPBF_OPEN_TOP_P=1
export LPBF_RELEASE_KEYHOLE_DAMPING=1
export LPBF_MOMENTUM_ADVECTION=1
export LPBF_CELL_ALIGNED_RAYS=1
export LPBF_RAY_SUBCELL=2
export LPBF_DESPIKE_POWER=1
export LPBF_TWO_FLUID_ENTHALPY=1
export LPBF_CP_GAS=520.0
export LPBF_K_GAS=0.02
export LPBF_EVAP_3D_CSF=1
export LPBF_TOP_SPATTER_OUTFLOW=2

# --- D10 controls (vs D9: rho_gas=15.0, T_max=4800 K, raytrace_ell=6.0 um) ---
export LPBF_RHO_GAS=15.0

# --- D12: literature-standard mushy Darcy + flat-surface Fresnel (n=3.5, k=5.27 -> A0=0.2915) ---
export LPBF_MUSHY_C=1.0e8
export LPBF_MUSHY_EPS=1.0e-4
export LPBF_OPT_N=3.5
export LPBF_OPT_K=5.27
export LPBF_T_MAX_K=6000.0

export DIAG_CSV="$OUTDIR/nist_amb2022_scan_300us_v5fast_D12_diag.csv"

python3 -u -c 'import warp as wp, os; print("WARP",wp.__version__,"CUDA",wp.is_cuda_available(),flush=True); print("D12_ENV", {k:os.environ.get(k) for k in ["LPBF_RHO_GAS","LPBF_T_MAX_K","LPBF_RELEASE_KEYHOLE_DAMPING","LPBF_EVAP_3D_CSF","LPBF_TOP_SPATTER_OUTFLOW","LPBF_TWO_FLUID_ENTHALPY","LPBF_MOMENTUM_ADVECTION","LPBF_SIGMA_OF_T","LPBF_EVAP_MODEL"]},flush=True)'

# Launch solver in background + automatic in-job fuse watchdog (zero missed triggers)
python3 -u run_coupled_case.py \
  --config configs/NIST_AMB2022_Ti64_Scan.json \
  --physics-from-config \
  --laser-mode raytrace \
  --raytrace-ell-um 0.0 --rays-per-axis 32 --max-bounces 16 \
  --power-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
  --beam-tilt-deg 7.0 \
  --k-solid 5.15 \
  --T-boil 3560 \
  --nx 128 --ny 40 --nz 64 --n-metal 48 --dx-um 3.0 \
  --half-y --adaptive-dt --target-time-us 300.0 \
  --dt 5e-8 --dt-min 2e-9 --dt-max 5.0e-8 --cfl-target 0.25 \
  --beam-x0-um 60 --no-beam-clamp \
  --bottom-T 300.0 \
  --capillary-theta 0.25 \
  --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
  --graph-block 4 \
  --viscous-rtol 1e-7 --warp-fields \
  --audit-stride 30 \
  --vtk-dir "$OUTDIR/vtk" --vtk-stride 500 \
  --diag-csv "$DIAG_CSV" &
SOLVER_PID=$!

if [ -f tools/watch_d10_fuse.py ]; then
  python3 -u tools/watch_d10_fuse.py \
    --pid "$SOLVER_PID" \
    --csv "$DIAG_CSV" \
    --out-json "$OUTDIR/D12_fuse_status.json" \
    --u-liq-max 150.0 --u-max 250.0 --cfl-max 0.8 --div-max 1e-5 \
    --streak 10 --poll-s 15 &
  WATCH_PID=$!
fi

wait "$SOLVER_PID"
SOLVER_RC=$?
if [ -n "${WATCH_PID:-}" ]; then
  wait "$WATCH_PID" || true
fi
echo "[D12] solver exit code = $SOLVER_RC"

if [ -f "$DIAG_CSV" ]; then
  python3 tools/compare_nist_amb2022.py \
    --sim-csv "$DIAG_CSV" \
    --nist-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
    --out-png "$OUTDIR/D12_nist_cmp.png"
fi

if [ -f tools/audit_fragmentation.py ]; then
  python3 tools/audit_fragmentation.py \
    --vtk-dir "$OUTDIR/vtk" \
    --n-metal 48 \
    --out-json "$OUTDIR/d12_fragmentation_metrics.json"
fi
