#!/bin/bash
#SBATCH --job-name=nist_plicfix
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=nist_plicfix_%j.out
#SBATCH --error=nist_plicfix_%j.err

set -eo pipefail
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
set -u
cd "${SLURM_SUBMIT_DIR:?}"
export MPLBACKEND=Agg

export OUTDIR=runs/nist_amb2022_scan_300us_plicfix_${SLURM_JOB_ID:-local}
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:${PYTHONPATH:-}

source scripts/env_d15_frozen.sh
export LPBF_VOID_BASELINE=plic
export LPBF_VOID_INTERFACE_COND=1
export LPBF_VOID_HEIGHT_REFINE=0
export LPBF_CELL_ALIGNED_RAYS=1
export LPBF_RAY_SUBCELL=12
export LPBF_CURVATURE_MODE=psd
export LPBF_HYBRID_3D_CURV=1
export LPBF_MARANGONI_3D=1
export LPBF_MU_OF_T=1
export LPBF_OPT_TEMP_DRUDE=1
export LPBF_OPT_T_SOLID=3200.0
export LPBF_OPT_T_HOT=4200.0
export LPBF_OPT_K_SOLID=5.2
export LPBF_OPT_K_HOT=3.0
export LPBF_PLUME_ATTEN_M=0

export LPBF_SINGLE_PHASE_VOID=1
export LPBF_VOID_PHI_THR=0.05
export LPBF_OPEN_TOP_P=0
export LPBF_VAPOR_COND_TAU_US=0
export LPBF_DRAG_GAS_HARMONIC=0
export LPBF_ADVECT_RHO_GATE=0
export LPBF_MUSHY_C=1e9
export LPBF_RAY_SMOOTH_PASSES=0
export DIAG_CSV="$OUTDIR/nist_amb2022_spvoid_diag.csv"

echo "=== NIST AM-Bench 2022 Ti-6Al-4V (160x56x80, dx=3.0 um, 300 us) — PLIC + IFACE_COND=1 + HEIGHT_REFINE=0 ==="
hostname; nvidia-smi -L

set +e
python3 -u run_coupled_case.py \
  --config configs/NIST_AMB2022_Ti64_Scan.json \
  --physics-from-config \
  --laser-mode raytrace \
  --raytrace-ell-um 2.0 --max-bounces 16 \
  --power-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
  --beam-tilt-deg 7.0 \
  --k-solid 5.15 \
  --T-boil 3560 \
  --nx 160 --ny 56 --nz 80 --n-metal 64 --dx-um 3.0 \
  --half-y --adaptive-dt --target-time-us 300.0 \
  --dt 5e-8 --dt-min 2e-9 --dt-max 5.0e-8 --cfl-target 0.25 \
  --beam-x0-um 60 --no-beam-clamp \
  --bottom-T 300.0 \
  --capillary gfm --capillary-theta 0.25 \
  --projection warp --precond mg --mg-precision fp64 --projection-rtol 1e-12 \
  --graph-block 4 \
  --viscous-rtol 1e-7 --warp-precision fp64 --warp-fields --gpu-resident \
  --audit-stride 30 \
  --vtk-dir "$OUTDIR/vtk" --vtk-stride 500 \
  --diag-csv "$DIAG_CSV"
SOLVER_RC=$?
set -e
echo "[NIST_PLICFIX] solver exit code = $SOLVER_RC"

if [[ ! -s "${DIAG_CSV%.csv}_audit.json" ]]; then exit "${SOLVER_RC}"; fi
set +e
python3 tools/compare_nist_amb2022.py --sim-csv "$DIAG_CSV" \
  --nist-csv data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv \
  --out-png "$OUTDIR/nist_amb2022_spvoid_cmp.png"
PLOT_RC=$?
set -e
if (( SOLVER_RC != 0 )); then exit "$SOLVER_RC"; fi
exit "$PLOT_RC"
