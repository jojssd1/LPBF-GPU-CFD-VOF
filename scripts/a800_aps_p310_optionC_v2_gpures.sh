#!/bin/bash
#SBATCH --job-name=aps_optC2
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=runs/aps_hojjatzadeh2020_p310_optCv2_6um/slurm_%j.out
#SBATCH --error=runs/aps_hojjatzadeh2020_p310_optCv2_6um/slurm_%j.err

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
export LPBF_NO_SUBSTRATE_REFILL=1

# Production Golden + P0 Conserved + Option C v2 (phi_max=0.90, tau_cond=10 us, D_vap=2e-5)
export LPBF_ADVECT_RHO_GATE=1
export LPBF_GFM_LOWPHI_GATE=1
export LPBF_MUSHY_C=1e9
export LPBF_FREEZE_SOLID_SURFACE=0
export LPBF_DRAG_GAS_HARMONIC=1
export LPBF_VAPOR_COND_TAU_US=10.0
export LPBF_VAPOR_COND_STRIDE=10
export LPBF_VAPOR_DIFF_M2S=2e-5
export LPBF_VAPOR_PHI_MAX=0.90

OUTDIR="runs/aps_hojjatzadeh2020_p310_optCv2_6um"
mkdir -p "$OUTDIR/vtk"

echo "=== Option C v2 A/B: APS Ti-6Al-4V (tau=10 us, phi_max=0.90, D_vap=2e-5) vs 2278601 & 2279283 ==="
nvidia-smi -L || true

set +e
python -u run_coupled_case.py \
  --config configs/APS_HOJJATZADEH2020_TC4_P310_V600.json \
  --card data/tc4_lpbf_thermal_v1.json \
  --physics-from-config \
  --nx 144 --ny 32 --nz 72 --n-metal 56 --dx-um 6.0 --half-y \
  --scan-path-json data/aps_benchmark/scan_path_aps_p310_v600.json \
  --no-freeze-solid \
  --laser-mode raytrace --rays-per-axis 24 --max-bounces 16 --raytrace-ell-um 2.0 \
  --capillary gfm --capillary-theta 0.25 --no-recoil-in-gfm \
  --projection warp --precond mg --mg-precision fp64 --warp-precision fp64 \
  --projection-rtol 1e-11 --graph-block 4 --viscous-rtol 1e-7 \
  --warp-fields --gpu-resident \
  --adaptive-dt --target-time-us 1200.0 --dt 1.2e-7 --dt-min 2.0e-8 --dt-max 2.5e-7 --cfl-target 0.35 \
  --audit-stride 100 --vtk-stride 300 \
  --diag-csv "$OUTDIR/aps_p310_optCv2_6um_diag.csv" \
  --vtk-dir "$OUTDIR/vtk"
SIM_RC=$?
set -e
echo "=== Solver exited with code $SIM_RC ==="
exit "$SIM_RC"
