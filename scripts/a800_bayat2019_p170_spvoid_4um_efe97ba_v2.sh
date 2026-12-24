#!/bin/bash
#SBATCH --job-name=bayat_p170_v2
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=runs/bayat2019_p170_4um_spvoid_efe97ba_v2_a800/slurm_%j.out
#SBATCH --error=runs/bayat2019_p170_4um_spvoid_efe97ba_v2_a800/slurm_%j.err

set -eo pipefail
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
set -u

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

# Single-phase PLIC-GFM void (commit efe97ba + 3 depth/crown fixes):
#   1. Tall headspace nz=136 (144 um above substrate vs old 72 um) so melt crown
#      never clips the top outflow plane (z=136..144 um), eliminating 7.4 W crown loss
#      and giving MG 3 clean coarsening levels (136 -> 68 -> 34 -> 17).
#   2. LPBF_SOLID_BLOCK_FL=0.25 (balanced mushy stiffness: preserves smooth bead top
#      and 100% airborne spatter release while preventing wide-funnel keyhole blow-out).
#   3. LPBF_RECOIL_NET=0 (exact Bayat 2019 Eq. 10 Anisimov recoil without artificial
#      sub-3315 K zeroing/halving that starved keyhole-bottom drilling thrust).
export LPBF_GPU_RESIDENT=1
export LPBF_SINGLE_PHASE_VOID=1
export LPBF_VOID_BASELINE=plic
export LPBF_VOID_PHI_THR=0.05
export LPBF_VOID_INTERFACE_COND=1
export LPBF_VOID_HEIGHT_REFINE=1
export LPBF_VOID_BUBBLE_COND=1
export LPBF_VOID_BUBBLE_COND_PA=1013250.0
export LPBF_VOID_BUBBLE_COND_MAX_CELLS=20
export LPBF_VOID_BUBBLE_COND_STRIDE=1
export LPBF_VOID_BUBBLE_COND_ZOMBIE=1
export LPBF_VOID_BUBBLE_COND_TAU_US=1.0
export LPBF_RAD_EPS=0.4
export LPBF_CONV_H=25.0
export LPBF_T_SURR_K=300.0
export LPBF_TWO_FLUID_ENTHALPY=1
export LPBF_VOF_WEYMOUTH_YUE=1
export LPBF_SIGMA_OF_T=1
export LPBF_CSF_RECOIL_LIT=1
export LPBF_RECOIL_NET=0
export LPBF_SPATTER_GUARD=1
export LPBF_RELEASE_KEYHOLE_DAMPING=1
export LPBF_MOMENTUM_ADVECTION=1
export LPBF_CELL_ALIGNED_RAYS=1
export LPBF_RAY_SUBCELL=2
export LPBF_DESPIKE_POWER=1
export LPBF_CP_GAS=520.0
export LPBF_K_GAS=0.02
export LPBF_EVAP_3D_CSF=1
export LPBF_TOP_SPATTER_OUTFLOW=2
export LPBF_T_MAX_K=6000.0
export LPBF_PURE_GAS_U_CAP=0
export LPBF_CAP_FL_GATE=1
export LPBF_K_LIQUID_CLAMP=33.0
export LPBF_EVAP_MODEL=single
export LPBF_RHO_GAS=1.6
export LPBF_CURVATURE_MODE=nonlinear
export LPBF_HYBRID_3D_CURV=1
export LPBF_MARANGONI_3D=1
export LPBF_MU_OF_T=0
export LPBF_OPT_TEMP_DRUDE=0
export LPBF_PLUME_ATTEN_M=0.0
export LPBF_RAY_SMOOTH_PASSES=0
export LPBF_POWDER_FREEZE_MODE=1
export LPBF_SOLID_BLOCK_FL=0.25
export LPBF_NO_SUBSTRATE_REFILL=1
export LPBF_OPEN_TOP_P=0
export LPBF_VAPOR_COND_TAU_US=0
export LPBF_DRAG_GAS_HARMONIC=0
export LPBF_ADVECT_RHO_GATE=0
export LPBF_GFM_LOWPHI_GATE=0
export LPBF_MUSHY_C=1e6
export LPBF_FREEZE_SOLID_SURFACE=0

OUTDIR="runs/bayat2019_p170_4um_spvoid_efe97ba_v2_a800"
mkdir -p "$OUTDIR/vtk"

echo "=== Bayat 2019 P170 A800 v2 (efe97ba + nz=136 tall headspace + SOLID_BLOCK_FL=0.25 + RECOIL_NET=0) ==="
nvidia-smi -L || true

set +e
python -u run_coupled_case.py \
  --config configs/BAYAT2019_TC4_P170_V500_TABLE1.json \
  --card data/bayat2019_benchmark/bayat2019_tc4_table1_card.json \
  --physics-from-config \
  --nx 160 --ny 36 --nz 136 --n-metal 100 --dx-um 4.0 --half-y \
  --powder-json data/bayat2019_benchmark/powder_bayat2019_p170_30um_4um_800us.json \
  --scan-path-json data/bayat2019_benchmark/scan_path_bayat2019_p170_4um_800us.json \
  --no-freeze-solid \
  --laser-mode raytrace --rays-per-axis 24 --max-bounces 16 --raytrace-ell-um 2.0 \
  --capillary gfm --capillary-theta 0.25 \
  --projection warp --precond mg --mg-precision fp64 --warp-precision fp64 \
  --projection-rtol 1e-11 --graph-block 4 --viscous-rtol 1e-7 \
  --warp-fields --gpu-resident \
  --adaptive-dt --target-time-us 800.0 --dt 6.0e-8 --dt-min 1.0e-8 --dt-max 8.0e-8 --cfl-target 0.30 \
  --audit-stride 500 --vtk-stride 1000 \
  --diag-csv "$OUTDIR/bayat2019_p170_4um_efe97ba_v2_a800_diag.csv" \
  --vtk-dir "$OUTDIR/vtk"
SIM_RC=$?
set -e
echo "=== Solver exited with code $SIM_RC ==="
exit "$SIM_RC"
