#!/bin/bash
#SBATCH --job-name=os_geotrans_mvp
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:30:00
#SBATCH --output=runs/os_geotransolver_single_track_mvp/slurm_%j.out
#SBATCH --error=runs/os_geotransolver_single_track_mvp/slurm_%j.err

set -eo pipefail
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
set -u

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

# Single-phase void PLIC certified physics stack (matching Bayat 2019 P170 v2)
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

BASE_DIR="runs/os_geotransolver_single_track_mvp"
SNAP_DIR="$BASE_DIR/snapshots_bayat_p170_4us"
AI_OUT="$BASE_DIR/models"
mkdir -p "$SNAP_DIR" "$AI_OUT"

echo "=== Phase 1: Generate Bayat 2019 P170 Single-Track AI Training Dataset (0->800 us, dT=4 us) ==="
nvidia-smi -L || true

if [ ! -f "$SNAP_DIR/manifest.json" ]; then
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
    --audit-stride 1000 \
    --ai-snapshot-dir "$SNAP_DIR" --ai-snapshot-us 4.0 \
    --diag-csv "$BASE_DIR/bayat_p170_datagen_diag.csv"
else
  echo "[Skip Phase 1] Reusing existing snapshots in $SNAP_DIR"
fi

echo "=== Phase 2: Train OS-GeoTransolver (0->500 us) & Blind Autoregressive Rollout (500->800 us) ==="
python -u scripts/train_os_geotransolver_single_track.py \
  --dataset-dir "$SNAP_DIR" \
  --card data/bayat2019_benchmark/bayat2019_tc4_table1_card.json \
  --out-dir "$AI_OUT" \
  --train-end-us 500.0 \
  --ablation os_geotransolver \
  --wx-back 48 --wx-front 16 --wy 32 --wz-below 88 --wz-above 24 \
  --stem-ch 32 --dim 128 --depth 6 --heads 4 --n-slices 64 \
  --epochs 80 --batch-size 4 --lr 3e-4 --pushforward-epoch 15 --amp

echo "=== Phase 3: Controlled Ablation (UNet3D & No-Optics) ==="
python -u scripts/train_os_geotransolver_single_track.py \
  --dataset-dir "$SNAP_DIR" \
  --card data/bayat2019_benchmark/bayat2019_tc4_table1_card.json \
  --out-dir "$AI_OUT" \
  --train-end-us 500.0 \
  --ablation unet3d \
  --wx-back 48 --wx-front 16 --wy 32 --wz-below 88 --wz-above 24 \
  --stem-ch 32 --epochs 80 --batch-size 4 --lr 3e-4 --pushforward-epoch 15 --amp

echo "=== MVP Pipeline Complete ==="
