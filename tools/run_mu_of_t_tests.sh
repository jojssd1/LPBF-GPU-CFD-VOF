#!/bin/bash
#SBATCH --job-name=test_mu_of_t
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=runs/test_mu_of_t_%j.log
#SBATCH --error=runs/test_mu_of_t_%j.err

set -euo pipefail
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
export PYTHONPATH=src:${PYTHONPATH:-}

nvidia-smi -L
python3 -u tests/test_mu_of_t.py
python3 -u tests/test_warp_viscous_parity.py
python3 -u tests/test_marangoni_3d.py
python3 -u tests/test_gpu_resident_parity.py
echo "ALL_MU_OF_T_SUITE_PASSED"
