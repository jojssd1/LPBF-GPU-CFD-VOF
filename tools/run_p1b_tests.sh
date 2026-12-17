#!/bin/bash
#SBATCH --job-name=test_p1b_mar3d
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=runs/test_p1b_mar3d_%j.log
#SBATCH --error=runs/test_p1b_mar3d_%j.err

set -euo pipefail
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
export PYTHONPATH=src:${PYTHONPATH:-}

nvidia-smi -L
python3 -u tests/test_marangoni_3d.py
python3 -u tests/test_warp_forces_parity.py
python3 -u tests/test_marangoni_csf.py
python3 -u tests/test_height_marangoni.py
python3 -u tests/test_recoil_csf_fixes.py
python3 -u tests/test_gpu_resident_parity.py
echo "ALL_P1B_TESTS_PASSED"
