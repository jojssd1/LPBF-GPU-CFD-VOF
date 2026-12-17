#!/bin/bash
#SBATCH --job-name=test_hybrid3d
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/test_hybrid3d_%j.out
#SBATCH --error=logs/test_hybrid3d_%j.out

set -euo pipefail
source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201
export PYTHONPATH=src:${PYTHONPATH:-}

nvidia-smi -L
python3 -m py_compile src/lpbf_ops/curvature.py src/lpbf_ops/forces_warp.py src/lpbf_ops/coupled_step.py src/lpbf_ops/recoil.py src/lpbf_ops/recoil_warp.py src/lpbf_ops/optical.py src/lpbf_ops/raytrace_laser.py src/lpbf_ops/warp_kernels.py src/lpbf_ops/gpu_resident.py tests/test_hybrid_3d_curvature.py tests/test_temp_optics_raytrace.py
python3 -u tests/test_temp_optics_raytrace.py
python3 -u tests/test_hybrid_3d_curvature.py

python3 -u - <<'PY'
import importlib, glob, sys
sys.path.insert(0, "src")
files = sorted(glob.glob("tests/test_curvature*.py")) + [
    "tests/test_warp_forces_parity.py",
    "tests/test_gpu_resident_parity.py",
]
for f in files:
    print("===", f, flush=True)
    m = importlib.import_module(f.replace("/", ".")[:-3])
    for k in sorted(dir(m)):
        if k.startswith("test_") and callable(getattr(m, k)):
            getattr(m, k)()
            print("  PASS:", k, flush=True)
print("ALL_UNIT_TESTS_PASSED", flush=True)
PY
