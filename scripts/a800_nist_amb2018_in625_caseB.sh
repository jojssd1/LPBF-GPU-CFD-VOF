#!/bin/bash
#SBATCH --job-name=in625_caseB_gpures
#SBATCH --partition=Nvidia_A800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=runs/nist_amb2018_in625_caseB_gpures_%j.log
#SBATCH --error=runs/nist_amb2018_in625_caseB_gpures_%j.err

set -euo pipefail

source /public/software/apps/anaconda3/2021.05/etc/profile.d/conda.sh
conda activate /public/home/yaojianhang/envs/lpbf
cd /public/home/yaojianhang/lpbf_a800/vof3d_solver_gpu_resident_20261201

export OUTDIR=runs/nist_amb2018_in625_caseB_gpures
mkdir -p "$OUTDIR/vtk"
export PYTHONPATH=src:${PYTHONPATH:-}

source scripts/env_in625_amb2018.sh
export DIAG_CSV="$OUTDIR/in625_caseB_gpures_diag.csv"

echo "=== NODE & GPU ==="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -u -c 'import warp as wp, os; print("WARP", wp.__version__, "CUDA", wp.is_cuda_available(), flush=True); print("IN625_ENV", {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("LPBF_")}, flush=True)'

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
    --out-json "$OUTDIR/in625_caseB_fuse_status.json" \
    --u-liq-max 150.0 --u-max 250.0 --cfl-max 0.8 --div-max 1e-5 \
    --streak 10 --poll-s 15 &
  WATCH_PID=$!
fi

wait "$SOLVER_PID"
SOLVER_RC=$?
if [ -n "${WATCH_PID:-}" ]; then
  wait "$WATCH_PID" || true
fi
echo "[IN625_CaseB] solver exit code = $SOLVER_RC"

if [ -f tools/audit_fragmentation.py ]; then
  python3 tools/audit_fragmentation.py \
    --vtk-dir "$OUTDIR/vtk" \
    --n-metal 48 \
    --out-json "$OUTDIR/in625_caseB_fragmentation_metrics.json"
fi

python3 - <<'PY'
import csv, json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, "tools")
from plot_meltpool_morphology import read_lpbf_vtk

outdir = Path("runs/nist_amb2018_in625_caseB_gpures")
cfg = json.loads(Path("configs/NIST_AMB2018_02_AMMT_CaseB.json").read_text())
card = json.loads(Path("data/in625_amb2018_v1.json").read_text())
T_sol = float(card["parameters"]["T_solidus"])
T_liq = float(card["parameters"]["T_liquidus"])
V_scan = float(cfg["speed_mm_s"]) * 1e-3  # m/s

rows = list(csv.DictReader((outdir / "in625_caseB_gpures_diag.csv").open()))
vtks = sorted((outdir / "vtk").glob("frame_*.vtk"))
last_vtk = vtks[-1]
data = read_lpbf_vtk(last_vtk)
phi = data["fields"]["phi"]
T = data["fields"]["temperature_K"]
dx, dy, dz = data["spacing"]
nx, ny, nz = T.shape

for label, T_thr in [("T >= T_liq (1623 K)", T_liq), ("T >= T_sol (1563 K)", T_sol)]:
    mask = (phi > 0.5) & (T >= T_thr)
    ix, iy, iz = np.where(mask)
    if ix.size == 0:
        print(f"[{label}] EMPTY")
        continue
    L_um = float(ix.max() - ix.min() + 1) * dx * 1e6
    W_um = float(2.0 * (iy.max() + 1)) * dy * 1e6
    D_um = float((48 - iz.min())) * dz * 1e6
    print(f"[Final VTK {last_vtk.name} | {label}] L={L_um:.2f} um, W={W_um:.2f} um, D={D_um:.2f} um")

# Centerline cooling rate at solidification tail along top metal surface (j=0)
k_surf = np.array([int(np.max(np.where(phi[i, 0, :] > 0.5)[0])) if np.any(phi[i, 0, :] > 0.5) else 0 for i in range(nx)])
T_surf = np.array([T[i, 0, k_surf[i]] for i in range(nx)])
ix_hot = int(np.argmax(T_surf))
col_T = T_surf[:ix_hot + 1]
idx_liq = np.where(col_T >= T_liq)[0]
if idx_liq.size > 0:
    i_tail = int(idx_liq[0])
    if 1 <= i_tail < ix_hot:
        dTdx = (col_T[i_tail + 1] - col_T[i_tail - 1]) / (2.0 * dx)
        cr = abs(V_scan * dTdx)
        print(f"[Centerline Cooling Rate @ T_liq tail] dT/dx={dTdx:.3e} K/m | |dT/dt|={cr:.3e} K/s (NIST ref: 1.08e6 +/- 0.588e6 K/s)")

print("[NIST Reference] W=123.5 +/- 6.5 um | D=36.0 +/- 1.9 um | L=359.0 +/- 20.0 um | CR=1.08e6 +/- 0.588e6 C/s")
if rows:
    t_steps = [float(r["t_step_s"]) for r in rows[1:]] if len(rows) > 1 else [float(rows[0]["t_step_s"])]
    print(f"[Timing] audit rows={len(rows)}, mean t_step(excl step1)={np.mean(t_steps)*1e3:.2f} ms, last step={rows[-1]['step']} @ t={rows[-1]['t_us']} us")
PY
