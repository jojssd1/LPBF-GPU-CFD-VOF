#!/usr/bin/env python3
"""Inspect exact (i, k) slice at j=0 of phi, T, fl, p_raw, vol27, and f_z inside the keyhole."""
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from plot_meltpool_morphology import read_lpbf_vtk
from lpbf_ops.recoil import recoil_pressure, recoil_csf_lit_flat
from lpbf_ops.faces import build_uniform

os.environ["LPBF_EVAP_MODEL"] = "tc4_3comp"
os.environ["LPBF_RECOIL_NET"] = "1"

run_dir = ROOT / "runs/nist_amb2022_scan_300us_D15_p1a_constk"
vtk_path = sorted((run_dir / "vtk").glob("frame_*.vtk"))[-1]
d = read_lpbf_vtk(vtk_path)
phi = d["fields"]["phi"]
T = d["fields"]["temperature_K"]
fl = d["fields"]["liquid_fraction"]
dx, dy, dz = d["spacing"]
nx, ny, nz = phi.shape
n_metal = 48

# vol27 current (no j=0 mirror)
p_pad = np.pad(phi, 1, mode="constant", constant_values=0.0)
vol27 = np.zeros_like(phi)
for di in (-1, 0, 1):
    for dj in (-1, 0, 1):
        for dk in (-1, 0, 1):
            vol27 += p_pad[1+di:1+di+nx, 1+dj:1+dj+ny, 1+dk:1+dk+nz]

t_fl = np.clip((fl - 0.50) / 0.10, 0.0, 1.0)
gate = t_fl * t_fl * (3.0 - 2.0 * t_fl)
p_raw = recoil_pressure(T) * gate

# Find keyhole bottom along j=0
col_h = np.sum(phi[:, 0, :n_metal], axis=1) * dz * 1e6
depth_x = n_metal * dz * 1e6 - col_h
ix_deep = int(np.argmax(depth_x))
print(f"VTK: {vtk_path.name}, deepest col at j=0: i={ix_deep} (x={ix_deep*3} um, D={depth_x[ix_deep]:.1f} um)")

# Print vertical profile along j=0 at ix_deep - 4 .. ix_deep + 8 (front wall + bottom)
for ic in [ix_deep - 2, ix_deep, ix_deep + 2, ix_deep + 4, ix_deep + 6, ix_deep + 8]:
    print(f"\n--- Column i={ic} (x={ic*3} um, D={depth_x[ic]:.1f} um) at j=0 ---")
    print(f"  {'k':>3} {'z_um':>6} {'phi':>6} {'T[K]':>7} {'fl':>5} {'p_raw[kPa]':>10} {'vol27':>6} {'status':>10}")
    for k in range(18, 52):
        if phi[ic, 0, k] > 0.005 or T[ic, 0, k] > 3000.0:
            # skip deep solid bulk far below interface
            if k < 46 and phi[ic, 0, k] > 0.999 and phi[ic, 0, k+1] > 0.999 and phi[ic, 0, k+2] > 0.999:
                continue
            st = "KILLED<7" if (p_raw[ic, 0, k] > 1e3 and vol27[ic, 0, k] < 7.0) else ("ACTIVE" if p_raw[ic, 0, k] > 1e3 else "")
            print(f"  {k:3d} {(k-n_metal)*3:6.0f} {phi[ic,0,k]:6.3f} {T[ic,0,k]:7.0f} {fl[ic,0,k]:5.2f} {p_raw[ic,0,k]/1e3:10.1f} {vol27[ic,0,k]:6.2f} {st:>10}")

# Also check: at the REAL keyhole wall (bottom-most interface cell where phi transitions from >0.5 to <0.5),
# what is T, phi, p_raw, vol27, and delivered f_z?
mesh = build_uniform(nx, ny, nz, dx, dy, dz)
os.environ["LPBF_SPATTER_GUARD"] = "1"
os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"
os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "1"
os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "0"
f_old, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0, mirror_y=False)
os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "1"
f_new_sm1, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0, mirror_y=True)
os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "0"
f_new_sm0, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0, mirror_y=True)

z_mask = (mesh.right - mesh.left) == 1
il_z = mesh.left[z_mask]
iz_i = il_z // (ny * nz)
iz_j = (il_z % (ny * nz)) // nz
iz_k = il_z % nz
fz_old = np.zeros((nx, ny, nz - 1))
fz_new1 = np.zeros((nx, ny, nz - 1))
fz_new0 = np.zeros((nx, ny, nz - 1))
fz_old[iz_i, iz_j, iz_k] = f_old[z_mask]
fz_new1[iz_i, iz_j, iz_k] = f_new_sm1[z_mask]
fz_new0[iz_i, iz_j, iz_k] = f_new_sm0[z_mask]

print("\n=== BEFORE vs AFTER FIX A+B ON KEYHOLE BOTTOM WALL (frame_06354, j=0) ===")
print(f"{'i':>3} {'D_um':>5} {'k_bot':>5} {'phi[k]':>6} {'p_wall':>8} | {'OLD(sm1)':>9} {'%OLD':>6} | {'NEW(sm1)':>9} {'%NEW1':>6} | {'NEW(sm0)':>9} {'%NEW0':>6}")
for ic in range(ix_deep - 5, ix_deep + 12):
    ks = np.where(phi[ic, 0, :] < 0.5)[0]
    if ks.size == 0:
        continue
    kb = int(ks[0])
    k0, k1 = max(0, kb - 2), min(nz - 1, kb + 2)
    i_old = -float(np.sum(fz_old[ic, 0, k0:k1]) * dz)
    i_n1 = -float(np.sum(fz_new1[ic, 0, k0:k1]) * dz)
    i_n0 = -float(np.sum(fz_new0[ic, 0, k0:k1]) * dz)
    pw = max(p_raw[ic, 0, kb], p_raw[ic, 0, max(kb - 1, 0)])
    if pw < 5e4:
        continue
    print(f"{ic:3d} {depth_x[ic]:5.1f} {kb:5d} {phi[ic,0,kb]:6.3f} {pw/1e3:8.1f} | {i_old/1e3:9.1f} {100*i_old/pw:5.1f}% | {i_n1/1e3:9.1f} {100*i_n1/pw:5.1f}% | {i_n0/1e3:9.1f} {100*i_n0/pw:5.1f}%")
