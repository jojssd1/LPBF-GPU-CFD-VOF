#!/usr/bin/env python3
"""Plot y=0 XZ diagnostic cross-section of Ti64 keyhole showing:
  (1) Temperature T + phi=0.5 interface + T_liq=1923K melt boundary + velocity vectors
  (2) Raw recoil pressure P_rec(T) vs cells KILLED by vol27<7 (Bug A)
  (3) Column-wise keyhole bottom delivered recoil pressure ratio (Bug A + Bug B + sm=1)
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
vel = d["fields"]["velocity_m_s"]
dx, dy, dz = d["spacing"]
nx, ny, nz = phi.shape
n_metal = 48

# Coordinates in um (z=0 at initial metal surface)
x_um = (np.arange(nx) + 0.5) * dx * 1e6
z_um = (np.arange(nz) + 0.5 - n_metal) * dz * 1e6
X, Z = np.meshgrid(x_um, z_um, indexing="ij")

# Compute raw recoil pressure and vol27 (current without j=0 mirror)
t_fl = np.clip((fl - 0.50) / 0.10, 0.0, 1.0)
gate = t_fl * t_fl * (3.0 - 2.0 * t_fl)
p_raw = recoil_pressure(T) * gate

p_pad = np.pad(phi, 1, mode="constant", constant_values=0.0)
vol27_cur = np.zeros_like(phi)
for di in (-1, 0, 1):
    for dj in (-1, 0, 1):
        for dk in (-1, 0, 1):
            vol27_cur += p_pad[1+di:1+di+nx, 1+dj:1+dj+ny, 1+dk:1+dk+nz]

# Compute delivered recoil force along z-faces
mesh = build_uniform(nx, ny, nz, dx, dy, dz)
os.environ["LPBF_SPATTER_GUARD"] = "1"
os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"
os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "1"
f_cur, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0)
os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "0"
f_sm0, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0)

z_mask = (mesh.right - mesh.left) == 1
il_z = mesh.left[z_mask]
iz_i = il_z // (ny * nz)
iz_j = (il_z % (ny * nz)) // nz
iz_k = il_z % nz
fz_cur = np.zeros((nx, ny, nz - 1))
fz_sm0 = np.zeros((nx, ny, nz - 1))
fz_cur[iz_i, iz_j, iz_k] = f_cur[z_mask]
fz_sm0[iz_i, iz_j, iz_k] = f_sm0[z_mask]

# Keyhole bottom wall profile along j=0
col_h = np.sum(phi[:, 0, :n_metal], axis=1) * dz * 1e6
depth_x = n_metal * dz * 1e6 - col_h
ix_deep = int(np.argmax(depth_x))
x0, x1 = max(0, (ix_deep - 30) * 3), min(nx * 3, (ix_deep + 25) * 3)

fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), gridspec_kw={"height_ratios": [1.15, 1.15, 0.9]})

# Panel 1: T + phi=0.5 + T_liq=1923K + velocity arrows
ax = axes[0]
T_xz = T[:, 0, :]
phi_xz = phi[:, 0, :]
pcm = ax.pcolormesh(X, Z, T_xz, cmap="inferno", vmin=300, vmax=4500, shading="auto")
fig.colorbar(pcm, ax=ax, label="T [K]")
ax.contour(X, Z, phi_xz, levels=[0.5], colors="cyan", linewidths=1.8)
ax.contour(X, Z, T_xz, levels=[1923.0], colors="lime", linewidths=1.4, linestyles="--")
# Quiver in metal only
st = 2
u_xz = vel[::st, 0, ::st, 0]
w_xz = vel[::st, 0, ::st, 2]
m_met = phi[::st, 0, ::st] > 0.5
ax.quiver(X[::st, ::st][m_met], Z[::st, ::st][m_met],
          u_xz[m_met], w_xz[m_met], color="white", scale=80, width=0.0025, alpha=0.85)
ax.set_xlim(x0, x1)
ax.set_ylim(-105, 30)
ax.set_ylabel("z [um]")
ax.set_title(f"Job 2159370 ({vtk_path.name}, y=0 XZ): T [K], phi=0.5 (cyan), T_liq=1923K (green), metal u (white)")

# Panel 2: Raw P_rec [kPa] in interface band + red 'x' where Bug A kills active keyhole bottom/wall cells
ax = axes[1]
p_xz_kpa = np.where(phi_xz > 0.01, p_raw[:, 0, :] / 1e3, np.nan)
pcm2 = ax.pcolormesh(X, Z, p_xz_kpa, cmap="viridis", vmin=0, vmax=600, shading="auto")
fig.colorbar(pcm2, ax=ax, label="Raw P_rec [kPa] (phi>0.01)")
ax.contour(X, Z, phi_xz, levels=[0.5], colors="white", linewidths=1.5)
# Mark keyhole bottom/wall cells killed by vol27<7 (p_raw > 50 kPa & phi > 0.01)
killed_wall = (phi_xz > 0.01) & (p_raw[:, 0, :] > 5e4) & (vol27_cur[:, 0, :] < 7.0)
ax.scatter(X[killed_wall], Z[killed_wall], marker="x", c="red", s=55, linewidths=1.8, label="Bug A: killed by vol27<7 (no j=0 mirror)")
ax.set_xlim(x0, x1)
ax.set_ylim(-105, 30)
ax.set_ylabel("z [um]")
ax.legend(loc="lower left", fontsize=9)
ax.set_title("Bug A Visualization: Hot Metal/Interface Cells (p_raw>50 kPa, phi>0.01) Zeroed by vol27<7 at j=0")

# Panel 3: Column-wise comparison of True P_rec(wall) vs Actually Delivered |int f_z dz| across keyhole floor
ax = axes[2]
xs_c, p_wall_c, p_cur_c, p_sm0_c, is_killed_c = [], [], [], [], []
for ic in range(max(1, ix_deep - 15), min(nx - 1, ix_deep + 18)):
    ks = np.where(phi[ic, 0, :] < 0.5)[0]
    if ks.size == 0:
        continue
    kb = int(ks[0])
    pw = max(p_raw[ic, 0, kb], p_raw[ic, 0, max(kb - 1, 0)]) / 1e3
    if pw < 30.0:
        continue
    k0, k1 = max(0, kb - 2), min(nz - 1, kb + 2)
    ic_cur = -float(np.sum(fz_cur[ic, 0, k0:k1]) * dz) / 1e3
    ic_sm0 = -float(np.sum(fz_sm0[ic, 0, k0:k1]) * dz) / 1e3
    xs_c.append(x_um[ic])
    p_wall_c.append(pw)
    p_cur_c.append(ic_cur)
    p_sm0_c.append(ic_sm0)
    is_killed_c.append(vol27_cur[ic, 0, kb] < 7.0 and p_raw[ic, 0, kb] > 5e4)

xs_c = np.array(xs_c)
p_wall_c = np.array(p_wall_c)
p_cur_c = np.array(p_cur_c)
p_sm0_c = np.array(p_sm0_c)
is_killed_c = np.array(is_killed_c)

ax.plot(xs_c, p_wall_c, "k-o", lw=2.0, ms=4, label="True wall P_rec(T_iface) [kPa]")
ax.plot(xs_c, p_sm0_c, "b--s", lw=1.6, ms=4, label="Delivered (sm=0, current phi-weighted p_f)")
ax.plot(xs_c, p_cur_c, "r-^", lw=1.8, ms=4, label="Delivered (current: sm=1 + phi-weighted p_f + Bug A)")
if np.any(is_killed_c):
    ax.scatter(xs_c[is_killed_c], p_cur_c[is_killed_c], facecolors="none", edgecolors="darkred", s=110, lw=2.0, zorder=5, label="Bottom cell killed by Bug A (vol27<7)")
ax.fill_between(xs_c, p_cur_c, p_wall_c, color="red", alpha=0.14, label="Lost downward recoil pressure (~45-58%)")
ax.set_xlim(x0, x1)
ax.set_xlabel("x [um] (scan direction -> +x)")
ax.set_ylabel("Downward Pressure [kPa]")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", fontsize=8.5, ncol=2)
ax.set_title("Bug A + Bug B Force Deficit Across Keyhole Floor (j=0): True P_rec vs Delivered |int f_z dz|")

plt.tight_layout()
out_path = run_dir / "ti64_2159370_recoil_loss_slice.png"
plt.savefig(out_path, dpi=150)
print(f"Saved {out_path}")
