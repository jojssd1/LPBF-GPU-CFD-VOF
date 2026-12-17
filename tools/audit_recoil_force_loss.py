#!/usr/bin/env python3
"""Measure two suspected recoil force losses on actual Ti64 keyhole VTKs:
1. LPBF_SPATTER_GUARD_MIN_VOL=7.0 clipping hot keyhole cells (especially at j=0 half-Y symmetry!)
2. Discrete CSF recoil force integral vs true interface P_rec(T_iface)
"""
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
vtks = sorted((run_dir / "vtk").glob("frame_*.vtk"))
print(f"Found {len(vtks)} VTKs in {run_dir.name}")

for vtk_path in [vtks[len(vtks)//3], vtks[2*len(vtks)//3], vtks[-1]]:
    d = read_lpbf_vtk(vtk_path)
    phi = d["fields"]["phi"]
    T = d["fields"]["temperature_K"]
    fl = d["fields"]["liquid_fraction"]
    dx, dy, dz = d["spacing"]
    nx, ny, nz = phi.shape
    n_metal = 48

    # Raw p_cell without spatter guard
    t_fl = np.clip((fl - 0.50) / 0.10, 0.0, 1.0)
    gate = t_fl * t_fl * (3.0 - 2.0 * t_fl)
    p_raw = recoil_pressure(T) * gate

    # Compute vol27 as currently implemented (NO mirror at j=0) vs WITH mirror at j=0
    p_pad_zero = np.pad(phi, 1, mode="constant", constant_values=0.0)
    vol27_cur = np.zeros_like(phi)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                vol27_cur += p_pad_zero[1+di:1+di+nx, 1+dj:1+dj+ny, 1+dk:1+dk+nz]

    # Mirror j=-1 -> j=0 (symmetric boundary for cell-centered half-Y)
    p_pad_sym = np.pad(phi, ((1, 1), (0, 1), (1, 1)), mode="constant", constant_values=0.0)
    # Prepend j=0 mirror slice at y-min
    p_pad_sym = np.concatenate([p_pad_sym[:, 0:1, :], p_pad_sym], axis=1)
    vol27_sym = np.zeros_like(phi)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                vol27_sym += p_pad_sym[1+di:1+di+nx, 1+dj:1+dj+ny, 1+dk:1+dk+nz]

    # Hot interface cells inside the melt/keyhole (k < n_metal + 2, 0.01 < phi < 0.99, p_raw > 50 kPa)
    hot_kh = (p_raw > 5e4) & (phi > 0.01) & (phi < 0.99)
    hot_j0 = hot_kh[:, 0, :]
    killed_cur = hot_kh & (vol27_cur < 7.0)
    killed_sym = hot_kh & (vol27_sym < 7.0)
    killed_j0_cur = hot_j0 & (vol27_cur[:, 0, :] < 7.0)
    killed_j0_sym = hot_j0 & (vol27_sym[:, 0, :] < 7.0)

    print(f"\n=== {vtk_path.name} ===")
    print(f"  Hot iface cells (p>50kPa): total={hot_kh.sum()}, at j=0: {hot_j0.sum()}")
    print(f"  Killed by vol27<7 (CURRENT, no j=0 mirror): total={killed_cur.sum()} ({100*killed_cur.sum()/max(hot_kh.sum(),1):.1f}%), at j=0: {killed_j0_cur.sum()}/{hot_j0.sum()} ({100*killed_j0_cur.sum()/max(hot_j0.sum(),1):.1f}%)")
    print(f"  Killed by vol27<7 (WITH j=0 mirror):        total={killed_sym.sum()} ({100*killed_sym.sum()/max(hot_kh.sum(),1):.1f}%), at j=0: {killed_j0_sym.sum()}/{hot_j0.sum()} ({100*killed_j0_sym.sum()/max(hot_j0.sum(),1):.1f}%)")
    if killed_j0_cur.sum() > 0:
        ii, kk = np.where(killed_j0_cur)
        print(f"  Examples of KILLED j=0 hot cells (top 5 by T):")
        order = np.argsort(-T[ii, 0, kk])[:5]
        for idx in order:
            i_, k_ = ii[idx], kk[idx]
            print(f"    (i={i_}, j=0, k={k_}): T={T[i_,0,k_]:.0f} K, phi={phi[i_,0,k_]:.3f}, p_raw={p_raw[i_,0,k_]/1e3:.1f} kPa, vol27_cur={vol27_cur[i_,0,k_]:.2f}, vol27_sym={vol27_sym[i_,0,k_]:.2f}")

    # 2. Measure actual delivered vertical recoil pressure integral vs true P_rec(T_iface)
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    os.environ["LPBF_SPATTER_GUARD"] = "1"
    os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"
    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "1"
    f_cur, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0)
    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "0"
    f_sm0, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0)
    os.environ["LPBF_SPATTER_GUARD"] = "0"
    f_nosg_sm0, _ = recoil_csf_lit_flat(mesh, T, phi, fl, 4405.0, 15.0)

    # Extract z-faces: faces where ir - il == 1 (k-direction)
    z_mask = (mesh.right - mesh.left) == 1
    il_z = mesh.left[z_mask]
    iz_i = il_z // (ny * nz)
    iz_j = (il_z % (ny * nz)) // nz
    iz_k = il_z % nz

    def col_fz_integral(f_flat):
        arr = np.zeros((nx, ny), dtype=float)
        np.add.at(arr, (iz_i, iz_j), f_flat[z_mask] * dz)
        return arr

    # Also compute total 3D force vector magnitude integrated across the whole keyhole (half-domain)
    def total_Fz(f_flat):
        return float(np.sum(f_flat[z_mask] * dx * dy * dz))

    # Compare ideal surface integral: sum over interface cells of -p_raw * |dphi/dz| * dx * dy * dz
    # Using exact 1-sided/central grad_z(phi) without density/p_f dilution:
    dphi_z = phi[:, :, 1:] - phi[:, :, :-1]
    # Ideal p on each z-face = max(p_raw[k], p_raw[k+1]) for interface faces
    p_face_max = np.maximum(p_raw[:, :, :-1], p_raw[:, :, 1:])
    # Ideal p on each z-face = hot interface cell pressure (where 0 < phi < 1)
    ideal_Fz_max = float(np.sum(p_face_max * dphi_z * dx * dy))

    # Column-by-column along j=0 where max_k(p_raw) > 100 kPa
    fz_cur_col = col_fz_integral(f_cur)
    fz_sm0_col = col_fz_integral(f_sm0)
    fz_nosg_col = col_fz_integral(f_nosg_sm0)
    p_col_max = p_raw[:, 0, :].max(axis=1)
    hot_cols = np.where(p_col_max > 1e5)[0]

    print(f"  Total downward Fz (half-domain, mN):")
    print(f"    Current (spatter=7, sm=1):   {total_Fz(f_cur)*1e3:8.3f} mN")
    print(f"    sm=0    (spatter=7, sm=0):   {total_Fz(f_sm0)*1e3:8.3f} mN")
    print(f"    NoSG+sm0(spatter=0, sm=0):   {total_Fz(f_nosg_sm0)*1e3:8.3f} mN")
    print(f"    Ideal max(p_L,p_R)*dphi_z:   {ideal_Fz_max*1e3:8.3f} mN")
    print(f"    --> Delivery ratio (Current / Ideal): {100*total_Fz(f_cur)/min(ideal_Fz_max,-1e-12):.1f}%")
    print(f"    --> Delivery ratio (NoSG+sm0 / Ideal): {100*total_Fz(f_nosg_sm0)/min(ideal_Fz_max,-1e-12):.1f}%")

    if hot_cols.size > 0:
        ratios_cur = -fz_cur_col[hot_cols, 0] / p_col_max[hot_cols]
        ratios_nosg = -fz_nosg_col[hot_cols, 0] / p_col_max[hot_cols]
        print(f"  Centerline (j=0) hot columns (n={hot_cols.size}, p_raw>100kPa):")
        print(f"    Delivered |int f_z dz| / p_raw_max: Current median={np.median(ratios_cur):.3f} (min={ratios_cur.min():.3f}, max={ratios_cur.max():.3f}) | NoSG+sm0 median={np.median(ratios_nosg):.3f}")
        # Print deepest 5 columns
        col_h = np.sum(phi[:, 0, :n_metal], axis=1) * dz * 1e6
        depth_x = n_metal * dz * 1e6 - col_h
        top_cols = hot_cols[np.argsort(-p_col_max[hot_cols])[:5]]
        for ic in top_cols:
            kc = int(np.argmax(p_raw[ic, 0, :]))
            T_below = T[ic, 0, max(kc-1,0)]
            p_below = p_raw[ic, 0, max(kc-1,0)]
            print(f"    col i={ic:3d} (D={depth_x[ic]:4.1f}um): k_hot={kc} phi={phi[ic,0,kc]:.2f} T={T[ic,0,kc]:.0f}K (T_below={T_below:.0f}K) | p_raw={p_raw[ic,0,kc]/1e3:6.1f}kPa (p_below={p_below/1e3:5.1f}kPa) | deliv_cur={-fz_cur_col[ic,0]/1e3:6.1f}kPa ({100*(-fz_cur_col[ic,0])/p_raw[ic,0,kc]:4.1f}%) | deliv_nosg={-fz_nosg_col[ic,0]/1e3:6.1f}kPa ({100*(-fz_nosg_col[ic,0])/p_raw[ic,0,kc]:4.1f}%)")
