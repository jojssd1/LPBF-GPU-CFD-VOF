#!/usr/bin/env python3
"""Inspect the top-10 largest velocity vectors drawn by _plot_xz in 2159489 & 2159370."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_meltpool_morphology import read_lpbf_vtk

for label, rel in [
    ("2159489 tc4_sm0 frame_03500", "runs/nist_amb2022_scan_300us_D15_p1a_tc4_sm0/vtk/frame_03500.vtk"),
    ("2159489 tc4_sm0 frame_05000", "runs/nist_amb2022_scan_300us_D15_p1a_tc4_sm0/vtk/frame_05000.vtk"),
    ("2159489 tc4_sm0 frame_06291", "runs/nist_amb2022_scan_300us_D15_p1a_tc4_sm0/vtk/frame_06291.vtk"),
    ("2159370 constk  frame_06354", "runs/nist_amb2022_scan_300us_D15_p1a_constk/vtk/frame_06354.vtk"),
]:
    d = read_lpbf_vtk(ROOT / rel)
    phi = d["fields"]["phi"][:, 0, :]
    T = d["fields"]["temperature_K"][:, 0, :]
    fl = d["fields"]["liquid_fraction"][:, 0, :]
    u = d["fields"]["velocity_m_s"][:, 0, :, :]
    ux, uz = u[:, :, 0], u[:, :, 2]
    umag = np.hypot(ux, uz)
    nx, nz = phi.shape
    n_metal = 48

    mask = (phi > 0.5) & (fl > 0.5)
    # Also check stride=4 subset actually plotted by quiver!
    sel = np.zeros_like(mask)
    sel[::4, ::4] = mask[::4, ::4]
    vals = umag[sel]
    ii, kk = np.where(sel)
    order = np.argsort(-vals)[:8]
    print(f"\n=== {label} (quiver sel count={sel.sum()}, median |u|={np.median(vals):.2f} m/s, max |u|={vals.max():.2f} m/s) ===")
    for idx in order:
        i, k = ii[idx], kk[idx]
        # Check minimum phi among 4-neighbors in XZ (is it an interface cell bordering gas?)
        nb_min = min(
            phi[max(i-1,0), k], phi[min(i+1,nx-1), k],
            phi[i, max(k-1,0)], phi[i, min(k+1,nz-1)],
        )
        print(f"  (i={i:3d}, k={k:2d}) x={i*3:3d}um z={(k-n_metal)*3:4d}um | phi={phi[i,k]:.3f} (min_nbr_phi={nb_min:.3f}) T={T[i,k]:.0f}K | ux={ux[i,k]:+6.2f}, uz={uz[i,k]:+6.2f}, |u|={umag[i,k]:5.2f} m/s")
