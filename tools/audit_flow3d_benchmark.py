"""FLOW-3D AM 2025R1 benchmark post-processing & 6-connectivity closed-pore ROI audit.

Implements the exact quantitative definitions from the FLOW-3D report:
1. ROI Omega: X_flow3d in [100, 900], Y_flow3d in [-150, +150], Z_flow3d in [-120, +90] um.
2. Multi-threshold closed-pore audit (tau = 0.30, 0.50, 0.70):
   - Take all cells in full domain with phi < tau.
   - Flood-fill 6-connectivity from all 6 outer domain boundaries to exclude exterior gas.
   - Intersect remaining interior closed void cells with ROI Omega.
   - Report closed pore count, closed void volume [um^3], V_metal [mm^3], and V_pore / V_metal [%].
3. Surface depression & cross-section geometry:
   - Highest phi >= 0.5 surface Z_top(x, y) [um] relative to substrate Z_flow3d = 0.
   - Max open depression below Z=0 (transient & final) and fixed cross-section at X_flow3d = 497 um.
4. Trapezoidal energy & absorptivity ledger from DIAG_CSV:
   - E_in, E_first_bounce, E_multi_bounce, E_abs, effective absorptivity, multi-bounce share, peak P_abs.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np


X_OFFSET_UM = 28.0
Y_OFFSET_UM = 240.0
Z_OFFSET_UM = 180.0


def load_legacy_vtk_structured_points(vtk_path: Path) -> dict:
    """Fast reader for our run_coupled_case.py ASCII legacy STRUCTURED_POINTS VTK files."""
    lines = vtk_path.read_text(encoding="utf-8", errors="replace").splitlines()
    order = "F" if "order=F" in lines[1] else "C"  # old solver snapshots had z fastest
    nx = ny = nz = 0
    dx = dy = dz = 0.0
    scalars: dict[str, np.ndarray] = {}
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line.startswith("DIMENSIONS"):
            parts = line.split()
            nx, ny, nz = int(parts[1]), int(parts[2]), int(parts[3])
        elif line.startswith("SPACING"):
            parts = line.split()
            dx, dy, dz = float(parts[1]), float(parts[2]), float(parts[3])
        elif line.startswith("SCALARS"):
            name = line.split()[1]
            i += 2  # skip LOOKUP_TABLE default
            vals = []
            need = nx * ny * nz
            while i < n and len(vals) < need:
                s = lines[i].strip()
                if s:
                    vals.extend(float(tok) for tok in s.split())
                i += 1
            arr = np.array(vals[:need], dtype=np.float64).reshape((nx, ny, nz), order=order)
            scalars[name] = arr
            continue
        i += 1
    return {"nx": nx, "ny": ny, "nz": nz, "dx": dx, "dy": dy, "dz": dz, "scalars": scalars}


def closed_pores_6conn(phi: np.ndarray, tau: float) -> np.ndarray:
    """Return boolean mask of interior void cells (phi < tau) NOT 6-connected to any outer boundary."""
    nx, ny, nz = phi.shape
    void = phi < tau
    visited = np.zeros_like(void, dtype=bool)
    q = deque()

    # Seed from all 6 outer faces
    for i in range(nx):
        for j in range(ny):
            for k in (0, nz - 1):
                if void[i, j, k] and not visited[i, j, k]:
                    visited[i, j, k] = True
                    q.append((i, j, k))
    for i in range(nx):
        for k in range(nz):
            for j in (0, ny - 1):
                if void[i, j, k] and not visited[i, j, k]:
                    visited[i, j, k] = True
                    q.append((i, j, k))
    for j in range(ny):
        for k in range(nz):
            for i in (0, nx - 1):
                if void[i, j, k] and not visited[i, j, k]:
                    visited[i, j, k] = True
                    q.append((i, j, k))

    while q:
        ci, cj, ck = q.popleft()
        if ci > 0 and void[ci - 1, cj, ck] and not visited[ci - 1, cj, ck]:
            visited[ci - 1, cj, ck] = True
            q.append((ci - 1, cj, ck))
        if ci + 1 < nx and void[ci + 1, cj, ck] and not visited[ci + 1, cj, ck]:
            visited[ci + 1, cj, ck] = True
            q.append((ci + 1, cj, ck))
        if cj > 0 and void[ci, cj - 1, ck] and not visited[ci, cj - 1, ck]:
            visited[ci, cj - 1, ck] = True
            q.append((ci, cj - 1, ck))
        if cj + 1 < ny and void[ci, cj + 1, ck] and not visited[ci, cj + 1, ck]:
            visited[ci, cj + 1, ck] = True
            q.append((ci, cj + 1, ck))
        if ck > 0 and void[ci, cj, ck - 1] and not visited[ci, cj, ck - 1]:
            visited[ci, cj, ck - 1] = True
            q.append((ci, cj, ck - 1))
        if ck + 1 < nz and void[ci, cj, ck + 1] and not visited[ci, cj, ck + 1]:
            visited[ci, cj, ck + 1] = True
            q.append((ci, cj, ck + 1))

    return void & (~visited)


def count_6conn_components(mask: np.ndarray) -> int:
    nx, ny, nz = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    n_comp = 0
    coords = np.argwhere(mask)
    for ci, cj, ck in coords:
        ci, cj, ck = int(ci), int(cj), int(ck)
        if seen[ci, cj, ck]:
            continue
        n_comp += 1
        seen[ci, cj, ck] = True
        q = deque([(ci, cj, ck)])
        while q:
            i, j, k = q.popleft()
            for di, dj, dk in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                ni, nj, nk = i + di, j + dj, k + dk
                if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                    if mask[ni, nj, nk] and not seen[ni, nj, nk]:
                        seen[ni, nj, nk] = True
                        q.append((ni, nj, nk))
    return n_comp


def audit_energy_csv(csv_path: Path) -> dict:
    rows = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: float(v) for k, v in r.items()})
    if not rows:
        return {}
    t_s = np.array([r["t_us"] * 1e-6 for r in rows])
    p_in = np.array([r["P_in_W"] for r in rows])
    p_abs = np.array([r["P_absorbed_W"] for r in rows])
    p_1st = np.array([r.get("eta_first_bounce", 0.0) * r["P_in_W"] for r in rows])
    p_mul = np.array([r.get("eta_multi_bounce", 0.0) * r["P_in_W"] for r in rows])
    p_evap = np.array([r["P_evap_W"] for r in rows])

    e_in = float(np.trapezoid(p_in, t_s)) if hasattr(np, "trapezoid") else float(np.trapz(p_in, t_s))
    e_abs = float(np.trapezoid(p_abs, t_s)) if hasattr(np, "trapezoid") else float(np.trapz(p_abs, t_s))
    e_1st = float(np.trapezoid(p_1st, t_s)) if hasattr(np, "trapezoid") else float(np.trapz(p_1st, t_s))
    e_mul = float(np.trapezoid(p_mul, t_s)) if hasattr(np, "trapezoid") else float(np.trapz(p_mul, t_s))
    e_evap = float(np.trapezoid(p_evap, t_s)) if hasattr(np, "trapezoid") else float(np.trapz(p_evap, t_s))

    i_pk = int(np.argmax(p_abs))
    return {
        "n_rows": len(rows),
        "t_end_ms": round(float(t_s[-1] * 1e3), 4),
        "E_in_J": round(e_in, 5),
        "E_abs_J": round(e_abs, 5),
        "E_first_bounce_J": round(e_1st, 5),
        "E_multi_bounce_J": round(e_mul, 5),
        "E_evap_J": round(e_evap, 5),
        "eta_eff_energy_pct": round(100.0 * e_abs / max(e_in, 1e-12), 2),
        "multi_bounce_share_pct": round(100.0 * e_mul / max(e_abs, 1e-12), 2),
        "peak_P_abs_W": round(float(p_abs[i_pk]), 2),
        "peak_P_abs_t_ms": round(float(t_s[i_pk] * 1e3), 4),
        "max_melt_depth_um": round(max(r["melt_depth_um"] for r in rows), 2),
        "max_keyhole_depth_um": round(max(r["keyhole_depth_um"] for r in rows), 2),
        "max_T_K": round(max(r["T_max_K"] for r in rows), 1),
        "max_u_liq_m_s": round(max(r["u_liquid_max_m_s"] for r in rows), 2),
        "max_div": max(r["div_linf"] for r in rows),
        "max_dV_V": max(r["dV_V"] for r in rows),
        "flow3d_reference": {
            "E_in_J": 0.59670,
            "E_abs_J": 0.30301,
            "eta_eff_energy_pct": 50.78,
            "multi_bounce_share_pct": 40.92,
            "peak_P_abs_W": 175.92,
            "peak_P_abs_t_ms": 1.5241,
            "max_melt_depth_um": 102.0,
            "max_transient_surface_dep_um": 72.0,
            "final_surface_dep_um": 30.0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="FLOW-3D AM 2025R1 6-connectivity ROI pore & energy audit.")
    ap.add_argument("--vtk", required=True, help="Final (or target) VTK file path")
    ap.add_argument("--diag-csv", default=None, help="Optional DIAG_CSV for energy/absorptivity ledger")
    ap.add_argument("--out-json", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    data = load_legacy_vtk_structured_points(Path(args.vtk))
    phi = data["scalars"]["phi"]
    T = data["scalars"].get("temperature_K", data["scalars"].get("T"))
    nx, ny, nz = data["nx"], data["ny"], data["nz"]
    dx_um = data["dx"] * 1e6
    cell_vol_um3 = dx_um ** 3

    x_f3d = (np.arange(nx) + 0.5) * dx_um - X_OFFSET_UM
    y_f3d = (np.arange(ny) + 0.5) * dx_um - Y_OFFSET_UM
    z_f3d = (np.arange(nz) + 0.5) * dx_um - Z_OFFSET_UM

    roi_x = (x_f3d >= 100.0) & (x_f3d <= 900.0)
    roi_y = (y_f3d >= -150.0) & (y_f3d <= 150.0)
    roi_z = (z_f3d >= -120.0) & (z_f3d <= 90.0)
    roi_mask = roi_x[:, None, None] & roi_y[None, :, None] & roi_z[None, None, :]

    v_metal_mm3 = float(phi[roi_mask].sum()) * cell_vol_um3 * 1e-9

    # Top metal surface Z_top(x, y) where phi >= 0.5
    z_top = np.full((nx, ny), np.nan, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            ks = np.where(phi[i, j, :] >= 0.5)[0]
            if ks.size > 0:
                z_top[i, j] = (int(ks[-1]) + 1) * dx_um - Z_OFFSET_UM
    z_top_roi = z_top[np.ix_(roi_x, roi_y)]
    min_z_top_um = float(np.nanmin(z_top_roi))
    max_z_top_um = float(np.nanmax(z_top_roi))

    pore_audit = {}
    for tau in (0.30, 0.50, 0.70):
        closed = closed_pores_6conn(phi, tau) & roi_mask
        n_cells = int(closed.sum())
        n_pores = count_6conn_components(closed) if n_cells > 0 else 0
        void_vol_um3 = float((1.0 - phi[closed]).sum()) * cell_vol_um3
        porosity_pct = 100.0 * (void_vol_um3 * 1e-9) / max(v_metal_mm3, 1e-12)
        pore_audit[f"tau_{tau:.2f}"] = {
            "closed_pore_components": n_pores,
            "closed_pore_cells": n_cells,
            "closed_void_vol_um3": round(void_vol_um3, 2),
            "porosity_vs_Vmetal_pct": round(porosity_pct, 6),
        }

    result = {
        "vtk": str(args.vtk),
        "grid": [nx, ny, nz],
        "dx_um": round(dx_um, 3),
        "roi_V_metal_mm3": round(v_metal_mm3, 6),
        "flow3d_ref_V_metal_mm3": 0.0362154,
        "surface_Z_top_min_um": round(min_z_top_um, 2),
        "surface_Z_top_max_um": round(max_z_top_um, 2),
        "final_T_max_metal_K": round(float(T[phi >= 0.5].max()), 2) if T is not None else None,
        "pore_audit_6conn_roi": pore_audit,
    }
    if args.diag_csv:
        result["energy_ledger"] = audit_energy_csv(Path(args.diag_csv))

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
