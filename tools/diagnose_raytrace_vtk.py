#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline ray-tracing diagnostic & sensitivity audit on existing LPBF VTK frames.

Matches the exact solver ray-tracing kernel (src/lpbf_ops/raytrace_laser.py &
warp_kernels.py) while recording:
  1. Per-bounce absorption & post-bounce escape ledger (b = 1, 2, 3, 4, 5+).
  2. Spatial partition ledger: outside flat surface (z >= z0 - 6 um) vs inside
     keyhole cavity (z < z0 - 6 um), plus front-wall / bottom / rear-wall deposition.
  3. Numerical health audit:
       - Suspect A: reflection push-off offset sensitivity (0.85/0.35 vs 0.35/0.15)
       - Suspect B: cos_theta <= 0 normal degeneration & n_cell fallback rates
       - Suspect C: 3-way plume power split (Fresnel surface vs incident/cavity plume
         vs escaping-ray plume)
       - Normal smoothing sensitivity: smooth_passes = 0 (solver) vs 1 vs 2
  4. Saves 2D deposition slices (first-bounce vs multi-bounce) and centerplane
     ray trajectories into a compact .npz for publication-grade plotting.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.optical import fresnel_absorptivity  # noqa: E402
from lpbf_ops.raytrace_laser import (  # noqa: E402
    RayTraceLaserParameters,
    build_gaussian_rays,
    compute_outward_normals,
    _trilinear_outward_normal,
)


def read_lpbf_vtk(vtk_path: Path) -> dict:
    lines = vtk_path.read_text(encoding="utf-8", errors="replace").splitlines()
    order = "F" if "order=F" in lines[1] else "C"  # old solver snapshots had z fastest
    nx = ny = nz = 0
    origin = np.zeros(3)
    spacing = np.ones(3)
    n_pts = 0
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        if not toks:
            i += 1
            continue
        key = toks[0].upper()
        if key == "DIMENSIONS":
            nx, ny, nz = int(toks[1]), int(toks[2]), int(toks[3])
        elif key == "ORIGIN":
            origin = np.array([float(toks[1]), float(toks[2]), float(toks[3])])
        elif key == "SPACING":
            spacing = np.array([float(toks[1]), float(toks[2]), float(toks[3])])
        elif key == "POINT_DATA":
            n_pts = int(toks[1])
            i += 1
            break
        i += 1
    shape = (nx, ny, nz)
    fields: dict[str, np.ndarray] = {}
    while i < len(lines):
        toks = lines[i].split()
        if not toks:
            i += 1
            continue
        key = toks[0].upper()
        if key == "SCALARS":
            name = toks[1]
            i += 1
            if i < len(lines) and lines[i].strip().upper().startswith("LOOKUP_TABLE"):
                i += 1
            if name in ("phi", "temperature_K", "liquid_fraction"):
                vals = np.fromstring(" ".join(lines[i : i + n_pts]), sep=" ", count=n_pts)
                fields[name] = vals.reshape(shape, order=order)
            i += n_pts
        elif key == "VECTORS":
            i += 1 + n_pts
        else:
            i += 1
    return {"nx": nx, "ny": ny, "nz": nz, "origin": origin, "spacing": spacing, "fields": fields}


def lookup_pvd_time_s(vtk_dir: Path, vtk_name: str) -> float | None:
    pvd = vtk_dir / "case.pvd"
    if not pvd.exists():
        return None
    tree = ET.parse(pvd)
    for ds in tree.iter("DataSet"):
        if ds.attrib.get("file", "") == vtk_name:
            return float(ds.attrib["timestep"])
    return None


def lookup_diag_row(diag_csv: Path, step_num: int) -> dict | None:
    if not diag_csv.exists():
        return None
    best = None
    best_diff = 10**9
    with diag_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = abs(int(r["step"]) - step_num)
            if d < best_diff:
                best_diff = d
                best = r
    return best


def run_diagnostic_trace(
    phi: np.ndarray,
    temp_arr: np.ndarray,
    fl_arr: np.ndarray,
    dx: float, dy: float, dz: float,
    bx: float, by: float,
    params: RayTraceLaserParameters,
    *,
    smooth_passes: int = 0,
    offset_n: float = 0.85,
    offset_d: float = 0.35,
    use_temp_opt: bool = False,
    t_solid: float = 3200.0,
    t_hot: float = 4200.0,
    n_solid: float = 3.5,
    n_hot: float = 3.5,
    k_solid_opt: float = 5.2,
    k_hot_opt: float = 3.0,
    plume_atten: float = 0.0,
    plume_t_min: float = 3000.0,
    z0_m: float = 192e-6,
    record_trajectories: bool = False,
    sub_per_cell: int = 2,
) -> tuple[dict, np.ndarray, np.ndarray, list]:
    nx, ny, nz = phi.shape
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    h_min = min(dx, dy, dz)
    step_ds = 0.45 * h_min
    max_steps = int(2.5 * (nx + ny + nz) / 0.45) + 16
    iso = float(params.iso_phi)

    normals = compute_outward_normals(
        phi, dx, dy, dz, smooth_passes=smooth_passes, y_symmetry=bool(params.y_symmetry)
    )
    z_start = lz - 1e-9 * dz
    origins, dirs, powers, incident_power = build_gaussian_rays(
        params, bx, by, z_start, lx, ly, dx=dx, dy=dy, sub_per_cell=sub_per_cell
    )

    power_first_3d = np.zeros_like(phi, dtype=float)
    power_multi_3d = np.zeros_like(phi, dtype=float)

    # Ledgers
    max_b = int(params.max_bounces)
    abs_by_bounce = np.zeros(max_b + 1, dtype=float)       # 1..max_b (index b = b-th hit, 0 unused)
    esc_after_bounce = np.zeros(max_b + 1, dtype=float)    # 0..max_b (escaped after b hits)
    hits_by_bounce = np.zeros(max_b + 1, dtype=int)
    residual_dump_W = 0.0

    # Plume 3-way split
    fresnel_abs_W = 0.0
    plume_hit_abs_W = 0.0
    plume_hit_first_W = 0.0
    plume_hit_multi_W = 0.0
    plume_escape_W = 0.0
    escaped_total_W = 0.0

    # Spatial partition by FIRST hit depth: cavity (z < z0 - 6 um) vs outside (z >= z0 - 6 um)
    cav_thresh_z = z0_m - 6.0e-6
    in_inc_W = 0.0
    in_abs_W = 0.0
    in_b1_W = 0.0
    in_bm_W = 0.0
    in_wb = 0.0
    out_inc_W = 0.0
    out_abs_W = 0.0
    out_b1_W = 0.0
    out_bm_W = 0.0
    out_wb = 0.0
    miss_inc_W = 0.0

    # Numerical health audit
    total_hits = 0
    fallback_ncell_hits = 0
    degen_cos_hits = 0
    degen_cos_power_W = 0.0
    grazing_hits = 0          # theta > 75 deg
    grazing_power_W = 0.0
    rehit_close_hits = 0      # bounce >= 2 and hit distance < 1.5 * h_min
    theta_w_sum = 0.0
    theta_p_sum = 0.0
    weighted_bounces = 0.0
    max_b_obs = 0

    # Centerplane trajectories (y near 0, i.e., origin y < 0.75 * dy)
    trajectories = []
    if record_trajectories:
        # Select centerplane rays (first row of y quadrature)
        y_min_orig = float(np.min(origins[:, 1])) if len(origins) > 0 else 0.0
        cp_indices = np.where(np.abs(origins[:, 1] - y_min_orig) < 1e-9)[0]
        # Subsample ~25 rays evenly across x where power > 2% of centerplane peak
        if len(cp_indices) > 0:
            cp_p = powers[cp_indices]
            sig = cp_indices[cp_p >= 0.02 * float(cp_p.max())]
            if len(sig) > 25:
                sel = sig[np.linspace(0, len(sig) - 1, 25).round().astype(int)]
            else:
                sel = sig
            traj_set = set(int(k) for k in sel)
        else:
            traj_set = set()
    else:
        traj_set = set()

    for ridx in range(len(powers)):
        pos = origins[ridx].copy()
        d = dirs[ridx].copy()
        p_init = float(powers[ridx])
        p_rem = p_init
        p_cut = p_init * float(params.min_power_fraction)

        bounce = 0
        p_plume_carry = 0.0
        prev_phi = 0.0
        last_hit_ijk = None
        last_hit_pos = None
        first_hit_in_cav = None
        ray_abs_b1 = 0.0
        ray_abs_bm = 0.0
        escaped_flag = False

        rec_this = ridx in traj_set
        pts_traj = []
        if rec_this:
            pts_traj.append((float(pos[0]), float(pos[2]), 1.0, 0))

        while bounce < max_b and p_rem > p_cut:
            hit = False
            hit_ijk = (0, 0, 0)
            hit_pos = pos
            for _ in range(max_steps):
                if params.y_symmetry and pos[1] < 0.0:
                    pos[1] = -pos[1]
                    d[1] = -d[1]
                if (pos[0] <= 0.0 or pos[0] >= lx or
                        (not params.y_symmetry and pos[1] <= 0.0) or pos[1] >= ly or
                        pos[2] <= 0.0 or pos[2] >= lz):
                    break
                ix = min(max(int(pos[0] / dx), 0), nx - 1)
                iy = min(max(int(pos[1] / dy), 0), ny - 1)
                iz = min(max(int(pos[2] / dz), 0), nz - 1)
                cell_phi = float(phi[ix, iy, iz])
                if cell_phi >= iso:
                    denom = max(cell_phi - prev_phi, 1e-12)
                    frac = min(max((iso - prev_phi) / denom, 0.0), 1.0)
                    hit_pos = pos - (1.0 - frac) * step_ds * d
                    hit_ijk = (ix, iy, iz)
                    hit = True
                    break
                if plume_atten > 0.0 and p_rem > p_cut:
                    t_gas = float(temp_arr[ix, iy, iz])
                    if t_gas > plume_t_min:
                        dp_plume = p_rem * (1.0 - math.exp(-plume_atten * step_ds))
                        p_plume_carry += dp_plume
                        p_rem -= dp_plume
                prev_phi = cell_phi
                pos = pos + step_ds * d

            if not hit:
                escaped_flag = True
                plume_escape_W += p_plume_carry
                esc_p = p_rem + p_plume_carry
                escaped_total_W += esc_p
                esc_after_bounce[min(bounce, max_b)] += esc_p
                p_plume_carry = 0.0
                if rec_this:
                    pts_traj.append((float(pos[0]), float(pos[2]), float(esc_p / max(p_init, 1e-30)), -1))
                break

            if bounce == 0:
                first_hit_in_cav = (hit_pos[2] < cav_thresh_z)
            elif last_hit_pos is not None:
                dist_h = float(np.linalg.norm(hit_pos - last_hit_pos))
                if dist_h < 1.5 * h_min:
                    rehit_close_hits += 1

            last_hit_ijk = hit_ijk
            last_hit_pos = hit_pos.copy()

            if p_plume_carry > 0.0:
                plume_hit_abs_W += p_plume_carry
                if bounce == 0:
                    power_first_3d[hit_ijk] += p_plume_carry
                    plume_hit_first_W += p_plume_carry
                    ray_abs_b1 += p_plume_carry
                else:
                    power_multi_3d[hit_ijk] += p_plume_carry
                    plume_hit_multi_W += p_plume_carry
                    ray_abs_bm += p_plume_carry
                abs_by_bounce[bounce + 1] += p_plume_carry
                p_plume_carry = 0.0

            n_out = _trilinear_outward_normal(
                normals, hit_pos, dx, dy, dz, hit_ijk, y_symmetry=bool(params.y_symmetry)
            )
            cos_theta = float(-np.dot(d, n_out))
            if cos_theta <= 0.0:
                n_cell = normals[hit_ijk]
                c_cell = float(-np.dot(d, n_cell))
                if c_cell > 0.0:
                    n_out = n_cell
                    cos_theta = c_cell
                    fallback_ncell_hits += 1
                else:
                    cos_theta = 1e-4
                    degen_cos_hits += 1
                    degen_cos_power_W += p_rem

            theta = math.acos(min(max(cos_theta, 0.0), 1.0))
            theta_deg = math.degrees(theta)
            theta_w_sum += theta_deg * p_rem
            theta_p_sum += p_rem
            if theta_deg > 75.0:
                grazing_hits += 1
                grazing_power_W += p_rem

            if use_temp_opt:
                t_cell = float(temp_arr[hit_ijk])
                s_t = min(max((t_cell - t_solid) / max(t_hot - t_solid, 1.0), 0.0), 1.0)
                n_eff = n_solid + s_t * (n_hot - n_solid)
                k_eff = k_solid_opt + s_t * (k_hot_opt - k_solid_opt)
            else:
                n_eff = params.n_refract
                if params.k_extinct_solid is not None:
                    fl_h = float(np.clip(fl_arr[hit_ijk], 0.0, 1.0))
                    k_eff = params.k_extinct_solid + fl_h * (params.k_extinct - params.k_extinct_solid)
                else:
                    k_eff = params.k_extinct

            alpha_abs = float(fresnel_absorptivity(theta, n=n_eff, k=k_eff))
            p_abs = p_rem * alpha_abs
            fresnel_abs_W += p_abs
            abs_by_bounce[bounce + 1] += p_abs
            hits_by_bounce[bounce + 1] += 1
            total_hits += 1

            if bounce == 0:
                power_first_3d[hit_ijk] += p_abs
                ray_abs_b1 += p_abs
            else:
                power_multi_3d[hit_ijk] += p_abs
                ray_abs_bm += p_abs

            p_rem -= p_abs
            bounce += 1
            weighted_bounces += p_init
            if bounce > max_b_obs:
                max_b_obs = bounce

            if rec_this:
                pts_traj.append((float(hit_pos[0]), float(hit_pos[2]), float(p_rem / max(p_init, 1e-30)), bounce))

            d = d + 2.0 * cos_theta * n_out
            d_nrm = float(np.linalg.norm(d))
            if d_nrm > 1e-30:
                d /= d_nrm
            pos = hit_pos + offset_n * h_min * n_out + offset_d * h_min * d
            if params.y_symmetry and pos[1] < 0.0:
                pos[1] = -pos[1]
                d[1] = -d[1]
            prev_phi = 0.0

        if (not escaped_flag) and p_rem > 0.0:
            if last_hit_ijk is not None:
                power_multi_3d[last_hit_ijk] += p_rem
            residual_dump_W += p_rem
            ray_abs_bm += p_rem
            abs_by_bounce[min(bounce, max_b)] += p_rem
            p_rem = 0.0

        if first_hit_in_cav is None:
            miss_inc_W += p_init
        elif first_hit_in_cav:
            in_inc_W += p_init
            in_abs_W += ray_abs_b1 + ray_abs_bm
            in_b1_W += ray_abs_b1
            in_bm_W += ray_abs_bm
            in_wb += p_init * bounce
        else:
            out_inc_W += p_init
            out_abs_W += ray_abs_b1 + ray_abs_bm
            out_b1_W += ray_abs_b1
            out_bm_W += ray_abs_bm
            out_wb += p_init * bounce

        if rec_this:
            trajectories.append({
                "p_init": p_init,
                "bounces": bounce,
                "in_cav": bool(first_hit_in_cav),
                "pts": pts_traj,
            })

    total_abs_W = float(power_first_3d.sum() + power_multi_3d.sum())
    inc = max(incident_power, 1e-30)

    # Cavity wall zone decomposition (based on deepest keyhole column at y=0)
    col_h = np.sum(phi[:, 0, :], axis=1) * dz
    i_deep = int(np.argmin(col_h))
    z_deep = float(col_h[i_deep])
    x_deep = (i_deep + 0.5) * dx
    X3 = (np.arange(nx)[:, None, None] + 0.5) * dx
    Z3 = (np.arange(nz)[None, None, :] + 0.5) * dz
    p_tot_3d = power_first_3d + power_multi_3d
    m_outside = Z3 >= cav_thresh_z
    m_bottom = (~m_outside) & (Z3 <= z_deep + 15.0e-6)
    m_front = (~m_outside) & (~m_bottom) & (X3 > x_deep)
    m_rear = (~m_outside) & (~m_bottom) & (X3 <= x_deep)

    stats = {
        "n_rays": int(len(powers)),
        "incident_W": float(incident_power),
        "absorbed_W": total_abs_W,
        "escaped_W": float(escaped_total_W),
        "eta_eff": float(total_abs_W / inc),
        "eta_first": float(power_first_3d.sum() / inc),
        "eta_multi": float(power_multi_3d.sum() / inc),
        "mean_bounces": float(weighted_bounces / inc),
        "max_bounces_obs": int(max_b_obs),
        "residual_dump_frac": float(residual_dump_W / inc),
        "abs_by_bounce_pct": [float(100.0 * abs_by_bounce[b] / inc) for b in range(1, min(max_b + 1, 9))],
        "abs_b5plus_pct": float(100.0 * abs_by_bounce[5:].sum() / inc),
        "esc_after_bounce_pct": [float(100.0 * esc_after_bounce[b] / inc) for b in range(0, min(max_b + 1, 6))],
        "esc_after_b5plus_pct": float(100.0 * esc_after_bounce[5:].sum() / inc),
        "plume_split": {
            "fresnel_surface_pct": float(100.0 * fresnel_abs_W / inc),
            "plume_hit_total_pct": float(100.0 * plume_hit_abs_W / inc),
            "plume_hit_first_pct": float(100.0 * plume_hit_first_W / inc),
            "plume_hit_multi_pct": float(100.0 * plume_hit_multi_W / inc),
            "plume_on_escape_pct": float(100.0 * plume_escape_W / inc),
            "eta_if_escape_plume_counted": float((total_abs_W + plume_escape_W) / inc),
        },
        "spatial_partition": {
            "z0_um": float(z0_m * 1e6),
            "kh_depth_um": float((z0_m - z_deep) * 1e6),
            "x_deep_um": float(x_deep * 1e6),
            "cav_inc_pct": float(100.0 * in_inc_W / inc),
            "cav_eta": float(in_abs_W / max(in_inc_W, 1e-30)),
            "cav_eta_b1": float(in_b1_W / max(in_inc_W, 1e-30)),
            "cav_eta_multi": float(in_bm_W / max(in_inc_W, 1e-30)),
            "cav_mean_bounces": float(in_wb / max(in_inc_W, 1e-30)),
            "out_inc_pct": float(100.0 * out_inc_W / inc),
            "out_eta": float(out_abs_W / max(out_inc_W, 1e-30)),
            "out_mean_bounces": float(out_wb / max(out_inc_W, 1e-30)),
            "miss_inc_pct": float(100.0 * miss_inc_W / inc),
            "dep_zone_pct_of_abs": {
                "outside": float(100.0 * (p_tot_3d * m_outside).sum() / max(total_abs_W, 1e-30)),
                "front_wall": float(100.0 * (p_tot_3d * m_front).sum() / max(total_abs_W, 1e-30)),
                "bottom_15um": float(100.0 * (p_tot_3d * m_bottom).sum() / max(total_abs_W, 1e-30)),
                "rear_wall": float(100.0 * (p_tot_3d * m_rear).sum() / max(total_abs_W, 1e-30)),
            },
        },
        "health": {
            "total_hits": int(total_hits),
            "fallback_ncell_hits": int(fallback_ncell_hits),
            "fallback_ncell_pct": float(100.0 * fallback_ncell_hits / max(total_hits, 1)),
            "degen_cos_hits": int(degen_cos_hits),
            "degen_cos_hit_pct": float(100.0 * degen_cos_hits / max(total_hits, 1)),
            "degen_cos_power_pct": float(100.0 * degen_cos_power_W / inc),
            "grazing_75deg_hit_pct": float(100.0 * grazing_hits / max(total_hits, 1)),
            "grazing_75deg_power_pct": float(100.0 * grazing_power_W / inc),
            "rehit_close_hits": int(rehit_close_hits),
            "rehit_close_pct": float(100.0 * rehit_close_hits / max(total_hits, 1)),
            "power_weighted_theta_deg": float(theta_w_sum / max(theta_p_sum, 1e-30)),
        },
    }
    return stats, power_first_3d, power_multi_3d, trajectories


CASES = [
    {
        "name": "v6_D122_k515",
        "run_dir": "runs/nist_amb2022_scan_300us_v6_D122_k515",
        "diag_csv": "v6_D122_k515_diag.csv",
        "r0_um": 61.25,
        "k_const": 5.15,
        "use_temp_opt": False,
        "plume_atten": 0.0,
    },
    {
        "name": "v6_D122_t3200_plume",
        "run_dir": "runs/nist_amb2022_scan_300us_v6_D122_t3200_plume",
        "diag_csv": "v6_D122_t3200_plume_diag.csv",
        "r0_um": 61.25,
        "k_const": 5.15,
        "use_temp_opt": True,
        "t_solid": 3200.0, "t_hot": 4200.0, "k_solid_opt": 5.2, "k_hot_opt": 3.0,
        "plume_atten": 2500.0, "plume_t_min": 3000.0,
    },
    {
        "name": "D70_k515_p1b_muT",
        "run_dir": "runs/nist_amb2022_scan_300us_D15_p1b_muT_D70_k515",
        "diag_csv": "nist_amb2022_scan_300us_D15_p1b_muT_D70_k515_diag.csv",
        "r0_um": 35.0,
        "k_const": 5.15,
        "use_temp_opt": False,
        "plume_atten": 0.0,
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/raytrace_diag")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tilt_rad = math.radians(7.0)
    beam_dir = (math.sin(tilt_rad), 0.0, -math.cos(tilt_rad))

    summary = {}
    for cfg in CASES:
        run_dir = ROOT / cfg["run_dir"]
        vtk_dir = run_dir / "vtk"
        vtks = sorted(vtk_dir.glob("frame_*.vtk"))
        vtk_path = vtks[-1]
        m = re.search(r"frame_(\d+)\.vtk", vtk_path.name)
        step_num = int(m.group(1)) if m else 0
        t_s = lookup_pvd_time_s(vtk_dir, vtk_path.name)
        row = lookup_diag_row(run_dir / cfg["diag_csv"], step_num)
        if t_s is None and row is not None:
            t_s = float(row["t_us"]) * 1e-6
        power_w = float(row["P_in_W"]) * 0.5 if row is not None else 98.1  # half-y solver logs full or half? check!
        # Wait: run_coupled_case sets power_w = full_power (196.2 W) and build_gaussian_rays integrates y in [0, ly] -> half power!
        power_w_full = 196.2
        if row is not None and float(row["P_in_W"]) > 0:
            # P_in_W in diag CSV is incident_power over the half-y domain (~98 W)
            power_w_full = 2.0 * float(row["P_in_W"]) if float(row["P_in_W"]) < 130.0 else float(row["P_in_W"])

        bx = 60.0e-6 + 0.7 * float(t_s)
        by = 0.0

        print(f"\n================ {cfg['name']} ({vtk_path.name}, t={t_s*1e6:.2f} us, bx={bx*1e6:.1f} um) ================", flush=True)
        data = read_lpbf_vtk(vtk_path)
        dx, dy, dz = [float(v) for v in data["spacing"]]
        phi = data["fields"]["phi"]
        temp = data["fields"]["temperature_K"]
        fl = data["fields"]["liquid_fraction"]
        col_h = np.sum(phi, axis=2) * dz
        z0_m = float(np.median(np.concatenate([col_h[0, :], col_h[-1, :], col_h[:, -1]])))

        params = RayTraceLaserParameters(
            power_w=power_w_full,
            r0_m=cfg["r0_um"] * 1e-6,
            ry_m=cfg["r0_um"] * 1e-6,
            wavelength_nm=1070.0,
            max_bounces=16,
            rays_per_axis=32,
            beam_dir=beam_dir,
            beer_lambert_ell_m=0.0,
            y_symmetry=True,
            n_refract=3.5,
            k_extinct=cfg["k_const"],
            k_extinct_solid=cfg["k_const"],
        )

        # 1. Exact solver baseline (smooth=0, offset=0.85/0.35)
        st0, pf0, pm0, trajs = run_diagnostic_trace(
            phi, temp, fl, dx, dy, dz, bx, by, params,
            smooth_passes=0, offset_n=0.85, offset_d=0.35,
            use_temp_opt=cfg["use_temp_opt"],
            t_solid=cfg.get("t_solid", 3200.0), t_hot=cfg.get("t_hot", 4200.0),
            k_solid_opt=cfg.get("k_solid_opt", 5.2), k_hot_opt=cfg.get("k_hot_opt", 3.0),
            plume_atten=cfg["plume_atten"], plume_t_min=cfg.get("plume_t_min", 3000.0),
            z0_m=z0_m, record_trajectories=True,
        )

        # 2. Sensitivity mini-matrix on exact same VTK geometry
        sens = {}
        for s_label, sm, on, od in [
            ("smooth1", 1, 0.85, 0.35),
            ("smooth2", 2, 0.85, 0.35),
            ("offset_small_035_015", 0, 0.35, 0.15),
            ("smooth1_offset_small", 1, 0.35, 0.15),
        ]:
            st_s, _, _, _ = run_diagnostic_trace(
                phi, temp, fl, dx, dy, dz, bx, by, params,
                smooth_passes=sm, offset_n=on, offset_d=od,
                use_temp_opt=cfg["use_temp_opt"],
                t_solid=cfg.get("t_solid", 3200.0), t_hot=cfg.get("t_hot", 4200.0),
                k_solid_opt=cfg.get("k_solid_opt", 5.2), k_hot_opt=cfg.get("k_hot_opt", 3.0),
                plume_atten=cfg["plume_atten"], plume_t_min=cfg.get("plume_t_min", 3000.0),
                z0_m=z0_m, record_trajectories=False,
            )
            sens[s_label] = {
                "eta_eff": st_s["eta_eff"],
                "eta_first": st_s["eta_first"],
                "eta_multi": st_s["eta_multi"],
                "mean_bounces": st_s["mean_bounces"],
                "degen_cos_hit_pct": st_s["health"]["degen_cos_hit_pct"],
                "fallback_ncell_pct": st_s["health"]["fallback_ncell_pct"],
                "rehit_close_pct": st_s["health"]["rehit_close_pct"],
            }

        logged_eta = float(row["eta_eff"]) if row is not None else float("nan")
        print(f"  Logged eta={logged_eta:.4f} | Offline eta={st0['eta_eff']:.4f} (b1={st0['eta_first']:.4f}, multi={st0['eta_multi']:.4f}) | mean_b={st0['mean_bounces']:.2f}")
        print(f"  Bounce abs (% P_in): b1..b5+ = {[round(x,2) for x in st0['abs_by_bounce_pct'][:4]]} + b5+={st0['abs_b5plus_pct']:.2f}%")
        print(f"  Escape after b (% P_in): b0..b4 = {[round(x,2) for x in st0['esc_after_bounce_pct'][:5]]} + b5+={st0['esc_after_b5plus_pct']:.2f}%")
        sp = st0["spatial_partition"]
        print(f"  Cavity ({sp['cav_inc_pct']:.1f}% P_in): eta={sp['cav_eta']:.3f} (b1={sp['cav_eta_b1']:.3f}, multi={sp['cav_eta_multi']:.3f}, mb={sp['cav_mean_bounces']:.2f})")
        print(f"  Outside({sp['out_inc_pct']:.1f}% P_in): eta={sp['out_eta']:.3f} (mb={sp['out_mean_bounces']:.2f})")
        print(f"  Dep zones (% of abs): { {k: round(v, 1) for k, v in sp['dep_zone_pct_of_abs'].items()} }")
        h = st0["health"]
        print(f"  Health: hits={h['total_hits']}, n_cell_fb={h['fallback_ncell_pct']:.2f}%, degen_cos={h['degen_cos_hit_pct']:.2f}% ({h['degen_cos_power_pct']:.2f}% P_in), grazing>75={h['grazing_75deg_hit_pct']:.1f}%, rehit<1.5h={h['rehit_close_pct']:.2f}%, avg_theta={h['power_weighted_theta_deg']:.1f}deg")
        ps = st0["plume_split"]
        if cfg["plume_atten"] > 0:
            print(f"  Plume split (% P_in): fresnel={ps['fresnel_surface_pct']:.2f}%, plume_hit={ps['plume_hit_total_pct']:.2f}% (b1={ps['plume_hit_first_pct']:.2f}%, bm={ps['plume_hit_multi_pct']:.2f}%), plume_on_escape={ps['plume_on_escape_pct']:.2f}% -> eta_apparent={ps['eta_if_escape_plume_counted']:.4f}")
        print("  Sensitivity:")
        for k, v in sens.items():
            print(f"    {k:22s}: eta={v['eta_eff']:.4f} (b1={v['eta_first']:.4f}, bm={v['eta_multi']:.4f}) mb={v['mean_bounces']:.2f} degen={v['degen_cos_hit_pct']:.2f}% fb={v['fallback_ncell_pct']:.2f}% rehit={v['rehit_close_pct']:.2f}%")

        # Save 2D slices + trajectories for local plotting
        npz_path = out_dir / f"{cfg['name']}_diag.npz"
        # Sum over y=0..1 (or full y for XY projection, and y=0 slice for XZ)
        # Convert cell power [W] to volumetric/areal density [W/mm^2] for XZ (sum over y? No, y=0 slice power/cell_vol or sum over y in [0, 3*dy]!)
        np.savez_compressed(
            npz_path,
            dx=dx, dy=dy, dz=dz, z0_m=z0_m, bx=bx, t_us=t_s * 1e6,
            phi_xz=phi[:, 0, :],
            temp_xz=temp[:, 0, :],
            p_first_xz=pf0[:, 0, :],
            p_multi_xz=pm0[:, 0, :],
            p_first_xz_ysum=pf0.sum(axis=1),
            p_multi_xz_ysum=pm0.sum(axis=1),
            p_first_xy=pf0.sum(axis=2),
            p_multi_xy=pm0.sum(axis=2),
            phi_col_depth=z0_m - np.sum(phi, axis=2) * dz,
        )
        traj_path = out_dir / f"{cfg['name']}_trajs.json"
        traj_path.write_text(json.dumps(trajs), encoding="utf-8")

        summary[cfg["name"]] = {
            "vtk": vtk_path.name,
            "t_us": float(t_s * 1e6),
            "bx_um": float(bx * 1e6),
            "logged_eta": logged_eta,
            "baseline": st0,
            "sensitivity": sens,
        }

    (out_dir / "raytrace_diag_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved summary to {out_dir / 'raytrace_diag_summary.json'}")


if __name__ == "__main__":
    main()
