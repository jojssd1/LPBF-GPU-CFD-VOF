"""Generate statistically equivalent 3D spherical powder bed & S-shaped 3-track scan path
matching the FLOW-3D AM 2025R1 Ti-6Al-4V single-layer benchmark report.

Reference FLOW-3D report specifications:
- Core domain: X in [-4, 1004] um, Y in [-240, +240] um, Z in [-162, +120] um (substrate top Z = 0).
- Simulation uniform 6 um grid (16-divisible for geometric MG):
    nx = 176 (1056 um, X_flow3d = x_sim - 28.0 um  -> [-28, +1028] um)
    ny =  80 ( 480 um, Y_flow3d = y_sim - 240.0 um -> [-240, +240] um)
    nz =  48 ( 288 um, Z_flow3d = z_sim - 180.0 um -> [-180, +108] um), n_metal = 30
- Powder PSD: 5 discrete diameters [15.0, 24.75, 34.5, 44.25, 54.0] um, 90 um recoater blade gap.
- Target 100 um X-bin equivalent solid thickness in X_flow3d in [100, 900], Y_flow3d in [-150, +150]:
    [38.73, 37.95, 33.02, 38.33, 34.81, 29.26, 28.56, 27.96] um (mean = 33.58 um, mass = 35.50 ug).
- S-shaped 3-track laser path (300 W continuous, r0 = 50 um 1/e^2):
    Track 1 (Y=-100): X=100 -> 900 um @ 1.23 m/s (650.4065 us)
    Turn 1  (X= 900): Y=-100 -> 0  um @ 5.00 m/s ( 20.0000 us)
    Track 2 (Y=   0): X=900 -> 100 um @ 1.23 m/s (650.4065 us)
    Turn 2  (X= 100): Y=0   ->+100 um @ 5.00 m/s ( 20.0000 us)
    Track 3 (Y=+100): X=100 -> 900 um @ 1.23 m/s (650.4065 us)
    Laser OFF at t = 1991.2195 us (1.99122 ms).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


FLOW3D_DIAMETERS_UM = [15.0, 24.75, 34.5, 44.25, 54.0]
FLOW3D_XBIN_TARGET_UM = [38.73, 37.95, 33.02, 38.33, 34.81, 29.26, 28.56, 27.96]
RHO_SOLID_TC4 = 4405.0  # kg/m^3


def generate_settled_powder_bed(
    x_min_f3d: float = -10.0,
    x_max_f3d: float = 1010.0,
    y_min_f3d: float = -225.0,
    y_max_f3d: float = 225.0,
    blade_gap_um: float = 90.0,
    seed: int = 20261217,
    x_offset_um: float = 28.0,
    y_offset_um: float = 240.0,
    z_offset_um: float = 180.0,
) -> dict:
    """Gravity-drop sequential non-overlapping sphere packing with 90 um recoater blade cut,
    calibrated bin-by-bin along X to reproduce FLOW-3D's 100 um X-bin equivalent solid thickness."""
    rng = np.random.default_rng(seed)

    # 10 X-bins covering [-10, 100], [100, 200], ..., [800, 900], [900, 1010]
    bin_edges = [x_min_f3d, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, x_max_f3d]
    bin_targets = [FLOW3D_XBIN_TARGET_UM[0]] + list(FLOW3D_XBIN_TARGET_UM) + [FLOW3D_XBIN_TARGET_UM[-1]]

    # Probability weights for the 5 discrete diameters (slightly favor mid/small to pack cleanly
    # below 90 um blade gap without excessive voids; all 5 bins well represented).
    diam_probs = np.array([0.28, 0.24, 0.20, 0.16, 0.12], dtype=float)
    diam_probs /= diam_probs.sum()

    # Spatial hash grid for fast collision checks (cell size = 60 um > max diameter 54 um)
    cell_sz = 60.0
    buckets: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
    particles: list[tuple[float, float, float, float]] = []  # (x_f3d, y_f3d, z_f3d, r)

    def _bucket_key(x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / cell_sz)), int(math.floor(y / cell_sz)))

    def _drop_z(x: float, y: float, r: float) -> float:
        z_min = r
        bx, by = _bucket_key(x, y)
        for ix in (bx - 1, bx, bx + 1):
            for iy in (by - 1, by, by + 1):
                for px, py, pz, pr in buckets.get((ix, iy), ()):
                    dx = x - px
                    dy = y - py
                    d_sum = r + pr + 0.12
                    d2 = dx * dx + dy * dy
                    if d2 < d_sum * d_sum:
                        dz = math.sqrt(d_sum * d_sum - d2)
                        cand = pz + dz
                        if cand > z_min:
                            z_min = cand
        return z_min

    def _settle_roll(x: float, y: float, r: float, x_lo: float, x_hi: float) -> tuple[float, float, float]:
        """DEM-style steepest-descent rolling settling: after vertical drop, roll down
        around supporting spheres into the lowest local valley or onto the substrate Z=0."""
        z = _drop_z(x, y, r)
        if z <= r + 0.2:
            return x, y, r
        for step_len in (6.0, 3.0, 1.5, 0.7):
            improved = True
            iters = 0
            while improved and iters < 12:
                improved = False
                iters += 1
                best_cand = None
                for ang in (0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978):
                    nx_c = min(x_hi, max(x_lo, x + step_len * math.cos(ang)))
                    ny_c = min(y_max_f3d - r, max(y_min_f3d + r, y + step_len * math.sin(ang)))
                    nz_c = _drop_z(nx_c, ny_c, r)
                    if nz_c < z - 0.15:
                        z = nz_c
                        best_cand = (nx_c, ny_c, nz_c)
                        improved = True
                if best_cand is not None:
                    x, y, z = best_cand
                if z <= r + 0.2:
                    return x, y, r
        return x, y, z

    # Fill each X-bin to its target equivalent solid thickness using DEM rolling settling
    # (evaluates K=28 drop sites + steepest-descent roll so bottom layer packs densely on Z=0).
    Ly_bed = y_max_f3d - y_min_f3d
    for b_idx in range(len(bin_targets)):
        x0, x1 = bin_edges[b_idx], bin_edges[b_idx + 1]
        area = (x1 - x0) * Ly_bed
        target_vol = area * bin_targets[b_idx]
        cur_vol = 0.0
        max_attempts = 6000
        attempts = 0
        while cur_vol < target_vol and attempts < max_attempts:
            attempts += 1
            rem_vol = target_vol - cur_vol
            frac_done = cur_vol / max(target_vol, 1e-9)
            if rem_vol < (4.0 / 3.0) * math.pi * (17.25 ** 3):
                d = float(rng.choice(FLOW3D_DIAMETERS_UM[:2], p=[0.65, 0.35]))
            elif frac_done < 0.55:
                d = float(rng.choice(FLOW3D_DIAMETERS_UM, p=[0.18, 0.22, 0.24, 0.20, 0.16]))
            else:
                d = float(rng.choice(FLOW3D_DIAMETERS_UM[:4], p=[0.42, 0.32, 0.16, 0.10]))
            r = 0.5 * d
            best_pos = None
            best_z = 1e9
            for _ in range(28):
                cx0 = float(rng.uniform(x0, x1))
                cy0 = float(rng.uniform(y_min_f3d + r, y_max_f3d - r))
                cx, cy, cz = _settle_roll(cx0, cy0, r, x0, x1)
                if cz + r <= blade_gap_um and cz < best_z:
                    best_z = cz
                    best_pos = (cx, cy, cz)
                    if cz <= r + 0.25:
                        break  # touching substrate is globally optimal
            if best_pos is not None:
                cx, cy, cz = best_pos
                vol = (4.0 / 3.0) * math.pi * (r ** 3)
                particles.append((cx, cy, cz, r))
                buckets.setdefault(_bucket_key(cx, cy), []).append((cx, cy, cz, r))
                cur_vol += vol

    # Compute analytical QA statistics in FLOW-3D ROI: X in [100, 900], Y in [-150, +150]
    bin_vols_roi = np.zeros(8, dtype=float)
    roi_vol_total = 0.0
    diam_counts = {str(d): 0 for d in FLOW3D_DIAMETERS_UM}
    for x, y, z, r in particles:
        d_str = str(round(2.0 * r, 4))
        for k in diam_counts:
            if abs(float(k) - 2.0 * r) < 1e-3:
                diam_counts[k] += 1
                break
        if 100.0 <= x < 900.0 and -150.0 <= y <= 150.0:
            v = (4.0 / 3.0) * math.pi * (r ** 3)
            roi_vol_total += v
            b = min(7, max(0, int((x - 100.0) // 100.0)))
            bin_vols_roi[b] += v

    bin_thick_um = (bin_vols_roi / (100.0 * 300.0)).tolist()
    mean_thick_um = float(roi_vol_total / (800.0 * 300.0))
    roi_mass_ug = float(roi_vol_total * 1e-18 * RHO_SOLID_TC4 * 1e9)  # um^3 -> m^3 -> kg -> ug

    # Convert to simulation coordinates
    sim_particles = [
        {
            "x_um": round(x + x_offset_um, 4),
            "y_um": round(y + y_offset_um, 4),
            "z_um": round(z + z_offset_um, 4),
            "r_um": round(r, 4),
        }
        for (x, y, z, r) in particles
    ]

    return {
        "schema_version": 1,
        "description": "Statistically equivalent 3D spherical Ti-6Al-4V powder bed matching FLOW-3D AM 2025R1 report",
        "seed": seed,
        "blade_gap_um": blade_gap_um,
        "diameters_um": FLOW3D_DIAMETERS_UM,
        "coordinate_mapping": {
            "x_sim_minus_x_flow3d_um": x_offset_um,
            "y_sim_minus_y_flow3d_um": y_offset_um,
            "z_sim_minus_z_flow3d_um": z_offset_um,
        },
        "qa_summary": {
            "total_particles": len(particles),
            "diameter_counts": diam_counts,
            "roi_x_flow3d_um": [100.0, 900.0],
            "roi_y_flow3d_um": [-150.0, 150.0],
            "roi_mean_equiv_thickness_um": round(mean_thick_um, 3),
            "flow3d_target_mean_equiv_thickness_um": 33.58,
            "roi_mass_ug": round(roi_mass_ug, 4),
            "flow3d_target_roi_mass_ug": 35.5018,
            "xbin_100um_equiv_thickness_um": [round(v, 2) for v in bin_thick_um],
            "flow3d_target_xbin_um": FLOW3D_XBIN_TARGET_UM,
        },
        "particles": sim_particles,
    }


def generate_s3_scan_path(
    x_offset_um: float = 28.0,
    y_offset_um: float = 240.0,
    power_w: float = 300.0,
    v_track_m_s: float = 1.23,
    v_turn_m_s: float = 5.0,
) -> dict:
    """Exact S-shaped 3-track piecewise-linear laser path from FLOW-3D AM 2025R1 report."""
    dt_track = 800e-6 / v_track_m_s  # 650.406504 us
    dt_turn = 100e-6 / v_turn_m_s    #  20.000000 us

    t0 = 0.0
    t1 = t0 + dt_track
    t2 = t1 + dt_turn
    t3 = t2 + dt_track
    t4 = t3 + dt_turn
    t5 = t4 + dt_track  # 1991.219512 us = 1.99122 ms

    def _pt(t_s: float, xf: float, yf: float, p_w: float, label: str) -> dict:
        return {
            "t_us": round(t_s * 1e6, 6),
            "x_um": round(xf + x_offset_um, 4),
            "y_um": round(yf + y_offset_um, 4),
            "x_flow3d_um": xf,
            "y_flow3d_um": yf,
            "power_W": p_w,
            "label": label,
        }

    segments = [
        {
            "name": "track_1",
            "t0_us": round(t0 * 1e6, 6), "t1_us": round(t1 * 1e6, 6),
            "x0_um": 100.0 + x_offset_um, "y0_um": -100.0 + y_offset_um,
            "x1_um": 900.0 + x_offset_um, "y1_um": -100.0 + y_offset_um,
            "power_W": power_w,
        },
        {
            "name": "turn_1",
            "t0_us": round(t1 * 1e6, 6), "t1_us": round(t2 * 1e6, 6),
            "x0_um": 900.0 + x_offset_um, "y0_um": -100.0 + y_offset_um,
            "x1_um": 900.0 + x_offset_um, "y1_um": 0.0 + y_offset_um,
            "power_W": power_w,
        },
        {
            "name": "track_2",
            "t0_us": round(t2 * 1e6, 6), "t1_us": round(t3 * 1e6, 6),
            "x0_um": 900.0 + x_offset_um, "y0_um": 0.0 + y_offset_um,
            "x1_um": 100.0 + x_offset_um, "y1_um": 0.0 + y_offset_um,
            "power_W": power_w,
        },
        {
            "name": "turn_2",
            "t0_us": round(t3 * 1e6, 6), "t1_us": round(t4 * 1e6, 6),
            "x0_um": 100.0 + x_offset_um, "y0_um": 0.0 + y_offset_um,
            "x1_um": 100.0 + x_offset_um, "y1_um": 100.0 + y_offset_um,
            "power_W": power_w,
        },
        {
            "name": "track_3",
            "t0_us": round(t4 * 1e6, 6), "t1_us": round(t5 * 1e6, 6),
            "x0_um": 100.0 + x_offset_um, "y0_um": 100.0 + y_offset_um,
            "x1_um": 900.0 + x_offset_um, "y1_um": 100.0 + y_offset_um,
            "power_W": power_w,
        },
    ]

    return {
        "schema_version": 1,
        "description": "FLOW-3D AM 2025R1 S-shaped 3-track continuous scan path (300 W, 1.23 m/s tracks, 5 m/s 20 us turns)",
        "laser_off_us": round(t5 * 1e6, 6),
        "total_incident_energy_J": round(power_w * t5, 6),
        "coordinate_mapping": {
            "x_sim_minus_x_flow3d_um": x_offset_um,
            "y_sim_minus_y_flow3d_um": y_offset_um,
        },
        "segments": segments,
        "waypoints": [
            _pt(t0, 100.0, -100.0, power_w, "track1_start"),
            _pt(t1, 900.0, -100.0, power_w, "turn1_start"),
            _pt(t2, 900.0, 0.0, power_w, "track2_start"),
            _pt(t3, 100.0, 0.0, power_w, "turn2_start"),
            _pt(t4, 100.0, 100.0, power_w, "track3_start"),
            _pt(t5, 900.0, 100.0, 0.0, "laser_off"),
        ],
    }


def rasterize_powder_to_vof(
    powder_data: dict,
    nx: int,
    ny: int,
    nz: int,
    dx_um: float,
    n_metal: int,
    sub_n: int = 5,
) -> np.ndarray:
    """Supersampled (sub_n^3) exact volume-fraction rasterization of spherical powder bed
    onto a uniform 3D VOF grid on top of flat substrate phi[:, :, :n_metal] = 1.0."""
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :n_metal] = 1.0

    # Sub-cell offsets in [0, dx_um]
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) * (dx_um / sub_n)
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    inv_sub3 = 1.0 / float(sub_n ** 3)

    for p in powder_data["particles"]:
        cx, cy, cz, r = float(p["x_um"]), float(p["y_um"]), float(p["z_um"]), float(p["r_um"])
        r2 = r * r
        ix0 = max(0, int(math.floor((cx - r) / dx_um)))
        ix1 = min(nx, int(math.ceil((cx + r) / dx_um)))
        iy0 = max(0, int(math.floor((cy - r) / dx_um)))
        iy1 = min(ny, int(math.ceil((cy + r) / dx_um)))
        iz0 = max(n_metal, int(math.floor((cz - r) / dx_um)))
        iz1 = min(nz, int(math.ceil((cz + r) / dx_um)))
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue

        xs = np.arange(ix0, ix1, dtype=np.float64) * dx_um
        ys = np.arange(iy0, iy1, dtype=np.float64) * dx_um
        zs = np.arange(iz0, iz1, dtype=np.float64) * dx_um

        for ii, x_cell in enumerate(xs):
            dx2 = (x_cell + ox - cx) ** 2
            for jj, y_cell in enumerate(ys):
                dxy2 = dx2 + (y_cell + oy - cy) ** 2
                for kk, z_cell in enumerate(zs):
                    dist2 = dxy2 + (z_cell + oz - cz) ** 2
                    frac = float(np.count_nonzero(dist2 <= r2)) * inv_sub3
                    if frac > 0.0:
                        val = phi[ix0 + ii, iy0 + jj, iz0 + kk] + frac
                        phi[ix0 + ii, iy0 + jj, iz0 + kk] = 1.0 if val > 1.0 else val
    return phi


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate FLOW-3D S-track benchmark powder bed & scan path.")
    ap.add_argument("--out-dir", default="data/flow3d_s3_benchmark")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--dx-um", type=float, default=6.0)
    ap.add_argument("--nx", type=int, default=176)
    ap.add_argument("--ny", type=int, default=80)
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--n-metal", type=int, default=30)
    ap.add_argument("--verify-vof", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    powder = generate_settled_powder_bed(seed=args.seed)
    scan = generate_s3_scan_path()

    p_path = out_dir / "powder_flow3d_s3.json"
    s_path = out_dir / "scan_path_flow3d_s3.json"
    p_path.write_text(json.dumps(powder, indent=2), encoding="utf-8")
    s_path.write_text(json.dumps(scan, indent=2), encoding="utf-8")

    qa = powder["qa_summary"]
    print(f"[POWDER] Wrote {qa['total_particles']} particles -> {p_path}")
    print(f"  Diameter counts : {qa['diameter_counts']}")
    print(f"  ROI mean thick  : {qa['roi_mean_equiv_thickness_um']:.2f} um (FLOW-3D target: {qa['flow3d_target_mean_equiv_thickness_um']:.2f} um)")
    print(f"  ROI mass        : {qa['roi_mass_ug']:.3f} ug (FLOW-3D target: {qa['flow3d_target_roi_mass_ug']:.3f} ug)")
    print(f"  100um X-bins    : {qa['xbin_100um_equiv_thickness_um']}")
    print(f"  FLOW-3D X-bins  : {qa['flow3d_target_xbin_um']}")
    print(f"[SCAN]   Wrote 5-segment S-track -> {s_path} (laser_off={scan['laser_off_us']:.4f} us, E_in={scan['total_incident_energy_J']:.5f} J)")

    if args.verify_vof:
        phi = rasterize_powder_to_vof(powder, args.nx, args.ny, args.nz, args.dx_um, args.n_metal, sub_n=5)
        # Verify VOF mass in ROI X_flow3d in [100, 900], Y_flow3d in [-150, +150], Z_flow3d > 0
        x_c = (np.arange(args.nx) + 0.5) * args.dx_um - 28.0
        y_c = (np.arange(args.ny) + 0.5) * args.dx_um - 240.0
        mx = (x_c >= 100.0) & (x_c <= 900.0)
        my = (y_c >= -150.0) & (y_c <= 150.0)
        phi_roi = phi[np.ix_(mx, my, np.arange(args.n_metal, args.nz))]
        vof_vol_um3 = float(phi_roi.sum()) * (args.dx_um ** 3)
        roi_area_um2 = float(mx.sum() * args.dx_um) * float(my.sum() * args.dx_um)
        vof_thick_um = vof_vol_um3 / roi_area_um2
        vof_mass_ug = vof_vol_um3 * 1e-18 * RHO_SOLID_TC4 * 1e9
        rel_err = (vof_thick_um - qa["roi_mean_equiv_thickness_um"]) / qa["roi_mean_equiv_thickness_um"] * 100.0
        print(f"[VOF QA] Grid {args.nx}x{args.ny}x{args.nz} (dx={args.dx_um} um, n_metal={args.n_metal}):")
        print(f"  VOF ROI equiv thick = {vof_thick_um:.3f} um (err vs analytical spheres = {rel_err:+.2f}%)")
        print(f"  VOF ROI powder mass = {vof_mass_ug:.3f} ug")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
