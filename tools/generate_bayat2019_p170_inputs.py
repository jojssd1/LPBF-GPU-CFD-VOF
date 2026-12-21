"""Generate 30 um Ti-6Al-4V DEM-settled powder bed & single-track scan path for
Bayat et al. (2019, KU Leuven, Additive Manufacturing 30, 100835) P170 half-y benchmark.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(r"c:\Users\user\WorkBuddy\2026-11-28-03-00-24\vof3d_solver_gpu_resident_20261201")


def rasterize_powder_qa(powder_data: dict, phi: np.ndarray, dx_um: float, n_metal: int, sub_n: int = 5) -> tuple[int, float]:
    nx, ny, nz = phi.shape
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) * (dx_um / sub_n)
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    inv_sub3 = 1.0 / float(sub_n ** 3)
    particles = powder_data.get("particles", [])
    for pt in particles:
        cx, cy, cz, r = float(pt["x_um"]), float(pt["y_um"]), float(pt["z_um"]), float(pt["r_um"])
        r2 = r * r
        ix0, ix1 = max(0, int(math.floor((cx - r) / dx_um))), min(nx, int(math.ceil((cx + r) / dx_um)))
        iy0, iy1 = max(0, int(math.floor((cy - r) / dx_um))), min(ny, int(math.ceil((cy + r) / dx_um)))
        iz0, iz1 = max(n_metal, int(math.floor((cz - r) / dx_um))), min(nz, int(math.ceil((cz + r) / dx_um)))
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue
        xs = np.arange(ix0, ix1, dtype=np.float64) * dx_um
        ys = np.arange(iy0, iy1, dtype=np.float64) * dx_um
        zs = np.arange(iz0, iz1, dtype=np.float64) * dx_um
        for ii, xc in enumerate(xs):
            dx2 = (xc + ox - cx) ** 2
            for jj, yc in enumerate(ys):
                dxy2 = dx2 + (yc + oy - cy) ** 2
                for kk, zc in enumerate(zs):
                    frac = float(np.count_nonzero(dxy2 + (zc + oz - cz) ** 2 <= r2)) * inv_sub3
                    if frac > 0.0:
                        phi[ix0 + ii, iy0 + jj, iz0 + kk] = min(1.0, phi[ix0 + ii, iy0 + jj, iz0 + kk] + frac)
    return len(particles), float(phi[:, :, n_metal:].sum()) * (dx_um ** 3)


def main() -> int:
    rng = np.random.default_rng(20261219)
    nx, ny, nz, n_metal, dx = 160, 32, 88, 70, 6.0
    Lx, Ly, z_sub = nx * dx, ny * dx, n_metal * dx  # 960 x 192 um, z_sub = 420 um
    layer_cap_um = 42.0  # nominal 30 um layer with particles up to ~40 um

    # Ti-6Al-4V 15-45 um PSD (D10~20, D50~30, D90~42 um)
    diam_bins = np.array([16.0, 22.0, 28.0, 34.0, 40.0])
    probs = np.array([0.22, 0.28, 0.26, 0.16, 0.08])

    particles: list[tuple[float, float, float, float]] = []  # (x, y, z_above_sub, r)

    def lowest_valid_z(x: float, y: float, r: float) -> float:
        z_min = r
        for px, py, pz, pr in particles:
            dx2 = (x - px) ** 2 + (y - py) ** 2
            rs = r + pr
            if dx2 < rs * rs:
                zc = pz + math.sqrt(max(0.0, rs * rs - dx2))
                if zc > z_min:
                    z_min = zc
        return z_min

    # Rain + steepest-descent rolling settling for dense packing
    n_attempts = 6500
    for _ in range(n_attempts):
        r = 0.5 * float(rng.choice(diam_bins, p=probs))
        x = float(rng.uniform(r + 2.0, Lx - r - 2.0))
        # Allow particles near y=0 symmetry plane (center >= 0.5*r so no self-overlap across y=0)
        y = float(rng.uniform(r + 0.5, Ly - r - 2.0))
        z = lowest_valid_z(x, y, r)
        # Steepest-descent rolling (4 local trials)
        for _step in range(5):
            best = (x, y, z)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                nx_p = min(max(x + 0.6 * r * math.cos(ang), r + 2.0), Lx - r - 2.0)
                ny_p = min(max(y + 0.6 * r * math.sin(ang), r + 0.5), Ly - r - 2.0)
                nz_p = lowest_valid_z(nx_p, ny_p, r)
                if nz_p < best[2] - 0.15:
                    best = (nx_p, ny_p, nz_p)
            if best[2] >= z - 0.15:
                break
            x, y, z = best
        if z + r <= layer_cap_um:
            particles.append((x, y, z, r))

    out_dir = ROOT / "data/bayat2019_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    pt_list = [
        {"x_um": round(x, 3), "y_um": round(y, 3), "z_um": round(z_sub + z, 3), "r_um": round(r, 3)}
        for (x, y, z, r) in particles
    ]
    vol_spheres = sum((4.0 / 3.0) * math.pi * (r ** 3) for (_, _, _, r) in particles)
    equiv_thick = vol_spheres / (Lx * Ly)
    touching = sum(1 for (_, _, z, r) in particles if abs(z - r) < 0.5)

    powder_obj = {
        "schema_version": 1,
        "description": "Bayat 2019 P170 half-y 30 um nominal Ti-6Al-4V powder bed (16-40 um PSD, DEM settled on z_sub=420 um)",
        "domain_um": {"Lx": Lx, "Ly": Ly, "Lz": nz * dx, "z_sub": z_sub, "dx": dx, "half_y": True},
        "qa_summary": {
            "total_particles": len(pt_list),
            "touching_substrate_pct": round(100.0 * touching / max(len(pt_list), 1), 1),
            "mean_equiv_thickness_um": round(equiv_thick, 2),
            "packing_fraction_in_30um": round(equiv_thick / 30.0, 3),
            "max_z_top_above_sub_um": round(max(z + r for (_, _, z, r) in particles), 2),
        },
        "particles": pt_list,
    }
    p_path = out_dir / "powder_bayat2019_p170_30um.json"
    p_path.write_text(json.dumps(powder_obj, indent=2), encoding="utf-8")

    # Self-check via actual rasterize_powder_json
    phi = np.zeros((nx, ny, nz), dtype=float)
    phi[:, :, :n_metal] = 1.0
    n_p, p_vol = rasterize_powder_qa(powder_obj, phi, dx, n_metal, sub_n=5)
    vof_equiv = p_vol / (Lx * Ly)
    print(f"[QA POWDER] n={n_p}, touching={powder_obj['qa_summary']['touching_substrate_pct']}%, "
          f"sphere_equiv={equiv_thick:.2f} um, vof_equiv={vof_equiv:.2f} um, "
          f"packing_in_30um={vof_equiv/30.0:.3f}, max_z_top={powder_obj['qa_summary']['max_z_top_above_sub_um']} um")

    # Single-track scan path: x=120 -> 840 um (720 um) at y=0 symmetry plane, v=500 mm/s -> 1440 us, cool to 1900 us
    scan_obj = {
        "schema_version": 1,
        "description": "Bayat 2019 P170 single-track half-y scan path (170 W, 500 mm/s, 720 um track, 1440 us on, cool to 1900 us)",
        "laser_off_us": 1440.0,
        "total_incident_energy_J": round(170.0 * 1440e-6, 6),
        "segments": [
            {
                "name": "track_1",
                "t0_us": 0.0,
                "t1_us": 1440.0,
                "x0_um": 120.0,
                "y0_um": 0.0,
                "x1_um": 840.0,
                "y1_um": 0.0,
                "power_W": 170.0,
            }
        ],
    }
    s_path = out_dir / "scan_path_bayat2019_p170.json"
    s_path.write_text(json.dumps(scan_obj, indent=2), encoding="utf-8")
    print(f"[QA SCAN] Saved {s_path.name} (x: 120->840 um, y=0, 170 W, 0->1440 us)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
