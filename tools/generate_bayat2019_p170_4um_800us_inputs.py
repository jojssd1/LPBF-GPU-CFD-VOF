"""Generate 30 um Ti-6Al-4V DEM-settled powder bed & single-track scan path for
Bayat et al. (2019) P170 half-y dx=4 um A800 steady-state benchmark (0 -> 800 us).
Domain: 160x36x118 (640 x 144 x 472 um, z_sub = 400 um, n_metal = 100).
Scan track: x = 100 -> 500 um (400 um), y = 0, 170 W, 500 mm/s (800 us).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(r"c:\Users\user\WorkBuddy\2026-11-28-03-00-24\vof3d_solver_gpu_resident_20261201")


def main() -> int:
    rng = np.random.default_rng(20261225)
    nx, ny, nz, n_metal, dx = 160, 36, 118, 100, 4.0
    Lx, Ly, z_sub = nx * dx, ny * dx, n_metal * dx  # 640 x 144 um, z_sub = 400 um
    layer_cap_um = 40.0

    diam_bins = np.array([16.0, 22.0, 28.0, 34.0, 40.0])
    probs = np.array([0.22, 0.28, 0.26, 0.16, 0.08])
    particles: list[tuple[float, float, float, float]] = []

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

    for _ in range(5500):
        r = 0.5 * float(rng.choice(diam_bins, p=probs))
        x = float(rng.uniform(r + 2.0, Lx - r - 2.0))
        y = float(rng.uniform(r + 0.5, Ly - r - 2.0))
        z = lowest_valid_z(x, y, r)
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
        "description": "Bayat 2019 P170 half-y 30 um nominal Ti-6Al-4V powder bed for A800 800 us steady-state run (160x36x118, dx=4 um, z_sub=400 um)",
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
    p_path = out_dir / "powder_bayat2019_p170_30um_4um_800us.json"
    p_path.write_text(json.dumps(powder_obj, indent=2), encoding="utf-8")

    scan_obj = {
        "schema_version": 1,
        "description": "Bayat 2019 P170 single-track half-y A800 scan path (170 W, 500 mm/s, 400 um track, 0->800 us)",
        "laser_off_us": 800.0,
        "total_incident_energy_J": round(170.0 * 800e-6, 6),
        "segments": [
            {
                "name": "track_1",
                "t0_us": 0.0,
                "t1_us": 800.0,
                "x0_um": 100.0,
                "y0_um": 0.0,
                "x1_um": 500.0,
                "y1_um": 0.0,
                "power_W": 170.0,
            }
        ],
    }
    s_path = out_dir / "scan_path_bayat2019_p170_4um_800us.json"
    s_path.write_text(json.dumps(scan_obj, indent=2), encoding="utf-8")
    print(f"[QA POWDER] n={len(pt_list)}, touching={powder_obj['qa_summary']['touching_substrate_pct']}%, "
          f"equiv={equiv_thick:.2f} um, packing_in_30um={equiv_thick/30.0:.3f}")
    print(f"[QA SCAN] {s_path.name} (x: 100->500 um, 0->800 us)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
