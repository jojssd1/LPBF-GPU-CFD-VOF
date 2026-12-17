#!/usr/bin/env python3
"""Fast 0-300 us offline sweep of metal vs apparent integrating-sphere absorptivity
(including escaping-ray plume attenuation) over all VTK frames of v6_D122_t3200_plume.
Uses the exact compiled Warp ray-tracing kernel (trace_keyhole_rays_warp_or_cpu).
"""
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.raytrace_laser import RayTraceLaserParameters  # noqa: E402
from lpbf_ops.warp_kernels import trace_keyhole_rays_warp_or_cpu  # noqa: E402
from diagnose_raytrace_vtk import read_lpbf_vtk  # noqa: E402


SWEEP_CONFIGS = [
    ("plume_2500_T3000", 2500.0, 3000.0),
    ("plume_2500_T1500", 2500.0, 1500.0),
    ("plume_5000_T1500", 5000.0, 1500.0),
    ("plume_8000_T1500", 8000.0, 1500.0),
]


def main():
    run_dir = ROOT / "runs" / "nist_amb2022_scan_300us_v6_D122_t3200_plume"
    vtk_dir = run_dir / "vtk"
    pvd = vtk_dir / "case.pvd"
    tree = ET.parse(pvd)
    frames = []
    for ds in tree.iter("DataSet"):
        frames.append((float(ds.attrib["timestep"]), ds.attrib["file"]))
    frames.sort()

    os.environ["LPBF_CELL_ALIGNED_RAYS"] = "1"
    os.environ["LPBF_RAY_SUBCELL"] = "2"
    os.environ["LPBF_RAY_SMOOTH_PASSES"] = "0"
    os.environ["LPBF_OPT_TEMP_DRUDE"] = "1"
    os.environ["LPBF_OPT_T_SOLID"] = "3200.0"
    os.environ["LPBF_OPT_T_HOT"] = "4200.0"
    os.environ["LPBF_OPT_K_SOLID"] = "5.2"
    os.environ["LPBF_OPT_K_HOT"] = "3.0"

    tilt_rad = math.radians(7.0)
    params = RayTraceLaserParameters(
        power_w=196.2,
        r0_m=61.25e-6,
        ry_m=61.25e-6,
        wavelength_nm=1070.0,
        max_bounces=16,
        rays_per_axis=32,
        beam_dir=(math.sin(tilt_rad), 0.0, -math.cos(tilt_rad)),
        beer_lambert_ell_m=0.0,
        y_symmetry=True,
        n_refract=3.5,
        k_extinct=5.15,
        k_extinct_solid=5.15,
    )

    results = {name: [] for name, _, _ in SWEEP_CONFIGS}
    for t_s, fname in frames:
        data = read_lpbf_vtk(vtk_dir / fname)
        dx, dy, dz = [float(v) for v in data["spacing"]]
        phi = data["fields"]["phi"]
        temp = data["fields"]["temperature_K"]
        fl = data["fields"]["liquid_fraction"]
        bx = 60.0e-6 + 0.7 * t_s

        for name, atten, tmin in SWEEP_CONFIGS:
            os.environ["LPBF_PLUME_ATTEN_M"] = str(atten)
            os.environ["LPBF_PLUME_T_MIN"] = str(tmin)
            _, info = trace_keyhole_rays_warp_or_cpu(
                phi, dx, dy, dz, bx, 0.0, params,
                liquid_fraction=fl, temp=temp, precision="fp64", device="cpu",
            )
            results[name].append({
                "t_us": t_s * 1e6,
                "eta_metal": info["effective_absorptivity"],
                "eta_b1": info["first_bounce_absorptivity"],
                "eta_multi": info["multi_bounce_absorptivity"],
                "eta_apparent": info["apparent_absorptivity"],
                "plume_esc_pct": 100.0 * info["plume_escape_power_W"] / max(info["incident_power_W"], 1e-30),
                "mean_bounces": info["mean_bounces"],
            })

    out_path = ROOT / "runs" / "raytrace_diag" / "apparent_plume_sweep_0_300us.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"{'Config':20s} | {'t=20-50us metal/app':22s} | {'t=150-300us metal/app':22s} | {'plume_esc (150-300)':19s}")
    print("-" * 92)
    for name, _, _ in SWEEP_CONFIGS:
        rows = results[name]
        early = [r for r in rows if 15.0 <= r["t_us"] <= 55.0]
        steady = [r for r in rows if r["t_us"] >= 150.0]
        em = np.mean([r["eta_metal"] for r in early]) if early else 0.0
        ea = np.mean([r["eta_apparent"] for r in early]) if early else 0.0
        sm = np.mean([r["eta_metal"] for r in steady]) if steady else 0.0
        sa = np.mean([r["eta_apparent"] for r in steady]) if steady else 0.0
        pe = np.mean([r["plume_esc_pct"] for r in steady]) if steady else 0.0
        print(f"{name:20s} | {em:.4f} / {ea:.4f}         | {sm:.4f} / {sa:.4f}         | +{pe:.2f} pp")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
