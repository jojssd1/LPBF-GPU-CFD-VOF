#!/usr/bin/env python3
"""Test 3: Exact 3D Fresnel raytracing on the ground-truth NIST X-ray keyhole geometry
(D_kh = 110 um, W_open = 58 um, J-shaped tilted cavity from Frames 108-114) across
beam diameters D(1/e^2) and optical constants k_extinct, PLUS exact analysis of
data/nist_amb2022/Beam_Profile_5p5um.csv."""
import os
import sys
from pathlib import Path
import numpy as np

os.environ["LPBF_CELL_ALIGNED_RAYS"] = "0"  # 32x32 deterministic quadrature = 1024 rays (~50x faster on CPU)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays, fresnel_absorptivity

# 1. Inspect Beam_Profile_5p5um.csv
bp_path = ROOT / "data/nist_amb2022/Beam_Profile_5p5um.csv"
bp = np.maximum(np.loadtxt(bp_path, delimiter=","), 0.0)
bp_sum = float(bp.sum())
ny_b, nx_b = bp.shape
pix_um = 5.5
yy, xx = np.mgrid[0:ny_b, 0:nx_b]
xc = float((bp * xx).sum() / bp_sum)
yc = float((bp * yy).sum() / bp_sum)
sx = float(np.sqrt((bp * (xx - xc) ** 2).sum() / bp_sum)) * pix_um
sy = float(np.sqrt((bp * (yy - yc) ** 2).sum() / bp_sum)) * pix_um
d4sig_x, d4sig_y = 4.0 * sx, 4.0 * sy
# Enclosed power radii (50% = FWHM-like, 86.5% = 1/e^2 radius)
r_um = np.hypot((xx - xc) * pix_um, (yy - yc) * pix_um).ravel()
w_b = (bp / bp_sum).ravel()
order = np.argsort(r_um)
cum = np.cumsum(w_b[order])
r50 = float(r_um[order][np.searchsorted(cum, 0.50)])
r865 = float(r_um[order][np.searchsorted(cum, 1.0 - np.exp(-2.0))])
print("=== 1. NIST Beam_Profile_5p5um.csv (measured at focal waist) ===")
print(f"  shape={bp.shape}, sum={bp_sum:.6f}, D4sigma=({d4sig_x:.1f}, {d4sig_y:.1f}) um")
print(f"  R_50%={r50:.1f} um (D_50%={2*r50:.1f} um) | R_86.5%(1/e^2)={r865:.1f} um (D_1/e^2={2*r865:.1f} um)")

# 2. Build 3D VOF field matching NIST X-ray Frame 109/112 ground-truth keyhole:
#    D_kh = 110 um, top opening diameter W_open = 58 um (and also test wider 80 um & 100 um)
#    plus realistic rear-tilted J-shape (bottom shifted -20 um behind top center, as seen in Frame 109!)
def build_nist_keyhole_vof(nx, ny, nz, n_metal, dx_um, D_kh_um, W_open_um, W_bot_um, tilt_shift_um):
    dx = dx_um * 1e-6
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    bx_um = 0.5 * nx * dx_um
    by_um = 0.5 * ny * dx_um
    z_surf_um = n_metal * dx_um

    # Sub-sample 4x4x4 inside each cell for smooth PLIC-like VOF volume fraction
    sub = (np.arange(4) + 0.5) / 4.0
    xs = (np.arange(nx)[:, None] + sub[None, :]).ravel() * dx_um
    ys = (np.arange(ny)[:, None] + sub[None, :]).ravel() * dx_um
    zs = (np.arange(nz)[:, None] + sub[None, :]).ravel() * dx_um

    # Vectorized over z layers
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    for k in range(nz):
        z_sub = (k + sub) * dx_um
        acc = np.zeros((nx, ny), dtype=np.float64)
        for z_val in z_sub:
            if z_val > z_surf_um:
                continue  # gas above surface
            depth = z_surf_um - z_val  # >= 0
            if depth >= D_kh_um:
                acc += 1.0
                continue
            s = depth / D_kh_um  # 0 at top, 1 at bottom
            # Tapered radius from W_open/2 at top to W_bot/2 at s=0.85, rounded hemisphere tip at bottom
            if s <= 0.85:
                r_cav = 0.5 * (W_open_um + (W_bot_um - W_open_um) * (s / 0.85))
            else:
                u = (s - 0.85) / 0.15
                r_cav = 0.5 * W_bot_um * np.sqrt(max(0.0, 1.0 - u * u))
            # J-shaped rearward bend (beam scans +x, keyhole bottom lags in -x)
            xc_z = bx_um - tilt_shift_um * (s ** 1.3)
            in_cav = ((X - xc_z) ** 2 + (Y - by_um) ** 2) < (r_cav ** 2)
            # Average 4x4 subcells into (nx, ny)
            metal = (~in_cav).astype(np.float64).reshape(nx, 4, ny, 4).mean(axis=(1, 3))
            acc += metal
        phi[:, :, k] = acc / 4.0
    return phi, bx_um * 1e-6, by_um * 1e-6

# Grid: dx = 2.0 um for high geometric accuracy (120 x 120 x 80, n_metal=68 -> 136 um deep metal)
dx_um = 2.0
dx = dx_um * 1e-6
nx, ny, nz, n_metal = 120, 120, 80, 68

print("\n=== 2. 3D FRESNEL RAYTRACE ON EXACT NIST X-RAY KEYHOLE GEOMETRY ===")
print("  Ground truth target (t = 187-307 us): eta_NIST = 0.672 - 0.708 (mean ~0.695)")
print("  Exact NIST X-ray keyhole: D_kh = 110 um, W_open = 58 um, W_bot = 38 um, rear-bend = 22 um")

geoms = [
    ("NIST X-ray exact (D=110, W_top=58, W_bot=38, J-bend=22)", 110.0, 58.0, 38.0, 22.0),
    ("NIST X-ray wide  (D=110, W_top=70, W_bot=42, J-bend=22)", 110.0, 70.0, 42.0, 22.0),
    ("NIST X-ray deep  (D=125, W_top=60, W_bot=38, J-bend=22)", 125.0, 60.0, 38.0, 22.0),
    ("Our Sim 2159914  (D=72,  W_top=132, W_bot=45, J-bend=10)",  72.0, 132.0, 45.0, 10.0),
]

for gname, Dkh, Wtop, Wbot, bend in geoms:
    phi, bx, by = build_nist_keyhole_vof(nx, ny, nz, n_metal, dx_um, Dkh, Wtop, Wbot, bend)
    fl = np.ones_like(phi)
    print(f"\n--- Geometry: {gname} ---")
    print(f"  {'D_beam[um]':>10} | {'k=5.15 (A0=0.300)':>18} | {'k=4.40 (A0=0.353)':>18} | {'k=3.20 (A0=0.453)':>18} | {'k=2.20 (A0=0.565)':>18}")
    for D_beam in [49.5, 65.0, 80.0, 100.0, 122.5]:
        etas = []
        for k_ext in [5.15, 4.40, 3.20, 2.20]:
            tilt = np.radians(7.0)
            params = RayTraceLaserParameters(
                power_w=196.2,
                r0_m=0.5 * D_beam * 1e-6,
                n_refract=3.45,
                k_extinct=k_ext,
                rays_per_axis=32,
                max_bounces=16,
                beam_dir=(float(np.sin(tilt)), 0.0, float(-np.cos(tilt))),
            )
            _, info = trace_keyhole_rays(phi, dx, dx, dx, bx, by, params, liquid_fraction=fl)
            etas.append(info["effective_absorptivity"])
        print(f"  {D_beam:10.1f} | {etas[0]:18.4f} | {etas[1]:18.4f} | {etas[2]:18.4f} | {etas[3]:18.4f}")
