#!/usr/bin/env python3
"""Verify P1-A CPU vs GPU raytracing exact parity on flat, keyhole, half-Y, and max_bounces cavities."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays
from lpbf_ops.warp_kernels import trace_keyhole_rays_warp_or_cpu


def compare_case(label, dx_um, depth_um, r_kh_um, r0_um=49.5, max_bounces=16, half_y=False):
    dx = dy = dz = dx_um * 1e-6
    nx = int(round(240.0 / dx_um))
    ny = int(round(120.0 / dx_um)) if half_y else int(round(240.0 / dx_um))
    nz = int(round(120.0 / dx_um))
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    z = (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    bx = 0.5 * nx * dx
    by = 0.0 if half_y else 0.5 * ny * dy
    H_flat = 80.0e-6
    r2 = (X - bx) ** 2 + (Y - by) ** 2
    z_surf = H_flat - (depth_um * 1e-6) * np.exp(-r2 / ((r_kh_um * 1e-6) ** 2))
    phi = np.clip((z_surf - Z) / dz + 0.5, 0.0, 1.0)

    lp = RayTraceLaserParameters(
        power_w=150.0 if half_y else 300.0,
        r0_m=r0_um * 1e-6,
        max_bounces=max_bounces,
        rays_per_axis=64,
        y_symmetry=half_y,
    )
    p_cpu, info_cpu = trace_keyhole_rays(phi, dx, dy, dz, bx, by, lp)
    p_gpu, info_gpu = trace_keyhole_rays_warp_or_cpu(phi, dx, dy, dz, bx, by, lp, device="cuda")

    rel_l2 = np.linalg.norm(p_cpu - p_gpu) / max(np.linalg.norm(p_cpu), 1e-30)
    max_abs = np.max(np.abs(p_cpu - p_gpu))
    d_eta = abs(info_gpu["effective_absorptivity"] - info_cpu["effective_absorptivity"])
    d_esc = abs(info_gpu["escaped_power_W"] - info_cpu["escaped_power_W"])
    print(f"[{label}]")
    print(f"  CPU: eta={info_cpu['effective_absorptivity']:.6f}, Pabs={p_cpu.sum():.4f} W, multi={info_cpu['multi_bounce_power_W']:.4f} W, esc={info_cpu['escaped_power_W']:.4f} W, max_b={info_cpu['max_bounces_observed']}")
    print(f"  GPU: eta={info_gpu['effective_absorptivity']:.6f}, Pabs={p_gpu.sum():.4f} W, multi={info_gpu['multi_bounce_power_W']:.4f} W, esc={info_gpu['escaped_power_W']:.4f} W, max_b={info_gpu['max_bounces_observed']}")
    print(f"  Diff: |d_eta|={d_eta:.3e}, |d_esc|={d_esc:.3e}, rel_L2(P)={rel_l2:.3e}, max|dP|={max_abs:.3e} W")
    assert d_eta < 1e-10, f"eta mismatch in {label}: {d_eta}"
    assert d_esc < 1e-9, f"escaped mismatch in {label}: {d_esc}"
    assert rel_l2 < 1e-9, f"power field mismatch in {label}: {rel_l2}"
    return info_gpu["effective_absorptivity"]


if __name__ == "__main__":
    compare_case("Flat surface (3 um)", 3.0, 0.0, 25.0)
    compare_case("Shallow keyhole 30um (3 um)", 3.0, 30.0, 35.0)
    eta_full = compare_case("Deep keyhole 60um full-Y (3 um)", 3.0, 60.0, 25.0, half_y=False)
    eta_half = compare_case("Deep keyhole 60um half-Y (3 um)", 3.0, 60.0, 25.0, half_y=True)
    print(f"[Full-Y vs Half-Y 60um keyhole] eta_full={eta_full:.6f} vs eta_half={eta_half:.6f} | diff={abs(eta_full-eta_half):.3e}")
    assert abs(eta_full - eta_half) < 1e-6, f"Full vs Half-Y mismatch: {eta_full} vs {eta_half}"
    compare_case("Deep keyhole max_bounces=2 trapped residual (3 um)", 3.0, 72.0, 18.0, max_bounces=2, half_y=True)
    compare_case("Deep keyhole 60um (2 um)", 2.0, 60.0, 25.0)
    print("ALL_RAYTRACE_P1A_PARITY_PASSED")
