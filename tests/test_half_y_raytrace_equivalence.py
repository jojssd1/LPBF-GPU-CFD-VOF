# -*- coding: utf-8 -*-
"""Full-domain vs half-domain raytrace equivalence with y=0 mirror symmetry."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path("C:/Users/user/WorkBuddy/2026-11-28-03-00-24/GPU-CFD-LPBF-warp-upgraded/vof3d_solver_TC4card_20261104")
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.raytrace_laser import RayTraceLaserParameters
from lpbf_ops.warp_kernels import (WARP_AVAILABLE,
                                   trace_keyhole_rays_warp_or_cpu)

DX = 1e-6
NZ = 32
NX = 40


def _cone_phi(ny: int, half_y: bool) -> np.ndarray:
    phi = np.ones((NX, ny, NZ), dtype=np.float64)
    x = (np.arange(NX) + 0.5) * DX
    y = (np.arange(ny) + 0.5) * DX
    yc = 0.0 if half_y else 0.5 * ny * DX
    xx, yy = np.meshgrid(x, y, indexing="ij")
    r = np.sqrt((xx - 0.5 * NX * DX) ** 2 + (yy - yc) ** 2)
    radius = 10.0 * DX
    depth = 12.0 * np.clip(1.0 - r / radius, 0.0, 1.0)
    surface_z = (NZ - 2.0) - depth
    for i in range(NX):
        for j in range(ny):
            zs = surface_z[i, j]
            phi[i, j, :] = (np.arange(NZ) < zs).astype(np.float64)
    return phi


def _params(power_w: float, y_symmetry: bool) -> RayTraceLaserParameters:
    return RayTraceLaserParameters(
        power_w=power_w,
        r0_m=8e-6,
        rays_per_axis=16,
        max_bounces=8,
        beam_dir=(0.0, 0.0, -1.0),
        beer_lambert_ell_m=0.0,
        y_symmetry=y_symmetry,
    )


def test_half_y_raytrace_equivalence():
    if not WARP_AVAILABLE:
        return

    phi_full = _cone_phi(40, half_y=False)
    phi_half = _cone_phi(20, half_y=True)

    p_full, info_full = trace_keyhole_rays_warp_or_cpu(
        phi_full, DX, DX, DX, NX * DX / 2, 40 * DX / 2,
        _params(100.0, False), device="cuda", precision="fp64")
    p_half, info_half = trace_keyhole_rays_warp_or_cpu(
        phi_half, DX, DX, DX, NX * DX / 2, 0.0,
        _params(100.0, True), device="cuda", precision="fp64")

    eta_full = float(info_full["effective_absorptivity"])
    eta_half = float(info_half["effective_absorptivity"])
    rel = abs(eta_half - eta_full) / max(eta_full, 1e-30)
    assert rel < 0.01, (eta_full, eta_half, rel)
    assert eta_full > 0.35 and eta_half > 0.35, (eta_full, eta_half)


def main():
    if WARP_AVAILABLE:
        test_half_y_raytrace_equivalence()
    print("HALF-Y RAYTRACE EQUIVALENCE PASS")


if __name__ == "__main__":
    main()
