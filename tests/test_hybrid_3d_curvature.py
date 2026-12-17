# -*- coding: utf-8 -*-
"""Unit and CPU/GPU parity tests for hybrid 3D overhang curvature and 3x3x3 spatter guard."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.curvature import curvature_psd, curvature_psd_hybrid, extract_main_height_and_overhang
from lpbf_ops.forces_warp import (
    _DEV,
    WARP_AVAILABLE,
    curvature_device,
    curvature_psd_hybrid_warp,
    curvature_psd_warp,
    smooth_clip_kappa_warp,
)
from lpbf_ops.recoil import recoil_csf_lit_flat
from lpbf_ops.recoil_warp import recoil_csf_lit_flat_warp


def _make_pool_with_floating_sphere(mirror_y: bool):
    """Flat pool (k < 30) + floating sphere R=3*dx 4 cells above pool."""
    dx = dy = dz = 3.0e-6
    nx, ny, nz = 24, 24, 48
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :30] = 1.0

    # Sphere center: 4 cells above k=29 -> k_c = 34 + 3 = 37 (gap at k=30..33)
    xc = 12.0
    yc = 0.0 if mirror_y else 12.0
    zc = 37.0
    r_cells = 3.0
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    dist = np.sqrt((ii - xc) ** 2 + (jj - yc) ** 2 + (kk - zc) ** 2)
    sphere = np.clip(0.5 + (r_cells - dist), 0.0, 1.0)
    phi = np.maximum(phi, sphere)
    return phi, dx, dy, dz, int(xc), int(yc), int(zc), r_cells


def test_floating_sphere_above_flat_pool():
    for mirror_y in (False, True):
        phi, dx, dy, dz, xc, yc, zc, r_cells = _make_pool_with_floating_sphere(mirror_y=mirror_y)
        h_main, k_gap, oh_raw = extract_main_height_and_overhang(phi, dz)
        assert np.allclose(h_main, 30.0 * dz, atol=1e-18), f"h_main contaminated (mirror_y={mirror_y})"
        has_oh_col = np.any(oh_raw > 0, axis=2)
        assert np.all(k_gap[has_oh_col] == 30), f"k_gap expected 30 under overhang"
        assert np.all(k_gap[~has_oh_col] == phi.shape[2]), f"k_gap expected nz without overhang"
        assert np.any(oh_raw[:, :, 34:] == 1)

        k3 = curvature_psd_hybrid(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y, mode="psd")

        # Directly below the floating sphere (k < 30), main pool must remain strictly flat
        sub_pool = k3[xc - 3 : xc + 4, max(0, yc - 3) : yc + 4, :30]
        max_pool_k = float(np.max(np.abs(sub_pool)))
        assert max_pool_k < 1e-12, f"main pool below sphere polluted: max|k|={max_pool_k}"

        # Droplet interface + 1-cell gas halo should have positive curvature ~ +2/R
        k_expected = 2.0 / (r_cells * dx)
        droplet_region = k3[xc - 4 : xc + 5, max(0, yc - 4) : yc + 5, zc - 4 : zc + 5]
        max_drop_k = float(np.max(droplet_region))
        # On the outer 1-cell shell of the sphere, kappa > 0
        assert max_drop_k > 0.1 * k_expected, (
            f"floating sphere curvature too small (mirror_y={mirror_y}): "
            f"max={max_drop_k:.3e}, expected ~{k_expected:.3e}"
        )
        # No NaN/Inf and clipped within [-1/dx, 1/dx]
        assert np.all(np.isfinite(k3))
        assert float(np.max(np.abs(k3))) <= 1.0 / dx + 1e-9

        if WARP_AVAILABLE:
            k3_gpu = curvature_psd_hybrid_warp(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y, mode="psd")
            rel = float(np.max(np.abs(k3 - k3_gpu))) / max(1.0, float(np.max(np.abs(k3))))
            assert rel < 1e-13, f"floating sphere CPU/GPU mismatch (mirror_y={mirror_y}): rel={rel:.3e}"


def test_single_valued_keyhole_zero_diff():
    dx = dy = dz = 3.0e-6
    nx, ny, nz = 24, 20, 32
    ii, jj, kk = np.meshgrid(
        np.arange(nx, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nz, dtype=np.float64),
        indexing="ij",
    )
    # Deep single-valued keyhole depression (monotonically transitions from metal to gas)
    r2 = ((ii - 12.0) / 3.0) ** 2 + (jj / 3.0) ** 2
    z_surf = 22.0 - 12.0 * np.exp(-0.5 * r2)
    phi = np.clip(z_surf - kk, 0.0, 1.0)

    for mirror_y in (False, True):
        k2_ref = curvature_psd(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y)
        k2_ref = np.clip(k2_ref, -1.0 / dx, 1.0 / dx)
        k3_ref = np.repeat(k2_ref[:, :, None], nz, axis=2)

        k3_hyb = curvature_psd_hybrid(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y, mode="psd")
        diff_cpu = float(np.max(np.abs(k3_hyb - k3_ref)))
        assert diff_cpu == 0.0, f"CPU single-valued diff={diff_cpu}"

        if WARP_AVAILABLE:
            import warp as wp

            phi_w = wp.array(np.ascontiguousarray(phi, dtype=np.float64).reshape(-1), dtype=wp.float64, device=_DEV)
            k_on = wp.zeros(nx * ny * nz, dtype=wp.float64, device=_DEV)
            k_off = wp.zeros(nx * ny * nz, dtype=wp.float64, device=_DEV)
            curvature_device(phi_w, k_on, dx, dy, dz, nx, ny, nz, passes=2, mode="psd", mirror_y=mirror_y, hybrid_3d=True)
            curvature_device(phi_w, k_off, dx, dy, dz, nx, ny, nz, passes=2, mode="psd", mirror_y=mirror_y, hybrid_3d=False)
            diff_gpu = float(np.max(np.abs(k_on.numpy() - k_off.numpy())))
            assert diff_gpu == 0.0, f"GPU hybrid_3d=True vs False single-valued diff={diff_gpu}"


def test_cpu_gpu_parity_hybrid_and_recoil_guard():
    if not WARP_AVAILABLE:
        print("WARP_AVAILABLE=False, skipping GPU parity assertions")
        return

    for mirror_y in (False, True):
        phi, dx, dy, dz, _, _, _, _ = _make_pool_with_floating_sphere(mirror_y=mirror_y)
        k_cpu = curvature_psd_hybrid(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y, mode="psd")
        k_gpu = curvature_psd_hybrid_warp(phi, dx, dy, dz, pre=1, post=2, mirror_y=mirror_y, mode="psd")
        denom = max(1.0, float(np.max(np.abs(k_cpu))))
        rel = float(np.max(np.abs(k_cpu - k_gpu))) / denom
        assert rel < 1e-13, f"curvature_psd_hybrid parity failed (mirror_y={mirror_y}): rel={rel:.3e}"

    # Recoil 3x3x3 spatter guard parity + small isolated droplet suppression
    dx = dy = dz = 3.0e-6
    nx, ny, nz = 20, 16, 28
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :14] = 1.0
    # Hot isolated 4-cell fragment (vol27 = 4.0 < 7.0) at k=20
    phi[10, 8, 20] = 1.0
    phi[11, 8, 20] = 1.0
    phi[10, 9, 20] = 1.0
    phi[11, 9, 20] = 1.0

    fl = phi.copy()
    T3 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T3[:, :, 13] = 3300.0  # hot main pool surface
    T3[10:12, 8:10, 20] = 4200.0  # superheated airborne micro-droplet

    old_val = os.environ.get("LPBF_SPATTER_GUARD_MIN_VOL")
    try:
        os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"
        f_cpu, p_cpu = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l=7400.0, rho_g=1.2)
        f_gpu, p_gpu = recoil_csf_lit_flat_warp(mesh, T3, phi, fl, rho_l=7400.0, rho_g=1.2)

        denom_f = max(1.0, float(np.max(np.abs(f_cpu))))
        rel_f = float(np.max(np.abs(f_cpu - f_gpu))) / denom_f
        rel_p = abs(p_cpu - p_gpu) / max(1.0, abs(p_cpu))
        assert rel_f < 1e-13, f"recoil spatter guard force parity failed: rel={rel_f:.3e}"
        assert rel_p < 1e-13, f"recoil spatter guard p_max parity failed: rel={rel_p:.3e}"

        # Check that the 4-cell droplet produces zero vertical recoil force around k=20
        fz_3d = f_cpu[-nx * ny * (nz - 1) :].reshape(nx, ny, nz - 1)
        droplet_fz = float(np.max(np.abs(fz_3d[9:13, 7:11, 18:22])))
        assert droplet_fz == 0.0, f"4-cell droplet recoil not suppressed: max|fz|={droplet_fz}"
        pool_fz = float(np.max(np.abs(fz_3d[:, :, 12:15])))
        assert pool_fz > 0.0, "main pool recoil was unexpectedly zeroed"
    finally:
        if old_val is None:
            os.environ.pop("LPBF_SPATTER_GUARD_MIN_VOL", None)
        else:
            os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = old_val


if __name__ == "__main__":
    test_floating_sphere_above_flat_pool()
    print("PASS: test_floating_sphere_above_flat_pool")
    test_single_valued_keyhole_zero_diff()
    print("PASS: test_single_valued_keyhole_zero_diff")
    test_cpu_gpu_parity_hybrid_and_recoil_guard()
    print("PASS: test_cpu_gpu_parity_hybrid_and_recoil_guard")
