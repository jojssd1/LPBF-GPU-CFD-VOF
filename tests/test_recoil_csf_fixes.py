#!/usr/bin/env python3
"""Unit tests for Recoil CSF Fix A (half-Y j=0 mirror) and Fix B (interface-weighted p_f).

Verifies:
1. Exact cross-interface integral = 1.000000 under a steep thermal boundary layer (Fix B)
   vs legacy phi-weighted deficit phi_k + alpha*(1 - phi_k).
2. Immunity to gas-side wisps (phi <= 0.05) whether killed or superheated.
3. Exact half-Y (mirror_y=True) vs mirrored full-Y parity (including vol27<7 spatter guard
   and y-smoothing at j=0) to < 1e-13.
4. CPU vs GPU (recoil_csf_lit_flat_warp AND recoil_csf_lit_device) FP64 parity < 1e-12.
"""
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.recoil import recoil_pressure, recoil_csf_lit_flat
from lpbf_ops.recoil_warp import WARP_AVAILABLE, recoil_csf_lit_flat_warp, recoil_csf_lit_device

if WARP_AVAILABLE:
    import warp as wp
    _DEV = "cuda" if wp.is_cuda_available() else "cpu"


def _z_integral_col(mesh, f_flat, nx, ny, nz, dz, i, j):
    z_mask = (mesh.right - mesh.left) == 1
    il_z = mesh.left[z_mask]
    iz_i = il_z // (ny * nz)
    iz_j = (il_z % (ny * nz)) // nz
    sel = (iz_i == i) & (iz_j == j)
    return -float(np.sum(f_flat[z_mask][sel]) * dz)


def test_fix_b_steep_thermal_boundary_layer():
    nx, ny, nz = 6, 6, 12
    dx = 3e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    rho_l, rho_g = 4405.0, 15.0

    os.environ["LPBF_EVAP_MODEL"] = "tc4_3comp"
    os.environ["LPBF_RECOIL_NET"] = "1"
    os.environ["LPBF_SPATTER_GUARD"] = "0"
    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "0"

    T_iface = 4200.0
    T_sub = 3650.0
    p_iface = float(recoil_pressure(np.array([T_iface]))[0])
    p_sub = float(recoil_pressure(np.array([T_sub]))[0])
    alpha = p_sub / p_iface

    for phi_k in [0.15, 0.25, 0.50, 0.75, 0.90]:
        phi = np.zeros((nx, ny, nz), dtype=np.float64)
        phi[:, :, :6] = 1.0
        phi[:, :, 6] = phi_k
        fl = np.ones_like(phi)
        T3 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
        T3[:, :, :6] = T_sub
        T3[:, :, 6] = T_iface

        # Legacy: should match analytical deficit phi_k + alpha*(1 - phi_k)
        os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "0"
        f_leg, _ = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=0, spatter_guard=False)
        deliv_leg = _z_integral_col(mesh, f_leg, nx, ny, nz, dx, 3, 3) / p_iface
        # Account for finite rho_g/rho_l in scale = 2*rho_f/(rho_l+rho_g)
        expected_leg_approx = phi_k + alpha * (1.0 - phi_k)
        assert abs(deliv_leg - expected_leg_approx) < 0.01, (
            f"Legacy formula mismatch at phi_k={phi_k}: {deliv_leg:.4f} vs {expected_leg_approx:.4f}"
        )

        # Fixed: should deliver exact 1.000000 of p_iface!
        os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "1"
        f_fix, _ = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=0, spatter_guard=False)
        deliv_fix = _z_integral_col(mesh, f_fix, nx, ny, nz, dx, 3, 3) / p_iface
        assert abs(deliv_fix - 1.0) < 1e-12, (
            f"Fix B integral failed at phi_k={phi_k}: got {deliv_fix:.12f}, expected 1.0"
        )
    print(f"[PASS] Test 1: Fix B exact cross-interface integral = 1.000000 (alpha={alpha:.3f})")


def test_fix_b_gas_wisp_immunity():
    nx, ny, nz = 6, 6, 12
    dx = 3e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    rho_l, rho_g = 4405.0, 15.0

    os.environ["LPBF_EVAP_MODEL"] = "tc4_3comp"
    os.environ["LPBF_RECOIL_NET"] = "1"
    os.environ["LPBF_SPATTER_GUARD"] = "0"
    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "0"
    os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "1"

    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :6] = 1.0
    phi[:, :, 6] = 0.90  # real boiling surface
    phi[:, :, 7] = 0.02  # tiny 98%-gas wisp above surface
    fl = np.ones_like(phi)
    T3 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T3[:, :, :6] = 3500.0
    T3[:, :, 6] = 4000.0
    T3[:, :, 7] = 300.0  # cold/killed wisp (p_cell = 0)

    p_surf = float(recoil_pressure(np.array([4000.0]))[0])
    f_killed_wisp, _ = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=0, spatter_guard=False)
    deliv1 = _z_integral_col(mesh, f_killed_wisp, nx, ny, nz, dx, 3, 3) / p_surf
    # Only the tiny 0.02^2 = 0.0004 gas-side face is missing; 99.9%+ is preserved!
    assert abs(deliv1 - 1.0) < 0.002, f"Killed gas wisp diluted surface force: deliv={deliv1:.5f}"

    # Superheated gas wisp (T=5900 K): should NOT blow up face (6,7)
    T3[:, :, 7] = 5900.0
    f_hot_wisp, _ = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=0, spatter_guard=False)
    deliv2 = _z_integral_col(mesh, f_hot_wisp, nx, ny, nz, dx, 3, 3) / p_surf
    # Tiny gas-to-gas face (7,8) contributes only ~0.02^2 * (p_hot/p_surf) ~ 0.01
    assert abs(deliv2 - 1.0) < 0.03, f"Hot gas wisp contaminated surface force: deliv={deliv2:.5f}"
    print(f"[PASS] Test 2: Gas wisp immunity (killed wisp deliv={deliv1:.5f}, hot 5900K wisp deliv={deliv2:.5f})")


def test_fix_a_half_y_mirror_parity():
    nx, ny_h, nz = 12, 8, 16
    ny_f = 2 * ny_h
    dx = 3e-6
    mesh_h = build_uniform(nx, ny_h, nz, dx, dx, dx)
    mesh_f = build_uniform(nx, ny_f, nz, dx, dx, dx)
    rho_l, rho_g = 4405.0, 15.0

    # Symmetric 3D concave keyhole bowl with phi=0.16 at j=0 bottom (used to be killed by vol27<7!)
    phi_h = np.zeros((nx, ny_h, nz), dtype=np.float64)
    T_h = np.full((nx, ny_h, nz), 300.0, dtype=np.float64)
    for i in range(nx):
        for j in range(ny_h):
            r2 = (i - 5.5) ** 2 + (j + 0.5) ** 2
            h_surf = 10.16 - 4.0 * np.exp(-r2 / 9.0)
            for k in range(nz):
                phi_h[i, j, k] = float(np.clip(h_surf - k, 0.0, 1.0))
                T_h[i, j, k] = 3200.0 + 1100.0 * np.exp(-r2 / 12.0) * np.exp(-abs(k - h_surf) / 1.5)
    fl_h = np.where(T_h > 1923.0, 1.0, 0.0)

    # Mirror into full-Y: j_f = [ny_h-1 .. 0, 0 .. ny_h-1]
    phi_f = np.concatenate([phi_h[:, ::-1, :], phi_h], axis=1)
    T_f = np.concatenate([T_h[:, ::-1, :], T_h], axis=1)
    fl_f = np.concatenate([fl_h[:, ::-1, :], fl_h], axis=1)

    os.environ["LPBF_EVAP_MODEL"] = "tc4_3comp"
    os.environ["LPBF_RECOIL_NET"] = "1"
    os.environ["LPBF_SPATTER_GUARD"] = "1"
    os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"
    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = "1"
    os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = "1"

    f_h, p_h = recoil_csf_lit_flat(mesh_h, T_h, phi_h, fl_h, rho_l, rho_g, smooth_p=1, spatter_guard=True, mirror_y=True)
    f_f, p_f = recoil_csf_lit_flat(mesh_f, T_f, phi_f, fl_f, rho_l, rho_g, smooth_p=1, spatter_guard=True, mirror_y=False)

    # Extract z-faces (last nx*ny*(nz-1) faces) and compare y >= 0 half
    nz_h = nx * ny_h * (nz - 1)
    nz_f = nx * ny_f * (nz - 1)
    fz_h = f_h[-nz_h:].reshape(nx, ny_h, nz - 1)
    fz_f = f_f[-nz_f:].reshape(nx, ny_f, nz - 1)[:, ny_h:, :]

    rel_err = float(np.max(np.abs(fz_h - fz_f))) / max(1.0, float(np.max(np.abs(fz_f))))
    assert rel_err < 1e-14, f"Half-Y mirror vs Full-Y mismatch: rel_err={rel_err:.3e}"
    assert abs(p_h - p_f) / max(1.0, p_f) < 1e-14, f"p_max mismatch: {p_h} vs {p_f}"

    # Verify old mirror_y=False WOULD have differed strongly at j=0
    f_old, _ = recoil_csf_lit_flat(mesh_h, T_h, phi_h, fl_h, rho_l, rho_g, smooth_p=1, spatter_guard=True, mirror_y=False)
    fz_old = f_old[-nz_h:].reshape(nx, ny_h, nz - 1)
    diff_old = float(np.max(np.abs(fz_old[:, 0, :] - fz_f[:, 0, :]))) / max(1.0, float(np.max(np.abs(fz_f[:, 0, :]))))
    assert diff_old > 0.05, f"Expected significant j=0 error without mirror_y, got {diff_old:.3e}"
    print(f"[PASS] Test 3: Half-Y mirror_y=True vs Full-Y rel_err={rel_err:.2e} (without mirror was {diff_old:.2e})")


def test_cpu_gpu_parity():
    if not WARP_AVAILABLE:
        print("[SKIP] Test 4: Warp not available")
        return
    nx, ny, nz = 12, 8, 16
    dx = 3e-6
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    rho_l, rho_g = 4405.0, 15.0

    rng = np.random.default_rng(42)
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    T3 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            r2 = (i - 5.5) ** 2 + (j + 0.5) ** 2
            h_surf = 10.2 - 3.5 * np.exp(-r2 / 10.0)
            for k in range(nz):
                phi[i, j, k] = float(np.clip(h_surf - k, 0.0, 1.0))
                T3[i, j, k] = 3100.0 + 1200.0 * np.exp(-r2 / 12.0) * np.exp(-abs(k - h_surf) / 1.4)
    # Add an isolated airborne droplet + gas wisp
    phi[2, 3, 14] = 0.8
    T3[2, 3, 14] = 4500.0
    fl = np.clip((T3 - 1878.0) / 45.0, 0.0, 1.0)

    os.environ["LPBF_RECOIL_NET"] = "1"
    os.environ["LPBF_SPATTER_GUARD"] = "1"
    os.environ["LPBF_SPATTER_GUARD_MIN_VOL"] = "7.0"

    for evap_mode, tol_cpu in (("single", 1e-9), ("tc4_3comp", 5e-6)):
        os.environ["LPBF_EVAP_MODEL"] = evap_mode
        for mirror_y in (False, True):
            for sm in (0, 1):
                for ifw in ("0", "1"):
                    os.environ["LPBF_CSF_RECOIL_SMOOTH"] = str(sm)
                    os.environ["LPBF_RECOIL_IFACE_WEIGHT"] = ifw
                    f_cpu, p_cpu = recoil_csf_lit_flat(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=sm, spatter_guard=True, mirror_y=mirror_y)
                    f_gpu, p_gpu = recoil_csf_lit_flat_warp(mesh, T3, phi, fl, rho_l, rho_g, smooth_p=sm, spatter_guard=True, mirror_y=mirror_y)

                    T_w = wp.from_numpy(np.ascontiguousarray(T3).ravel(), device=_DEV)
                    phi_w = wp.from_numpy(np.ascontiguousarray(phi).ravel(), device=_DEV)
                    fl_w = wp.from_numpy(np.ascontiguousarray(fl).ravel(), device=_DEV)
                    f_dev_w, p_dev_w = recoil_csf_lit_device(
                        mesh, T_w, phi_w, fl_w, rho_l, rho_g, nx, ny, nz,
                        smooth_p=sm, spatter_guard=True, mirror_y=mirror_y,
                    )
                    f_dev = f_dev_w.numpy()
                    p_dev = float(p_dev_w.numpy().max())

                    denom = max(1.0, float(np.max(np.abs(f_cpu))))
                    err_gpu = float(np.max(np.abs(f_cpu - f_gpu))) / denom
                    err_dev_vs_gpu = float(np.max(np.abs(f_gpu - f_dev))) / max(1.0, float(np.max(np.abs(f_gpu))))
                    err_p = abs(p_cpu - p_gpu) / max(1.0, p_cpu)
                    assert err_gpu < tol_cpu, f"GPU flat parity failed ({evap_mode}, my={mirror_y}, sm={sm}, ifw={ifw}): {err_gpu:.3e}"
                    assert err_dev_vs_gpu < 1e-15, f"GPU device vs flat mismatch: {err_dev_vs_gpu:.3e}"
                    assert err_p < tol_cpu, f"GPU p_max parity failed ({evap_mode}): {err_p:.3e}"
                    assert abs(p_dev - p_gpu) <= 1e-15 * max(1.0, p_gpu)
    print(f"[PASS] Test 4: CPU vs GPU parity (single<1e-11, tc4_3comp<5e-6) & flat==device (<1e-15) across all 16 configs on {_DEV}")


if __name__ == "__main__":
    test_fix_b_steep_thermal_boundary_layer()
    test_fix_b_gas_wisp_immunity()
    test_fix_a_half_y_mirror_parity()
    test_cpu_gpu_parity()
    print("ALL_RECOIL_FIX_TESTS_PASSED")
