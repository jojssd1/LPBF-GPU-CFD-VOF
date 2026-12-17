# -*- coding: utf-8 -*-
"""CPU vs Warp parity for curvature, CSF force, gradient, Hysing mu_cap, and Marangoni CSF."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.viscous import uniform_geometry
from lpbf_ops.curvature import curvature_lsq
from lpbf_ops.csf import csf_force
from lpbf_ops.operators import cell_gradient
from lpbf_ops.step import FlowParameters, marangoni_csf_faces
from lpbf_ops.forces_warp import (WARP_AVAILABLE, curvature_lsq_warp,
                                  smooth_clip_kappa_warp, csf_force_warp,
                                  cell_gradient_warp, hysing_mu_cap_warp,
                                  marangoni_csf_faces_warp)


def _field():
    nx, ny, nz = 12, 10, 8
    x = np.linspace(-1, 1, nx)[:, None, None]
    y = np.linspace(-1, 1, ny)[None, :, None]
    z = np.linspace(-1, 1, nz)[None, None, :]
    r = np.sqrt(x*x + y*y + z*z)
    return np.clip(0.5 - 2.0*(r - 0.4), 0.0, 1.0)


def test_forces_warp_parity():
    if not WARP_AVAILABLE:
        return
    phi3 = _field()
    dx = dy = dz = 5e-6
    kc = curvature_lsq(phi3, dx, dy, dz)
    kw = curvature_lsq_warp(phi3, dx, dy, dz)
    assert np.max(np.abs(kc - kw)) / max(np.max(np.abs(kc)), 1e-300) < 1e-12

    g = kc.copy()
    for _ in range(2):
        t = g.copy(); g[1:-1, :] = 0.5*t[1:-1, :] + 0.25*(t[2:, :] + t[:-2, :])
        t = g.copy(); g[:, 1:-1] = 0.5*t[:, 1:-1] + 0.25*(t[:, 2:] + t[:, :-2])
    k3_cpu = np.repeat(np.clip(g, -1/dx, 1/dx)[:, :, None], phi3.shape[2], axis=2)
    k3_warp = smooth_clip_kappa_warp(kc, dx, phi3.shape[2])
    assert np.max(np.abs(k3_cpu - k3_warp)) < 1e-12

    mesh = build_uniform(*phi3.shape, dx, dy, dz)
    f_cpu = csf_force(mesh, phi3.ravel(), k3_cpu.ravel(), 1.65)
    f_warp = csf_force_warp(mesh, phi3, k3_cpu, 1.65)
    assert np.max(np.abs(f_cpu - f_warp)) < 1e-12

    grad_cpu = cell_gradient(mesh, phi3.ravel())
    grad_warp = cell_gradient_warp(mesh, phi3.ravel())
    assert np.max(np.abs(grad_cpu - grad_warp)) / max(np.max(np.abs(grad_cpu)), 1e-300) < 1e-12

    mag = np.linalg.norm(grad_cpu, axis=1).reshape(phi3.shape)
    mask = (phi3 >= 0.05) & (mag > 1e-6)
    mu_cpu = np.where(mask, 0.5 * 1e-7 * 1.65 * mag, 0.0)
    mu_warp = hysing_mu_cap_warp(mesh, phi3, 0.5, 1e-7, 1.65)
    assert np.max(np.abs(mu_cpu - mu_warp)) / max(np.max(np.abs(mu_cpu)), 1e-300) < 1e-12


def test_marangoni_warp_parity():
    if not WARP_AVAILABLE:
        return
    phi3 = _field()
    nx, ny, nz = phi3.shape
    dx = dy = dz = 5e-6
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    geom = uniform_geometry(mesh)
    rng = np.random.default_rng(77)
    T3 = 1800.0 + 1200.0 * rng.uniform(0.0, 1.0, (nx, ny, nz))
    fl3 = np.clip((T3 - 1878.0) / (1928.0 - 1878.0), 0.0, 1.0)
    params = FlowParameters(rho=4100.0, mu=4e-3, dgamma_dT=-2.6e-4,
                            mushy_C=1e10, mushy_eps=1e-4, sigma=1.65)
    for normal_mode in ("height", "phi"):
        fc = marangoni_csf_faces(mesh, T3, phi3.ravel(), params, geom,
                                 mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50,
                                 normal_from=normal_mode, force_smooth=1)
        fw = marangoni_csf_faces_warp(mesh, T3, phi3.ravel(), params, geom,
                                      mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50,
                                      normal_from=normal_mode, force_smooth=1)
        for ax in range(3):
            scale = max(float(np.max(np.abs(fc[ax]))), 1e-30)
            rel_err = float(np.max(np.abs(fc[ax] - fw[ax]))) / scale
            assert rel_err < 1e-12, (normal_mode, ax, rel_err)


def main() -> int:
    if WARP_AVAILABLE:
        test_forces_warp_parity()
        test_marangoni_warp_parity()
    print("WARP FORCES PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
