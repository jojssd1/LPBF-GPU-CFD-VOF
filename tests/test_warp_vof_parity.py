# -*- coding: utf-8 -*-
"""CPU vs Warp parity for VOF, interface_normals, and GPU-resident PLIC."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.step_vof import vof_step
from lpbf_ops.plic_flux import interface_normals, plic_flux_step
from lpbf_ops.plic_vec import plic_volume_many
from lpbf_ops.vof_warp import (vof_step_warp, plic_flux_step_warp,
                               plic_volume_warp, interface_normals_warp,
                               WARP_AVAILABLE)


def _case():
    rng = np.random.default_rng(21)
    nx, ny, nz = 12, 10, 8
    phi = rng.uniform(0.05, 0.95, (nx, ny, nz))
    uf = np.full((nx + 1, ny, nz), 0.02)
    vf = np.full((nx, ny + 1, nz), 0.01)
    wf = np.full((nx, ny, nz + 1), -0.005)
    return phi, (uf, vf, wf)


def test_warp_vof_parity():
    if not WARP_AVAILABLE:
        return
    phi, (uf, vf, wf) = _case()
    for compression in (0.0, 0.5):
        cpu = vof_step(phi, uf, vf, wf, 1e-11, 1.0, 1.0, 1.0, compression=compression)
        gpu = vof_step_warp(phi, uf, vf, wf, 1e-11, 1.0, 1.0, 1.0, compression=compression)
        err = float(np.max(np.abs(cpu - gpu)))
        assert err < 1e-12, (compression, err)
        v0, v1 = phi.sum(), gpu.sum()
        assert abs(v1 - v0) / max(v0, 1e-30) < 1e-13


def test_interface_normals_warp_parity():
    if not WARP_AVAILABLE:
        return
    rng = np.random.default_rng(42)
    phi = rng.uniform(0.0, 1.0, (12, 10, 8))
    phi[0:3] = 0.0
    phi[-3:] = 1.0
    m_cpu = interface_normals(phi, 5e-6, 5e-6, 5e-6)
    m_gpu = interface_normals_warp(phi, 5e-6, 5e-6, 5e-6)
    err = float(np.max(np.abs(m_cpu - m_gpu)))
    assert err < 1e-12, err


def test_plic_volume_atomic():
    """Atomic parity: Warp _plic_volume vs CPU plic_volume_many, 10000 samples."""
    if not WARP_AVAILABLE:
        return
    rng = np.random.default_rng(991)
    n = rng.normal(size=(10000, 3))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    n[1000:2000, 0] = 0.0
    n[2000:3000, 2] = 0.0
    n[3000:4000, 1] = 0.0
    n[4000:5000, 1] = 0.0
    n[4000:5000, 2] = 0.0
    n[5000:6000, 0] = -np.abs(n[5000:6000, 0])
    n[6000:7000, 1] = -np.abs(n[6000:7000, 1])
    n[7000:8000, 2] = -np.abs(n[7000:8000, 2])
    n[8000:9000, 1] = 0.0
    n[8000:9000, 2] = 0.0
    alpha = rng.uniform(-0.2, 2.2, 10000)

    nrm = np.linalg.norm(n, axis=1)
    u = n / np.maximum(nrm[:, None], 1e-300)
    w = np.abs(u)
    a_off = np.abs(np.where(u < 0.0, u, 0.0)).sum(axis=1)
    a_scaled = alpha / np.maximum(nrm, 1e-300) + a_off
    ws = np.sort(w, axis=1)[:, ::-1]
    got = plic_volume_warp(ws, a_scaled)
    exp = plic_volume_many(n, alpha)
    err = float(np.max(np.abs(got - exp)))
    assert err < 1e-13, err


def test_warp_plic_parity():
    if not WARP_AVAILABLE:
        return
    phi, vel = _case()
    dt = 1e-6
    pc, gc = phi.copy(), phi.copy()
    v0 = float(phi.sum())
    for step in range(10):
        pc, _ = plic_flux_step(pc, vel, dt, (1.0, 1.0, 1.0),
                               reuse_normals=True, use_warp=False)
        gc, flx = plic_flux_step_warp(gc, vel, dt, (1.0, 1.0, 1.0),
                                      reuse_normals=True, return_fluxes=(step == 0))
        if step == 0:
            assert flx is not None and len(flx) == 3
        else:
            assert flx is None
        err = float(np.max(np.abs(pc - gc)))
        assert err < 1e-12, (step, err)
        assert abs(float(gc.sum()) - v0) / max(v0, 1e-30) < 1e-13


def main() -> int:
    if WARP_AVAILABLE:
        test_warp_vof_parity()
        test_interface_normals_warp_parity()
        test_plic_volume_atomic()
        test_warp_plic_parity()
    print("WARP VOF/PLIC PARITY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
