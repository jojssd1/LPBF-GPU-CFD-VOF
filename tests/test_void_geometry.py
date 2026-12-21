"""Resident single-phase interface and detached transport regressions."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
wp = pytest.importorskip("warp")


@pytest.fixture(autouse=True)
def single(monkeypatch):
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA required")
    for key, value in {"SINGLE_PHASE_VOID": "1", "PLUME_ATTEN_M": "0",
                       "OPT_TEMP_DRUDE": "0", "CELL_ALIGNED_RAYS": "1",
                       "RAY_SUBCELL": "2"}.items():
        monkeypatch.setenv("LPBF_" + key, value)


def device(x):
    return wp.from_numpy(np.asarray(x, dtype=np.float64).flatten(), device="cuda:0")


@pytest.mark.parametrize("fraction", [0., .03, .5, .95, 1.])
def test_surface_area(fraction):
    from lpbf_ops.vof_warp import void_plic_planes, _void_surface_density
    phi = np.zeros((7, 7, 7))
    dx = (2., 3., 4.)
    for backed in [True, False]:
        phi[:, :, :3] = float(backed)
        phi[:, :, 3] = fraction
        p = device(phi)
        area = wp.zeros_like(p)
        m, a = void_plic_planes(p, *phi.shape, *dx, True)
        wp.launch(_void_surface_density, dim=phi.size, inputs=[
            p, m, a, area, *phi.shape, *map(wp.float64, dx)], device="cuda")
        total = area.numpy().reshape(phi.shape).sum(axis=2)*dx[2]
        expected = 1. if backed else (2. if fraction else 0.)
        np.testing.assert_allclose(total, expected, atol=1.e-10)


@pytest.mark.parametrize("angle", [0., 37.])
def test_film_against_complex_amplitudes(monkeypatch, angle):
    from lpbf_ops import raytrace_laser as op
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device
    h = 3.e-6
    theta = np.deg2rad(angle)
    c = np.cos(theta)
    N = 3.5+3j
    u = np.sqrt(N*N-np.sin(theta)**2)
    rs = (c-u)/(c+u)
    rp = (N*N*c-u)/(N*N*c+u)
    def beam(*args, **kwargs):
        return (np.array([[2.5, 3.5, 8.9]])*h,
                np.array([[np.sin(theta), 0., -c]]), np.ones(1), 1.)
    monkeypatch.setattr(op, "build_gaussian_rays", beam)
    for f in (.001, .01, .262004, .333332, .333334):
        e = np.exp(2j*np.pi*u*h*f/1070e-9)
        target = 1.
        for r in (rs, rp):
            target -= .5*(abs(r*(1-e**2)/(1-r*r*e**2))**2 +
                           abs((1-r*r)*e/(1-r*r*e**2))**2)
        phi = np.zeros((9, 7, 9))
        phi[:, :, 6] = f
        p = device(phi)
        q = wp.zeros_like(p)
        for ell in (0., 1.e-6, 3.e-6):
            laser = op.RayTraceLaserParameters(1., h, n_refract=N.real, k_extinct=N.imag,
                                               wavelength_nm=1070., beer_lambert_ell_m=ell)
            met = trace_keyhole_rays_device(p, None, q, *phi.shape, h, h, h, 0., 0., laser)
            assert met["energy_balance_error_W"] < 1.e-12
            assert met["first_bounce_power_W"] == pytest.approx(target, abs=1.e-9)
            assert q.numpy().sum()*h**3 == pytest.approx(target, abs=1.e-9)


@pytest.mark.parametrize("axis", range(3))
def test_detached_transport(axis):
    from lpbf_ops.gpu_resident import _void_transport_faces, _void_carry_velocity
    from lpbf_ops.vof_warp import plic_flux_step_device
    shape = (13, 13, 13)
    phi = np.zeros(shape)
    phi[4, 4, 4] = .04
    p = device(phi)
    v = np.zeros((phi.size, 3))
    v[phi.ravel() > 0, axis] = .2
    vel = wp.from_numpy(v, dtype=wp.vec3d, device="cuda:0")
    u = [device(np.zeros(np.array(shape)+e)) for e in np.eye(3, dtype=int)]
    flux = [wp.zeros_like(a) for a in u]
    for step in range(5):
        for a in u:
            a.zero_()
        wp.launch(_void_transport_faces, dim=phi.size, inputs=[
            p, vel, *u, *shape, wp.float64(.05)], device="cuda")
        out = wp.zeros_like(p)
        plic_flux_step_device(p, out, u, flux, 1., 1., 1., 1., *shape, void_threshold=.05)
        nxt = wp.zeros_like(vel)
        wp.launch(_void_carry_velocity, dim=phi.size, inputs=[
            out, vel, nxt, *flux, 13, 13], device="cuda")
        vel, p = nxt, out
    result = p.numpy().reshape(shape)
    assert result.min() >= 0
    assert result.sum() == pytest.approx(.04, abs=1.e-14)
    assert (np.indices(shape)[axis]*result).sum()/.04 == pytest.approx(5., abs=1.e-12)
