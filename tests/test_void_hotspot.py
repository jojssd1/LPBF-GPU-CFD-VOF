"""CUDA regressions for single-phase subcell geometry and enthalpy."""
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
        pytest.skip("resident CUDA solver required")
    monkeypatch.setenv("LPBF_SINGLE_PHASE_VOID", "1")
    monkeypatch.setenv("LPBF_PLUME_ATTEN_M", "0")


def device(a):
    return wp.from_numpy(np.asarray(a, dtype=np.float64).ravel().copy(), device="cuda:0")


def advect(phi, velocity, threshold, mirror):
    from lpbf_ops.vof_warp import plic_flux_step_device

    u = [device(v) for v in velocity]
    flux = [wp.zeros_like(v) for v in u]
    initial = device(phi)
    result = wp.zeros_like(initial)
    plic_flux_step_device(initial, result, u, flux, 1., 1., 1., 1., *phi.shape,
                          void_threshold=threshold, mirror_y=mirror, clip_output=False)
    return result.numpy().reshape(phi.shape), [
        f.numpy().reshape(v.shape) for f, v in zip(flux, velocity)]


@pytest.mark.parametrize("j", [0, 3])
@pytest.mark.parametrize("speed", [-0.15, 0.15])
def test_translation(j, speed):
    shape = (7, 7, 7)
    phi = np.zeros(shape)
    phi[3, j, 3] = 0.54
    vel = [np.zeros(np.array(shape) + e) for e in np.eye(3, dtype=int)]
    vel[0][1:-1] = speed
    result, flux = advect(phi, vel, .05, j == 0)
    expected = np.zeros(shape)
    expected[3, j, 3] = .54 * (1 - abs(speed))
    expected[3 + int(np.sign(speed)), j, 3] = .54 * abs(speed)
    np.testing.assert_allclose(result, expected, atol=1e-14)
    np.testing.assert_allclose(result - phi, -np.diff(flux[0], axis=0), atol=1e-14)


def test_symmetry_outflow_and_connected_interface():
    shape = (7, 7, 7)
    v = [np.zeros(np.array(shape) + e) for e in np.eye(3, dtype=int)]
    v[0][3, 0, 3], v[0][4, 0, 3] = .03, -.03
    v[2][3, 0, 3], v[2][3, 0, 4] = .03, -.03
    v[1][3, 1, 3] = .12
    phi = np.zeros(shape)
    phi[3, 0, 3] = .54
    result, flux = advect(phi, v, .05, True)
    assert flux[1][3, 0, 3] == 0.
    assert flux[1][3, 1, 3] > 0.
    assert result[3, 0, 3] < .54
    assert result.sum() == pytest.approx(.54, abs=1e-14)
    np.testing.assert_allclose(result - phi, -sum(np.diff(f, axis=i)
                               for i, f in enumerate(flux)), atol=1e-14)
    phi[:, :, :3] = 1.
    phi[:, :, 3] = .54
    v = [np.zeros_like(x) for x in v]
    v[0][1:-1] = .15
    new = advect(phi, v, .05, True)
    old = advect(phi, v, 0., False)
    np.testing.assert_allclose(new[0], old[0], atol=1e-13)
    for a, b in zip(new[1], old[1]):
        np.testing.assert_allclose(a, b, atol=1e-13)


def trace(monkeypatch, phi, origin, direction=(0., 0., -1.), ell=0., half=False,
          precision="fp64", max_bounces=12, dx=1.):
    from lpbf_ops import raytrace_laser as optics
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device

    def beam(*args, **kwargs):
        d = np.array(direction, dtype=float)
        return np.array([origin])*dx, np.array([d / np.linalg.norm(d)]), np.ones(1), 1.

    monkeypatch.setattr(optics, "build_gaussian_rays", beam)
    laser = optics.RayTraceLaserParameters(1., 1., beer_lambert_ell_m=ell*dx,
                                           y_symmetry=half, max_bounces=max_bounces)
    data = device(phi)
    q = wp.zeros_like(data)
    info = trace_keyhole_rays_device(data, None, q, *phi.shape, dx, dx, dx,
                                     3., 3., laser, precision=precision)
    tol = 2e-6 if precision == "fp32" else 2e-13
    assert info["energy_balance_error_W"] < tol
    a = q.numpy().reshape(phi.shape)*dx**3
    assert a.min() >= 0 and a[phi == 0].sum() == 0
    assert a.sum() == pytest.approx(info["first_bounce_power_W"] +
                                    info["multi_bounce_power_W"], abs=tol)
    return a, info


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_plane_crossing_and_no_self_hit(monkeypatch, precision):
    phi = np.zeros((7, 7, 7))
    phi[:, :, :3] = 1
    phi[:, :, 3] = .35
    # Enter through x=2. The exact crossing is at x=2.1, z=3.35.
    a, info = trace(monkeypatch, phi, (1.5, 3.5, 3.95), (1., 0., -1.), precision=precision)
    assert a[2, 3, 3] > 0 and np.count_nonzero(a) == 1
    assert info["max_bounces_observed"] == 1 and info["escaped_power_W"] > 0
    a, _ = trace(monkeypatch, phi, (1.5, 3.5, 3.95), (1., 0., 0.), precision=precision)
    assert not a.any()


def test_symmetry_and_threshold(monkeypatch):
    phi = np.zeros((7, 7, 7))
    phi[:, :, :3] = 1
    samples = []
    for ph in (.499999, .5, .500001):
        phi[:, :, 3] = ph
        a, _ = trace(monkeypatch, phi, (3.5, .25, 6.9), (0., -.5, -1.), .8, True)
        assert a[3, 1, 3] > 0
        b, _ = trace(monkeypatch, phi, (3.5, 2.75, 6.9), (0., -.5, -1.), .8)
        np.testing.assert_allclose(a.sum(axis=1), b.sum(axis=1), atol=1e-13)
        samples.append(a[3, 1, 3])
    assert np.max(np.abs(np.diff(samples))) < 1e-5


def test_thin_sheet_and_cutoff(monkeypatch):
    phi = np.zeros((7, 7, 9))
    # SI lengths matter for physical optical thickness. A 0.2-cell
    # film at 3 um pitch is opaque, a vanishing film transmits.
    phi[:, :, :2] = 1.
    phi[:, :, 6] = 1e-10
    a, _ = trace(monkeypatch, phi, (3.5, 3.5, 8.9), ell=.8, dx=3.e-6)
    assert 0 < a[3, 3, 6] < 1e-6
    assert a[:, :, :2].sum() > .1
    phi[:, :, 6] = .2
    a, info = trace(monkeypatch, phi, (3.5, 3.5, 8.9), ell=5., dx=3.e-6)
    assert a[3, 3, 6] > .1 and a[:, :, :2].sum() < 1e-8
    _, limited = trace(monkeypatch, phi, (3.5, 3.5, 8.9), ell=.8, max_bounces=1, dx=3.e-6)
    assert limited["cutoff_power_W"] > 0 and limited["escaped_power_W"] == 0


def test_steep_keyhole_wall_no_staircase_retroreflection(monkeypatch):
    """A vertical ray hitting an exposed horizontal PLIC staircase ledge on a steep
    (and slightly overhanging) keyhole wall must reflect downward into the cavity
    for multiple reflections rather than retro-reflecting 180 deg straight up."""
    nx, ny, nz = 15, 7, 24
    phi = np.ones((nx, ny, nz), dtype=float)
    # Carve a narrow steep keyhole: rear wall at i=4, front wall tilts from x=9.0 (top) to x=7.2 (bottom)
    for k in range(4, nz):
        x_hi = 7.2 + 1.8 * (k - 4) / (nz - 5)
        if k == 14:
            x_hi = 7.55  # slight overhang: cell (7, *, 15) is void (phi=0), cell (7, *, 14) is phi=0.45
        for i in range(4, nx):
            if i < int(x_hi):
                phi[i, :, k] = 0.0
            elif i == int(x_hi):
                phi[i, :, k] = float(np.clip(1.0 - (x_hi - i), 0.0, 1.0))
    # Ray drops at x=7.85 directly onto the exposed horizontal top face of partial cell (7, 3, 14)
    a, info = trace(monkeypatch, phi, (7.85, 3.5, 23.8), (0., 0., -1.),
                    ell=0.5, max_bounces=16, dx=4.0e-6)
    assert info["energy_balance_error_W"] < 2e-13
    # Must penetrate deep into the keyhole (k < 12) via multiple reflections instead of 1-bounce escape
    assert info["max_bounces_observed"] >= 3
    assert info["effective_absorptivity"] > 0.70, f"Staircase retro-reflection lost power: {info}"
    assert a[:, :, :12].sum() > 0.15, f"Deep keyhole starved of power: deep={a[:, :, :12].sum()}"


def test_enthalpy_round_trip_cooling_and_legacy():
    from lpbf_ops.two_fluid_thermal import _tf_E_to_T_kernel, _tf_build_Hm_Hg_kernel

    H = device([0, 4000, 12000])
    T = device([300, 3150, 6000])
    p = np.array([0., .54, 1., .8])
    hm = device(p)
    hg = device(p)
    out = device(p)
    init = np.array([6500., 7000., 7500., 275.])
    for target in (init, np.full_like(p, 5500.)):
        wp.launch(_tf_build_Hm_Hg_kernel, dim=len(p), inputs=[
            device(target), H, wp.float64(300.), wp.float64(1./2850), 3, wp.float64(.2),
            hm, hg, len(p), 1], device="cuda")
        energy = p * hm.numpy() + (1-p) * hg.numpy()
        for extend in (1, 0):
            wp.launch(_tf_E_to_T_kernel, dim=len(p), inputs=[
                device(energy), device(p), H, T, wp.float64(.2), out, len(p), 3, extend], device="cuda")
            expected = target if extend else np.clip(target, 300., 6000.)
            np.testing.assert_allclose(out.numpy(), expected, atol=1e-9, rtol=0)
