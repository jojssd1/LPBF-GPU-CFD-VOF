"""Single-phase degeneracy and balanced-pressure regressions on CUDA."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"src")]
from test_void_geometry import device, single
from test_void_hotspot import trace

wp = pytest.importorskip("warp")


@pytest.mark.parametrize("fraction", [1.e-35, 1.e-9, .04, .54])
def test_isolated_geometry(single, fraction):
    from lpbf_ops.vof_warp import void_plic_planes, void_surface_density
    field = np.zeros((7,7,7))
    field[3,3,3] = fraction
    p = device(field)
    grid = (*field.shape, 2., 3., 4.)
    planes = void_plic_planes(p, *grid, False)
    a = void_surface_density(p, planes, wp.zeros_like(p), *grid)
    assert a.numpy().sum()*24. == pytest.approx(52.*fraction**(2/3), rel=1.e-12, abs=0.)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_box_hit_and_miss(single, monkeypatch, precision):
    field = np.zeros((7,7,7))
    field[3,3,3] = .04
    for x in (3.5,3.05):
        q, _ = trace(monkeypatch, field, (x,3.5,6.9), dx=3.e-6, precision=precision, ell=1.)
        assert (q[3,3,3] > 0.) == (x == 3.5)


def test_capillary_gradient(single):
    from lpbf_ops.void_capillary import void_capillary_jump
    phi = np.array([0., .049, .05, .051, .45, .7, 1., 1., .01])
    idx = np.arange(len(phi)-1, dtype=np.int32)
    out = device(np.zeros(len(idx)))
    wp.launch(void_capillary_jump, dim=len(idx), inputs=[
        wp.from_numpy(idx, device="cuda"), wp.from_numpy(idx+1, device="cuda"),
        device(phi), device(np.full_like(phi, 2.)), out, wp.float64(1.52), wp.float64(.05)],
        device="cuda")
    expected = np.diff(1.52*2.*np.where(phi >= .05, phi, 0.))
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-15, rtol=1e-14)


@pytest.mark.parametrize("n", [24, 48])
def test_static_pressure_and_spurious_currents(n, monkeypatch):
    # Regression envelopes for this short manufactured case only.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from scripts import validate_void as check
    finally:
        sys.path.pop(0)
    for key in list(os.environ):
        if key.startswith("LPBF_"):
            monkeypatch.delenv(key)
    for key,value in check.ENV.items():
        monkeypatch.setenv("LPBF_"+key, str(value))
    monkeypatch.setattr(check, "wp", wp, raising=False)
    monkeypatch.setattr(check, "np", np, raising=False)
    monkeypatch.setattr(check, "threshold", .05, raising=False)
    run = check.dynamics(n)
    next(run)
    last = next(run)
    assert last["case"] == "static" and last["checks_ok"]
    assert abs(last["laplace_rel"]) < .03
    assert last["peak_velocity_error_ms"] < .04
