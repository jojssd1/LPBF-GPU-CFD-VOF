"""Check geometry lifetime across the complete resident single-phase step."""
from dataclasses import replace

import numpy as np
import pytest

from test_single_phase_void import build_state, gpu, single


def test_shared_step_planes(gpu, monkeypatch):
    from lpbf_ops import vof_warp
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters

    state = build_state(hot=True)
    state.flow_cfg = replace(state.flow_cfg, max_vof_cfl=.01)
    laser = RayTraceLaserParameters(120., 35e-6, y_symmetry=True)
    with pytest.raises(ValueError, match="symmetry"):
        state.step(5.e-8, replace(laser, y_symmetry=False), (32e-6, 0.))
    reconstruct = vof_warp.void_plic_planes
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[0])
        return reconstruct(*args, **kwargs)
    monkeypatch.setattr(vof_warp, "void_plic_planes", counted)
    for _ in range(2):
        calls.clear()
        d = state.step(5.e-8, laser, (32e-6, 0.))
        assert len(calls) == d["vof_substeps"]
        assert calls[0] is state.phi
        assert d["balance"]["evaporation_J"] > 0.
        assert abs(d["balance"]["heat_residual_J"]) < 1e-14
        grid = (*state.shape, state.dx, state.dy, state.dz)
        planes = reconstruct(state.phi_prev, *grid, True)
        expected = vof_warp.void_surface_density(
            state.phi_prev, planes, gpu.zeros_like(state.phi), *grid)
        np.testing.assert_array_equal(state._void_area.numpy(), expected.numpy())
