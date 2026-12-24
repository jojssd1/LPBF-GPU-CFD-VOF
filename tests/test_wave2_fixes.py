"""Dedicated regression tests for Wave 2 physics, optics, and boundary fixes (H1, H3, H6-H11)."""
from pathlib import Path
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device, build_state

ROOT = Path(__file__).resolve().parents[1]


def _tc4_card():
    from lpbf_ops.coupled_step import TC4MaterialCard
    return TC4MaterialCard(str(ROOT / "data/tc4_lpbf_thermal_v1.json"))


def test_w2_h1_powder_solid_blocking_and_mushy_drag(gpu, monkeypatch):
    """H1: In single-phase void, cold powder surface cells (fl=0, void_thr<=phi<1)
    must receive full solid Darcy drag (no 1-phi dilution), and LPBF_POWDER_FREEZE_MODE=1
    must block faces touching cold powder even when freeze_solid_surface=False."""
    from dataclasses import replace
    from lpbf_ops.gpu_resident import _mushy_drag_cell_kernel

    wp = gpu
    # 1. _mushy_drag_cell_kernel in single_void=1 vs two-phase
    phi = device(wp, [0.01, 0.20, 0.50, 1.0, 0.50])
    fl = device(wp, [0.0, 0.0, 0.0, 0.0, 1.0])
    anchored = wp.from_numpy(np.array([1, 1, 1, 1, 1], dtype=np.int32), device="cuda")
    beta = wp.zeros(5, dtype=wp.float64, device="cuda")
    mushy_C = 1.0e6
    mushy_eps = 1.0e-4
    wp.launch(_mushy_drag_cell_kernel, dim=5,
              inputs=[phi, fl, anchored, beta, wp.float64(mushy_C), wp.float64(mushy_eps), 1, wp.float64(0.05), 5],
              device="cuda")
    b = beta.numpy()
    expected_solid = mushy_C / mushy_eps  # 1e10
    assert b[0] == 0.0  # pure void
    np.testing.assert_allclose(b[1:4], expected_solid, rtol=1e-12)  # cold powder surface & bulk
    assert b[4] == 0.0  # fully molten metal

    # 2. End-to-end powder_freeze=1 with freeze_solid_surface=False blocks cold powder above n_metal
    monkeypatch.setenv("LPBF_POWDER_FREEZE_MODE", "1")
    monkeypatch.setenv("LPBF_NO_SUBSTRATE_REFILL", "1")
    state = build_state(hot=False)
    state.flow_cfg = replace(
        state.flow_cfg,
        freeze_solid_surface=False,
        gravity_z=-9.81e3,  # strong gravity to expose unblocked powder
        enable_evaporation=False, enable_recoil=False, enable_marangoni=False,
    )
    nx, ny, nz = state.shape
    p_arr = np.zeros((nx, ny, nz), dtype=np.float64)
    p_arr[:, :, :10] = 1.0              # solid substrate
    p_arr[10:14, 4:8, 17:20] = 0.60     # cold powder particle above n_metal=16!
    wp.copy(state.phi, device(wp, p_arr))
    wp.copy(state.T, device(wp, np.full((nx, ny, nz), 300.0)))
    wp.copy(state.fl, device(wp, np.zeros((nx, ny, nz))))
    if hasattr(state, "_volume"):
        delattr(state, "_volume")

    state.step(dt=2.0e-8)
    phi_end, _, _, u_end, _ = state.snapshot_to_numpy()
    # Cold powder particle must not slump or acquire velocity
    np.testing.assert_allclose(phi_end[10:14, 4:8, 17:20], 0.60, atol=1e-14)
    assert float(np.max(np.abs(u_end[2][10:14, 4:8, 17:21]))) == 0.0


def test_w2_h3_youngs_normal_not_flipped_by_6pt_central_diff(gpu):
    """H3: void_plic_planes must preserve 27-point Youngs/WLS normal orientation
    on an asymmetric ridge where 6-point central difference points the wrong way."""
    from lpbf_ops.vof_warp import void_plic_planes, interface_normals_warp
    from lpbf_ops.plic_flux import interface_normals

    wp = gpu
    nx, ny, nz = 7, 7, 7
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    # Asymmetric corner/ridge where 27-pt Youngs points +x/+z while 6-pt gx has opposite sign
    phi[1:4, 2:5, 1:4] = 1.0
    phi[4, 2:5, 2] = 0.05
    phi[3, 3, 3] = 0.50
    phi[4, 3, 3] = 0.90  # 6-pt gx at (3,3,3) = (0.90 - 1.0)/2 = -0.05 (flipped if diagonal differs)
    phi[2, 3, 3] = 0.80  # 6-pt gx at (3,3,3) = (0.90 - 0.80)/2 = +0.05 > 0 -> 6-pt flips mx < 0!
    phi[2, 2:5, 2:5] = 0.95
    phi[4, 2:5, 2:5] = 0.10
    phi[4, 3, 3] = 0.99  # single spike makes 6-pt gx > 0 while 27-pt bulk liquid is on i=2 side!

    m_cpu = interface_normals(phi, 1.0, 1.0, 1.0)
    m_gpu = interface_normals_warp(phi, 1.0, 1.0, 1.0)
    np.testing.assert_allclose(m_gpu, m_cpu, atol=1e-12)

    nrm_w, _ = void_plic_planes(device(wp, phi), nx, ny, nz, 1.0, 1.0, 1.0, mirror_y=False, threshold=0.05)
    m_void = nrm_w.numpy().reshape(nx, ny, nz, 3)
    # At (3,3,3), bulk liquid is on i=2 -> physical outward normal m_x MUST be > 0 (matching Youngs!)
    assert m_cpu[3, 3, 3, 0] > 0.3
    assert m_void[3, 3, 3, 0] > 0.3, f"6-pt central diff flipped Youngs normal: {m_void[3,3,3]}"


def test_w2_h6_void_evap_implicit_no_subcooling_jump_at_tliq(gpu):
    """H6: With radiation/convection active, _void_evap_implicit must stay continuous
    and monotone across T=t_liq without subcooling a cell below t_liq via the evap step."""
    from lpbf_ops.two_fluid_thermal import (
        _void_evap_implicit, _get_tf_mat_tables, _get_evap_table_gpu, _EVAP_T_MIN,
        mixture_enthalpy_from_temp, temp_from_mixture_enthalpy,
    )

    wp = gpu
    card = _tc4_card()
    Cg = 927.2
    H_grid_w, T_grid_w, _, _, T0, inv_dT, _ = _get_tf_mat_tables(card)
    q_evap_tab = _get_evap_table_gpu(0.82, 3315.0, 9.7e6, 0.042638)

    # Probe temperatures bracketing t_liq = 1928 K in a thin partial cell (large area/phi)
    # where q_evap(t_liq) jump is noticeable vs thermal mass
    T_vals = np.array([1920.0, 1927.5, 1928.0, 1928.5, 1932.0, 1950.0, 2200.0, 3400.0], dtype=np.float64)
    n = T_vals.size
    phi = np.full(n, 0.06, dtype=np.float64)
    area = np.full(n, 2.5e5, dtype=np.float64)  # 1/dx for dx=4 um
    E0 = mixture_enthalpy_from_temp(T_vals, phi, card, Cg)

    # Make q_evap table large at t_liq to aggressively stress the jump at t_liq!
    q_stress = q_evap_tab.numpy().copy()
    q_stress[:] = np.maximum(q_stress, 1.0e8)  # 100 MW/m^2 step jump at t_liq
    q_stress_w = device(wp, q_stress)

    E_w = device(wp, E0.copy())
    loss_w = wp.zeros(n, dtype=wp.float64, device="cuda")
    dt = 5.0e-8
    wp.launch(
        _void_evap_implicit, dim=n,
        inputs=[
            device(wp, phi), device(wp, area), device(wp, T_vals),
            E_w, loss_w, q_stress_w,
            wp.float64(_EVAP_T_MIN), int(q_stress.size),
            H_grid_w, int(card._H_grid.size),
            wp.float64(T0), wp.float64(inv_dT), wp.float64(Cg),
            wp.float64(card.T_liq), wp.float64(dt),
            wp.float64(0.4), wp.float64(25.0), wp.float64(300.0),
        ],
        device="cuda",
    )
    E_end = E_w.numpy()
    T_end = temp_from_mixture_enthalpy(E_end, phi, card, Cg)

    # 1) Strictly monotone in initial energy
    assert np.all(np.diff(E_end) >= -1e-12), f"Non-monotone E_end across t_liq: {E_end}"
    # 2) Cells starting above t_liq (where rad+conv alone cannot reach below t_liq) must NOT subcool below t_liq!
    E_liq = mixture_enthalpy_from_temp(np.full(n, card.T_liq), phi, card, Cg)
    assert np.all(T_end[T_vals > card.T_liq] >= card.T_liq - 1e-6), f"Subcooled below t_liq: {T_end}"
    assert np.all(E_end[T_vals > card.T_liq] >= E_liq[T_vals > card.T_liq] - 1e-6)


def test_w2_h7_raytrace_ysymmetry_bypass_no_double_hit(gpu):
    """H7: Under y_symmetry=True, a ray bypassing a partial cell at j=0 toward y=0
    must reflect cleanly out of (hit_i, 0, hit_k) without double-hitting it."""
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device
    from lpbf_ops.vof_warp import void_plic_planes

    wp = gpu
    nx, ny, nz = 12, 8, 12
    h = 4.0e-6
    phi = np.zeros((nx, ny, nz), dtype=np.float64)
    phi[:, :, :4] = 1.0
    # Put an oblique wall that reflects rays toward y=0 through a partial cell at j=0
    phi[6, 0, 6] = 0.25
    phi[7, 1, 6] = 0.85
    phi_w = device(wp, phi)
    planes = void_plic_planes(phi_w, nx, ny, nz, h, h, h, mirror_y=True, threshold=0.05)
    q_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")

    beam = RayTraceLaserParameters(power_w=100.0, r0_m=12.0e-6, ry_m=12.0e-6,
                                   max_bounces=12, y_symmetry=True)
    info = trace_keyhole_rays_device(
        phi_w, None, q_w, nx, ny, nz, h, h, h,
        6.5 * h, 0.0, beam, precision="fp64", void_planes=planes,
    )
    assert info["energy_balance_error_W"] < 1.0e-11
    q = q_w.numpy().reshape(nx, ny, nz)
    assert np.all(np.isfinite(q))
    assert float(q.min()) >= 0.0


def test_w2_h8_h9_beer_lambert_spot_dust_and_halfy():
    """H8 & H9: Beer-Lambert matches exp(-2 r^2 / r0^2) (86.47% within r<=r0),
    does not dump 100% column power into a 1e-8 dust speck, and handles half_y=True."""
    from lpbf_ops.source import compute_beer_lambert_vof_source
    from lpbf_ops.diag import pool_diag

    nx, ny, nz = 80, 80, 20
    dx = dy = dz = 2.0e-6
    r0 = 20.0e-6
    bx = 40.0 * dx
    by = 40.0 * dy

    phi = np.ones((nx, ny, nz), dtype=np.float64)
    p_cell, info = compute_beer_lambert_vof_source(phi, dx, dy, dz, bx, by, 100.0, r0, eta=0.40, d_p=4.0e-6)
    # Power inside circle r <= r0 for exp(-2 r^2 / r0^2) is 1 - exp(-2) = 0.86466
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    rr2 = (xc[:, None] - bx) ** 2 + (yc[None, :] - by) ** 2
    col_p = p_cell.sum(axis=2)
    frac_in_r0 = float(col_p[rr2 <= r0 * r0].sum()) / float(col_p.sum())
    assert abs(frac_in_r0 - (1.0 - np.exp(-2.0))) < 0.015, f"Wrong spot width: frac={frac_in_r0:.4f}"

    # Single 1e-8 dust speck in an empty column must NOT absorb 100% of column power!
    phi_dust = np.zeros((10, 10, 10), dtype=np.float64)
    phi_dust[5, 5, 8] = 1.0e-8
    p_dust, info_dust = compute_beer_lambert_vof_source(phi_dust, dx, dy, dz, 5.5 * dx, 5.5 * dy, 100.0, r0, eta=0.40, d_p=4.0e-6)
    assert float(p_dust.sum()) < 1.0e-6, f"Dust speck blew up absorption: {p_dust.sum()}"

    # half_y=True: incident_power_W = 0.5 * power_w and effective_absorptivity ~ eta
    phi_hy = np.ones((80, 40, 20), dtype=np.float64)
    _, info_hy = compute_beer_lambert_vof_source(phi_hy, dx, dy, dz, 40.0 * dx, 0.0, 100.0, r0, eta=0.40, d_p=4.0e-6, half_y=True)
    assert info_hy["incident_power_W"] == pytest.approx(50.0)
    assert info_hy["effective_absorptivity"] == pytest.approx(0.40, rel=1e-3)

    # diag.pool_diag ignores hot gas (phi=0) and handles half_y=False without doubling width
    T3 = np.full((8, 10, 8), 300.0)
    phi3 = np.zeros((8, 10, 8))
    phi3[:, :, :5] = 1.0
    T3[3:5, 3:6, 3:5] = 2500.0  # 3 cells wide in y -> 12 um
    T3[3:5, 0:10, 6] = 4000.0   # hot pure gas -> must be ignored!
    d_full = pool_diag(T3, phi3, dz=4.0e-6, T_solidus=1900.0, dy=4.0e-6, half_y=False)
    assert d_full["W_um"] == pytest.approx(12.0, abs=1e-9)


def test_w2_h10_viscous_top_and_symmetry_bc_parity(gpu):
    """H10: CPU viscous_predict and GPU viscous_predict_warp must agree to <1e-11
    for ALL free_top x symmetry combos (verifying axis!=2 top BC and y_max solid wall)."""
    from lpbf_ops.faces import build_uniform
    from lpbf_ops.viscous import viscous_predict, mac_viscous_matrix
    from lpbf_ops.viscous_warp import viscous_predict_warp

    nx, ny, nz = 10, 8, 6
    dx = dy = dz = 5.0e-6
    dt = 1.0e-7
    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    rng = np.random.default_rng(77)
    phi = rng.uniform(0.0, 1.0, (nx, ny, nz))
    rho = 4405.0 * phi + 44.05 * (1.0 - phi)
    mu = 4.03e-3 * phi + 1.8e-5 * (1.0 - phi)
    drag_face = rng.uniform(0.0, 1e8, mesh.n_faces)
    u0 = (
        rng.normal(0.0, 0.5, (nx + 1, ny, nz)),
        rng.normal(0.0, 0.5, (nx, ny + 1, nz)),
        rng.normal(0.0, 0.5, (nx, ny, nz + 1)),
    )
    u0[0][0, :, :] = 0.0; u0[0][-1, :, :] = 0.0
    u0[1][:, 0, :] = 0.0; u0[1][:, -1, :] = 0.0
    u0[2][:, :, 0] = 0.0; u0[2][:, :, -1] = 0.0

    # Check y_max solid wall term is NOT dropped when symmetry=(1, -1)
    A_sym, _, _ = mac_viscous_matrix(mesh, 0, dt, 4400.0, 0.005, symmetry=(1, -1))
    A_nosym, _, _ = mac_viscous_matrix(mesh, 0, dt, 4400.0, 0.005, symmetry=None)
    # Row for (i=0, j=ny-1, k=2) on y_max solid wall must have identical diagonal with or without y=0 symmetry!
    row_ymax = (0 * ny + (ny - 1)) * nz + 2
    assert A_sym[row_ymax, row_ymax] == pytest.approx(A_nosym[row_ymax, row_ymax], rel=1e-14)

    for free_top in (False, True):
        for sym in (None, (1, -1)):
            uc, _ = viscous_predict(mesh, u0, dt, rho, mu, rtol=1e-12,
                                    drag_face=drag_face, free_top=free_top, symmetry=sym)
            ug, _ = viscous_predict_warp(mesh, u0, dt, rho, mu, rtol=1e-12,
                                         drag_face=drag_face, free_top=free_top, symmetry=sym)
            for ax in range(3):
                scale = max(float(np.max(np.abs(uc[ax]))), 1e-30)
                rel = float(np.max(np.abs(uc[ax] - ug[ax]))) / scale
                assert rel < 1e-11, f"Parity mismatch free_top={free_top}, sym={sym}, ax={ax}: rel={rel:.3e}"


def test_w2_h11_mg_open_top_ctop_coarsening_and_fast_projector_reset(gpu):
    """H11: _build_mg_levels_from_outer must coarsen ctop when open_top_p=True,
    and _FastProjector64 must reset fp.p = fp.z cleanly across consecutive solves."""
    from lpbf_ops.gfm_warp import _MGPCGProjector, gfm_project_warp_graph64
    from lpbf_ops.faces import build_uniform

    wp = gpu
    # 1. MG coarse ctop check with open_top_p=True
    proj = _MGPCGProjector((8, 8, 8), precision="fp64", block=4, open_top_p=True)
    proj.outer_cx.fill_(1.0)
    proj.outer_cy.fill_(1.0)
    proj.outer_cz.fill_(1.0)
    proj.outer_ctop.fill_(2.0)
    proj._build_mg_levels_from_outer(galerkin=False)
    for li in range(1, len(proj.levels)):
        lev = proj.levels[li]
        assert float(lev["ctop"].numpy().min()) > 0.0, f"Level {li} ctop was not coarsened!"
        # Top-layer diagonal must exceed sum of interior face weights by ctop > 0
        nx_l, ny_l, nz_l = lev["shape"]
        dg = lev["diag"].numpy().reshape(nx_l, ny_l, nz_l)
        assert float(dg[:, :, -1].min()) > 0.0

    # 2. _FastProjector64 consecutive solves with different RHS must both converge cleanly
    mesh = build_uniform(8, 8, 8, 4.0e-6, 4.0e-6, 4.0e-6)
    rng = np.random.default_rng(19)
    rho = np.full(mesh.n_faces, 4400.0)
    jump = np.zeros(mesh.n_faces)
    for trial in range(2):
        u_star = rng.normal(0.0, 1.0, mesh.n_faces)
        u_new, p, info = gfm_project_warp_graph64(mesh, u_star, 1.0e-7, rho, jump, rtol=1e-11)
        assert info["cg_relative_residual"] < 1e-10, f"Trial {trial} failed to converge (stale fp.p?): {info}"
        assert np.all(np.isfinite(p))
