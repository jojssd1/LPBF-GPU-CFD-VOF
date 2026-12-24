"""Dedicated regression tests for Wave 1 P0/H numerical and physics fixes."""
from pathlib import Path
import numpy as np
import pytest

from test_single_phase_void import gpu, single, device, build_state

ROOT = Path(__file__).resolve().parents[1]


def _tc4_card():
    from lpbf_ops.coupled_step import TC4MaterialCard
    return TC4MaterialCard(str(ROOT / "data/tc4_lpbf_thermal_v1.json"))


def test_w1_sequential_wy_enthalpy_no_crossflow_spike_or_negative_T(gpu):
    """P0-1 & P0-2: 3-sweep sequential WY enthalpy advection must stay bounded
    [T_cold, T_hot] on a hot-wall/cold-void diagonal cross-flow where the old
    unsplit kernel produced 15,000-37,677 K spikes or negative-K temperatures,
    and must conserve total enthalpy to machine precision."""
    from lpbf_ops.two_fluid_thermal import two_fluid_thermal_step_device
    from lpbf_ops.vof_warp import plic_flux_step_device

    wp = gpu
    card = _tc4_card()
    nx, ny, nz = 4, 4, 4
    dx = dy = dz = 4.0e-6
    dt = 2.0e-8

    # Cell (0,0,1) is hot liquid metal (phi=1, T=3200 K);
    # Cell (1,0,1) starts as pure cold void (phi=0, T=300 K);
    # Diagonal cross-flow: ux pushes hot metal into (1,0,1) on Sweep 0 (x),
    # and uy sweeps almost all of it out into (1,1,1) on Sweep 1 (y)!
    phi0 = np.zeros((nx, ny, nz), dtype=np.float64)
    phi0[0, :, :] = 1.0
    T0 = np.full((nx, ny, nz), 300.0, dtype=np.float64)
    T0[0, :, :] = 3200.0

    ux = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    ux[1, 0, 1] = 0.10 * dx / dt
    uy[1, 1, 1] = 0.099999 * dy / dt

    phi_prev_w = device(wp, phi0)
    phi_next_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    T_w = device(wp, T0)
    fl_w = device(wp, np.where(T0 > card.T_liq, 1.0, 0.0))
    q_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    ux_w, uy_w, uz_w = device(wp, ux), device(wp, uy), device(wp, uz)

    c_ref_w = device(wp, (phi0 > 0.5).astype(np.float64))
    fx_w = wp.zeros(ux.size, dtype=wp.float64, device="cuda")
    fy_w = wp.zeros(uy.size, dtype=wp.float64, device="cuda")
    fz_w = wp.zeros(uz.size, dtype=wp.float64, device="cuda")
    axis_order = (0, 1, 2)

    plic_flux_step_device(
        phi_prev_w, phi_next_w, (ux_w, uy_w, uz_w), (fx_w, fy_w, fz_w),
        dt, dx, dy, dz, nx, ny, nz,
        axis_order=axis_order, weymouth_yue=True,
        void_threshold=0.05, c_ref_override=c_ref_w,
    )

    ledger = {}
    two_fluid_thermal_step_device(
        T_w, phi_prev_w, fl_w, q_w,
        [(phi_next_w, (fx_w, fy_w, fz_w), axis_order, c_ref_w)],
        (ux_w, uy_w, uz_w),
        nx, ny, nz, dx, dy, dz, dt, dt, 1,
        card, 927.2, 0.0177,
        enable_evaporation=False, evap_factor=0.0,
        bottom_temperature_K=None, T_ambient=300.0, open_top=False,
        void_ledger=ledger,
    )
    T_end = T_w.numpy().reshape(nx, ny, nz)
    assert np.all(np.isfinite(T_end))
    # Must stay strictly bounded within [300, 3200] K (no 15,000+ K spike and no negative-K!)
    assert float(T_end.min()) >= 299.9, f"Underflow temperature: {T_end.min()}"
    assert float(T_end.max()) <= 3200.1, f"Overshoot hotspot temperature: {T_end.max()}"
    assert abs(float(ledger["heat_residual_J"])) < 1.0e-14, f"Ledger drift: {ledger['heat_residual_J']}"


def test_w1_uniform_temperature_preserved_with_nonzero_divergence_and_cref1(gpu):
    """P0-2: Uniform T must stay exact to FP64 under nonzero div(u) for BOTH
    c_ref=0 and c_ref=1 cells, with zero thermal ledger residual."""
    from lpbf_ops.two_fluid_thermal import two_fluid_thermal_step_device
    from lpbf_ops.vof_warp import plic_flux_step_device

    wp = gpu
    card = _tc4_card()
    nx, ny, nz = 4, 3, 3
    dx = dy = dz = 4.0e-6
    dt = 2.0e-8

    phi0 = np.full((nx, ny, nz), 0.2, dtype=np.float64)
    phi0[1, :, :] = 0.8  # c_ref = 1
    phi0[2, :, :] = 0.2  # c_ref = 0
    T_uniform = 2500.0
    T0 = np.full((nx, ny, nz), T_uniform, dtype=np.float64)

    ux = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    # Nonzero divergence across i=1 (c_ref=1) and i=2 (c_ref=0)
    ux[1, :, :] = 0.08 * dx / dt
    ux[2, :, :] = -0.06 * dx / dt
    ux[3, :, :] = 0.05 * dx / dt

    phi_prev_w = device(wp, phi0)
    phi_next_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    T_w = device(wp, T0)
    fl_w = device(wp, np.ones_like(phi0))
    q_w = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
    ux_w, uy_w, uz_w = device(wp, ux), device(wp, uy), device(wp, uz)
    c_ref_w = device(wp, (phi0 > 0.5).astype(np.float64))
    fx_w = wp.zeros(ux.size, dtype=wp.float64, device="cuda")
    fy_w = wp.zeros(uy.size, dtype=wp.float64, device="cuda")
    fz_w = wp.zeros(uz.size, dtype=wp.float64, device="cuda")
    axis_order = (0, 1, 2)

    plic_flux_step_device(
        phi_prev_w, phi_next_w, (ux_w, uy_w, uz_w), (fx_w, fy_w, fz_w),
        dt, dx, dy, dz, nx, ny, nz,
        axis_order=axis_order, weymouth_yue=True,
        void_threshold=0.05, c_ref_override=c_ref_w,
    )

    ledger = {}
    two_fluid_thermal_step_device(
        T_w, phi_prev_w, fl_w, q_w,
        [(phi_next_w, (fx_w, fy_w, fz_w), axis_order, c_ref_w)],
        (ux_w, uy_w, uz_w),
        nx, ny, nz, dx, dy, dz, dt, dt, 1,
        card, 927.2, 0.0177,
        enable_evaporation=False, evap_factor=0.0,
        bottom_temperature_K=None, T_ambient=300.0, open_top=False,
        void_ledger=ledger,
    )
    T_end = T_w.numpy().reshape(nx, ny, nz)
    np.testing.assert_allclose(T_end, T_uniform, rtol=0.0, atol=1.0e-10)
    assert abs(float(ledger["heat_residual_J"])) < 1.0e-14


def test_w1_frozen_cref_multi_substep_preserves_exact_volume(gpu):
    """P0-3: Freezing c_ref across n_vof_sub=3 substeps keeps exact metal volume
    conservation even when a zombie-sink cell (div u < 0) crosses phi=0.50 mid-subcycle,
    whereas recomputing c_ref per substep destroys metal volume."""
    from lpbf_ops.vof_warp import plic_flux_step_device

    wp = gpu
    nx, ny, nz = 4, 3, 4
    dx = dy = dz = 4.0e-6
    dt_sub = 1.0e-8

    phi0 = np.zeros((nx, ny, nz), dtype=np.float64)
    phi0[:, :, :2] = 1.0          # bulk metal in k=0..1; k=2..3 is pure void (c_ref=0)
    phi0[1, 1, 1] = 0.42          # enclosed zombie bubble (c_ref=0), will cross 0.50!

    ux = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    # Exact div(u)=0 in every c_ref=1 cell: void (0,1,2) -> (0,1,1) -> (1,1,1) <- (2,1,1) <- void (2,1,2)
    uz[0, 1, 2] = -0.06 * dz / dt_sub
    ux[1, 1, 1] = +0.06 * dx / dt_sub
    uz[2, 1, 2] = -0.06 * dz / dt_sub
    ux[2, 1, 1] = -0.06 * dx / dt_sub

    def run(freeze_cref: bool):
        phi_a = device(wp, phi0)
        phi_b = wp.zeros(nx * ny * nz, dtype=wp.float64, device="cuda")
        ux_w, uy_w, uz_w = device(wp, ux), device(wp, uy), device(wp, uz)
        fx_w = wp.zeros(ux.size, dtype=wp.float64, device="cuda")
        fy_w = wp.zeros(uy.size, dtype=wp.float64, device="cuda")
        fz_w = wp.zeros(uz.size, dtype=wp.float64, device="cuda")
        c_ref_w = device(wp, (phi0 > 0.5).astype(np.float64)) if freeze_cref else None
        for _ in range(3):
            plic_flux_step_device(
                phi_a, phi_b, (ux_w, uy_w, uz_w), (fx_w, fy_w, fz_w),
                dt_sub, dx, dy, dz, nx, ny, nz,
                axis_order=(0, 1, 2), weymouth_yue=True,
                void_threshold=0.05, c_ref_override=c_ref_w,
            )
            phi_a, phi_b = phi_b, phi_a
        return phi_a.numpy().reshape(nx, ny, nz)

    vol0 = float(phi0.sum())
    phi_frozen = run(freeze_cref=True)
    phi_unfrozen = run(freeze_cref=False)
    assert float(phi_frozen[1, 1, 1]) > 0.60
    rel_frozen = abs(float(phi_frozen.sum()) - vol0) / vol0
    rel_unfrozen = abs(float(phi_unfrozen.sum()) - vol0) / vol0
    assert rel_frozen < 1.0e-14, f"Frozen c_ref volume drift: {rel_frozen:.3e}"
    assert rel_unfrozen > 1.0e-3, f"Expected unfrozen c_ref to drift, got {rel_unfrozen:.3e}"


def test_w1_limit_flux_and_plic_subnormal_no_nan(gpu):
    """P0-9: limit_flux with 1-ULP out-of-range phi and _plic_flux_kernel with
    subnormal |c|=1e-200 on axis-aligned normal must never produce NaN (also
    guards Warp 1.4.2 float32 literal truncation of 1e-300)."""
    from lpbf_ops.void_transport import limit_flux
    from lpbf_ops.vof_warp import _plic_flux_kernel

    wp = gpu
    # 1. limit_flux edge cases: p = 1.0 + 1e-16 and p = -1e-16
    p = device(wp, [1.0 + 1e-16, -1e-16])
    c = device(wp, [0.0, 0.1, 0.0])
    f = device(wp, [0.0, 0.05, 0.0])
    wp.launch(limit_flux, dim=2, inputs=[p, c, f, 0, 1, 1], device="cuda")
    assert np.all(np.isfinite(f.numpy()))

    # 2. _plic_flux_kernel with c=1e-200 (c*c underflows to 0.0) and axis-aligned normal (0,0,1)
    nx, ny, nz = 2, 1, 2
    phi = device(wp, np.full(nx * ny * nz, 0.5))
    normals = np.zeros((nx * ny * nz, 3), dtype=np.float64)
    normals[:, 2] = 1.0
    nrm_w = device(wp, normals.ravel())
    alpha_w = device(wp, np.full(nx * ny * nz, 0.5))
    cfl_z = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    cfl_z[:, :, 1] = 1.0e-200  # c*c == 0.0 in FP64
    cfl_w = device(wp, cfl_z)
    flux_w = wp.zeros(cfl_z.size, dtype=wp.float64, device="cuda")
    wp.launch(
        _plic_flux_kernel, dim=cfl_z.size,
        inputs=[phi, nrm_w, alpha_w, cfl_w, flux_w, 2, nx, ny, nz, phi, wp.float64(0.05)],
        device="cuda",
    )
    flx = flux_w.numpy()
    assert np.all(np.isfinite(flx)), f"NaN/Inf in subnormal _plic_flux_kernel: {flx}"


def test_w1_bubble_cond_stride1_halfy_mirror_and_solid_row_guard(gpu, monkeypatch):
    """P0-6, P0-7, H5: Default stride=1 refreshes open_mask every step; half_y
    doubles symmetry-plane j=0 bubble count; solid zombie cell next to molten
    neighbor stays s_div=0; _mg_void_diag_rhs_sink_kernel zeroes s_div on decoupled rows."""
    from lpbf_ops.void_bubble_cond import VoidBubbleCondensation
    from lpbf_ops.gfm_warp import _mg_void_diag_rhs_sink_kernel

    wp = gpu
    monkeypatch.delenv("LPBF_VOID_BUBBLE_COND_STRIDE", raising=False)
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_MAX_CELLS", "20")
    monkeypatch.setenv("LPBF_VOID_BUBBLE_COND_ZOMBIE", "1")

    nx, ny, nz = 12, 8, 12
    phi = np.ones((nx, ny, nz), dtype=np.float64)
    phi[5, 3, 8:nz] = 0.0
    T = np.full((nx, ny, nz), 2200.0, dtype=np.float64)
    fl = np.ones((nx, ny, nz), dtype=np.float64)

    cond = VoidBubbleCondensation(nx, ny, nz, half_y=False)
    # Step 1: cavity reaches k=8
    cond.update(device(wp, phi), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0, fl=device(wp, fl), dt=2e-8)
    # Step 2: cavity expands immediately to k=6 -> default stride=1 must mark k=6..7 open immediately!
    phi[5, 3, 6:8] = 0.0
    p_cond = cond.update(device(wp, phi), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0, fl=device(wp, fl), dt=2e-8)
    assert np.all(p_cond.numpy().reshape(nx, ny, nz)[5, 3, 6:nz] == 0.0)

    # half_y mirror test:
    # 1) A tiny 1x1x1 bubble on symmetry plane j=0 IS enclosed (not seeded as open wall) -> p_cond < -1e4
    # 2) A 3x2x3 = 18 half-domain bubble on j=0 mirrors to 36 physical cells (> 20) -> macro-pore (p_cond == 0),
    #    whereas an identical 18-cell bubble in the interior (j=4:6) stays <= 20 -> micro-bubble (p_cond < -1e4)!
    cond_hy = VoidBubbleCondensation(nx, ny, nz, half_y=True)
    phi_tiny = np.ones((nx, ny, nz), dtype=np.float64)
    phi_tiny[5, 0, 4] = 0.0
    p_tiny = cond_hy.update(device(wp, phi_tiny), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0).numpy().reshape(nx, ny, nz)
    assert float(p_tiny[5, 0, 4]) < -1.0e4

    phi_m = np.ones((nx, ny, nz), dtype=np.float64)
    phi_m[4:7, 0:2, 3:6] = 0.0  # 18 half-cells on symmetry plane -> >=27 mirrored in 5x5x5 (> 20)
    phi_m[4:7, 4:6, 3:6] = 0.0  # identical 18 cells away from symmetry plane (<= 20)
    p_hy = cond_hy.update(device(wp, phi_m), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0).numpy().reshape(nx, ny, nz)
    assert np.all(p_hy[4:7, 0:2, 3:6] == 0.0)
    assert np.all(p_hy[4:7, 4:6, 3:6] < -1.0e4)

    cond_full = VoidBubbleCondensation(nx, ny, nz, half_y=False)

    # Solid cell fl=0 surrounded by liquid neighbors fl=1 must still get s_div == 0
    phi_s = np.ones((nx, ny, nz), dtype=np.float64)
    phi_s[6, 4, 4] = 0.20
    fl_s = np.ones((nx, ny, nz), dtype=np.float64)
    fl_s[6, 4, 4] = 0.0
    cond_full.update(device(wp, phi_s), device(wp, T), void_thr=0.05, T_boil=3315.0, T_liq=1928.0, fl=device(wp, fl_s), dt=2e-8)
    assert float(cond_full.s_div.numpy().reshape(nx, ny, nz)[6, 4, 4]) == 0.0

    # _mg_void_diag_rhs_sink_kernel clears s_div and b on void (phi<thr) and blocked (diag<=0) rows
    phi_k = device(wp, [0.01, 0.8, 0.8])
    diag_k = device(wp, [1.0, 0.0, 2.0])
    b_k = device(wp, [5.0, 6.0, 7.0])
    px_k = device(wp, [1.0, 2.0, 3.0])
    sd_k = device(wp, [-10.0, -20.0, -30.0])
    wp.launch(_mg_void_diag_rhs_sink_kernel, dim=3,
              inputs=[phi_k, diag_k, b_k, px_k, sd_k, wp.float64(1.0), wp.float64(0.05), 3],
              device="cuda")
    np.testing.assert_allclose(b_k.numpy(), [0.0, 0.0, 7.0])
    np.testing.assert_allclose(sd_k.numpy(), [0.0, 0.0, -30.0])


def test_w1_recoil_table_nonnegative_near_onset(gpu, monkeypatch):
    """H4: Cubic Lagrange interpolation in recoil_warp._lookup_1k must never
    return negative suction pressure near LPBF_RECOIL_NET=1 or tc4_3comp cutoff."""
    from lpbf_ops.recoil_warp import recoil_gfm_device

    wp = gpu
    for net_flag in ("0", "1"):
        monkeypatch.setenv("LPBF_RECOIL_NET", net_flag)
        T_scan = np.linspace(2500.0, 3600.0, 11001, dtype=np.float64)
        T_w = device(wp, T_scan)
        phi_w = device(wp, np.full(T_scan.size, 0.5))
        fl_w = device(wp, np.ones(T_scan.size))
        out_w = wp.zeros(T_scan.size, dtype=wp.float64, device="cuda")
        recoil_gfm_device(T_w, phi_w, fl_w, out_w, T_scan.size, mode="void", void_thr=0.05,
                          T_boil=3315.0, L_vap=9.83e6, M=0.047867)
        p_rec = out_w.numpy()
        assert np.all(np.isfinite(p_rec))
        assert float(p_rec.min()) >= 0.0, f"Negative recoil pressure (net={net_flag}): {p_rec.min()}"


def test_w1_conduction_fo_ceiling_enforced(gpu, monkeypatch):
    """H2: GPUResidentState must cap conduction substeps to Fo_sub <= 0.24 even
    when cfg.max_cond_fo is configured above the discrete max-principle limit."""
    from dataclasses import replace
    from lpbf_ops import gpu_resident

    captured = {}
    orig = gpu_resident.two_fluid_thermal_step_device

    def spy(*args, **kwargs):
        # n_cond_sub is positional arg index 14
        captured["n_cond_sub"] = args[14] if len(args) > 14 else kwargs.get("n_cond_sub")
        return orig(*args, **kwargs)

    monkeypatch.setattr(gpu_resident, "two_fluid_thermal_step_device", spy)

    state = build_state(hot=True)
    state.flow_cfg = replace(state.flow_cfg, max_cond_fo=0.50, enable_evaporation=False, enable_recoil=False)
    dt = 1.0e-7
    state.step(dt, need_full_diag=True)

    mat = state.material
    alpha_m = float(np.max(mat.k_nodes)) / max(float(mat.rho_s) * float(np.min(mat.cp_nodes)), 1.0)
    alpha_g = 0.02 / max(float(state.flow_cfg.rho_gas) * 520.0, 1.0)
    alpha_max = max(alpha_m, alpha_g)
    fo_sum = alpha_max * dt * (1.0 / (state.dx ** 2) + 1.0 / (state.dy ** 2) + 1.0 / (state.dz ** 2))
    n_sub = int(captured["n_cond_sub"])
    assert fo_sum / n_sub <= 0.24 + 1e-12, f"Fo_sub={fo_sum/n_sub:.4f} exceeded 0.24 ceiling (n_sub={n_sub})"
