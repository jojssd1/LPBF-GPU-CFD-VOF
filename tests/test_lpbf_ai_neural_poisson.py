# -*- coding: utf-8 -*-
"""Mathematical theorem & solver tests for Neural-Poisson v4.0 (OpCondLinearMG)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ai.neural_poisson import (
    OpCondLinearMG,
    apply_gfm_poisson_3d,
    jacobi_pcg_baseline,
)
from lpbf_ai.neural_poisson_v5 import (
    OpCondLinearMGv5,
    galerkin_coarsen_7pt_3d,
    galerkin_prolong_3d,
    galerkin_restrict_3d,
)
from lpbf_ai.neural_piso import (
    NeuralPoissonProjectorHook,
    _compute_tight_bbox,
    _solve_mixed_precision_neural_fcg,
)
from lpbf_ai.fast_neural_piso import (
    CUDAGraphNeuralPoissonRunner,
    _compute_bucket_bbox,
    _solve_graph_body,
    apply_gfm_poisson_3d_inplace,
)
from lpbf_ai.long_horizon_distill import (
    HardOperatorBuffer,
    compute_long_horizon_telemetry,
    distill_hard_operators_self_supervised,
    sample_long_horizon_synthetic_rhs,
)
from lpbf_ai.fused_stencil_warp import (
    apply7_fused_warp,
    can_use_fused_warp_stencil,
    jacobi_step_fused_warp,
    residual_fused_warp,
)
from lpbf_ai.unified_neural_piso import (
    _solve_congruence_graph_body,
    assemble_viscous_brinkman_batch_gpu,
)


def _make_synthetic_gfm_system(B: int = 1, Nx: int = 16, Ny: int = 12, Nz: int = 20):
    """Build a realistic SPD 3D keyhole GFM Poisson matrix (Dirichlet free surface + Neumann solid)."""
    active = torch.zeros((B, 1, Nx, Ny, Nz), dtype=torch.float32)
    # Melt pool bowl: active liquid cells inside solid substrate + cavity void above
    active[:, :, 3:13, 0:7, 4:14] = 1.0
    # Keyhole cavity carved into top-center of melt pool (void Dirichlet p=0!)
    active[:, :, 6:10, 0:3, 9:14] = 0.0

    # Uniform face conductance = 1.0 inside active liquid, 0 on solid/void faces
    cx = active[:, :, :-1, :, :] * active[:, :, 1:, :, :]
    cy = active[:, :, :, :-1, :] * active[:, :, :, 1:, :]
    cz = active[:, :, :, :, :-1] * active[:, :, :, :, 1:]

    # Free-surface cells adjacent to void (z >= 9 cavity or z == 13 top) carry Dirichlet conductance +1.0!
    diag = torch.zeros_like(active)
    diag[:, :, :-1, :, :] += cx
    diag[:, :, 1:, :, :] += cx
    diag[:, :, :, :-1, :] += cy
    diag[:, :, :, 1:, :] += cy
    diag[:, :, :, :, :-1] += cz
    diag[:, :, :, :, 1:] += cz

    # Add Dirichlet coupling to void cells (making A strictly SPD!)
    void_mask = torch.zeros_like(active)
    void_mask[:, :, :, :, 14:] = 1.0
    void_mask[:, :, 6:10, 0:3, 9:14] = 1.0
    # Count 6-neighbor void faces
    n_void = torch.zeros_like(active)
    n_void[:, :, :-1, :, :] += void_mask[:, :, 1:, :, :]
    n_void[:, :, 1:, :, :] += void_mask[:, :, :-1, :, :]
    n_void[:, :, :, :-1, :] += void_mask[:, :, :, 1:, :]
    n_void[:, :, :, 1:, :] += void_mask[:, :, :, :-1, :]
    n_void[:, :, :, :, :-1] += void_mask[:, :, :, :, 1:]
    n_void[:, :, :, :, 1:] += void_mask[:, :, :, :, :-1]
    diag = diag + n_void * active
    diag = torch.where(active > 0.5, diag.clamp_min(1e-3), torch.ones_like(diag))
    return cx, cy, cz, diag, active


def test_gfm_poisson_operator_exact_spd():
    """Verify 7-point GFM Poisson operator is strictly symmetric positive definite on active cells."""
    torch.manual_seed(0)
    cx, cy, cz, diag, active = _make_synthetic_gfm_system()
    x = torch.randn_like(active) * active
    y = torch.randn_like(active) * active
    ax = apply_gfm_poisson_3d(x, cx, cy, cz, diag, active)
    ay = apply_gfm_poisson_3d(y, cx, cy, cz, diag, active)
    sym_err = abs(float((x * ay).sum() - (y * ax).sum())) / max(float((x * ax).sum().abs()), 1.0)
    assert sym_err < 1e-6, f"Operator broke symmetry: {sym_err}"
    assert float((x * ax).sum()) > 0.0, "Operator must be strictly positive definite!"


def test_opcond_linear_mg_exact_linearity_scale_equivariance_and_zero_fixed_point():
    """Verify M_theta(A, a*r1 + b*r2) == a*M_theta(A, r1) + b*M_theta(A, r2) and M(0) == 0."""
    torch.manual_seed(42)
    cx, cy, cz, diag, active = _make_synthetic_gfm_system()
    model = OpCondLinearMG(c0=12, c1=24, c2=32, n_smooth=2).eval()

    with torch.no_grad():
        ctx = model.encode_operator(cx, cy, cz, diag, active)
        # 1. Exact zero fixed point
        z0 = model.apply_precond(torch.zeros_like(active), ctx, cx, cy, cz, diag, active)
        assert float(z0.abs().max()) == 0.0

        # 2. Exact superposition linearity (implies exact 10x / 100x recoil-pressure scale equivariance!)
        r1 = torch.randn_like(active) * active
        r2 = torch.randn_like(active) * active
        alpha, beta = 7.3, -2.9
        z1 = model.apply_precond(r1, ctx, cx, cy, cz, diag, active)
        z2 = model.apply_precond(r2, ctx, cx, cy, cz, diag, active)
        z12 = model.apply_precond(alpha * r1 + beta * r2, ctx, cx, cy, cz, diag, active)
        rel_lin = float((z12 - (alpha * z1 + beta * z2)).norm() / (z12.norm() + 1e-12))
        assert rel_lin < 1e-5, f"OpCondLinearMG broke exact linearity: rel_err={rel_lin:.3e}"

        # 3. Exact 10x scale equivariance of full K-iteration MinRes solve!
        out1 = model.solve_iterative(r1, cx, cy, cz, diag, active, n_iters=4)
        out10 = model.solve_iterative(10.0 * r1, cx, cy, cz, diag, active, n_iters=4)
        rel_scale = float((out10["p"] - 10.0 * out1["p"]).norm() / (out10["p"].norm() + 1e-12))
        assert rel_scale < 1e-5, f"Iterative solve broke 10x scale equivariance: {rel_scale:.3e}"


def test_guaranteed_monotonic_residual_descent_and_lossless_fcg():
    """Verify MinRes residual strictly decreases every step & Neural-FCG converges to rtol=1e-6."""
    torch.manual_seed(7)
    cx, cy, cz, diag, active = _make_synthetic_gfm_system()
    model = OpCondLinearMG(c0=12, c1=24, c2=32, n_smooth=2).eval()
    b = torch.randn_like(active) * active

    with torch.no_grad():
        out = model.solve_iterative(b, cx, cy, cz, diag, active, n_iters=5)
        hist = [float(v.item()) for v in out["rel_hist"]]
        assert hist[0] < 1.0
        for k in range(len(hist) - 1):
            assert hist[k + 1] <= hist[k] + 1e-6, f"Residual failed monotonic descent: {hist}"

        p_fcg, curve_fcg = model.solve_neural_fcg(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=30)
        _, curve_jac = jacobi_pcg_baseline(b, cx, cy, cz, diag, active, rtol=1e-6, max_iters=80)
        assert curve_fcg[-1] <= 1e-6, f"Neural-FCG did not converge: {curve_fcg[-1]:.3e}"
        assert len(curve_fcg) < len(curve_jac), f"Even untrained Neural-FCG ({len(curve_fcg)}) should beat Jacobi-PCG ({len(curve_jac)})!"


def test_tight_bbox_and_mixed_precision_neural_fcg_fp64():
    """Verify exact bbox enclosure, y=0 symmetry preservation, and FP64-outer Neural-FCG."""
    torch.manual_seed(11)
    # 1. Tight bbox test with scattered active patch + y=0 symmetry
    act = torch.zeros((48, 28, 64), dtype=torch.bool)
    act[18:27, 0:6, 30:41] = True
    bbox = _compute_tight_bbox(act, half_y=True, margin=4, mult=4)
    assert bbox is not None
    x0, x1, y0, y1, z0, z1 = bbox
    assert y0 == 0, "half_y=True must pin y0 == 0 symmetry plane"
    assert (x1 - x0) % 4 == 0 and (y1 - y0) % 4 == 0 and (z1 - z0) % 4 == 0
    # Zero active cells outside bbox!
    inside = torch.zeros_like(act)
    inside[x0:x1, y0:y1, z0:z1] = True
    assert not bool((act & ~inside).any().item()), "Active cells leaked outside tight bbox!"

    # 2. Mixed-precision FP64-outer / FP32-Neural-MG FCG must hit FP64 rtol=1e-9!
    cx, cy, cz, diag, active = _make_synthetic_gfm_system()
    model = OpCondLinearMG(c0=12, c1=24, c2=32, n_smooth=2).eval()
    b64 = (torch.randn_like(active, dtype=torch.float64) * active.double())
    with torch.no_grad():
        p64, iters, rel = _solve_mixed_precision_neural_fcg(
            model,
            b64,
            cx.double(),
            cy.double(),
            cz.double(),
            diag.double(),
            active.double(),
            d_scale=1.0,
            rtol=1e-9,
            max_iters=60,
        )
    assert rel <= 1e-9, f"Mixed-precision FP64 Neural-FCG failed to reach 1e-9: rel={rel:.3e} ({iters} iters)"
    r_check = b64 - apply_gfm_poisson_3d(p64, cx.double(), cy.double(), cz.double(), diag.double(), active.double())
    rel_check = float(torch.linalg.vector_norm(r_check) / torch.linalg.vector_norm(b64))
    assert rel_check <= 1e-9


def test_projector_hook_clean_attach_detach_restoration():
    """Verify NeuralPoissonProjectorHook cleanly restores all original projector attributes."""
    class _DummyProj:
        def __init__(self):
            self.graph_ok = True
            self.graph = "orig_graph"
            self.block = 4
            self.fine_shape = (16, 12, 16)
        def _build_mg_levels_from_outer(self, *a, **k): return "orig_mg"
        def precondition(self): return "orig_precond"
        def iteration(self): return "orig_iter"

    proj = _DummyProj()
    model = OpCondLinearMG(c0=8, c1=16, c2=24, n_smooth=1).eval()
    with NeuralPoissonProjectorHook(proj, model, mode="standalone", n_iters=3) as hook:
        assert proj.graph_ok is False
        assert proj.graph is None
        assert proj.block == 1
        assert proj._build_mg_levels_from_outer() is None
        assert proj.precondition() is None
        assert hook.stats.n_solves == 0

    assert proj.graph_ok is True
    assert proj.graph == "orig_graph"
    assert proj.block == 4
    assert proj._build_mg_levels_from_outer() == "orig_mg"
    assert proj.precondition() == "orig_precond"
    assert proj.iteration() == "orig_iter"


def test_fast_inplace_operator_bucket_bbox_and_branchless_solve():
    """Verify inplace 7-pt operator matches reference, bucket bbox encloses all active cells, and branchless solve matches."""
    torch.manual_seed(19)
    cx, cy, cz, diag, active = _make_synthetic_gfm_system(B=1, Nx=24, Ny=16, Nz=24)
    p = torch.randn_like(active) * active

    ap_ref = apply_gfm_poisson_3d(p, cx, cy, cz, diag, active)
    ap_fast = apply_gfm_poisson_3d_inplace(p, cx, cy, cz, diag, active)
    rel_diff = float((ap_ref - ap_fast).abs().max().item()) / max(float(ap_ref.abs().max().item()), 1.0)
    assert rel_diff < 1e-6, f"In-place 7-pt operator diverged from reference: rel_diff={rel_diff:.3e}"

    # Bucket bbox quantization test (1-sync GPU metadata + zero active cell leak!)
    act_big = torch.zeros((72, 28, 92), dtype=torch.bool)
    act_big[26:41, 0:7, 50:67] = True
    bbox = _compute_bucket_bbox(act_big, half_y=True, margin=4, bucket_mult=8, min_shape=(24, 16, 24))
    assert bbox is not None
    x0, x1, y0, y1, z0, z1 = bbox
    assert y0 == 0
    assert (x1 - x0) % 8 == 0 and (y1 - y0) % 4 == 0 and (z1 - z0) % 8 == 0
    inside = torch.zeros_like(act_big)
    inside[x0:x1, y0:y1, z0:z1] = True
    assert not bool((act_big & ~inside).any().item()), "Active cell escaped bucket bbox!"

    # Branchless solve body (both cold-start and warm-start) must reduce residual monotonically!
    model = OpCondLinearMG(c0=8, c1=16, c2=24, n_smooth=1).eval()
    b = torch.randn_like(active) * active
    with torch.no_grad():
        p_cold = _solve_graph_body(
            model, cx, cy, cz, diag, b, torch.zeros_like(b), active,
            n_iters=3, amp_dtype=None, use_warm_start=False,
        )
        r_cold = float((b - apply_gfm_poisson_3d(p_cold, cx, cy, cz, diag, active)).norm() / b.norm())
        assert r_cold < 0.85, f"Branchless cold-start failed to reduce residual: {r_cold:.3e}"
        # Warm-starting from p_cold must reduce residual strictly further!
        p_warm = _solve_graph_body(
            model, cx, cy, cz, diag, b, p_cold, active,
            n_iters=3, amp_dtype=None, use_warm_start=True,
        )
        r_warm = float((b - apply_gfm_poisson_3d(p_warm, cx, cy, cz, diag, active)).norm() / b.norm())
        assert r_warm < r_cold, f"Branchless warm-start failed to improve residual: {r_warm:.3e} vs {r_cold:.3e}"


def test_unified_congruence_batch3_scale_invariance_and_viscous_assembly():
    """Verify batched B=3 congruence solver handles 10^9x per-sample scale jumps & viscous assembly is SPD."""
    torch.manual_seed(29)
    cx1, cy1, cz1, d1, a1 = _make_synthetic_gfm_system(B=1, Nx=24, Ny=16, Nz=24)
    # Build B=3 batch with wildly different per-sample operator & RHS scales (1e-4, 1.0, 1e+5)!
    scales_A = torch.tensor([1e-4, 1.0, 1e5], dtype=torch.float32).view(3, 1, 1, 1, 1)
    scales_b = torch.tensor([3e-3, 1.0, 7e4], dtype=torch.float32).view(3, 1, 1, 1, 1)
    cx3 = cx1.repeat(3, 1, 1, 1, 1) * scales_A
    cy3 = cy1.repeat(3, 1, 1, 1, 1) * scales_A
    cz3 = cz1.repeat(3, 1, 1, 1, 1) * scales_A
    d3 = d1.repeat(3, 1, 1, 1, 1) * scales_A
    a3 = a1.repeat(3, 1, 1, 1, 1)
    b_base = torch.randn_like(a1) * a1
    b3 = b_base.repeat(3, 1, 1, 1, 1) * scales_b

    model = OpCondLinearMG(c0=8, c1=16, c2=24, n_smooth=1).eval()
    with torch.no_grad():
        x3 = _solve_congruence_graph_body(
            model, cx3, cy3, cz3, d3, b3, torch.zeros_like(b3), a3,
            n_iters=4, amp_dtype=None, use_warm_start=False,
        )
        # Exact solution scales as scales_b / scales_A across all 3 batch elements!
        expected_ratio = scales_b / scales_A
        x_normed = x3 / expected_ratio
        rel_01 = float((x_normed[0] - x_normed[1]).norm() / x_normed[1].norm().clamp_min(1e-12))
        rel_21 = float((x_normed[2] - x_normed[1]).norm() / x_normed[1].norm().clamp_min(1e-12))
        assert rel_01 < 1e-4 and rel_21 < 1e-4, f"B=3 congruence scaling broke: {rel_01:.2e}, {rel_21:.2e}"

        # Residual must strictly shrink for all 3 independent batch components
        for bi in range(3):
            ap_i = apply_gfm_poisson_3d(x3[bi:bi+1], cx3[bi:bi+1], cy3[bi:bi+1], cz3[bi:bi+1], d3[bi:bi+1], a3[bi:bi+1])
            rel_i = float((b3[bi:bi+1] - ap_i).norm() / b3[bi:bi+1].norm())
            assert rel_i < 0.70, f"Batch item {bi} residual too large: {rel_i:.3e}"

    # Verify assemble_viscous_brinkman_batch_gpu builds strictly SPD batched B=3 operator
    nx, ny, nz = 24, 16, 24
    rho_c = torch.full((nx, ny, nz), 4420.0, dtype=torch.float64)
    mu_c = torch.full((nx, ny, nz), 0.005, dtype=torch.float64)
    mu_c[:, :, 16:] = 0.0  # void above z=16
    n0 = (nx - 1) * ny * nz
    n1 = nx * (ny - 1) * nz
    n2 = nx * ny * (nz - 1)
    idx0 = torch.arange(0, n0, dtype=torch.long)
    idx1 = torch.arange(n0, n0 + n1, dtype=torch.long)
    idx2 = torch.arange(n0 + n1, n0 + n1 + n2, dtype=torch.long)
    u_f = torch.zeros(n0 + n1 + n2, dtype=torch.float64)
    drag_f = torch.zeros(n0 + n1 + n2, dtype=torch.float64)
    u_f[idx2.view(nx, ny, nz - 1)[8:16, 0:6, 8:15].reshape(-1)] = 2.5
    drag_f[idx2.view(nx, ny, nz - 1)[:, :, :8].reshape(-1)] = 1e8

    pack = assemble_viscous_brinkman_batch_gpu(
        rho_c, mu_c, u_f, drag_f, (idx0, idx1, idx2),
        dt=100e-9, dx=4e-6, has_drag=True, free_top=False, half_y=True,
    )
    assert not pack["empty"]
    assert pack["cx"].shape[0] == 3
    # Verify exact SPD symmetry for all 3 axes!
    for axis in range(3):
        xa = torch.randn_like(pack["act"][axis:axis+1]) * pack["act"][axis:axis+1]
        ya = torch.randn_like(pack["act"][axis:axis+1]) * pack["act"][axis:axis+1]
        axa = apply_gfm_poisson_3d(xa, pack["cx"][axis:axis+1], pack["cy"][axis:axis+1], pack["cz"][axis:axis+1], pack["diag"][axis:axis+1], pack["act"][axis:axis+1])
        aya = apply_gfm_poisson_3d(ya, pack["cx"][axis:axis+1], pack["cy"][axis:axis+1], pack["cz"][axis:axis+1], pack["diag"][axis:axis+1], pack["act"][axis:axis+1])
        sym = abs(float((xa * aya).sum() - (ya * axa).sum())) / max(float((xa * axa).sum().abs()), 1e-12)
        assert sym < 1e-5, f"Assembled viscous axis {axis} broke symmetry: {sym}"
        assert float((xa * axa).sum()) > 0.0


def test_galerkin_coarsening_exact_variational_identity_and_v5_theorems():
    """Verify A_c x_c == R A_f (P x_c) to machine precision & OpCondLinearMGv5 exact linearity/resolution scaling."""
    torch.manual_seed(31)
    # Test on BOTH even (24, 16, 24) AND odd-sized (21, 13, 19) irregular 3D keyhole domains!
    for shp in [(24, 16, 24), (21, 13, 19)]:
        cx, cy, cz, diag, active = _make_synthetic_gfm_system(B=1, Nx=shp[0], Ny=shp[1], Nz=shp[2])
        coarse = galerkin_coarsen_7pt_3d(cx, cy, cz, diag, active)
        xc = torch.randn_like(coarse["active"]) * coarse["active"]
        # Direct coarse operator apply A_c x_c
        ac_xc = apply_gfm_poisson_3d(
            xc, coarse["cx"], coarse["cy"], coarse["cz"], coarse["diag"], coarse["active"]
        )
        # Variational product R (A_f (P x_c))
        xf = galerkin_prolong_3d(xc, coarse["fine_shape"], active)
        af_xf = apply_gfm_poisson_3d(xf, cx, cy, cz, diag, active)
        r_af_p_xc = galerkin_restrict_3d(af_xf, coarse["pad_xyz"]) * coarse["active"]
        rel_gal = float((ac_xc - r_af_p_xc).norm() / ac_xc.norm().clamp_min(1e-12))
        assert rel_gal < 1e-5, f"Galerkin variational identity failed on {shp}: rel_err={rel_gal:.3e}"

    # Verify OpCondLinearMGv5 exact zero fixed point, superposition linearity, and 10x scale equivariance!
    cx, cy, cz, diag, active = _make_synthetic_gfm_system(B=1, Nx=24, Ny=16, Nz=24)
    model = OpCondLinearMGv5(c0=12, c1=16, c2=24, c3=32, n_smooth=2, n_coarse_iters=8).eval()
    with torch.no_grad():
        ctx = model.encode_operator(cx, cy, cz, diag, active)
        z0 = model.apply_precond(torch.zeros_like(active), ctx, cx, cy, cz, diag, active)
        assert float(z0.abs().max()) == 0.0

        r1 = torch.randn_like(active) * active
        r2 = torch.randn_like(active) * active
        a_s, b_s = -4.2, 6.7
        z1 = model.apply_precond(r1, ctx, cx, cy, cz, diag, active)
        z2 = model.apply_precond(r2, ctx, cx, cy, cz, diag, active)
        z12 = model.apply_precond(a_s * r1 + b_s * r2, ctx, cx, cy, cz, diag, active)
        rel_lin = float((z12 - (a_s * z1 + b_s * z2)).norm() / (z12.norm() + 1e-12))
        assert rel_lin < 1e-5, f"OpCondLinearMGv5 broke exact linearity: {rel_lin:.3e}"

        out1 = model.solve_iterative(r1, cx, cy, cz, diag, active, n_iters=4)
        out10 = model.solve_iterative(10.0 * r1, cx, cy, cz, diag, active, n_iters=4)
        rel_sc = float((out10["p"] - 10.0 * out1["p"]).norm() / (out10["p"].norm() + 1e-12))
        assert rel_sc < 1e-5, f"OpCondLinearMGv5 broke 10x scale equivariance: {rel_sc:.3e}"

        # Even UNTRAINED Epoch-0 OpCondLinearMGv5 must crush Jacobi-PCG via exact 4-level Galerkin spine!
        _, c_fcg = model.solve_neural_fcg(r1, cx, cy, cz, diag, active, rtol=1e-6, max_iters=25)
        _, c_jac = jacobi_pcg_baseline(r1, cx, cy, cz, diag, active, rtol=1e-6, max_iters=120)
        assert c_fcg[-1] <= 1e-6, f"Untrained v5 FCG did not converge: {c_fcg[-1]:.3e}"
        assert len(c_fcg) * 2 < len(c_jac), f"Untrained v5 FCG ({len(c_fcg)-1}) should be >2x faster than Jacobi ({len(c_jac)-1})!"


def test_hard_operator_buffer_and_zero_gt_distillation(tmp_path):
    """Verify Zero-GT HardOperatorBuffer, synthetic RHS consistency, and variable-shape distillation."""
    torch.manual_seed(51)
    buf = HardOperatorBuffer(max_ops=3, collect_thr=1e-4, min_solve_gap=1, periodic_stride=0)

    # Feed 4 variable-shape congruence-normalized operators (1 easy + 3 hard + 1 even harder to test eviction)
    shapes = [(16, 12, 16), (20, 12, 16), (16, 16, 20), (24, 12, 16), (20, 16, 20)]
    pre_rels = [2e-5, 3e-4, 8e-4, 5e-4, 2e-3]
    for shp, pr in zip(shapes, pre_rels):
        cx, cy, cz, diag, act = _make_synthetic_gfm_system(B=1, Nx=shp[0], Ny=shp[1], Nz=shp[2])
        inv_sd = torch.where(act > 0.5, diag.clamp_min(1e-12).rsqrt(), torch.zeros_like(diag))
        cx_t = cx * inv_sd[:, :, :-1] * inv_sd[:, :, 1:]
        cy_t = cy * inv_sd[:, :, :, :-1] * inv_sd[:, :, :, 1:]
        cz_t = cz * inv_sd[:, :, :, :, :-1] * inv_sd[:, :, :, :, 1:]
        buf.observe(
            pre_guard_rel=pr,
            post_guard_rel=min(pr, 8e-5),
            extra_fcg_iters=1 if pr > 1e-4 else 0,
            cx_t=cx_t, cy_t=cy_t, cz_t=cz_t, act_t=act,
        )

    assert buf.n_seen == 5
    assert buf.n_guard_triggers == 4
    assert len(buf.records) == 3
    # Priority eviction must keep the 3 hardest residuals (2e-3, 8e-4, 5e-4), evicting 3e-4!
    kept = sorted([r.pre_guard_rel for r in buf.records])
    assert kept[0] >= 4.9e-4 and kept[-1] >= 1.9e-3

    # Save / load round-trip
    save_p = tmp_path / "hard_ops.pt"
    buf.save(save_p)
    buf2 = HardOperatorBuffer.load(save_p)
    assert len(buf2.records) == 3
    assert buf2.records[0].shape == buf.records[0].shape

    # Verify exact b_syn == A_tilde x_syn consistency
    rec0 = buf2.records[0]
    cx0 = torch.from_numpy(rec0.cx)[None, None]
    cy0 = torch.from_numpy(rec0.cy)[None, None]
    cz0 = torch.from_numpy(rec0.cz)[None, None]
    act0 = torch.from_numpy(rec0.active)[None, None]
    d0 = torch.ones_like(act0)
    b_syn, x_syn = sample_long_horizon_synthetic_rhs(cx0, cy0, cz0, d0, act0)
    ax_syn = apply_gfm_poisson_3d(x_syn, cx0, cy0, cz0, d0, act0)
    rel_rhs = float((b_syn - ax_syn).norm() / b_syn.norm().clamp_min(1e-12))
    assert rel_rhs < 1e-5, f"Synthetic RHS inconsistency: {rel_rhs:.3e}"

    # Verify variable-shape Zero-GT self-supervised distillation strictly lowers K=3 residual
    model = OpCondLinearMGv5(c0=8, c1=12, c2=16, c3=24, n_smooth=1, n_coarse_iters=6)
    res = distill_hard_operators_self_supervised(
        model, buf2.records, steps=10, accum_steps=2, k_train=3, lr=2e-3,
        anchor_lambda=1e-4, seed=7, verbose=False,
    )
    assert res["after"]["mean_rel_k3"] < res["before"]["mean_rel_k3"], (
        f"Zero-GT distillation failed to reduce residual: "
        f"{res['before']['mean_rel_k3']:.3e} -> {res['after']['mean_rel_k3']:.3e}"
    )


def test_long_horizon_pore_and_spatter_telemetry():
    """Verify exact 3D connected-component trapped keyhole pore & spatter droplet detection."""
    nx, ny, nz = 24, 12, 32
    n_metal = 20
    dx_um = 4.0
    phi = np.zeros((nx, ny, nz), dtype=np.float32)
    T = np.full((nx, ny, nz), 300.0, dtype=np.float32)

    # Solid substrate below n_metal
    phi[:, :, :n_metal] = 1.0
    # Melt pool around center
    phi[8:16, 0:6, 10:n_metal] = 1.0
    T[8:16, 0:6, 10:n_metal] = 2400.0

    # Open keyhole cavity connected to top atmosphere (z = 14..nz-1, depth = (20-14)*4 = 24 um)
    phi[11:13, 0:2, 14:n_metal] = 0.0

    # Detached trapped sub-surface keyhole pore (2x2x2 = 8 voxels touching y=0 symmetry plane -> 2x mirrored = 16 voxels!)
    phi[6:8, 0:2, 10:12] = 0.0

    # Detached hot liquid spatter droplet floating above substrate (2x1x2 = 4 voxels at y=3, NOT touching y=0!)
    phi[18:20, 3:4, 24:26] = 1.0
    T[18:20, 3:4, 24:26] = 2500.0

    tele = compute_long_horizon_telemetry(phi, T, dx_um=dx_um, n_metal=n_metal, T_liq=1928.0, half_y=True, eta_eff=0.81)
    assert tele["trapped_pore_count"] == 1, f"Expected 1 trapped pore, got {tele['trapped_pore_count']}"
    assert abs(tele["trapped_pore_vol_um3"] - 16.0 * (dx_um ** 3)) < 1e-3
    assert abs(tele["deepest_pore_depth_um"] - (n_metal - 10) * dx_um) < 1e-3
    assert tele["spatter_droplet_count"] == 1, f"Expected 1 spatter droplet, got {tele['spatter_droplet_count']}"
    assert abs(tele["spatter_vol_um3"] - 4.0 * (dx_um ** 3)) < 1e-3
    assert abs(tele["eta_eff"] - 0.81) < 1e-6


def test_fused_warp_stencils_and_separable_v5_exact_parity():
    """Verify 10x fused Warp 7-pt stencils match PyTorch to <1e-5 and separable v5.2 stays strictly linear."""
    torch.manual_seed(61)
    cx, cy, cz, diag, act = _make_synthetic_gfm_system(B=2, Nx=20, Ny=14, Nz=20)
    p = torch.randn_like(act) * act
    r = torch.randn_like(act) * act

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        p_g, r_g, cx_g, cy_g, cz_g, d_g, a_g = [t.to(dev) for t in (p, r, cx, cy, cz, diag, act)]
        with torch.no_grad():
            assert can_use_fused_warp_stencil(p_g)
            ap_ref = apply_gfm_poisson_3d(p_g, cx_g, cy_g, cz_g, d_g, a_g)
            ap_wp = apply7_fused_warp(p_g, cx_g, cy_g, cz_g, d_g, a_g)
            assert float((ap_wp - ap_ref).norm() / ap_ref.norm().clamp_min(1e-12)) < 1e-5

            res_ref = (r_g - ap_ref) * a_g
            res_wp = residual_fused_warp(r_g, p_g, cx_g, cy_g, cz_g, d_g, a_g)
            assert float((res_wp - res_ref).norm() / res_ref.norm().clamp_min(1e-12)) < 1e-5

            w_t = torch.tensor(0.67, device=dev, dtype=torch.float32)
            j_ref = (p_g + w_t * res_ref / d_g.clamp_min(1e-12)) * a_g
            j_wp_s = jacobi_step_fused_warp(p_g, r_g, cx_g, cy_g, cz_g, d_g, a_g, 0.67)
            j_wp_t = jacobi_step_fused_warp(p_g, r_g, cx_g, cy_g, cz_g, d_g, a_g, w_t)
            assert float((j_wp_s - j_ref).norm() / j_ref.norm().clamp_min(1e-12)) < 1e-5
            assert float((j_wp_t - j_ref).norm() / j_ref.norm().clamp_min(1e-12)) < 1e-5

    # Verify separable=True OpCondLinearMGv5 preserves exact zero fixed point & superposition linearity!
    model_sep = OpCondLinearMGv5(c0=8, c1=12, c2=16, c3=24, n_smooth=1, n_coarse_iters=6, separable=True).eval()
    with torch.no_grad():
        ctx = model_sep.encode_operator(cx[:1], cy[:1], cz[:1], diag[:1], act[:1])
        z0 = model_sep.apply_precond(torch.zeros_like(act[:1]), ctx, cx[:1], cy[:1], cz[:1], diag[:1], act[:1])
        assert float(z0.abs().max()) == 0.0
        r1 = r[:1]
        r2 = p[:1]
        z1 = model_sep.apply_precond(r1, ctx, cx[:1], cy[:1], cz[:1], diag[:1], act[:1])
        z2 = model_sep.apply_precond(r2, ctx, cx[:1], cy[:1], cz[:1], diag[:1], act[:1])
        z12 = model_sep.apply_precond(2.5 * r1 - 1.7 * r2, ctx, cx[:1], cy[:1], cz[:1], diag[:1], act[:1])
        rel_lin = float((z12 - (2.5 * z1 - 1.7 * z2)).norm() / (z12.norm() + 1e-12))
        assert rel_lin < 1e-5, f"Separable OpCondLinearMGv5 broke linearity: {rel_lin:.3e}"
