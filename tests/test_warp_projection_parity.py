# -*- coding: utf-8 -*-
"""CPU vs Warp parity + exact-Galerkin / SPD checks for MG-PCG."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path("C:/Users/user/WorkBuddy/2026-11-28-03-00-24/GPU-CFD-LPBF-warp-upgraded/vof3d_solver_TC4card_20261104")
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.gfm import face_jump, gfm_project
from lpbf_ops.gfm_warp import (face_jump_warp, gfm_project_warp, available,
                               _mg_coarsen_cond, _mg_diag_from_cond,
                               _MGPCGProjector, mg_precondition_vector_fp64)
from lpbf_ops.viscous import uniform_geometry, component_lattice
from lpbf_ops.operators import gradient


def _problem():
    mesh = build_uniform(16, 12, 10, 5e-6, 5e-6, 5e-6)
    rng = np.random.default_rng(7)
    n = mesh.n_cells
    phi = np.zeros(n)
    phi[: n // 2] = 1.0
    phi[n // 2 : n // 2 + 8] = rng.uniform(0.1, 0.9, 8)
    kappa = np.zeros(n)
    kappa[phi > 0.1] = 1.0 / 5e-6
    prec = np.zeros(n)
    prec[phi > 0.5] = rng.uniform(1e4, 2e5, int((phi > 0.5).sum()))
    j = face_jump(mesh, phi, kappa, 1.65, p_recoil=prec)
    rho = np.where(phi > 0.5, 4400.0, 44.0)
    rf = 0.5 * (rho[mesh.left] + rho[mesh.right])
    u = rng.normal(0, 0.01, mesh.n_faces)
    return mesh, phi, kappa, prec, j, rf, u


def _conds(mesh, rho_face=None):
    geom = uniform_geometry(mesh)
    shp = (geom["nx"], geom["ny"], geom["nz"])
    if rho_face is None:
        rho_face = np.ones(mesh.n_faces)
    w = mesh.area / mesh.dist / rho_face
    return (w[component_lattice(mesh, 0, geom)],
            w[component_lattice(mesh, 1, geom)],
            w[component_lattice(mesh, 2, geom)], shp)


def _cond_to_sparse(cx, cy, cz, shape):
    nx, ny, nz = shape
    dg = _mg_diag_from_cond(cx, cy, cz, shape)
    A = sp.diags(dg.ravel())
    ii, jj, kk = np.indices((nx - 1, ny, nz))
    li = ((ii * ny + jj) * nz + kk).ravel()
    ri = li + ny * nz
    f = cx.ravel()
    A += sp.coo_matrix((-f, (li, ri)), shape=A.shape) + sp.coo_matrix((-f, (ri, li)), shape=A.shape)
    ii, jj, kk = np.indices((nx, ny - 1, nz))
    li = ((ii * ny + jj) * nz + kk).ravel()
    ri = li + nz
    f = cy.ravel()
    A += sp.coo_matrix((-f, (li, ri)), shape=A.shape) + sp.coo_matrix((-f, (ri, li)), shape=A.shape)
    ii, jj, kk = np.indices((nx, ny, nz - 1))
    li = ((ii * ny + jj) * nz + kk).ravel()
    ri = li + 1
    f = cz.ravel()
    A += sp.coo_matrix((-f, (li, ri)), shape=A.shape) + sp.coo_matrix((-f, (ri, li)), shape=A.shape)
    return A.tocsr()


def _prolong(shape):
    nx, ny, nz = shape
    cn = (nx // 2, ny // 2, nz // 2)
    ii, jj, kk = np.indices((nx, ny, nz))
    rows = ((ii * ny + jj) * nz + kk).ravel()
    cols = (((ii // 2) * cn[1] + (jj // 2)) * cn[2] + (kk // 2)).ravel()
    return sp.coo_matrix((np.ones(len(rows)), (rows, cols)),
                         shape=(nx * ny * nz, int(np.prod(cn)))).tocsr()


def test_galerkin_exact():
    """Test A: (P x)^T A_f (P x) == x^T A_c x with R = P^T."""
    mesh = build_uniform(16, 12, 10, 5e-6, 5e-6, 5e-6)
    _, _, _, _, j, rf, _ = _problem()
    cx, cy, cz, shape = _conds(mesh, rf)
    A_f = _cond_to_sparse(cx, cy, cz, shape)
    cx2, cy2, cz2, shape2 = _mg_coarsen_cond(cx, cy, cz)
    A_c = _cond_to_sparse(cx2, cy2, cz2, shape2)
    P = _prolong(shape)
    rng = np.random.default_rng(11)
    x = rng.normal(size=A_c.shape[0])
    qf = (P @ x) @ (A_f @ (P @ x))
    qc = x @ (A_c @ x)
    rel = abs(qf - qc) / max(abs(qf), 1e-300)
    assert rel < 1e-12, (qf, qc, rel)


def test_vcycle_spd_and_convergence():
    """Test B: V-cycle M is SPD-symmetric and converges monotonically."""
    if not available():
        return
    mesh = build_uniform(16, 12, 10, 5e-6, 5e-6, 5e-6)
    _, _, _, _, j, rf, u = _problem()
    cx, cy, cz, shape = _conds(mesh, rf)
    A_f = _cond_to_sparse(cx, cy, cz, shape)
    proj = _MGPCGProjector(shape, "fp64", 4)
    proj.upload(cx, cy, cz)
    rng = np.random.default_rng(13)
    r1 = rng.normal(size=A_f.shape[0]); r1 -= r1.mean()
    r2 = rng.normal(size=A_f.shape[0]); r2 -= r2.mean()
    z1 = mg_precondition_vector_fp64(proj, r1)
    z2 = mg_precondition_vector_fp64(proj, r2)
    lhs, rhs = r1 @ z2, r2 @ z1
    assert abs(lhs - rhs) / max(abs(lhs), 1e-300) < 1e-8, (lhs, rhs)
    assert r1 @ z1 > 0.0

    import warp as wp
    from lpbf_ops.gfm_warp import _mg_zero_x_f64
    wp.copy(proj.levels[0]["b"], wp.from_numpy(r1, device="cuda"))
    for lev in proj.levels:
        wp.launch(_mg_zero_x_f64, dim=lev["n"], inputs=[lev["x"], int(lev["n"])], device="cuda")
    prev = np.linalg.norm(r1)
    for _ in range(10):
        proj._vcycle(0)
        z = proj.levels[0]["x"].numpy().astype(np.float64)
        cur = np.linalg.norm(r1 - A_f @ z)
        assert cur < prev, (prev, cur)
        prev = cur
    assert prev / np.linalg.norm(r1) < 0.05



def test_mg_pcg_parity():
    """MG-PCG fp64/fp32 must match CPU and keep div < 1e-8."""
    if not available():
        return
    mesh = build_uniform(16, 12, 10, 5e-6, 5e-6, 5e-6)
    rng = np.random.default_rng(3)
    p_true = rng.normal(size=mesh.n_cells)
    p_true -= p_true.mean()
    rho_face = np.ones(mesh.n_faces) * 1000.0
    jump = np.zeros(mesh.n_faces)
    dt = 1e-7
    u = dt * gradient(mesh, p_true) / rho_face[0]
    _, pc, _ = gfm_project(mesh, u, dt, rho_face, jump, rtol=1e-12)
    for mp in ("fp64", "fp32"):
        _, pm, im = gfm_project_warp(mesh, u, dt, rho_face, jump, rtol=1e-10,
                                     precond="mg", mg_precision=mp, graph_block=4)
        assert im["div_linf"] < 1e-8, (mp, im["div_linf"])
        assert np.max(np.abs(pm - pc)) < 1e-6, (mp, np.max(np.abs(pm - pc)))


def main() -> int:
    print("WARP_AVAILABLE", available())
    mesh, phi, kappa, prec, jc, rf, u = _problem()
    jw = face_jump_warp(mesh, phi, kappa, 1.65, p_recoil=prec)
    ej = float(np.max(np.abs(jc - jw)))
    uc, pc, ic = gfm_project(mesh, u, 1e-7, rf, jc, rtol=1e-10)
    uw, pw, iw = gfm_project_warp(mesh, u, 1e-7, rf, jw, rtol=1e-10)
    eu, ep = float(np.max(np.abs(uc - uw))), float(np.max(np.abs(pc - pw)))
    print("face_jump", ej, "jacobi u/p/div", eu, ep, iw["div_linf"])
    ok = ej < 1e-8 and eu < 1e-6 and ep < 1e-2 and iw["div_linf"] <= 1.2 * ic["div_linf"]
    print("PARITY PASS" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
