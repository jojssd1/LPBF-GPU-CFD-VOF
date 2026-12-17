#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A800 / RTX benchmark & parity verifier for the zero-atomic SRBGS MG-PCG patch.

Usage (on A800 or local RTX GPU):
    python3 tools/bench_mg_speedup.py
    python3 tools/bench_mg_speedup.py --nx 128 --ny 40 --nz 64 --repeats 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.gfm import face_jump
from lpbf_ops.gfm_warp import (
    WARP_AVAILABLE,
    _MGPCGProjector,
    gfm_project_warp,
    mg_precondition_vector_fp64,
)
from lpbf_ops.viscous import component_lattice, uniform_geometry
from lpbf_ops.viscous_warp import viscous_predict_warp


def build_lpbf_problem(nx: int, ny: int, nz: int, dx: float = 3.0e-6):
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    geom = uniform_geometry(mesh)
    shp = (nx, ny, nz)
    ii, jj, kk = np.indices(shp)
    # Bare plate: metal below z = 0.65 * nz, keyhole depression at center
    z_surf = int(0.65 * nz)
    r2 = ((ii - nx // 2) * dx) ** 2 + (jj * dx) ** 2
    kh_depth = np.where(r2 < (30e-6) ** 2, 10.0 * (1.0 - r2 / (30e-6) ** 2), 0.0)
    phi = (kk < (z_surf - kh_depth)).astype(np.float64).ravel()

    # Melt pool around keyhole
    dist2 = ((ii - nx // 2) * dx) ** 2 + (jj * dx) ** 2 + ((kk - (z_surf - 2)) * dx) ** 2
    fl = np.clip(1.0 - dist2 / (65e-6) ** 2, 0.0, 1.0).ravel()

    rho = np.where(phi > 0.5, 4405.0, 44.05)
    rho_f = 0.5 * (rho[mesh.left] + rho[mesh.right])
    eff_fl = np.clip(fl + (1.0 - phi), 0.0, 1.0)
    beta_c = 1.0e10 * (1.0 - eff_fl) ** 2 / (eff_fl ** 3 + 1.0e-4)
    beta_f = 0.5 * (beta_c[mesh.left] + beta_c[mesh.right])

    kappa = np.zeros(mesh.n_cells, dtype=np.float64)
    kappa[phi > 0.1] = 1.0 / (5.0 * dx)
    p_rec = np.zeros(mesh.n_cells, dtype=np.float64)
    p_rec[r2.ravel() < (25e-6) ** 2] = 1.5e5
    jump = face_jump(mesh, phi, kappa, 1.52, p_recoil=p_rec)

    rng = np.random.default_rng(123)
    u_face = rng.normal(0.0, 0.2, size=mesh.n_faces)
    return mesh, geom, phi, rho, rho_f, beta_f, jump, u_face


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=40)
    ap.add_argument("--nz", type=int, default=64)
    ap.add_argument("--dx", type=float, default=3.0e-6)
    ap.add_argument("--dt", type=float, default=5.0e-8)
    ap.add_argument("--rtol", type=float, default=1.0e-12)
    ap.add_argument("--mg-precision", type=str, default="fp64", choices=("fp64", "fp32"))
    ap.add_argument("--graph-block", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    print(f"WARP_AVAILABLE={WARP_AVAILABLE} | grid={args.nx}x{args.ny}x{args.nz} "
          f"({args.nx*args.ny*args.nz:,} cells) | mg_precision={args.mg_precision}")
    if not WARP_AVAILABLE:
        print("CUDA Warp not available on this host; exiting.")
        return 1

    mesh, geom, phi, rho, rho_f, beta_f, jump, u_face = build_lpbf_problem(
        args.nx, args.ny, args.nz, args.dx
    )

    # 1. SPD symmetry check on a smaller slice or full grid
    w = mesh.area / mesh.dist / (rho_f + args.dt * beta_f)
    cx = w[component_lattice(mesh, 0, geom)]
    cy = w[component_lattice(mesh, 1, geom)]
    cz = w[component_lattice(mesh, 2, geom)]
    proj = _MGPCGProjector((args.nx, args.ny, args.nz), "fp64", args.graph_block)
    proj.upload(cx, cy, cz)
    rng = np.random.default_rng(7)
    r1 = rng.normal(size=mesh.n_cells); r1 -= r1.mean()
    r2 = rng.normal(size=mesh.n_cells); r2 -= r2.mean()
    z1 = mg_precondition_vector_fp64(proj, r1)
    z2 = mg_precondition_vector_fp64(proj, r2)
    lhs, rhs = float(r1 @ z2), float(r2 @ z1)
    sym_err = abs(lhs - rhs) / max(abs(lhs), 1e-300)
    print(f"[Check 1] MG V-cycle SPD symmetry ({len(proj.levels)} levels): "
          f"rel_err={sym_err:.3e}, r1.z1={float(r1@z1):.3e} -> "
          f"{'PASS' if sym_err < 1e-8 and float(r1@z1) > 0 else 'FAIL'}")

    # 2. Warmup + timed projection benchmark
    u_out, p_out, info0 = gfm_project_warp(
        mesh, u_face, args.dt, rho_f, jump,
        rtol=args.rtol, drag_face=beta_f,
        precond="mg", mg_precision=args.mg_precision,
        graph_block=args.graph_block,
    )
    print(f"[Warmup]  iters={info0['cg_iterations']} res={info0['cg_relative_residual']:.2e} "
          f"div_linf={info0['div_linf']:.2e} levels={info0['mg_levels']} graph={info0['mg_graph']}")

    times = []
    t_asm, t_h2d, t_cg, t_d2h, t_fix = [], [], [], [], []
    p_init = p_out
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        u_out, p_out, info = gfm_project_warp(
            mesh, u_face, args.dt, rho_f, jump,
            rtol=args.rtol, drag_face=beta_f, p_init=p_init,
            precond="mg", mg_precision=args.mg_precision,
            graph_block=args.graph_block,
        )
        times.append(time.perf_counter() - t0)
        t_asm.append(info["t_assembly_s"])
        t_h2d.append(info["t_h2d_s"])
        t_cg.append(info["t_cg_s"])
        t_d2h.append(info["t_d2h_s"])
        t_fix.append(info["t_refine_s"])

    print(f"[Bench Projection ({args.repeats} runs, warm-start)]")
    print(f"  Total   : {1000*np.mean(times):.2f} ms  (min {1000*np.min(times):.2f} ms)")
    print(f"  Assembly: {1000*np.mean(t_asm):.2f} ms | H2D+MGbuild: {1000*np.mean(t_h2d):.2f} ms | "
          f"CG: {1000*np.mean(t_cg):.2f} ms | D2H: {1000*np.mean(t_d2h):.2f} ms | Post: {1000*np.mean(t_fix):.2f} ms")
    print(f"  Last    : iters={info['cg_iterations']} res={info['cg_relative_residual']:.2e} div_linf={info['div_linf']:.2e}")

    # Cold-start benchmark (p_init=None)
    t_cold = []
    for _ in range(min(5, args.repeats)):
        t0 = time.perf_counter()
        _, _, infc = gfm_project_warp(
            mesh, u_face, args.dt, rho_f, jump,
            rtol=args.rtol, drag_face=beta_f, p_init=None,
            precond="mg", mg_precision=args.mg_precision,
            graph_block=args.graph_block,
        )
        t_cold.append(time.perf_counter() - t0)
    print(f"[Bench Projection (cold-start)] Total={1000*np.mean(t_cold):.2f} ms | "
          f"CG={1000*infc['t_cg_s']:.2f} ms | iters={infc['cg_iterations']} | div_linf={infc['div_linf']:.2e}")

    # 3. Viscous predictor benchmark
    shp = (args.nx, args.ny, args.nz)
    ux = np.zeros((args.nx + 1, args.ny, args.nz), dtype=np.float64)
    uy = np.zeros((args.nx, args.ny + 1, args.nz), dtype=np.float64)
    uz = np.zeros((args.nx, args.ny, args.nz + 1), dtype=np.float64)
    ux[1:-1] = rng.normal(0.0, 0.1, size=(args.nx - 1, args.ny, args.nz))
    mu = np.where(phi > 0.5, 4.03e-3, 1.8e-5).reshape(shp)
    rho3 = rho.reshape(shp)
    # warmup
    viscous_predict_warp(mesh, (ux, uy, uz), args.dt, rho3, mu, drag_face=beta_f, rtol=1e-7)
    tv = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        _, vinfo = viscous_predict_warp(mesh, (ux, uy, uz), args.dt, rho3, mu, drag_face=beta_f, rtol=1e-7)
        tv.append(time.perf_counter() - t0)
    print(f"[Bench Viscous ({args.repeats} runs)] Total={1000*np.mean(tv):.2f} ms | iters={vinfo['iterations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
