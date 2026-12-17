#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A800 benchmark & parity check for v3 fused GPU-resident free_surface_step."""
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
from lpbf_ops.step_fs import free_surface_step
from lpbf_ops.viscous import uniform_geometry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=40)
    ap.add_argument("--nz", type=int, default=64)
    ap.add_argument("--dx", type=float, default=3.0e-6)
    ap.add_argument("--dt", type=float, default=3.0e-8)
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    mesh = build_uniform(args.nx, args.ny, args.nz, args.dx, args.dx, args.dx)
    geom = uniform_geometry(mesh)
    shp = (args.nx, args.ny, args.nz)
    ii, jj, kk = np.indices(shp)
    z_surf = int(0.65 * args.nz)
    r2 = ((ii - args.nx // 2) * args.dx) ** 2 + (jj * args.dx) ** 2
    kh = np.where(r2 < (30e-6) ** 2, 10.0 * (1.0 - r2 / (30e-6) ** 2), 0.0)
    phi = (kk < (z_surf - kh)).astype(np.float64).ravel()
    dist2 = ((ii - args.nx // 2) * args.dx) ** 2 + (jj * args.dx) ** 2 + ((kk - (z_surf - 2)) * args.dx) ** 2
    fl = np.clip(1.0 - dist2 / (65e-6) ** 2, 0.0, 1.0).ravel()
    eff_fl = np.clip(fl + (1.0 - phi), 0.0, 1.0)
    beta_c = 1.0e10 * (1.0 - eff_fl) ** 2 / (eff_fl ** 3 + 1.0e-4)
    drag_f = 0.5 * (beta_c[mesh.left] + beta_c[mesh.right])
    kappa = np.where(phi > 0.1, 1.0 / (5.0 * args.dx), 0.0)
    p_rec = np.where(r2.ravel() < (25e-6) ** 2, 1.5e5, 0.0)
    rng = np.random.default_rng(7)
    extra_f = rng.normal(0.0, 1e6, mesh.n_faces)
    vel = (
        np.zeros((args.nx + 1, args.ny, args.nz)),
        np.zeros((args.nx, args.ny + 1, args.nz)),
        np.zeros((args.nx, args.ny, args.nz + 1)),
    )
    vel[0][1:-1] = rng.normal(0.0, 0.1, (args.nx - 1, args.ny, args.nz))

    for mp in ("fp64", "fp32"):
        # Warmup
        u_cur, p_cur, info0 = free_surface_step(
            mesh, phi, kappa, vel, args.dt, geom,
            rho_l=4405.0, rho_g=44.05, mu=4.03e-3, sigma=1.65,
            extra_force=extra_f, do_viscous=True, mu_gas=1.8e-5,
            projection_rtol=1e-12, capillary="gfm", drag_face=drag_f,
            free_top=True, projection="warp", gravity_z=-9.81,
            symmetry=(1, -1), p_recoil=p_rec, capillary_theta=0.2,
            p_init=None, warp_graph_block=4, preconditioner="mg",
            mg_precision=mp, forces_backend="warp", viscous_backend="warp",
            viscous_rtol=1e-7,
        )
        ts, tv, tp, tcg = [], [], [], []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            u_cur, p_cur, inf = free_surface_step(
                mesh, phi, kappa, u_cur, args.dt, geom,
                rho_l=4405.0, rho_g=44.05, mu=4.03e-3, sigma=1.65,
                extra_force=extra_f, do_viscous=True, mu_gas=1.8e-5,
                projection_rtol=1e-12, capillary="gfm", drag_face=drag_f,
                free_top=True, projection="warp", gravity_z=-9.81,
                symmetry=(1, -1), p_recoil=p_rec, capillary_theta=0.2,
                p_init=p_cur, warp_graph_block=4, preconditioner="mg",
                mg_precision=mp, forces_backend="warp", viscous_backend="warp",
                viscous_rtol=1e-7,
            )
            ts.append(time.perf_counter() - t0)
            tv.append(inf["t_viscous_s"])
            tp.append(inf["t_projection_s"])
            tcg.append(inf["t_cg_s"])
        print(f"[v3 Fused mg_precision={mp}] total={1000*np.mean(ts):.2f} ms (min {1000*np.min(ts):.2f} ms) | "
              f"visc={1000*np.mean(tv):.2f} ms | proj={1000*np.mean(tp):.2f} ms (cg={1000*np.mean(tcg):.2f} ms) | "
              f"iters={inf['cg_iterations']} div={inf['div_linf']:.2e} fused={inf.get('fused_gpu_fs')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
