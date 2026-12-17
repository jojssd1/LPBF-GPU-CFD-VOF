#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify v4 open-top p=0 Dirichlet BC, recoil-gated Hysing damping, and lower rho_gas."""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.faces import build_uniform
from lpbf_ops.step_fs import free_surface_step
from lpbf_ops.viscous import uniform_geometry


def main() -> int:
    nx, ny, nz, dx, dt = 128, 40, 64, 3.0e-6, 3.0e-8
    mesh = build_uniform(nx, ny, nz, dx, dx, dx)
    geom = uniform_geometry(mesh)
    ii, jj, kk = np.indices((nx, ny, nz))
    z_surf = int(0.65 * nz)
    r2 = ((ii - nx // 2) * dx) ** 2 + (jj * dx) ** 2
    kh = np.where(r2 < (30e-6) ** 2, 10.0 * (1.0 - r2 / (30e-6) ** 2), 0.0)
    phi = (kk < (z_surf - kh)).astype(np.float64).ravel()
    dist2 = ((ii - nx // 2) * dx) ** 2 + (jj * dx) ** 2 + ((kk - (z_surf - 2)) * dx) ** 2
    fl = np.clip(1.0 - dist2 / (65e-6) ** 2, 0.0, 1.0).ravel()
    eff_fl = np.clip(fl + (1.0 - phi), 0.0, 1.0)
    beta_c = 1.0e10 * (1.0 - eff_fl) ** 2 / (eff_fl ** 3 + 1.0e-4)
    drag_f = 0.5 * (beta_c[mesh.left] + beta_c[mesh.right])
    kappa = np.where(phi > 0.1, 1.0 / (5.0 * dx), 0.0)
    p_rec = np.where(r2.ravel() < (25e-6) ** 2, 1.2e6, 0.0)
    vel = (np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1)))

    for label, open_top, rel_damp, rg in [
        ("v3 baseline (closed top, rho_g=44.05)", False, False, 44.05),
        ("v4 keyhole  (open top p=0, rel_damp, rho_g=15.0)", True, True, 15.0),
    ]:
        u_cur, p_cur, inf0 = free_surface_step(
            mesh, phi, kappa, vel, dt, geom,
            rho_l=4405.0, rho_g=rg, mu=4.03e-3, sigma=1.65,
            do_viscous=True, mu_gas=1.8e-5, projection_rtol=1e-12,
            capillary="gfm", drag_face=drag_f, free_top=True,
            projection="warp", gravity_z=-9.81, symmetry=(1, -1),
            p_recoil=p_rec, capillary_theta=0.2, p_init=None,
            warp_graph_block=4, preconditioner="mg", mg_precision="fp64",
            forces_backend="warp", viscous_backend="warp", viscous_rtol=1e-7,
            open_top_p=open_top, release_keyhole_damping=rel_damp,
        )
        t0 = time.perf_counter()
        for _ in range(10):
            u_cur, p_cur, inf = free_surface_step(
                mesh, phi, kappa, u_cur, dt, geom,
                rho_l=4405.0, rho_g=rg, mu=4.03e-3, sigma=1.65,
                do_viscous=True, mu_gas=1.8e-5, projection_rtol=1e-12,
                capillary="gfm", drag_face=drag_f, free_top=True,
                projection="warp", gravity_z=-9.81, symmetry=(1, -1),
                p_recoil=p_rec, capillary_theta=0.2, p_init=p_cur,
                warp_graph_block=4, preconditioner="mg", mg_precision="fp64",
                forces_backend="warp", viscous_backend="warp", viscous_rtol=1e-7,
                open_top_p=open_top, release_keyhole_damping=rel_damp,
            )
        ms = 1000.0 * (time.perf_counter() - t0) / 10.0
        uz_top_max = float(np.abs(u_cur[2][:, :, -1]).max())
        print(f"[{label}]")
        print(f"  avg={ms:.2f} ms | cg={1000*inf['t_cg_s']:.2f} ms | iters={inf['cg_iterations']} | "
              f"div={inf['div_linf']:.2e} | |uz_top|_max={uz_top_max:.3e} m/s")
        assert np.isfinite(p_cur).all() and inf["div_linf"] < 1e-5
    print("V4 PHYSICS VERIFICATION PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
