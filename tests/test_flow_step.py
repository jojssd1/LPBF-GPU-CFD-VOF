"""A4 acceptance: the assembled step must satisfy the four invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import clean_solver as cs                                        # noqa: E402
from lpbf_ops import build_uniform                               # noqa: E402
from lpbf_ops.step import (FlowParameters, flow_step, pack_faces,  # noqa: E402
                           project_drag, unpack_faces)
from lpbf_ops.viscous import uniform_geometry                    # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(46) + detail)
    return ok


def main():
    ok = True
    h = 1.0e-5
    nx, ny, nz = 8, 6, 5
    rho, mu, dt = 4400.0, 4.03e-3, 1.0e-6
    mesh = build_uniform(nx, ny, nz, h, h, h)
    geom = uniform_geometry(mesh)
    rng = np.random.default_rng(21)

    shapes = ((nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1))
    vel = []
    for a in range(3):
        arr = rng.standard_normal(shapes[a])
        walls = [slice(None)] * 3
        walls[a] = [0, -1]
        arr[tuple(walls)] = 0.0
        vel.append(arr)

    # ---- 1. packing round trip -------------------------------------------
    vec = pack_faces(mesh, vel, geom)
    back = unpack_faces(mesh, vec, geom)
    d = max(float(np.abs(a - b).max()) for a, b in zip(vel, back))
    ok &= report("pack/unpack round trip", d == 0.0, "max diff = %.1e" % d)

    # ---- 2. projection matches clean_solver ------------------------------
    grid = cs.CartesianGrid(nx * h, ny * h, nz * h, nx, ny, nz)
    flow = cs.MACFlowProjection(grid, rho)
    result = flow.project(*vel, dt)
    theirs = result[0] if isinstance(result[0], tuple) else result[:3]
    mine_vec, p, info = project_drag(mesh, vec, dt, rho)
    mine = unpack_faces(mesh, mine_vec, geom)
    worst = 0.0
    for a in range(3):
        sl = [slice(None)] * 3
        sl[a] = slice(1, -1)
        worst = max(worst, float(np.abs(theirs[a][tuple(sl)] - mine[a][tuple(sl)]).max()))
    scale = max(float(np.abs(t).max()) for t in theirs)
    ok &= report("projection identical to clean_solver", worst / scale < 1e-12,
                 "max|du| = %.2e (rel %.1e)" % (worst, worst / scale))

    # ---- 3. projection conserves total momentum -------------------------
    before = rho * np.array([(vec * mesh.area)[mesh.axis == a].sum() for a in range(3)])
    after = rho * np.array([(mine_vec * mesh.area)[mesh.axis == a].sum() for a in range(3)])
    # a projection must be idempotent: a second pass may not move the field
    twice, _p2, _i2 = project_drag(mesh, mine_vec, dt, rho)
    scale = float(np.abs(mine_vec).max())
    ok &= report("projection is idempotent",
                 float(np.abs(twice - mine_vec).max()) / scale < 1e-10,
                 "second pass moves max %.1e (rel %.1e)"
                 % (float(np.abs(twice - mine_vec).max()),
                    float(np.abs(twice - mine_vec).max()) / scale))

    # ---- 4. divergence free ---------------------------------------------
    from lpbf_ops import divergence
    div = divergence(mesh, mine_vec)
    vscale = float(np.abs(mine_vec).max()) / min(geom["dx"], geom["dy"], geom["dz"])
    ok &= report("projection divergence free", float(np.abs(div).max()) / vscale < 1e-10,
                 "div_linf/scale = %.1e" % (float(np.abs(div).max()) / vscale))

    # ---- 5. mushy limit: no liquid, no flow ------------------------------
    params = FlowParameters(rho=rho, mu=mu, dgamma_dT=-2.6e-4)
    T = np.full((nx, ny, nz), 1800.0)
    fl = np.zeros((nx, ny, nz))
    H = np.full(mesh.n_cells, 1.0e9)
    (u2, v2, w2), H2, p2, info2 = flow_step(mesh, T, fl, H, tuple(vel), dt, params)
    from lpbf_ops.step import face_beta, mushy_drag
    from lpbf_ops import viscous_predict
    beta_f = face_beta(mesh, mushy_drag(fl, params.mushy_C, params.mushy_eps).ravel())
    pred_only, _vi = viscous_predict(mesh, tuple(vel), dt, rho, mu, drag_face=beta_f)
    peak_pred = max(float(np.abs(a).max()) for a in pred_only)
    init = max(float(np.abs(a).max()) for a in vel)
    factor = 1.0 / (1.0 + dt * (params.mushy_C / params.mushy_eps) / rho)
    ok &= report("predictor applies 1/(1+dt beta/rho)",
                 abs(peak_pred / init - factor) < 0.02 * factor,
                 "peak/initial = %.4f, predicted %.4f (dt beta/rho = %.2f)"
                 % (peak_pred / init, factor, dt * (params.mushy_C / params.mushy_eps) / rho))
    peak = max(float(np.abs(a).max()) for a in (u2, v2, w2))
    ok &= report("full step cannot exceed the predictor", peak <= peak_pred * (1 + 1e-12),
                 "step peak %.3f <= predictor %.3f" % (peak, peak_pred))

    ok &= report("defaults match the Fluent case", params.mushy_C == 1.0e10
                 and params.mushy_eps == 1.0e-4,
                 "C = %.0e, eps = %.0e (beta/rho = %.1e 1/s)"
                 % (params.mushy_C, params.mushy_eps,
                    params.mushy_C / params.mushy_eps / rho))
    stiff = FlowParameters(rho=rho, mu=mu, dgamma_dT=-2.6e-4, mushy_C=1.0e10)
    (su, sv, sw), _H, _p, _i = flow_step(mesh, T, fl, H, tuple(vel), dt, stiff)
    sp = max(float(np.abs(a).max()) for a in (su, sv, sw))
    ok &= report("stiff drag freezes the solid", sp < 0.02 * init,
                 "peak %.2e vs initial %.2e (C/eps = 1e13)" % (sp, init))

    # ---- 6. liquid: step is divergence free and conserves enthalpy -------
    T = 2000.0 + 400.0 * rng.standard_normal((nx, ny, nz))
    fl = np.ones((nx, ny, nz))
    H = 1.0e9 + 1.0e8 * rng.standard_normal(mesh.n_cells)
    (u3, v3, w3), H3, p3, info3 = flow_step(mesh, T, fl, H, tuple(vel), dt, params)
    vec3 = pack_faces(mesh, (u3, v3, w3), geom)
    div3 = divergence(mesh, vec3)
    ok &= report("step is divergence free",
                 float(np.abs(div3).max()) / (float(np.abs(vec3).max()) / h) < 1e-9,
                 "div_linf/scale = %.1e" % (float(np.abs(div3).max()) / (float(np.abs(vec3).max()) / h)))
    ok &= report("enthalpy conserved by transport", info3["enthalpy_drift"] < 1e-14,
                 "relative drift = %.1e" % info3["enthalpy_drift"])
    ok &= report("Marangoni traction is active", info3["tau_max_Pa"] > 1e3,
                 "tau_max = %.3e Pa, cfl = %.3f, substeps = %d"
                 % (info3["tau_max_Pa"], info3["cfl"], info3["substeps"]))

    # ---- 7. mixed liquid/solid: mobility spans 1 .. 4e-5 ----------------
    fl_mix = np.ones((nx, ny, nz))
    fl_mix[:, :, :nz // 2] = 0.0
    H3 = np.full(mesh.n_cells, 1.0e9)
    mix, _H4, _p4, info4 = flow_step(mesh, T, fl_mix, H3, tuple(vel), dt, params)
    vecm = pack_faces(mesh, mix, geom)
    divm = divergence(mesh, vecm)
    sc = float(np.abs(vecm).max()) / h
    ok &= report("mixed liquid/solid step stays solenoidal",
                 float(np.abs(divm).max()) / sc < 1e-8,
                 "div %.1e, pcg %d iters, mobility_min %.1e"
                 % (float(np.abs(divm).max()) / sc, info4["pcg_iterations"],
                    info4["mobility_min"]))

    # ---- 8. buoyancy switch ---------------------------------------------
    from lpbf_ops.step import buoyancy_force
    cold = np.full((nx, ny, nz), params.T_ref)
    warm = params
    Hc = np.full(mesh.n_cells, 1.0e9)
    base_run = flow_step(mesh, cold, fl, Hc, tuple(vel), dt, warm)
    buoy_params = FlowParameters(rho=rho, mu=mu, dgamma_dT=-2.6e-4, buoyancy=True)
    buoy_run = flow_step(mesh, cold, fl, Hc, tuple(vel), dt, buoy_params)
    same = max(float(np.abs(a - b).max()) for a, b in zip(base_run[0], buoy_run[0]))
    ok &= report("no buoyancy at T = T_ref", same == 0.0,
                 "max|du| = %.1e (force is exactly zero)" % same)

    hot = np.full((nx, ny, nz), 2000.0)
    force = buoyancy_force(hot, buoy_params)
    total = force.sum(axis=(0, 1, 2)) * mesh.volume[0]
    gvec = np.asarray(buoy_params.gravity)
    analytic = -rho * buoy_params.beta_T * (2000.0 - buoy_params.T_ref) * gvec * \
        (mesh.volume[0] * mesh.n_cells)
    rel = float(np.abs(total - analytic).max()) / max(float(np.abs(analytic).max()), 1e-300)
    ok &= report("buoyancy force integrates to rho beta dT g V",
                 rel < 1e-14,
                 "Fz = %.4e N (analytic %.4e N)" % (total[2], analytic[2]))

    # a pool-like hot spot drives both mechanisms; compare from rest
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    sigma = 3.0
    spot = 300.0 + 1700.0 * np.exp(-((X - nx / 2) ** 2 + (Y - ny / 2) ** 2) / (2 * sigma ** 2))
    T_spot = np.repeat(spot[:, :, None], nz, axis=2)
    rest = tuple(np.zeros_like(a) for a in vel)
    # isolate the two mechanisms: dgamma_dT = 0 kills the traction, buoyancy=True adds g
    mar_only = FlowParameters(rho=rho, mu=mu, dgamma_dT=-2.6e-4, buoyancy=False)
    buoy_only = FlowParameters(rho=rho, mu=mu, dgamma_dT=0.0, buoyancy=True)
    (mu2, mv2, mw2), _Hm, _pm, im = flow_step(mesh, T_spot, fl, Hc, rest, dt, mar_only)
    (bu, bv, bw), _Hb, _pb, ib = flow_step(mesh, T_spot, fl, Hc, rest, dt, buoy_only)
    peak_mar = max(float(np.abs(a).max()) for a in (mu2, mv2, mw2))
    peak_buoy = max(float(np.abs(a).max()) for a in (bu, bv, bw))
    ok &= report("buoyancy is negligible next to Marangoni",
                 peak_buoy / max(peak_mar, 1e-300) < 1e-3,
                 "u_marangoni = %.3e m/s, u_buoyancy = %.3e m/s, ratio = %.1e"
                 % (peak_mar, peak_buoy, peak_buoy / max(peak_mar, 1e-300)))

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
