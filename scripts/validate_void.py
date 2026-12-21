"""Single-phase checks 1–4. Run with python scripts/validate_void.py [--jobs 4]."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
NAMES = ("transport", "geometry", "dynamics", "thermal")
R = 15e-6
L = 72e-6
SIGMA = 1.52
ENV = dict(SINGLE_PHASE_VOID=1, TWO_FLUID_ENTHALPY=1, VOF_WEYMOUTH_YUE=1,
           MOMENTUM_ADVECTION=1, CAP_FL_GATE=1, EVAP_3D_CSF=1, MARANGONI_3D=1,
           HYBRID_3D_CURV=1, OPEN_TOP_P=0, VAPOR_COND_TAU_US=0, TOP_SPATTER_OUTFLOW=0,
           PLUME_ATTEN_M=0, OPT_TEMP_DRUDE=0, CELL_ALIGNED_RAYS=1,
           EVAP_MODEL="tc4_3comp", RECOIL_NET=1, RAY_SUBCELL=2, SIGMA_OF_T=0)
DEV = "cuda:0"


def device(arr):
    return wp.from_numpy(np.asarray(arr, dtype=float).flatten(), device=DEV)


def faces(shape, speed=0.):
    u = [np.zeros(np.array(shape)+e) for e in np.eye(3, dtype=int)]
    u[0][1:-1] = speed
    return u


def sphere(n, shift=0., half=False):
    """Integrate z chord exactly. Use subcell quadrature in x,y only on cut cells."""
    h = L/n
    center = np.array([n/2 + shift, n/2, n/2])
    r = R/h
    x = np.moveaxis(np.indices((n,)*3), 0, -1) + .5 - center
    d = np.linalg.norm(x, axis=-1)
    p = (d < r).astype(float)
    cut = abs(d-r) <= np.sqrt(3)/2
    a, b, c = x[cut].T
    v = (np.arange(24)+.5)/24-.5
    z = np.sqrt(np.maximum(0., r*r-(a[:, None, None]+v[:, None])**2-(b[:, None, None]+v)**2))
    hi = np.minimum(z, c[:, None, None]+.5)
    lo = np.maximum(-z, c[:, None, None]-.5)
    p[cut] = np.maximum(0., hi-lo).mean(axis=(1, 2))
    return p[:, n//2:, :].copy() if half else p


def plane(n, f):
    p = np.zeros((n,)*3)
    p[:, :, :n//2] = 1.
    p[:, :, n//2] = f
    return p


def geometry(p, h, half=False):
    from lpbf_ops.vof_warp import void_plic_planes, void_surface_density
    x = device(p)
    pair = void_plic_planes(x, *p.shape, h, h, h, half)
    area = void_surface_density(x, pair, wp.zeros_like(x), *p.shape, h, h, h)
    return x, pair, area


def metrics(p, h):
    from scipy.ndimage import binary_dilation, label
    active = p >= threshold
    trace = (p > 0) & ~binary_dilation(active)
    labels, count = label(active)
    bulk = np.bincount(labels.ravel(), weights=p.ravel())[1:]
    return dict(volume_um3=p.sum()*(h*1e6)**3,
                cx_um=np.dot(p.sum(axis=(1, 2)), np.arange(len(p))+.5)*h*1e6/p.sum(),
                components=count, detached_cells=bulk.sum()-bulk.max(initial=0.),
                trace_cells=p[trace].sum(), phi_min=p.min(), phi_max=p.max())


def transport(n):
    from lpbf_ops.vof_warp import plic_flux_step_device
    h = L/n
    steps = 5*(n//12)
    for case in ("sphere", "half", "plane", "trace", "trace_fixed_volume"):
        half = case == "half"
        p = sphere(n, half=half)
        if case == "plane":
            # A finite x slab, far from the impermeable x boundaries.
            p.fill(0.)
            p[n//3:2*n//3] = 1.
        if case.startswith("trace"):
            p.fill(0.)
            width = n//24 if case == "trace_fixed_volume" else 1
            p[(slice(n//2,n//2+width),)*3] = .04
        u = list(map(device, faces(p.shape, 1.)))
        flux = [wp.zeros_like(a) for a in u]
        cur = device(p)
        nxt = wp.zeros_like(cur)
        start = metrics(p, h)
        max_volume = max_bounds = max_flux = 0.
        for i in range(steps):
            order = ((0, 1, 2), (1, 2, 0), (2, 0, 1))[i%3]
            plic_flux_step_device(cur, nxt, u, flux, .2*h, h, h, h, *p.shape,
                                  void_threshold=threshold, mirror_y=half, axis_order=order,
                                  clip_output=False)
            q = nxt.numpy().reshape(p.shape)
            fx = flux[0].numpy().reshape((len(p)+1, *p.shape[1:]))
            max_flux = max(max_flux, abs(q-cur.numpy().reshape(p.shape)+np.diff(fx, axis=0)).max())
            max_bounds = max(max_bounds, -q.min(), q.max()-1.)
            max_volume = max(max_volume, abs(q.sum()/p.sum()-1))
            cur, nxt = nxt, cur
        m = metrics(q, h)
        target = np.roll(p, n//12, axis=0)
        area0 = geometry(p, h, half)[2].numpy().sum() * h**3 * 1e12
        area1 = geometry(q, h, half)[2].numpy().sum() * h**3 * 1e12
        yield dict(case=case, **m, steps=steps, max_volume_rel=max_volume,
                   max_bounds=max_bounds, max_flux_error=max_flux, area_ratio=area1/area0,
                   area_start_um2=area0, area_end_um2=area1,
                   centroid_error_um=m["cx_um"]-start["cx_um"]-L*1e6/12,
                   shape_L1=abs(q-target).sum()/p.sum(), trace_start=start["trace_cells"],
                   checks_ok=max(max_flux, max_volume, max_bounds) < 1e-10)


def surfaces(n):
    h = L/n
    for case, offset in (("flat", .03), ("flat", .5), ("sphere", 0.), ("sphere", .37), ("half", 0.)):
        half = case == "half"
        flat = case == "flat"
        p = plane(n, offset) if flat else sphere(n, offset, half)
        _, (normals, _), area = geometry(p, h, half)
        a = area.numpy().reshape(p.shape)*h**3
        exact = L*L if flat else 4*np.pi*R**2/(1+half)
        target = np.moveaxis(np.indices(p.shape), 0, -1)+.5-[n/2+offset, 0 if half else n/2, n/2]
        if flat:
            target[:] = (0., 0., 1.)
        target /= np.linalg.norm(target, axis=-1, keepdims=True)
        normal = normals.numpy().reshape(target.shape)
        cut = (p > 0) & (p < 1)
        angle = np.degrees(np.arccos(np.clip((target*normal).sum(axis=-1), -1., 1.)))
        err = a.sum()/exact-1
        yield dict(case=case, offset_cells=offset, **metrics(p, h),
                   area_um2=a.sum()*1e12, area_rel=err,
                   angle_deg=np.average(angle[cut], weights=a[cut]),
                   checks_ok=bool(a.min() >= 0 and (not flat or abs(err) < 1e-10)))


def card():
    from lpbf_ops.coupled_step import TC4MaterialCard
    return TC4MaterialCard(str(ROOT/"data/tc4_lpbf_thermal_v1.json"))


def dynamics(n):
    from lpbf_ops.coupled_step import CoupledLPBFConfig
    from lpbf_ops.faces import build_uniform
    from lpbf_ops.gpu_resident import GPUResidentState
    h = L/n
    mesh = build_uniform(n, n, n, h, h, h)
    for speed in (0., 2.):
        cfg = CoupledLPBFConfig(projection="warp", preconditioner="mg", mg_precision="fp64",
            viscous_rtol=1e-9, vof_backend="warp", forces_backend="warp", viscous_backend="warp",
            thermal_backend="warp", use_warp=True, warp_graph_block=4, rho_gas=15.,
            capillary_theta=.25, enable_recoil=False, enable_marangoni=False,
            enable_evaporation=False, gravity_z=0., sigma=SIGMA if not speed else 0.)
        p = sphere(n)
        state = GPUResidentState.from_numpy(p, np.full_like(p, 2200.), faces(p.shape, speed),
                                            np.zeros(p.size), mesh, card(), cfg)
        steps = 12*(n//24)*2
        dt = .24e-6/steps
        peak = residual = 0.
        for i in range(steps):
            info = state.step(dt)
            q, _, _, u, pressure = state.snapshot_to_numpy()
            v = np.stack([.5*(a.take(range(n), axis=d)+a.take(range(1,n+1), axis=d))
                          for d,a in enumerate(u)], axis=-1)
            # Momentum over all metal includes carried velocity below the pressure threshold.
            carried = state._carry.numpy().reshape(v.shape)
            v[q < threshold] = carried[q < threshold]
            peak = max(peak, np.linalg.norm(v[q >= threshold]-[speed,0,0], axis=-1).max())
            residual = max(residual, abs(info["balance"]["heat_residual_J"]))
            if i in (0, steps-1):
                dp = pressure.reshape(q.shape)[q > .999].mean() - pressure[q.ravel() == 0].mean()
                m = metrics(q, h)
                volume_err = abs(q.sum()/p.sum()-1)
                yield dict(case="moving" if speed else "static", step=i+1, t_us=(i+1)*dt*1e6,
                           **m, volume_rel=volume_err, max_heat_residual_J=residual,
                           dp_Pa=dp, target_Pa=0. if speed else 2*SIGMA/R,
                           laplace_rel=None if speed else dp*R/(2*SIGMA)-1,
                           momentum_rel=(v[...,0]*q).sum()/(speed*p.sum())-1 if speed else None,
                           peak_velocity_error_ms=peak,
                           mean_ux_ms=(v[...,0]*q).sum()/q.sum(),
                           momentum_error_kgms=cfg.rho_liquid*h**3*((v[...,0]*q).sum()-speed*p.sum()),
                           centroid_error_um=m["cx_um"]-(L/2+speed*(i+1)*dt)*1e6,
                           checks_ok=bool(volume_err < 1e-9 and residual < 1e-13
                               and (not speed or abs((v[...,0]*q).sum()/(speed*p.sum())-1) < 1e-10)))


def thermal(n):
    from lpbf_ops.void_stress import recoil_jump
    from lpbf_ops.faces import build_uniform
    from lpbf_ops.recoil import recoil_pressure, evaporative_heat_flux
    from lpbf_ops.recoil_warp import recoil_gfm_device
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device
    from lpbf_ops.two_fluid_thermal import two_fluid_thermal_step_device
    h = L/n
    mat = card()
    temp, dt = 3800., 1.e-10
    mesh = build_uniform(n,n,n,h,h,h)
    il, ir = (wp.from_numpy(x.astype(np.int32), device=DEV) for x in (mesh.left,mesh.right))
    jump = wp.zeros(mesh.n_faces, dtype=wp.float64, device=DEV)
    for case, f in (("flat", .03), ("flat", .05), ("flat", .5), ("sphere", 0.), ("sphere", .37)):
        flat = case == "flat"
        p = plane(n, f) if flat else sphere(n, f)
        x, planes, area = geometry(p, h)
        exact = L*L if flat else 4*np.pi*R**2
        T = device(np.full_like(p, temp))
        fl = device(np.ones_like(p))
        rec, zero = wp.zeros_like(x), wp.zeros_like(x)
        recoil_gfm_device(T, x, fl, rec, p.size, mode="void", factor=.54, T_boil=3560.)
        wp.launch(recoil_jump, dim=mesh.n_faces, inputs=[
            il,ir,x,rec,area,jump,wp.float64(threshold)], device=DEV)
        # z pressure jump integral on active faces. For a sphere take upper hemisphere only.
        mask = np.maximum(p.ravel()[mesh.left],p.ravel()[mesh.right]) >= threshold
        if not flat:
            mask &= (mesh.center[mesh.left,2]+mesh.center[mesh.right,2]) >= L
        fz = -np.sum((mesh.normal[:,2]*mesh.area*jump.numpy())[mask])
        expected_fz = float(recoil_pressure(temp, factor=.54, T_boil=3560.))*(L*L if flat else np.pi*R**2)
        # Isothermal initial state, no transport or laser. Compare the implicit sink
        # against the initial heat flux limit at a short dt.
        u = tuple(map(device, faces(p.shape)))
        ledger = {}
        two_fluid_thermal_step_device(T,x,fl,zero,[(x,u)],u,*p.shape,h,h,h,dt,dt,1,
                                     mat,15.*520.,.02,void_ledger=ledger,void_area=area,
                                     evap_T_boil_K=3560.)
        evap = ledger["evaporation_J"]/dt
        target = float(evaporative_heat_flux(temp, beta=.82, T_boil=3560.))*exact
        for samples in (2, 4):
            os.environ["LPBF_RAY_SUBCELL"] = str(samples)
            laser = RayTraceLaserParameters(1., 12e-6, n_refract=3.5, k_extinct=3.,
                                            wavelength_nm=1070., beer_lambert_ell_m=1.e-6)
            q = wp.zeros_like(x)
            beam_x = L/2 if flat else L/2+f*h
            info = trace_keyhole_rays_device(x,fl,q,*p.shape,h,h,h,beam_x,L/2,laser,void_planes=planes)
            eta = info["effective_absorptivity"]
            fresnel = 4*3.5/(4.5**2+3**2)
            error = max(abs(info["energy_balance_error_W"]),
                        abs(q.numpy().sum()*h**3-info["absorbed_power_W"]))
            yield dict(case=case, offset_cells=f, rays_per_edge=samples, rays=info["n_rays"],
                       eta=eta, flat_reference=fresnel if flat else None, power_error_W=error,
                       area_rel=area.numpy().sum()*h**3/exact-1, evaporation_W=evap,
                       evaporation_rel=evap/target-1, recoil_z_N=fz, recoil_rel=fz/expected_fz-1,
                       heat_residual_J=ledger["heat_residual_J"],
                       checks_ok=bool(error < 1e-10 and abs(ledger["heat_residual_J"]) < 1e-13
                                      and (not flat or (abs(eta-fresnel)<1e-7 and abs(fz/expected_fz-1)<1.e-10))))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def worker(args):
    global np, wp, threshold
    import numpy as np
    import warp as wp
    from lpbf_ops.void_mode import void_threshold
    threshold = void_threshold()
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("The resident single-phase kernels require CUDA")
    stage = args.worker
    run = (transport, surfaces, dynamics, thermal)[stage-1]
    rows = []
    for n in (24,48):
        for row in run(n):
            row.update(n=n, dx_um=L*1e6/n)
            print(row, flush=True)
            if not all(np.isfinite(v) for v in row.values() if isinstance(v, (int,float,np.number))):
                raise ValueError("Non-finite diagnostic")
            rows.append(row)
            write_csv(args.out/(NAMES[stage-1]+".csv"), rows)
    return 0 if all(r["checks_ok"] for r in rows) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=4)
    parser.add_argument("--stages", nargs="+", type=int, choices=range(1,5), default=[1,2,3,4])
    parser.add_argument("--threshold", type=float, default=.05)
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/datetime.now().strftime("void_%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--worker", type=int, choices=range(1,5), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.threshold <= .5:
        parser.error("--threshold must be in (0,0.5]")
    if args.worker:
        return worker(args)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    env = {k:v for k,v in os.environ.items() if not k.startswith("LPBF_")}
    settings = {f"LPBF_{k}": str(v) for k,v in dict(ENV,VOID_PHI_THR=args.threshold).items()}
    env.update(settings, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUTF8="1")
    files = [Path(__file__).resolve(), *sorted((ROOT/"src"/"lpbf_ops").glob("*.py")),
             *sorted((ROOT/"data").glob("tc4*.json"))]
    fingerprint = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    start = time.monotonic()
    def launch(i):
        name = NAMES[i-1]
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(i),
               "--out", str(args.out)]
        with (args.out/(name+".log")).open("w", encoding="utf8") as fp:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fp, stderr=subprocess.STDOUT)
            t = time.monotonic()
            code = proc.wait()
        result = dict(name=name, pid=proc.pid, start_s=t-start, end_s=time.monotonic()-start,
                      status={0:"numerical_checks_passed",2:"check_failed"}.get(code,"error"), exit_code=code)
        print(result, flush=True)
        return result
    print(args.out, flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(launch, dict.fromkeys(args.stages)))
    meta = dict(settings=settings, jobs=args.jobs, stages=results, elapsed_s=time.monotonic()-start,
                scope="Checks cover numerical invariants and flat references. Review physical errors separately.",
                python=sys.version, sha256=fingerprint)
    (args.out/"manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return int(any(r["exit_code"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
