#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Out-of-the-box CLI runner and 4-tier correctness auditor for the LPBF VOF-CFD solver.

Usage:
    python run_coupled_case.py
    python run_coupled_case.py --config configs/P300_V3200.json --steps 15 --dt 1e-7
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.coupled_step import (CoupledLPBFConfig, TC4MaterialCard,      # noqa: E402
                                   coupled_free_surface_step)
from lpbf_ops.faces import build_uniform                                    # noqa: E402
from lpbf_ops.metrics import (grid_energy, interface_height_um,             # noqa: E402
                              pool_envelope_um, surface_trend)
from lpbf_ops.raytrace_laser import RayTraceLaserParameters                 # noqa: E402
from lpbf_ops.gpu_resident import GPUResidentState, can_use_gpu_resident      # noqa: E402
from lpbf_ops.warp_kernels import WARP_AVAILABLE                            # noqa: E402


def build_cell_centers(nx: int, ny: int, nz: int, dx: float, dy: float, dz: float) -> np.ndarray:
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    z = (np.arange(nz) + 0.5) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def write_paraview_vtk(path, centers, phi, T, p, u, fl, material, nx, ny, nz, dx):
    """Write one structured-points legacy VTK snapshot readable by ParaView.

    Fields are cell-centred. Face-staggered velocity components are averaged to
    cell centres before export. The XML ``case.pvd`` collection written by
    ``main`` turns the frames into a time animation.
    """
    n = nx * ny * nz
    u_c = np.stack(
        [
            0.5 * (u[0][:-1, :, :] + u[0][1:, :, :]),
            0.5 * (u[1][:, :-1, :] + u[1][:, 1:, :]),
            0.5 * (u[2][:, :, :-1] + u[2][:, :, 1:]),
        ],
        axis=-1,
    ).reshape(n, 3)
    speed = np.linalg.norm(u_c, axis=1)
    scalars = {
        "phi": np.asarray(phi, dtype=float).ravel(),
        "temperature_K": np.asarray(T, dtype=float).ravel(),
        "pressure_Pa": np.asarray(p, dtype=float).ravel(),
        "liquid_fraction": np.asarray(fl, dtype=float).ravel(),
        "melted": (np.asarray(T, dtype=float).ravel() >= material.T_liq).astype(float),
        "speed_m_s": speed,
    }

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# vtk DataFile Version 3.0\n")
        fh.write("LPBF coupled VOF-CFD snapshot\n")
        fh.write("ASCII\n")
        fh.write("DATASET STRUCTURED_POINTS\n")
        fh.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        fh.write(f"ORIGIN {centers[0, 0]:.9g} {centers[0, 1]:.9g} {centers[0, 2]:.9g}\n")
        fh.write(f"SPACING {dx:.9g} {dx:.9g} {dx:.9g}\n")
        fh.write(f"POINT_DATA {n}\n")
        for name, arr in scalars.items():
            fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            fh.write("\n".join(f"{float(v):.7g}" for v in arr))
            fh.write("\n")
        fh.write("VECTORS velocity_m_s float\n")
        for vx, vy, vz in u_c:
            fh.write(f"{vx:.7g} {vy:.7g} {vz:.7g}\n")



def load_power_waveform_csv(csv_path: str | Path, threshold_w: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Load (t_rel_s, power_W) from a NIST A-AMB2022-01 CSV (Time, InputLaser)."""
    import csv as _csv
    ts, ps = [], []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = _csv.DictReader(fh)
        for row in reader:
            try:
                t_val = float(row["Time"])
                p_val = float(row["InputLaser"])
            except (KeyError, TypeError, ValueError):
                continue
            ts.append(t_val)
            ps.append(max(0.0, p_val))
    t_arr = np.asarray(ts, dtype=float)
    p_arr = np.asarray(ps, dtype=float)
    on = np.where(p_arr > threshold_w)[0]
    if on.size == 0:
        raise ValueError(f"No laser-on samples (> {threshold_w} W) in {csv_path}")
    t0 = float(t_arr[on[0]])
    t_rel = t_arr - t0
    # [spot-ray-fix] clip NIST turn-on photodiode artifact
    import os as _os
    if _os.environ.get("LPBF_DESPIKE_POWER", "1") != "0":
        steady_mask = (t_rel >= 20.0e-6) & (p_arr > threshold_w)
        if np.any(steady_mask):
            p_med = float(np.median(p_arr[steady_mask]))
            spike_mask = (t_rel >= 0.0) & (t_rel <= 2.0e-6) & (p_arr > 1.05 * p_med)
            if np.any(spike_mask):
                p_arr = p_arr.copy()
                p_arr[spike_mask] = p_med
    return t_rel, p_arr


def instant_pool_metrics_um(phi: np.ndarray, T: np.ndarray, dx: float, dy: float, dz: float,
                            n_metal: int, t_liq: float, half_y: bool = False) -> tuple[float, float, float]:
    """Return (keyhole_depth_um, melt_depth_um, melt_width_um) relative to initial metal top."""
    z0 = n_metal * dz
    col_h = np.sum(phi, axis=2) * dz
    kh_depth_um = max(0.0, float(z0 - col_h.min()) * 1e6)

    melted = (phi > 0.5) & (T >= t_liq)
    if not np.any(melted):
        return kh_depth_um, 0.0, 0.0
    ix, iy, iz = np.where(melted)
    z_min_melt = (float(iz.min()) + 0.5) * dz
    melt_depth_um = max(0.0, (z0 - z_min_melt) * 1e6)
    if half_y:
        melt_width_um = float(2.0 * (iy.max() + 1) * dy * 1e6)
    else:
        melt_width_um = float(iy.max() - iy.min() + 1) * dy * 1e6
    return kh_depth_um, melt_depth_um, melt_width_um


def metal_clearance_um(phi, T, centers, n_cells: int, t_liq: float,
                       lx: float, ly: float) -> dict:
    """Clearance of true-metal melt cells to x_max/y_min/y_max/z_min [um]."""
    mask = (np.asarray(phi, dtype=float).ravel() > 0.5) & (np.asarray(T, dtype=float).ravel() >= t_liq)
    if not np.any(mask):
        return {"x_max": float("inf"), "y_min": float("inf"),
                "y_max": float("inf"), "z_min": float("inf")}
    c = np.asarray(centers, dtype=float)[mask]
    return {
        "x_max": float((lx - c[:, 0].max()) * 1e6),
        "y_min": float(c[:, 1].min() * 1e6),
        "y_max": float((ly - c[:, 1].max()) * 1e6),
        "z_min": float(c[:, 2].min() * 1e6),
    }


def eval_scan_path(scan_data: dict, t_s: float) -> tuple[float, float, float]:
    """Evaluate piecewise-linear multi-track scan path JSON at time t_s [s].
    Returns (bx_m, by_m, power_W). Returns power_W=0.0 once past all segments."""
    t_us = t_s * 1e6
    segs = scan_data.get("segments", [])
    for seg in segs:
        t0 = float(seg["t0_us"])
        t1 = float(seg["t1_us"])
        if t0 <= t_us <= t1 + 1e-9:
            alpha = 0.0 if t1 <= t0 else min(1.0, max(0.0, (t_us - t0) / (t1 - t0)))
            bx_um = float(seg["x0_um"]) + alpha * (float(seg["x1_um"]) - float(seg["x0_um"]))
            by_um = float(seg["y0_um"]) + alpha * (float(seg["y1_um"]) - float(seg["y0_um"]))
            return bx_um * 1e-6, by_um * 1e-6, float(seg["power_W"])
    if segs:
        last = segs[-1]
        return float(last["x1_um"]) * 1e-6, float(last["y1_um"]) * 1e-6, 0.0
    return 0.0, 0.0, 0.0


def rasterize_powder_json(
    powder_data: dict,
    phi: np.ndarray,
    dx_um: float,
    n_metal: int,
    sub_n: int = 5,
) -> tuple[int, float]:
    """Supersampled (sub_n^3) spherical powder bed rasterization into phi (in-place)
    above substrate layer n_metal. Returns (n_particles, total_vof_powder_vol_um3)."""
    nx, ny, nz = phi.shape
    offs = (np.arange(sub_n, dtype=np.float64) + 0.5) * (dx_um / sub_n)
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    inv_sub3 = 1.0 / float(sub_n ** 3)
    particles = powder_data.get("particles", [])
    for pt in particles:
        cx, cy, cz, r = float(pt["x_um"]), float(pt["y_um"]), float(pt["z_um"]), float(pt["r_um"])
        r2 = r * r
        ix0 = max(0, int(math.floor((cx - r) / dx_um)))
        ix1 = min(nx, int(math.ceil((cx + r) / dx_um)))
        iy0 = max(0, int(math.floor((cy - r) / dx_um)))
        iy1 = min(ny, int(math.ceil((cy + r) / dx_um)))
        iz0 = max(n_metal, int(math.floor((cz - r) / dx_um)))
        iz1 = min(nz, int(math.ceil((cz + r) / dx_um)))
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue
        xs = np.arange(ix0, ix1, dtype=np.float64) * dx_um
        ys = np.arange(iy0, iy1, dtype=np.float64) * dx_um
        zs = np.arange(iz0, iz1, dtype=np.float64) * dx_um
        for ii, x_cell in enumerate(xs):
            dx2 = (x_cell + ox - cx) ** 2
            for jj, y_cell in enumerate(ys):
                dxy2 = dx2 + (y_cell + oy - cy) ** 2
                for kk, z_cell in enumerate(zs):
                    dist2 = dxy2 + (z_cell + oz - cz) ** 2
                    frac = float(np.count_nonzero(dist2 <= r2)) * inv_sub3
                    if frac > 0.0:
                        val = phi[ix0 + ii, iy0 + jj, iz0 + kk] + frac
                        phi[ix0 + ii, iy0 + jj, iz0 + kk] = 1.0 if val > 1.0 else val
    powder_vol_um3 = float(phi[:, :, n_metal:].sum()) * (dx_um ** 3)
    return len(particles), powder_vol_um3


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run coupled LPBF free-surface VOF + ray-tracing + thermo-fluid simulation with 4-tier correctness verification."
    )
    ap.add_argument("--config", default=str(ROOT / "configs" / "P300_V3200.json"),
                    help="Path to process configuration JSON (default: configs/P300_V3200.json)")
    ap.add_argument("--card", default=None,
                    help="Path to material thermal card JSON (default: config material_card or data/tc4_lpbf_thermal_v1.json)")
    ap.add_argument("--nx", type=int, default=24, help="Grid cells in x (scan direction)")
    ap.add_argument("--ny", type=int, default=16, help="Grid cells in y (transverse)")
    ap.add_argument("--nz", type=int, default=16, help="Grid cells in z (depth)")
    ap.add_argument("--n-metal", type=int, default=None,
                    help="Number of metal substrate layers (default: 0.75*nz)")
    ap.add_argument("--dx-um", type=float, default=5.0, help="Cell size [um]")
    ap.add_argument("--steps", type=int, default=10, help="Number of coupled time steps")
    ap.add_argument("--dt", type=float, default=1.0e-7, help="Time step [s]")
    ap.add_argument("--capillary", choices=("gfm", "csf"), default="gfm",
                    help="Surface tension scheme: gfm (Ghost Fluid) or csf (Continuum Surface Force)")
    ap.add_argument("--projection", choices=("cpu", "gpu", "warp"), default="cpu",
                    help="Pressure projection backend: cpu, gpu (CuPy) or warp (native Warp PCG)")
    ap.add_argument("--projection-rtol", type=float, default=None,
                    help="Override projection CG relative tolerance")
    ap.add_argument("--graph-block", type=int, default=10,
                    help="PCG iterations per Warp CUDA Graph block")
    ap.add_argument("--warp-refinement", type=int, default=2,
                    help="FP64 residual refinements after FP32 PCG")
    ap.add_argument("--warp-precision", choices=("fp64", "fp32"), default="fp64",
                    help="Warp graph PCG precision")
    ap.add_argument("--precond", choices=("jacobi", "mg"), default="jacobi",
                    help="Warp PCG preconditioner: Jacobi or 3-level geometric MG")
    ap.add_argument("--mg-precision", choices=("fp32", "fp64"), default="fp32",
                    help="MG V-cycle precision when --precond=mg")
    ap.add_argument("--vof-backend", choices=("cpu", "warp"), default="cpu",
                    help="VOF backend: CPU PLIC or Warp upwind+compression")
    ap.add_argument("--forces-backend", choices=("cpu", "warp"), default="cpu",
                    help="forces backend: CPU or Warp geometry kernels")
    ap.add_argument("--warp-fields", action="store_true",
                    help="Enable both Warp VOF and Warp forces backends")
    ap.add_argument("--vtk-dir", default=None,
                    help="Export ParaView-readable VTK frames + case.pvd into this directory")
    ap.add_argument("--vtk-stride", type=int, default=20,
                    help="Export one VTK frame every N steps (default: 20)")
    ap.add_argument("--diag-csv", default=None,
                    help="Write per-step force/energy/conservation diagnostics to CSV")
    ap.add_argument("--sigma", type=float, default=None,
                    help="Override surface tension sigma [N/m] (default: card value 1.52)")
    ap.add_argument("--capillary-theta", type=float, default=None,
                    help="Hysing semi-implicit capillary coefficient (default: 0.5)")
    ap.add_argument("--T-boil", type=float, default=None,
                    help="Override Ti-6Al-4V boiling temperature [K] for recoil/evaporation")
    ap.add_argument("--k-solid", type=float, default=None,
                    help="Solid-phase extinction coefficient k for phase-dependent Fresnel absorption")
    ap.add_argument("--no-recoil-in-gfm", action="store_true",
                    help="Disable IBF: put recoil back into explicit extra_force")
    ap.add_argument("--physics-from-config", action="store_true",
                    help="Read sigma/mu/eta/r0/P/V from the process JSON config")
    ap.add_argument("--beam-x0-um", type=float, default=None,
                    help="Beam start x [um] (default: 0.30*Lx)")
    ap.add_argument("--no-beam-clamp", action="store_true",
                    help="Do not clamp beam x at 0.80*Lx (continuous sweep)")
    ap.add_argument("--bottom-T", type=float, default=None,
                    help="Dirichlet temperature [K] at z_min (default: adiabatic)")
    ap.add_argument("--laser-mode", choices=("beer_lambert", "raytrace"), default=None,
                    help="Laser heat-source model (default: CoupledLPBFConfig default)")
    ap.add_argument("--beam-tilt-deg", type=float, default=None,
                    help="Laser beam incidence angle from surface normal [deg] (e.g. 7.0 for NIST A-AMB2022-01)")
    ap.add_argument("--power-csv", default=None,
                    help="Optional NIST time-resolved power CSV (Time, InputLaser) to drive P(t)")
    ap.add_argument("--rays-per-axis", type=int, default=16,
                    help="Quadrature rays per axis for raytrace laser mode (default: 16)")
    ap.add_argument("--max-bounces", type=int, default=16,
                    help="Maximum raytrace bounces per ray (default: 16)")
    ap.add_argument("--raytrace-ell-um", type=float, default=None,
                    help="Sub-surface Beer-Lambert deposition depth [um] for raytrace hits (default: config or 0)")
    ap.add_argument("--audit-stride", type=int, default=1,
                    help="Sample phi snapshots, clearance & CSV diagnostics every N steps (default: 1)")
    ap.add_argument("--half-y", action="store_true",
                    help="Use y=0 mirror symmetry plane (beam at y0=0, symmetry=(1,-1), 2x speedup)")
    ap.add_argument("--adaptive-dt", action="store_true",
                    help="Adapt dt each step to keep CFL_adv <= --cfl-target")
    ap.add_argument("--target-time-us", type=float, default=None,
                    help="Physical end time [us] (used with --adaptive-dt; overrides --steps when set)")
    ap.add_argument("--dt-min", type=float, default=2.0e-8,
                    help="Minimum adaptive dt [s] (default: 2e-8)")
    ap.add_argument("--dt-max", type=float, default=1.5e-7,
                    help="Maximum adaptive dt [s] (default: 1.5e-7)")
    ap.add_argument("--cfl-target", type=float, default=0.35,
                    help="Target advective CFL for --adaptive-dt (default: 0.35)")
    ap.add_argument("--viscous-rtol", type=float, default=1.0e-7,
                    help="Relative tolerance for Warp viscous Jacobi-PCG (default: 1e-7)")
    ap.add_argument("--gpu-resident", action="store_true",
                    help="Keep all 3-D fields resident on GPU across steps (also LPBF_GPU_RESIDENT=1)")
    ap.add_argument("--powder-json", default=None,
                    help="Optional 3D spherical powder bed JSON to rasterize above substrate n_metal")
    ap.add_argument("--scan-path-json", default=None,
                    help="Optional piecewise-linear multi-track laser scan path JSON (overrides linear bx/by/P)")
    ap.add_argument("--no-freeze-solid", action="store_true",
                    help="Disable artificial solid-column VOF rollback (essential for mass/energy conservation on powder beds)")
    args = ap.parse_args()

    cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    power_w = float(cfg_data.get("power_W", 300.0))
    speed_m_s = float(cfg_data.get("speed_mm_s", 3200.0)) * 1e-3
    r0_m = float(cfg_data.get("r_surface_um", cfg_data.get("a_x_um", 40.0))) * 1e-6
    ry_m = float(cfg_data.get("a_y_um", r0_m * 1e6)) * 1e-6
    sigma_cfg = float(cfg_data.get("sigma_N_per_m", 1.52))
    mu_cfg = float(cfg_data.get("mu_Pa_s", 4.03e-3))
    eta_cfg = float(cfg_data.get("eta", 0.35))
    T0_init = float(cfg_data.get("T0_K", 300.0)) if args.physics_from_config else 300.0

    card_path = args.card
    if card_path is None:
        if args.physics_from_config and cfg_data.get("material_card"):
            mc = Path(str(cfg_data["material_card"]))
            card_path = str(mc if mc.is_absolute() else (ROOT / mc))
        else:
            card_path = str(ROOT / "data" / "tc4_lpbf_thermal_v1.json")

    nx, ny, nz = int(args.nx), int(args.ny), int(args.nz)
    dx = dy = dz = float(args.dx_um) * 1e-6
    n_metal = (int(args.n_metal) if args.n_metal is not None
               else max(4, int(round(0.75 * nz))))

    mesh = build_uniform(nx, ny, nz, dx, dy, dz)
    centers = build_cell_centers(nx, ny, nz, dx, dy, dz)
    material = TC4MaterialCard(card_path)

    # Initial state: flat metal substrate occupying bottom n_metal layers at T0_init
    phi = np.zeros((nx, ny, nz), dtype=float)
    phi[:, :, :n_metal] = 1.0
    if args.powder_json is not None:
        powder_data = json.loads(Path(args.powder_json).read_text(encoding="utf-8-sig"))
        n_part, p_vol_um3 = rasterize_powder_json(powder_data, phi, float(args.dx_um), n_metal, sub_n=5)
        os.environ.setdefault("LPBF_POWDER_FREEZE_MODE", "1")
        os.environ.setdefault("LPBF_NO_SUBSTRATE_REFILL", "1")
        print(f"[POWDER INIT] Loaded {n_part} spheres from {Path(args.powder_json).name} | "
              f"VOF powder vol={p_vol_um3:.1f} um^3 (mean equiv thick over domain="
              f"{p_vol_um3 / (nx * ny * args.dx_um**2):.2f} um) | "
              f"POWDER_FREEZE=1 NO_SUBSTRATE_REFILL=1", flush=True)
    scan_path_data = None
    if args.scan_path_json is not None:
        scan_path_data = json.loads(Path(args.scan_path_json).read_text(encoding="utf-8-sig"))
        os.environ.setdefault("LPBF_NO_SUBSTRATE_REFILL", "1")
        print(f"[SCAN PATH] Loaded {len(scan_path_data.get('segments', []))} segments from "
              f"{Path(args.scan_path_json).name} (laser_off={scan_path_data.get('laser_off_us')} us)", flush=True)
    T = np.full((nx, ny, nz), T0_init, dtype=float)
    T_peak = T.copy()
    p = np.zeros(nx * ny * nz, dtype=float)
    u = (
        np.zeros((nx + 1, ny, nz), dtype=float),
        np.zeros((nx, ny + 1, nz), dtype=float),
        np.zeros((nx, ny, nz + 1), dtype=float),
    )

    flow_kwargs = dict(
        capillary_mode=args.capillary,
        projection=args.projection,
        warp_graph_block=int(args.graph_block),
        warp_refinement=int(args.warp_refinement),
        warp_precision=args.warp_precision,
        preconditioner=args.precond,
        mg_precision=args.mg_precision,
        vof_backend=("warp" if args.warp_fields else args.vof_backend),
        forces_backend=("warp" if args.warp_fields else args.forces_backend),
        viscous_backend=("warp" if args.warp_fields else "cpu"),
        thermal_backend=("warp" if args.warp_fields else "cpu"),
        viscous_rtol=float(args.viscous_rtol),
        use_warp=bool(args.warp_fields),
        symmetry=((1, -1) if args.half_y else None),
        n_metal_layers=n_metal,
        pin_solid_substrate=True,
        freeze_solid_surface=(
            False if (
                args.no_freeze_solid
                or os.environ.get("LPBF_FREEZE_SOLID_SURFACE", "").strip() == "0"
                or (args.powder_json is not None and os.environ.get("LPBF_FREEZE_SOLID_SURFACE", "").strip() != "1")
            ) else True
        ),
    )
    if args.physics_from_config:
        flow_kwargs.update(sigma=sigma_cfg, mu_liquid=mu_cfg, laser_eta=eta_cfg)
        if "rho_liquid_kg_per_m3" in cfg_data:
            flow_kwargs["rho_liquid"] = float(cfg_data["rho_liquid_kg_per_m3"])
        if "rho_gas_kg_per_m3" in cfg_data:
            flow_kwargs["rho_gas"] = float(cfg_data["rho_gas_kg_per_m3"])
        if "dgamma_dT_N_per_m_K" in cfg_data:
            flow_kwargs["dgamma_dT"] = float(cfg_data["dgamma_dT_N_per_m_K"])
        if "T_boil_K" in cfg_data:
            flow_kwargs["T_boil_K"] = float(cfg_data["T_boil_K"])
        if "L_vap_J_per_kg" in cfg_data:
            flow_kwargs["L_vap_J_per_kg"] = float(cfg_data["L_vap_J_per_kg"])
        if "M_mol_kg_per_mol" in cfg_data:
            flow_kwargs["M_mol_kg_per_mol"] = float(cfg_data["M_mol_kg_per_mol"])
        bottom_T = float(args.bottom_T) if args.bottom_T is not None else T0_init
        flow_kwargs["bottom_temperature_K"] = bottom_T
        flow_kwargs["T_ambient_K"] = T0_init
    elif args.bottom_T is not None:
        flow_kwargs["bottom_temperature_K"] = float(args.bottom_T)
    if args.T_boil is not None:
        flow_kwargs["T_boil_K"] = float(args.T_boil)
    if args.sigma is not None:
        flow_kwargs["sigma"] = float(args.sigma)
    if args.capillary_theta is not None:
        flow_kwargs["capillary_theta"] = float(args.capillary_theta)
    if args.no_recoil_in_gfm:
        flow_kwargs["recoil_in_gfm"] = False
    if args.projection_rtol is not None:
        flow_kwargs["projection_rtol"] = float(args.projection_rtol)
    if args.laser_mode is not None:
        flow_kwargs["laser_mode"] = str(args.laser_mode)
    if os.environ.get("LPBF_RHO_GAS"):
        flow_kwargs["rho_gas"] = float(os.environ["LPBF_RHO_GAS"])
    # [D12] optional mushy-zone Darcy constants (defaults keep legacy values)
    if os.environ.get("LPBF_MUSHY_C"):
        flow_kwargs["mushy_C"] = float(os.environ["LPBF_MUSHY_C"])
    if os.environ.get("LPBF_MUSHY_EPS"):
        flow_kwargs["mushy_eps"] = float(os.environ["LPBF_MUSHY_EPS"])
    if os.environ.get("LPBF_MARANGONI_SCALE"):
        _mscale = float(os.environ["LPBF_MARANGONI_SCALE"])
        flow_kwargs["dgamma_dT"] = float(flow_kwargs.get("dgamma_dT", CoupledLPBFConfig.dgamma_dT)) * _mscale
        if _mscale == 0.0:
            flow_kwargs["enable_marangoni"] = False
    flow_cfg = CoupledLPBFConfig(**flow_kwargs)

    tilt_deg = (float(args.beam_tilt_deg) if args.beam_tilt_deg is not None
                else float(cfg_data.get("beam_tilt_deg", 0.0)))
    tilt_rad = math.radians(tilt_deg)
    beam_dir = (math.sin(tilt_rad), 0.0, -math.cos(tilt_rad))

    power_wf = None
    if args.power_csv is not None:
        power_wf = load_power_waveform_csv(args.power_csv)

    rt_ell_m = (float(args.raytrace_ell_um) * 1e-6 if args.raytrace_ell_um is not None
                else float(cfg_data.get("raytrace_ell_um", 0.0)) * 1e-6)
    # [D12] optional flat-surface Fresnel constants (defaults keep legacy 3.5 / 4.4).
    # When LPBF_OPT_K is supplied it also overrides k_extinct_solid so the entire
    # surface uses one strict (n, k) pair and phase-dependent Fresnel is effectively OFF.
    _opt_n_env = os.environ.get("LPBF_OPT_N")
    if _opt_n_env:
        opt_n = float(_opt_n_env)
    elif args.physics_from_config and ("n_refract" in cfg_data):
        opt_n = float(cfg_data["n_refract"])
    else:
        opt_n = 3.5
    opt_k_env = os.environ.get("LPBF_OPT_K")
    if opt_k_env:
        opt_k = float(opt_k_env)
        opt_k_solid = opt_k
    elif args.physics_from_config and ("k_extinct" in cfg_data):
        opt_k = float(cfg_data["k_extinct"])
        if args.k_solid is not None:
            opt_k_solid = args.k_solid
        elif cfg_data.get("k_extinct_solid") is not None:
            opt_k_solid = float(cfg_data["k_extinct_solid"])
        else:
            opt_k_solid = opt_k
    else:
        opt_k = 4.4
        opt_k_solid = args.k_solid
    wavelength_nm = float(cfg_data.get("wavelength_nm", 1064.0)) if args.physics_from_config else 1064.0
    laser_params = RayTraceLaserParameters(
        power_w=power_w,
        r0_m=r0_m,
        ry_m=ry_m,
        wavelength_nm=wavelength_nm,
        max_bounces=int(args.max_bounces),
        rays_per_axis=int(args.rays_per_axis),
        beam_dir=beam_dir,
        beer_lambert_ell_m=rt_ell_m,
        y_symmetry=bool(args.half_y),
        n_refract=opt_n,
        k_extinct=opt_k,
        k_extinct_solid=opt_k_solid,
    )
    opt_a0 = 1.0 - ((opt_n - 1.0)**2 + opt_k**2) / ((opt_n + 1.0)**2 + opt_k**2)
    print(f"[D12 PHYSICS] mushy_C={flow_cfg.mushy_C:.6g} mushy_eps={flow_cfg.mushy_eps:.6g} "
          f"beta={flow_cfg.mushy_C / max(flow_cfg.mushy_eps, 1e-30):.6g} | "
          f"n_refract={laser_params.n_refract:.6g} k_extinct={laser_params.k_extinct:.6g} "
          f"k_extinct_solid={laser_params.k_extinct_solid} A(0deg)={opt_a0:.6f}", flush=True)
    _probe_laser = replace(laser_params, power_w=laser_params.power_w)
    print(f"[D13 RUNTIME] rho_gas={flow_cfg.rho_gas:.6g} mushy_C={flow_cfg.mushy_C:.6g} "
          f"mushy_eps={flow_cfg.mushy_eps:.6g} | step_laser n_refract={_probe_laser.n_refract:.6g} "
          f"k_extinct={_probe_laser.k_extinct:.6g} k_extinct_solid={_probe_laser.k_extinct_solid} "
          f"(waveform steps use dataclasses.replace => identical optical fields)", flush=True)
    print(f"[MATERIAL CARD] card={Path(card_path).name} rho_s={material.rho_s:.6g} "
          f"T_sol={material.T_sol:.6g} T_liq={material.T_liq:.6g} L_f={material.L_fusion:.6g} | "
          f"rho_l={flow_cfg.rho_liquid:.6g} sigma={flow_cfg.sigma:.6g} dgamma_dT={flow_cfg.dgamma_dT:.6g} "
          f"mu={flow_cfg.mu_liquid:.6g} | T_boil={flow_cfg.T_boil_K:.6g} L_vap={flow_cfg.L_vap_J_per_kg:.6g} "
          f"M_mol={flow_cfg.M_mol_kg_per_mol:.6g} T0={T0_init:.6g} lam={laser_params.wavelength_nm:.6g}", flush=True)

    x0_beam = (float(args.beam_x0_um) * 1e-6 if args.beam_x0_um is not None
               else 0.30 * nx * dx)
    y0_beam = 0.0 if args.half_y else 0.50 * ny * dy
    beam_clamp = None if args.no_beam_clamp else 0.80 * nx * dx

    vtk_dir = Path(args.vtk_dir).resolve() if args.vtk_dir else None
    vtk_frames: list[tuple[float, str]] = []
    if vtk_dir is not None:
        vtk_dir.mkdir(parents=True, exist_ok=True)
        if args.powder_json is not None:
            fl0 = np.zeros((nx, ny, nz), dtype=float)
            frame0 = vtk_dir / "frame_00000.vtk"
            write_paraview_vtk(frame0, centers, phi, T, p, u, fl0, material, nx, ny, nz, dx)
            vtk_frames.append((0.0, frame0.name))

    diag_rows: list[dict] = []
    diag_csv = Path(args.diag_csv).resolve() if args.diag_csv else None
    diag_header_written = False
    if diag_csv is not None:
        diag_csv.parent.mkdir(parents=True, exist_ok=True)
        diag_csv.write_text("", encoding="utf-8", newline="\n")

    print("=" * 78)
    print(f"LPBF VOF-CFD COUPLED SOLVER | Case: {cfg_data.get('case_id', Path(args.config).stem)}")
    print(f"Grid: {nx}x{ny}x{nz} (dx={args.dx_um:.1f} um) | P={power_w:.0f} W, V={speed_m_s*1e3:.0f} mm/s")
    print(f"Backend: {'NVIDIA Warp GPU/JIT' if WARP_AVAILABLE else 'Vectorised NumPy/SciPy Reference'}")
    print(f"sigma={flow_cfg.sigma:.3f} N/m | dt={args.dt:.3g} s | dt_cap(Brackbill)={math.sqrt((flow_cfg.rho_liquid + flow_cfg.rho_gas) * dx**3 / (4.0 * math.pi * max(flow_cfg.sigma, 1e-30))) if flow_cfg.sigma > 0 else float('inf'):.3g} s")
    print(f"IBF recoil_in_gfm={flow_cfg.recoil_in_gfm} | Hysing capillary_theta={flow_cfg.capillary_theta:.3f} | projection={flow_cfg.projection}")
    clamp_str = "none" if beam_clamp is None else f"{beam_clamp * 1e6:.1f} um"
    print(f"Beam x0={x0_beam*1e6:.1f} um, y0={y0_beam*1e6:.1f} um, clamp={clamp_str} | bottom_T={flow_cfg.bottom_temperature_K}")
    want_gpu_resident = bool(args.gpu_resident) or (os.environ.get("LPBF_GPU_RESIDENT", "0").strip() == "1")
    use_gpu_resident = want_gpu_resident and can_use_gpu_resident(flow_cfg)
    gpu_state = GPUResidentState.from_numpy(phi, T, u, p, mesh, material, flow_cfg) if use_gpu_resident else None
    print(f"[GPU RESIDENT] requested={want_gpu_resident} active={use_gpu_resident}", flush=True)
    print("=" * 78)

    phi_snaps = []
    step_indices = []
    max_energy_err = 0.0
    max_vol_drift = 0.0
    max_div = 0.0
    max_cfl = 0.0
    min_clearance = {k: float("inf") for k in ("x_max", "y_min", "y_max", "z_min")}
    eta_series = []

    t0 = time.perf_counter()
    target_time_s = (float(args.target_time_us) * 1e-6 if args.target_time_us is not None
                     else float(args.steps) * float(args.dt))
    dt_cur = float(args.dt)
    t_sim = 0.0
    step = 0
    has_host_snapshot = True
    max_steps_cap = int(args.steps) if not args.adaptive_dt else max(int(args.steps), int(math.ceil(target_time_s / max(float(args.dt_min), 1e-12))) + 10)
    while True:
        if args.adaptive_dt:
            if t_sim >= target_time_s - 1e-15 or step >= max_steps_cap:
                break
            dt_step = min(dt_cur, target_time_s - t_sim)
        else:
            if step >= args.steps:
                break
            dt_step = float(args.dt)
        step += 1
        t_cur = t_sim
        step_laser = laser_params
        if scan_path_data is not None:
            bx, by, p_now = eval_scan_path(scan_path_data, t_cur)
            if p_now > 1.0e-3:
                step_laser = replace(laser_params, power_w=p_now)
            else:
                step_laser = None
        else:
            bx = x0_beam + speed_m_s * t_cur
            if beam_clamp is not None:
                bx = min(bx, beam_clamp)
            by = y0_beam
            if power_wf is not None:
                p_now = float(np.interp(t_cur, power_wf[0], power_wf[1], left=0.0, right=0.0))
                if p_now > 1.0e-3:
                    # [D13] preserve every optical override (n, k, k_solid, etc.) on
                    # every waveform step; the old manual reconstruction dropped them.
                    step_laser = replace(laser_params, power_w=p_now)
                else:
                    step_laser = None

        t_sim_next = t_sim + dt_step
        audit_stride = max(1, int(args.audit_stride))
        is_last = (t_sim_next >= target_time_s - 1e-15 or step >= max_steps_cap) if args.adaptive_dt else (step == args.steps)
        do_audit = (step == 1 or is_last or (step % audit_stride == 0))
        do_vtk = (vtk_dir is not None and (step % max(1, args.vtk_stride) == 0 or is_last))
        need_full = bool(do_audit or do_vtk)

        if gpu_state is not None:
            diag = gpu_state.step(
                dt=dt_step,
                laser_params=step_laser,
                beam_xy=(bx, by),
                need_full_diag=need_full,
            )
            t_sim = t_sim_next
            has_host_snapshot = need_full
            if need_full:
                phi, T, fl, u, p = gpu_state.snapshot_to_numpy()
        else:
            phi, T, fl, u, p, diag = coupled_free_surface_step(
                mesh=mesh,
                phi=phi,
                temperature=T,
                velocity=u,
                dt=dt_step,
                material=material,
                flow_cfg=flow_cfg,
                laser_params=step_laser,
                beam_xy=(bx, by),
                pressure=p,
            )
            t_sim = t_sim_next
            T_peak = np.maximum(T_peak, T)

        if do_audit:
            phi_snaps.append(phi.copy())
            step_indices.append(step)

        e_err = diag["laser"].get("energy_balance_error_W", 0.0)
        v_drift = diag["vof_adv_relative_drift"]
        div_val = diag["div_linf"]
        max_energy_err = max(max_energy_err, e_err)
        max_vol_drift = max(max_vol_drift, v_drift)
        max_div = max(max_div, div_val)
        cfl_now = diag["u_max_m_s"] * dt_step / dx
        max_cfl = max(max_cfl, cfl_now)
        eta_now = diag["laser"].get("effective_absorptivity", 0.0)
        eta_series.append(eta_now)
        if do_audit:
            clearance = metal_clearance_um(phi, T, centers, nx * ny * nz,
                                           material.T_liq, nx * dx, ny * dy)
            for k, v in clearance.items():
                min_clearance[k] = min(min_clearance[k], v)
        else:
            clearance = min_clearance

        if diag_csv is not None and do_audit:
            kh_d_um, melt_d_um, melt_w_um = instant_pool_metrics_um(
                phi, T, dx, dy, dz, n_metal, material.T_liq, half_y=bool(args.half_y)
            )
            row = {
                "step": step,
                "t_us": t_sim * 1e6,
                "dt_s": dt_step,
                "keyhole_depth_um": kh_d_um,
                "melt_depth_um": melt_d_um,
                "melt_width_um": melt_w_um,
                "T_max_K": diag["T_max_K"],
                "u_max_m_s": diag["u_max_m_s"],
                "u_liquid_max_m_s": diag["u_pool_max_m_s"],
                "u_gas_max_m_s": diag["u_gas_max_m_s"],
                "P_in_W": diag["laser"].get("incident_power_W", 0.0),
                "P_absorbed_W": diag["laser"].get("absorbed_power_W", 0.0),
                "eta_eff": diag["laser"].get("effective_absorptivity", 0.0),
                "eta_first_bounce": diag["laser"].get("first_bounce_absorptivity", 0.0),
                "eta_multi_bounce": diag["laser"].get("multi_bounce_absorptivity", 0.0),
                "mean_bounces": diag["laser"].get("mean_bounces", 0.0),
                "P_plume_escape_W": diag["laser"].get("plume_escape_power_W", 0.0),
                "eta_apparent": diag["laser"].get("apparent_absorptivity", diag["laser"].get("effective_absorptivity", 0.0)),
                "P_evap_W": diag["evaporative_cooling_W"],
                "F_sigma_max_N_m3": diag["capillary_force_max_N_m3_csf_equiv"],
                "sigma_kappa_max_Pa": diag["capillary_jump_max_Pa"],
                "F_marangoni_max_N_m3": diag["marangoni_force_max_N_m3"],
                "F_recoil_max_N_m3": diag["recoil_force_max_N_m3"],
                "P_recoil_max_Pa": diag["recoil_pressure_max_Pa"],
                "recoil_in_gfm": int(diag["recoil_in_gfm"]),
                "capillary_theta": diag["capillary_theta"],
                "F_gravity_max_N_m3": diag["gravity_force_max_N_m3"],
                "t_laser_s": diag["timings_s"]["laser"],
                "t_forces_s": diag["timings_s"]["forces"],
                "t_momentum_s": diag["timings_s"]["momentum"],
                "t_viscous_s": diag["timings_s"]["viscous"],
                "t_projection_s": diag["timings_s"]["projection"],
                "t_face_jump_s": diag["timings_s"]["face_jump"],
                "t_proj_assembly_s": diag["timings_s"]["projection_assembly"],
                "t_proj_h2d_s": diag["timings_s"]["projection_h2d"],
                "t_proj_cg_s": diag["timings_s"]["projection_cg"],
                "t_proj_d2h_s": diag["timings_s"]["projection_d2h"],
                "t_proj_copy_s": diag["timings_s"]["projection_copy"],
                "pcg_iterations": diag["timings_s"]["pcg_iterations"],
                "t_vof_s": diag["timings_s"]["vof"],
                "t_thermal_s": diag["timings_s"]["thermal"],
                "t_step_s": diag["timings_s"]["total"],
                "div_linf": diag["div_linf"],
                "dV_V": diag["vof_adv_relative_drift"],
                "dV_V_net": diag.get("vof_net_relative_drift", diag["vof_adv_relative_drift"]),
                "CFL_adv": cfl_now,
                "CFL_vof_max": diag["vof_courant_max"],
                "clear_x_max_um": clearance["x_max"],
                "clear_y_min_um": clearance["y_min"],
                "clear_y_max_um": clearance["y_max"],
                "clear_z_min_um": clearance["z_min"],
                "dt_over_dt_cap": (args.dt / math.sqrt((flow_cfg.rho_liquid + flow_cfg.rho_gas) * dx**3 / (4.0 * math.pi * flow_cfg.sigma))
                                   if flow_cfg.sigma > 0 else 0.0),
                "liquid_cells": diag["liquid_cells"],
                "melted_all_cells": diag["melted_all_cells"],
                "melted_metal_cells": diag["melted_metal_cells"],
                "vof_substeps": diag["vof_substeps"],
                "cond_substeps": diag["cond_substeps"],
                "beam_x_um": bx * 1e6,
                "beam_y_um": by * 1e6,
            }
            diag_rows.append(row)
            if diag_csv is not None:
                with diag_csv.open("a", encoding="utf-8", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                    if not diag_header_written:
                        writer.writeheader()
                        diag_header_written = True
                    writer.writerow(row)
                    fh.flush()
                    os.fsync(fh.fileno())

        if vtk_dir is not None and (step % max(1, args.vtk_stride) == 0 or is_last):
            frame = vtk_dir / f"frame_{step:05d}.vtk"
            write_paraview_vtk(frame, centers, phi, T, p, u, fl, material,
                               nx, ny, nz, dx)
            vtk_frames.append((t_sim, frame.name))

        if args.adaptive_dt:
            u_m = max(float(diag["u_max_m_s"]), 1e-6)
            dt_cand = float(args.cfl_target) * dx / u_m
            dt_cur = min(float(args.dt_max), max(float(args.dt_min), min(dt_cand, 1.25 * dt_step)))

        if do_audit or not args.adaptive_dt and args.audit_stride == 1:
            print(
                f"Step {step:4d} | t={t_sim*1e6:6.2f} us | dt={dt_step*1e9:5.1f} ns | "
                f"T_max={diag['T_max_K']:6.1f} K | u_max={diag['u_max_m_s']:5.2f} m/s | "
                f"eta_eff={diag['laser']['effective_absorptivity']:.4f} "
                f"(bounces={diag['laser']['max_bounces_observed']}) | "
                f"div={div_val:.2e} | dV/V={v_drift:.2e}",
                flush=True,
            )

    if gpu_state is not None:
        if not has_host_snapshot:
            phi, T, fl, u, p = gpu_state.snapshot_to_numpy()
        T_peak = gpu_state.T_peak_to_numpy()
    elapsed = time.perf_counter() - t0
    trend = surface_trend(phi_snaps, step_indices, args.dt, dz)
    h_final = interface_height_um(phi, dz)
    ge_final = grid_energy(h_final)
    env = pool_envelope_um(T_peak, centers, iso_K=material.T_liq, y_symmetry=bool(args.half_y),
                           z_top=n_metal * dz)
    env_metal = pool_envelope_um(T, centers, iso_K=material.T_liq, y_symmetry=bool(args.half_y),
                                 z_top=n_metal * dz, mask=phi > 0.5)

    print("-" * 78)
    print("4-TIER CORRECTNESS & CONSERVATION AUDIT")
    print("-" * 78)
    g1_ok = (max_energy_err < 1e-11) and (max_vol_drift < 1e-11) and (max_div < 1e-5)
    g2_ok = bool(np.all(phi[:, :, :2] == 1.0))
    g3_ok = trend["ok_until_us"] is None or ge_final <= 0.35

    print(f"[Gate 1] Conservation & Incompressibility : {'PASS' if g1_ok else 'FAIL'} "
          f"(max |dE|={max_energy_err:.2e} W, max |dV/V|={max_vol_drift:.2e}, max |div u|={max_div:.2e})")
    print(f"[Gate 2] Solid Substrate Pinning (phi=1)  : {'PASS' if g2_ok else 'FAIL'} "
          f"(bottom min phi={phi[:, :, :2].min():.6f})")
    print(f"[Gate 3] Spectral Surface Quality (FFT)   : {'PASS' if g3_ok else 'WARN'} "
          f"(usable_until={trend['ok_until_us'] or 'ALL'} us, relief={h_final.max()-h_final.min():.3f} um)")
    print(f"[Gate 4] Melt-Pool Peak Envelope (T>=Tliq): W={env['W_um']:.2f} um, D={env['D_um']:.2f} um "
          f"({env['n_cells_ever_melted']} cells melted) | Wall time: {elapsed:.2f} s")
    print(f"[Metal] Final T>=Tliq & phi>0.5: W={env_metal['W_um']:.2f} um, D={env_metal['D_um']:.2f} um, "
          f"cells={env_metal['n_cells_ever_melted']} | liquid_cells(fl>0.5)={diag['liquid_cells']}")

    n_eta = len(eta_series)
    mid_eta = eta_series[n_eta // 4: 3 * n_eta // 4] if n_eta >= 4 else eta_series
    eta_mean = float(np.mean(mid_eta)) if mid_eta else 0.0
    eta_range = float(np.max(mid_eta) - np.min(mid_eta)) if mid_eta else 0.0
    g_cfl = bool(max_cfl < 0.5)
    g_div = bool(max_div < 1e-5)
    g_clear = bool(all(v >= 3.0 * args.dx_um for k, v in min_clearance.items() if not (args.half_y and k == "y_min")))
    g_eta = bool(abs(eta_mean - eta_cfg) <= 0.02 and eta_range <= 0.01)
    print("-" * 78)
    print("ENGINEERING AUDIT GATES")
    print(f"[Gate A] CFL_adv < 0.5                       : {'PASS' if g_cfl else 'FAIL'} (max={max_cfl:.3g})")
    print(f"[Gate B] max |div u| < 1e-5                  : {'PASS' if g_div else 'FAIL'} (max={max_div:.2e})")
    print(f"[Gate C] metal pool >= 3dx from boundaries   : {'PASS' if g_clear else 'FAIL'} "
          f"(x_max={min_clearance['x_max']:.1f}, y_min={min_clearance['y_min']:.1f}, "
          f"y_max={min_clearance['y_max']:.1f}, z_min={min_clearance['z_min']:.1f} um)")
    print(f"[Gate D] eta_eff stable near {eta_cfg:.4f}       : {'PASS' if g_eta else 'FAIL'} "
          f"(mid mean={eta_mean:.4f}, range={eta_range:.4f})")

    audit = {
        "gate_cfl": g_cfl, "max_cfl": max_cfl,
        "gate_div": g_div, "max_div": max_div,
        "gate_clearance": g_clear, "min_clearance_um": min_clearance,
        "gate_eta": g_eta, "eta_target": eta_cfg,
        "eta_mid_mean": eta_mean, "eta_mid_range": eta_range,
        "wall_s": elapsed,
    }
    if diag_csv is not None:
        audit_path = diag_csv.with_name(diag_csv.stem + "_audit.json")
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[Audit] {audit_path}")
    if diag_csv is not None and diag_rows:
        print(f"[Diagnostics] {len(diag_rows)} streamed rows -> {diag_csv}")
    if vtk_frames:
        pvd = vtk_dir / "case.pvd"
        with pvd.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write('<?xml version="1.0"?>\n')
            fh.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
            fh.write('  <Collection>\n')
            for t, name in vtk_frames:
                fh.write(f'    <DataSet timestep="{t:.9g}" group="" part="0" file="{name}"/>\n')
            fh.write('  </Collection>\n')
            fh.write('</VTKFile>\n')
        print(f"[ParaView] {len(vtk_frames)} frames exported -> {pvd}")
    print("=" * 78)
    return 0 if (g1_ok and g2_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
