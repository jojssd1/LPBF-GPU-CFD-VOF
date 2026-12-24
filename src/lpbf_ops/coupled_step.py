# -*- coding: utf-8 -*-
"""Full free-surface LPBF thermo-fluid-VOF-phase-change coupled time step.

Assembles all validated operators in ``src/lpbf_ops/`` into a single end-to-end
melt-pool free-surface step:

1. Multi-reflection keyhole ray-tracing laser heat source (``raytrace_laser.py``)
   with angle-dependent Ti-6Al-4V Fresnel absorptivity (``optical.py``).
2. Height-function curvature (``curvature.py``) and interface normal estimation
   (31x lower noise than raw VOF gradient).
3. Tangential Marangoni CSF traction (``marangoni_csf_faces``) + normal Anisimov
   recoil CSF pressure (``recoil_csf_faces``), both column-normalised on the
   liquid side and gated by a smoothstep on the liquid fraction.
4. Carman-Kozeny mushy-zone Darcy damping (``mushy_drag``, C = 1e10, eps = 1e-4)
   averaged onto MAC faces.
5. One-fluid variable-density free-surface momentum + Ghost Fluid Method (GFM)
   or balanced-force CSF pressure projection (``step_fs.py``).
6. Sub-cycled vectorised PLIC geometric VOF advection (``plic_flux.py`` +
   ``enforce_bounds``) followed by solid-substrate pinning (``pin_solid``) and
   solidified-track column freezing (``freeze_solid_columns`` in ``step_vof.py``).
7. Thermal diffusion + conservative upwind enthalpy transport + Ti-6Al-4V
   solid-liquid phase-change enthalpy inversion (loaded directly from
   ``data/tc4_lpbf_thermal_v1.json``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import time
from pathlib import Path
import numpy as np

from .curvature import curvature_from_height, curvature_lsq, curvature_psd, curvature_psd_hybrid
from .csf import csf_force
from .faces import FaceMesh
from .operators import advect_upwind, cell_gradient, laplacian
from .plic_flux import enforce_bounds, plic_flux_step
from .raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays
from .recoil import evaporative_heat_flux, recoil_csf_lit_flat, recoil_pressure
from .source import compute_beer_lambert_vof_source
from .step import (FlowParameters, face_beta, marangoni_csf_faces, mushy_drag,
                   pack_faces, recoil_csf_faces)
from .step_fs import free_surface_step
from .step_vof import freeze_solid_columns, pin_solid
from .viscous import uniform_geometry
from .vof import interface_courant
from .forces_warp import (WARP_AVAILABLE as FORCES_WARP_AVAILABLE,
                           csf_force_warp, curvature_lsq_warp, curvature_psd_warp,
                           curvature_psd_hybrid_warp,
                           marangoni_csf_faces_warp, smooth_clip_kappa_warp)
from .vof_warp import WARP_AVAILABLE as VOF_WARP_AVAILABLE, plic_flux_step_warp
from .forces_warp import cell_gradient_warp
from .thermal_warp import (WARP_AVAILABLE as THERMAL_WARP_AVAILABLE,
                            advect_upwind_warp, thermal_conduction_warp)
# [v5-gpu-fastpath]
from .two_fluid_thermal import (
    mixture_enthalpy_from_temp,
    temp_from_mixture_enthalpy,
    two_fluid_advect_enthalpy,
    two_fluid_conduction_step,
    two_fluid_thermal_step_fused,
)
from .recoil_warp import recoil_csf_lit_flat_warp


class TC4MaterialCard:
    """Ti-6Al-4V tabulated enthalpy-temperature-liquid_fraction converter.

    Reads ``data/tc4_lpbf_thermal_v1.json`` as the single source of truth for
    rho_solid, latent_heat, T_solidus, T_liquidus, cp(T) and k(T).
    """

    def __init__(self, card_path: str | Path | None = None):
        if card_path is None:
            default_path = (Path(__file__).resolve().parents[2]
                            / "data" / "tc4_lpbf_thermal_v1.json")
            card_path = default_path if default_path.exists() else None

        if card_path is not None and Path(card_path).exists():
            raw = json.loads(Path(card_path).read_text(encoding="utf-8-sig"))
            p = raw["parameters"]
            self.rho_s = float(p["rho_solid"])
            self.L_fusion = float(p["latent_heat"])
            self.T_sol = float(p["T_solidus"])
            self.T_liq = float(p["T_liquidus"])
            cp_tab = raw["tables"]["cp"]
            t_unit = str(raw.get("temperature_unit", "K")).strip().lower()
            t_offset = 273.15 if t_unit in ("degc", "c", "celsius") else 0.0
            self.T_nodes = np.asarray(cp_tab["T"], dtype=float) + t_offset
            self.cp_nodes = np.asarray(cp_tab.get("v", cp_tab.get("values")), dtype=float)
            kxy_tab = raw["tables"]["k_xy"]
            kz_tab = raw["tables"]["k_z"]
            kxy = np.asarray(kxy_tab.get("v", kxy_tab.get("values")), dtype=float)
            kz = np.asarray(kz_tab.get("v", kz_tab.get("values")), dtype=float)
            self.k_T_nodes = np.asarray(kxy_tab["T"], dtype=float) + t_offset
            self.k_nodes = (2.0 * kxy + kz) / 3.0
            if np.any(self.T_nodes <= 0.0) or np.any(self.k_T_nodes <= 0.0):
                raise ValueError(f"Material card {card_path} contains non-positive Kelvin temperatures")
            mu_tab = (raw.get("tables", {}).get("mu_liquid")
                      or raw.get("flow_diagnostic_parameters", {}).get("tables", {}).get("mu_liquid"))
            if mu_tab is not None:
                self.mu_T_nodes = np.asarray(mu_tab["T"], dtype=np.float64) + t_offset
                self.mu_nodes = np.asarray(mu_tab.get("v", mu_tab.get("values")), dtype=np.float64)
            else:
                self.mu_T_nodes = None
                self.mu_nodes = None
        else:
            # Certified TC4 fallback matching tc4_lpbf_thermal_v1.json
            self.rho_s = 4405.0
            self.L_fusion = 286000.0
            self.T_sol = 1878.15
            self.T_liq = 1928.15
            self.T_nodes = np.array([293.15, 1268.15, 1878.15, 1928.15, 3000.0, 4500.0])
            self.cp_nodes = np.array([546.0, 750.0, 759.0, 831.0, 831.0, 831.0])
            self.k_T_nodes = np.array([293.15, 1878.15, 1928.15, 4500.0])
            self.k_nodes = np.array([7.0, 28.4, 33.4, 54.0])
            self.mu_T_nodes = np.array([
                1878.15, 1928.15, 2000.0, 2200.0, 2400.0, 2600.0,
                2800.0, 3000.0, 3200.0, 3500.0, 4000.0, 4500.0,
            ], dtype=np.float64)
            self.mu_nodes = np.array([
                0.00439, 0.00403, 0.00360, 0.00273, 0.00217, 0.00179,
                0.00151, 0.00131, 0.00115, 0.00098, 0.00079, 0.00066,
            ], dtype=np.float64)

        # Build monotone volumetric enthalpy table H(T) [J/m^3] on a fine grid;
        # never silently truncate cards tabulated above 4500 K.
        import os as _os_tmax
        _env_tmax = float(_os_tmax.environ.get("LPBF_T_MAX_K", "4500.0"))
        _t_max_k = max(_env_tmax, float(self.T_nodes[-1]), float(self.k_T_nodes[-1]))
        self._T_grid = np.linspace(293.15, _t_max_k, 2049)
        cp_grid = np.interp(self._T_grid, self.T_nodes, self.cp_nodes)
        dT = np.diff(self._T_grid)
        sensible_J_kg = np.concatenate([
            [0.0],
            np.cumsum(0.5 * (cp_grid[:-1] + cp_grid[1:]) * dT)
        ])
        fl_grid = self.liquid_fraction(self._T_grid)
        self._H_grid = self.rho_s * (sensible_J_kg + self.L_fusion * fl_grid)

    def liquid_fraction(self, temperature) -> np.ndarray:
        """Lever-rule liquid fraction f_l in [0, 1] across [T_sol, T_liq]."""
        T = np.asarray(temperature, dtype=float)
        return np.clip((T - self.T_sol) / (self.T_liq - self.T_sol), 0.0, 1.0)

    def conductivity(self, temperature) -> np.ndarray:
        """Isotropic thermal conductivity k(T) = (2 k_xy + k_z)/3 [W/(m K)]."""
        T = np.clip(np.asarray(temperature, dtype=float),
                    self.k_T_nodes[0], self.k_T_nodes[-1])
        k_out = np.interp(T, self.k_T_nodes, self.k_nodes)
        # [tc4-3comp] optional liquid k clamp
        import os as _os
        _kc = _os.environ.get("LPBF_K_LIQUID_CLAMP", "").strip()
        if _kc:
            k_out = np.minimum(k_out, float(_kc))
        return k_out

    def viscosity(self, temperature, fallback_mu: float | None = None) -> np.ndarray:
        """Temperature-dependent liquid dynamic viscosity mu_l(T) [Pa*s].

        Uses piecewise-linear interpolation on the material card's ``mu_liquid``
        table with endpoint hold (solid/mushy held at T_sol node; superheated
        liquid held at highest tabulated node, e.g. 0.66 mPa*s at 4500 K for Ti64).
        Falls back to constant ``fallback_mu`` when the card has no mu table.
        """
        T = np.asarray(temperature, dtype=np.float64)
        if self.mu_T_nodes is None or self.mu_nodes is None or len(self.mu_T_nodes) < 2:
            if fallback_mu is None:
                raise ValueError("Material card has no mu_liquid table and no fallback_mu given")
            return np.full(T.shape, float(fallback_mu), dtype=np.float64)
        mu_out = np.interp(
            T, self.mu_T_nodes, self.mu_nodes,
            left=float(self.mu_nodes[0]), right=float(self.mu_nodes[-1]),
        )
        import os as _os_mu
        _mu_min = float(_os_mu.environ.get("LPBF_MU_MIN", "0").strip() or "0")
        if _mu_min > 0.0:
            mu_out = np.maximum(mu_out, _mu_min)
        return mu_out

    def enthalpy_from_temperature(self, temperature) -> np.ndarray:
        """Volumetric enthalpy H(T) [J/m^3] including latent heat of fusion."""
        T = np.asarray(temperature, dtype=float)
        return np.interp(T, self._T_grid, self._H_grid,
                         left=self._H_grid[0], right=self._H_grid[-1])

    def temperature_from_enthalpy(self, enthalpy) -> np.ndarray:
        """Invert volumetric enthalpy H [J/m^3] -> temperature T [K]."""
        H = np.asarray(enthalpy, dtype=float)
        return np.interp(H, self._H_grid, self._T_grid,
                         left=self._T_grid[0], right=self._T_grid[-1])


@dataclass(frozen=True)
class CoupledLPBFConfig:
    """Configuration for a coupled free-surface LPBF melt-pool step."""

    rho_liquid: float = 4405.0
    rho_gas: float = 44.05            # 100:1 density ratio for numerical conditioning
    mu_liquid: float = 4.03e-3
    mu_gas: float = 1.8e-5
    sigma: float = 1.52               # Surface tension [N/m]
    dgamma_dT: float = -2.6e-4        # Marangoni coefficient [N/(m K)]
    mushy_C: float = 1.0e10           # Carman-Kozeny constant [kg/(m^3 s)]
    mushy_eps: float = 1.0e-4
    recoil_factor: float = 0.54       # Anisimov recoil factor
    T_boil_K: float = 3133.0          # Legacy default; override via --T-boil for Ti-6Al-4V 3560 K
    enable_recoil: bool = True
    enable_marangoni: bool = True
    enable_evaporation: bool = True   # Hertz-Knudsen-Langmuir evaporative cooling
    evap_factor: float = 0.82         # Vaporization factor (1 - beta_R)
    capillary_mode: str = "gfm"       # "gfm" or "csf"
    projection_rtol: float = 1.0e-12
    vof_scheme: str = "plic"          # "plic" or "upwind"
    max_vof_cfl: float = 0.45
    n_metal_layers: int | None = None
    pin_solid_substrate: bool = True
    freeze_solid_surface: bool = True
    free_top: bool = True
    gravity_z: float = -9.81
    laser_mode: str = "beer_lambert"  # "beer_lambert" or "raytrace"
    laser_d_p: float = 8.0e-6         # Optical penetration depth [m] (typically 5-15 um for LPBF)
    laser_eta: float = 0.35           # Fresh Ti-6Al-4V absorptivity
    projection: str = "cpu"           # "cpu", "gpu" (CuPy) or "warp" (native Warp)
    warp_graph_block: int = 10        # PCG iterations per captured CUDA Graph
    warp_refinement: int = 2          # FP64 Jacobi residual refinements after FP32 solve
    warp_precision: str = "fp64"      # "fp64" graph or mixed "fp32" graph
    preconditioner: str = "jacobi"    # "jacobi" or "mg" (3-level geometric MG-PCG)
    mg_precision: str = "fp32"        # MG V-cycle precision: "fp32" or "fp64"
    symmetry: tuple[int, int] | None = None
    max_cond_fo: float = 0.35         # Explicit 3D conduction stability cap: alpha*dt*sum(1/h_i^2)
    use_warp: bool = False            # Route ray-tracing, PLIC alpha & 7-pt conduction through Warp
    warp_precision: str = "fp64"      # "fp64" or "fp32" (recommended on consumer RTX GPUs)
    vof_backend: str = "cpu"          # "cpu" or "warp" (PLIC stays CPU by default)
    forces_backend: str = "cpu"       # "cpu" or "warp"
    viscous_backend: str = "cpu"      # "cpu" or "warp"
    thermal_backend: str = "cpu"      # "cpu" or "warp"
    viscous_rtol: float = 1.0e-7      # Relative tolerance for Warp viscous Jacobi-PCG
    recoil_in_gfm: bool = True        # IBF: P_recoil enters the GFM pressure jump, not extra_force
    capillary_theta: float = 0.5      # Hysing semi-implicit capillary viscosity (0 = explicit)
    bottom_temperature_K: float | None = None  # Dirichlet T at z_min; None = adiabatic
    L_vap_J_per_kg: float = 1.05e7    # Single-component latent heat of vaporization [J/kg]
    M_mol_kg_per_mol: float = 0.047867  # Single-component molar mass [kg/mol]
    T_ambient_K: float = 300.0        # Gas ambient / top outflow temperature [K]


_WY_SWEEP_COUNTER = 0
_WY_AXIS_ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


def coupled_free_surface_step(
    mesh: FaceMesh,
    phi: np.ndarray,
    temperature: np.ndarray,
    velocity: tuple[np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    material: TC4MaterialCard,
    flow_cfg: CoupledLPBFConfig,
    laser_params: RayTraceLaserParameters | None = None,
    beam_xy: tuple[float, float] | None = None,
    pressure: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, dict]:
    """Advance (phi, temperature, liquid_fraction, velocity, pressure) by one coupled step.

    Returns
    -------
    phi_new : (nx, ny, nz) updated VOF liquid volume fraction
    T_new : (nx, ny, nz) updated temperature [K]
    fl_new : (nx, ny, nz) updated liquid fraction in [0, 1]
    u_new : 3-tuple of MAC face velocity arrays (u_x, u_y, u_z) [m/s]
    p_new : (n_cells,) cell pressure [Pa]
    diagnostics : dict of physical and numerical metrics for the step
    """
    t_step_start = time.perf_counter()
    geom = uniform_geometry(mesh)
    nx, ny, nz = geom["nx"], geom["ny"], geom["nz"]
    dx, dy, dz = geom["dx"], geom["dy"], geom["dz"]
    cell_vol = float(geom["volume"])
    shape = (nx, ny, nz)

    phi3 = np.asarray(phi, dtype=float).reshape(shape).copy()
    T3 = np.asarray(temperature, dtype=float).reshape(shape).copy()
    fl3 = material.liquid_fraction(T3)
    H3 = material.enthalpy_from_temperature(T3)

    # 1. Laser energy deposition on the VOF interface (Beer-Lambert or Ray-Trace)
    if laser_params is not None and beam_xy is not None:
        if flow_cfg.laser_mode == "beer_lambert":
            power_cell, laser_info = compute_beer_lambert_vof_source(
                phi=phi3,
                dx=dx,
                dy=dy,
                dz=dz,
                bx=float(beam_xy[0]),
                by=float(beam_xy[1]),
                power_w=laser_params.power_w,
                r0_m=laser_params.r0_m,
                eta=flow_cfg.laser_eta,
                d_p=flow_cfg.laser_d_p,
                half_y=(flow_cfg.symmetry == (1, -1)),
            )
        else:
            power_cell, laser_info = trace_keyhole_rays(
                phi3, dx, dy, dz, float(beam_xy[0]), float(beam_xy[1]), laser_params,
                use_warp=flow_cfg.use_warp, warp_precision=flow_cfg.warp_precision,
                liquid_fraction=fl3, temp=T3,
            )
    else:
        power_cell = np.zeros(shape, dtype=float)
        laser_info = {
            "incident_power_W": 0.0,
            "absorbed_power_W": 0.0,
            "effective_absorptivity": 0.0,
            "max_bounces_observed": 0,
        }

    t_laser_done = time.perf_counter()

    # 2. Free-surface curvature via column height function (with optional 3D overhang hybrid)
    if nx >= 3 and ny >= 3:
        import os as _os_curv
        _curv_mode = _os_curv.environ.get("LPBF_CURVATURE_MODE", "psd").strip().lower()
        _k_passes = max(0, int(_os_curv.environ.get("LPBF_KAPPA_SMOOTH_PASSES", "2")))
        _mirror_y = (flow_cfg.symmetry == (1, -1))
        _hybrid_3d = (_os_curv.environ.get("LPBF_HYBRID_3D_CURV", "1").strip() != "0")
        if _hybrid_3d:
            if str(flow_cfg.forces_backend).lower() == "warp" and FORCES_WARP_AVAILABLE:
                kappa3 = curvature_psd_hybrid_warp(
                    phi3, dx, dy, dz, pre=1, post=_k_passes,
                    mirror_y=_mirror_y, mode=_curv_mode,
                )
            else:
                kappa3 = curvature_psd_hybrid(
                    phi3, dx, dy, dz, pre=1, post=_k_passes,
                    mirror_y=_mirror_y, mode=_curv_mode,
                )
        elif str(flow_cfg.forces_backend).lower() == "warp" and FORCES_WARP_AVAILABLE:
            if _curv_mode == "psd" or nx < 5 or ny < 5:
                kappa2d = curvature_psd_warp(phi3, dx, dy, dz, pre=1, post=_k_passes, mirror_y=_mirror_y)
                kappa3 = np.repeat(np.clip(kappa2d, -1.0 / dx, 1.0 / dx)[:, :, None], nz, axis=2)
            else:
                kappa2d = curvature_lsq_warp(phi3, dx, dy, dz)
                kappa3 = smooth_clip_kappa_warp(kappa2d, dx, nz, passes=_k_passes, mirror_y=False)
        else:
            if _curv_mode == "psd" or nx < 5 or ny < 5:
                kappa2d = curvature_psd(phi3, dx, dy, dz, pre=1, post=_k_passes, mirror_y=_mirror_y)
                kappa2d = np.clip(kappa2d, -1.0 / dx, 1.0 / dx)
                kappa3 = np.repeat(kappa2d[:, :, None], nz, axis=2)
            else:
                kappa2d = curvature_lsq(phi3, dx, dy, dz)
                for _ in range(_k_passes):
                    g = kappa2d.copy()
                    kappa2d[1:-1, :] = 0.5 * g[1:-1, :] + 0.25 * (g[2:, :] + g[:-2, :])
                    g = kappa2d.copy()
                    kappa2d[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
                kappa2d = np.clip(kappa2d, -1.0 / dx, 1.0 / dx)
                kappa3 = np.repeat(kappa2d[:, :, None], nz, axis=2)
    else:
        kappa3 = np.zeros(shape, dtype=float)

    # CSF-equivalent capillary diagnostics. In GFM mode sigma*kappa enters the
    # pressure jump instead of a body force; both magnitudes are reported so the
    # two formulations can be compared on the same footing.
    capillary_jump_max = float(np.abs(flow_cfg.sigma * kappa3).max())
    use_forces_warp = (str(flow_cfg.forces_backend).lower() == "warp" and FORCES_WARP_AVAILABLE)
    if flow_cfg.sigma != 0.0 and flow_cfg.capillary_mode != "gfm":
        if use_forces_warp:
            capillary_force_max = float(np.abs(csf_force_warp(mesh, phi3.ravel(),
                                                              kappa3.ravel(),
                                                              flow_cfg.sigma)).max())
        else:
            capillary_force_max = float(np.abs(csf_force(mesh, phi3.ravel(),
                                                         kappa3.ravel(),
                                                         flow_cfg.sigma)).max())
    elif flow_cfg.sigma != 0.0:
        capillary_force_max = capillary_jump_max / min(dx, dy, dz)
    else:
        capillary_force_max = 0.0
    gravity_force_max = (float(flow_cfg.rho_liquid * abs(flow_cfg.gravity_z))
                         if flow_cfg.gravity_z else 0.0)

    # 3. Tangential Marangoni CSF + Normal Anisimov Recoil CSF on MAC faces
    flow_params = FlowParameters(
        rho=flow_cfg.rho_liquid,
        mu=flow_cfg.mu_liquid,
        dgamma_dT=flow_cfg.dgamma_dT,
        mushy_C=flow_cfg.mushy_C,
        mushy_eps=flow_cfg.mushy_eps,
        sigma=flow_cfg.sigma,
    )

    extra_comps = [np.zeros_like(velocity[a], dtype=float) for a in range(3)]
    marangoni_max = 0.0
    recoil_max = 0.0

    import os as _os_m3c
    _mar_3d = (_os_m3c.environ.get("LPBF_MARANGONI_3D", "0").strip() == "1")
    if flow_cfg.enable_marangoni and abs(flow_cfg.dgamma_dT) > 0.0:
        normal_mode = "height" if (nx >= 3 and ny >= 3) else "phi"
        if use_forces_warp:
            f_mar = marangoni_csf_faces_warp(
                mesh, T3, phi3.ravel(), flow_params, geom,
                mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50, normal_from=normal_mode,
                force_smooth=1, mode_3d=_mar_3d,
                rho_l=flow_cfg.rho_liquid, rho_g=flow_cfg.rho_gas,
                mirror_y=(flow_cfg.symmetry == (1, -1)),
            )
        else:
            f_mar = marangoni_csf_faces(
                mesh, T3, phi3.ravel(), flow_params, geom,
                mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50, normal_from=normal_mode,
                force_smooth=1, mode_3d=_mar_3d,
                rho_l=flow_cfg.rho_liquid, rho_g=flow_cfg.rho_gas,
                mirror_y=(flow_cfg.symmetry == (1, -1)),
            )
        marangoni_max = float(max(np.abs(f_mar[a]).max() for a in range(3)))
        for a in range(3):
            extra_comps[a] = extra_comps[a] + f_mar[a]

    p_rec_for_gfm = None
    _f_rec_lit_flat = None
    _p_rec_lit_max = 0.0
    if flow_cfg.enable_recoil and flow_cfg.recoil_factor > 0.0:
        # IBF path: cell-centred recoil pressure, gated by the same smoothstep on
        # liquid fraction that recoil_csf_faces uses, so solid cells produce none.
        _rec_kw = {
            "T_boil": flow_cfg.T_boil_K,
            "L_vap": getattr(flow_cfg, "L_vap_J_per_kg", 1.05e7),
            "M": getattr(flow_cfg, "M_mol_kg_per_mol", 0.047867),
        }
        p_rec = recoil_pressure(T3.ravel(), factor=flow_cfg.recoil_factor, **_rec_kw)
        t_rec = np.clip((fl3 - 0.50) / 0.10, 0.0, 1.0)
        phi_gate = np.clip((phi3 - 0.02) / 0.13, 0.0, 1.0)
        phi_gate = phi_gate * phi_gate * (3.0 - 2.0 * phi_gate)
        p_rec = p_rec * (t_rec * t_rec * (3.0 - 2.0 * t_rec)).ravel() * phi_gate.ravel()
        import os as _os_rec
        _use_lit_csf = (not flow_cfg.recoil_in_gfm) and (_os_rec.environ.get("LPBF_CSF_RECOIL_LIT", "0").strip() == "1")
        if flow_cfg.recoil_in_gfm:
            p_rec_for_gfm = p_rec
            recoil_max = float(p_rec.max()) / dz if p_rec.size else 0.0
        elif _use_lit_csf:
            # [csf-recoil-lit] OpenFOAM/IJHMT 2*rho/(rho_l+rho_g) MAC-face CSF recoil
            # _rec_kw populated above with (T_boil, L_vap, M)
            _rec_fn = recoil_csf_lit_flat_warp if use_forces_warp else recoil_csf_lit_flat
            _f_rec_lit_flat, _p_rec_lit_max = _rec_fn(
                mesh, T3, phi3, fl3, flow_cfg.rho_liquid, flow_cfg.rho_gas,
                factor=flow_cfg.recoil_factor, smooth_p=1, spatter_guard=True,
                mirror_y=(flow_cfg.symmetry == (1, -1)), **_rec_kw
            )
            recoil_max = float(np.abs(_f_rec_lit_flat).max()) if _f_rec_lit_flat.size else 0.0
        else:
            normal_mode = "height" if (nx >= 3 and ny >= 3) else "phi"
            f_rec = recoil_csf_faces(
                mesh, T3, phi3.ravel(), flow_params, geom,
                mag_smooth=1, liquid_fraction=fl3, liq_lo=0.50, factor=flow_cfg.recoil_factor,
                normal_from=normal_mode, force_smooth=1, **_rec_kw
            )
            recoil_max = float(max(np.abs(f_rec[a]).max() for a in range(3)))
            for a in range(3):
                extra_comps[a] = extra_comps[a] + f_rec[a]

    extra_force_flat = pack_faces(mesh, tuple(extra_comps), geom)
    # Prevent smoothed interface forces (force_smooth=1 + cell_to_faces) from
    # leaking onto pure-gas faces and being amplified ~100x by 1/rho_gas in
    # step_fs (a = f / rho_f).  Zero pure-gas faces (phi_f < 0.05) and scale
    # partial-interface faces by rho_f / rho_liquid so interface acceleration
    # stays bounded by liquid inertia while pure-liquid faces (phi_f = 1) are
    # completely unchanged.
    phi_flat = phi3.ravel()
    phi_f = 0.5 * (phi_flat[mesh.left] + phi_flat[mesh.right])
    rho_f = flow_cfg.rho_gas + (flow_cfg.rho_liquid - flow_cfg.rho_gas) * phi_f
    _legacy_rec_in_extra = (
        flow_cfg.enable_recoil and flow_cfg.recoil_factor > 0.0
        and (not flow_cfg.recoil_in_gfm) and (_f_rec_lit_flat is None)
    )
    if _mar_3d and (not _legacy_rec_in_extra):
        gas_gate = np.where(phi_f >= 0.05, 1.0, 0.0)
    else:
        gas_gate = np.where(phi_f >= 0.05, rho_f / flow_cfg.rho_liquid, 0.0)
    extra_force_flat = extra_force_flat * gas_gate
    if _f_rec_lit_flat is not None:
        extra_force_flat = extra_force_flat + _f_rec_lit_flat

    t_forces_done = time.perf_counter()

    # 4. Carman-Kozeny mushy-zone Darcy drag on internal MAC faces
    effective_fl = np.clip(fl3 + (1.0 - phi3), 0.0, 1.0)
    beta_cell = mushy_drag(effective_fl, flow_cfg.mushy_C, flow_cfg.mushy_eps)
    beta_f = face_beta(mesh, beta_cell.ravel())

    # 5. One-fluid variable-density momentum + GFM/CSF pressure projection
    # [sigma-of-T] temperature-dependent normal capillary jump sigma(T)*kappa
    import os as _os_st
    _kappa_for_fs = kappa3
    if _os_st.environ.get("LPBF_SIGMA_OF_T", "0").strip() == "1" and flow_cfg.sigma > 0.0:
        _sig_T = np.clip(
            flow_cfg.sigma + flow_cfg.dgamma_dT * np.maximum(T3 - material.T_liq, 0.0),
            0.25 * flow_cfg.sigma, flow_cfg.sigma
        )
        _kappa_for_fs = kappa3 * (_sig_T / flow_cfg.sigma)
        capillary_jump_max = float(np.abs(flow_cfg.sigma * _kappa_for_fs).max())
    if _os_st.environ.get("LPBF_CAP_FL_GATE", "0").strip() == "1":
        _met_m = phi3 >= 0.5
        _met_fl = np.where(_met_m, fl3, 0.0)
        _nbr_fl = np.zeros_like(fl3)
        _nbr_fl[1:, :, :] = np.maximum(_nbr_fl[1:, :, :], _met_fl[:-1, :, :])
        _nbr_fl[:-1, :, :] = np.maximum(_nbr_fl[:-1, :, :], _met_fl[1:, :, :])
        _nbr_fl[:, 1:, :] = np.maximum(_nbr_fl[:, 1:, :], _met_fl[:, :-1, :])
        _nbr_fl[:, :-1, :] = np.maximum(_nbr_fl[:, :-1, :], _met_fl[:, 1:, :])
        _nbr_fl[:, :, 1:] = np.maximum(_nbr_fl[:, :, 1:], _met_fl[:, :, :-1])
        _nbr_fl[:, :, :-1] = np.maximum(_nbr_fl[:, :, :-1], _met_fl[:, :, 1:])
        _fl_cap = np.where(_met_m, fl3, _nbr_fl)
        _t_cap = np.clip(_fl_cap / 0.5, 0.0, 1.0)
        _fl_gate = _t_cap * _t_cap * (3.0 - 2.0 * _t_cap)
        _kappa_for_fs = _kappa_for_fs * _fl_gate
        capillary_jump_max = float(np.abs(flow_cfg.sigma * _kappa_for_fs).max())
    if _os_st.environ.get("LPBF_RELEASE_KEYHOLE_DAMPING", "0").strip() == "1" and p_rec_for_gfm is None:
        try:
            from . import gfm_warp as _gw_damp
            _rec_kw_d = {
                "T_boil": flow_cfg.T_boil_K,
                "L_vap": getattr(flow_cfg, "L_vap_J_per_kg", 1.05e7),
                "M": getattr(flow_cfg, "M_mol_kg_per_mol", 0.047867),
            } if hasattr(flow_cfg, "T_boil_K") else {}
            _gw_damp._CSF_KEYHOLE_P_REC = np.asarray(
                recoil_pressure(T3.ravel(), factor=flow_cfg.recoil_factor, **_rec_kw_d) * (fl3.ravel() > 0.5),
                dtype=np.float64,
            )
        except Exception:
            pass
    _mu_liq_field = None
    if (_os_st.environ.get("LPBF_MU_OF_T", "0").strip() == "1"
            and getattr(material, "mu_T_nodes", None) is not None):
        _mu_liq_field = material.viscosity(T3, fallback_mu=flow_cfg.mu_liquid)

    u_new, p_new, fs_info = free_surface_step(
        mesh=mesh,
        phi=phi3.ravel(),
        kappa=_kappa_for_fs.ravel(),
        velocity=velocity,
        dt=dt,
        geom=geom,
        rho_l=flow_cfg.rho_liquid,
        rho_g=flow_cfg.rho_gas,
        mu=flow_cfg.mu_liquid,
        sigma=flow_cfg.sigma,
        extra_force=extra_force_flat,
        do_viscous=True,
        mu_gas=flow_cfg.mu_gas,
        mu_liquid_field=_mu_liq_field,
        projection_rtol=flow_cfg.projection_rtol,
        capillary=flow_cfg.capillary_mode,
        drag_face=beta_f,
        free_top=flow_cfg.free_top,
        projection=flow_cfg.projection,
        gravity_z=flow_cfg.gravity_z,
        symmetry=flow_cfg.symmetry,
        p_recoil=p_rec_for_gfm,
        capillary_theta=flow_cfg.capillary_theta,
        p_init=pressure,
        warp_graph_block=flow_cfg.warp_graph_block,
        warp_refinement=flow_cfg.warp_refinement,
        warp_precision=flow_cfg.warp_precision,
        forces_backend=flow_cfg.forces_backend,
        viscous_backend=flow_cfg.viscous_backend,
        viscous_rtol=flow_cfg.viscous_rtol,
        preconditioner=flow_cfg.preconditioner,
        mg_precision=flow_cfg.mg_precision,
    )
    t_momentum_done = time.perf_counter()

    import os as _os_cap
    _pure_gas_u_cap = float(_os_cap.environ.get("LPBF_PURE_GAS_U_CAP", "0").strip() or "0")
    if _pure_gas_u_cap > 0.0:
        _ux, _uy, _uz = u_new
        _ucx = 0.5 * (_ux[:-1, :, :] + _ux[1:, :, :])
        _ucy = 0.5 * (_uy[:, :-1, :] + _uy[:, 1:, :])
        _ucz = 0.5 * (_uz[:, :, :-1] + _uz[:, :, 1:])
        _umag = np.sqrt(_ucx * _ucx + _ucy * _ucy + _ucz * _ucz)
        _pure_gas = phi3 < 0.01
        _scale_c = np.where(_pure_gas & (_umag > _pure_gas_u_cap),
                            _pure_gas_u_cap / np.maximum(_umag, 1.0e-12), 1.0)
        # Apply soft cap only on MAC faces strictly inside pure gas (both sides phi < 0.01)
        _gx = _pure_gas[:-1, :, :] & _pure_gas[1:, :, :]
        _ux[1:-1, :, :] = np.where(_gx, _ux[1:-1, :, :] * np.minimum(_scale_c[:-1, :, :], _scale_c[1:, :, :]), _ux[1:-1, :, :])
        _ux[0, :, :] = np.where(_pure_gas[0, :, :], _ux[0, :, :] * _scale_c[0, :, :], _ux[0, :, :])
        _ux[-1, :, :] = np.where(_pure_gas[-1, :, :], _ux[-1, :, :] * _scale_c[-1, :, :], _ux[-1, :, :])
        _gy = _pure_gas[:, :-1, :] & _pure_gas[:, 1:, :]
        _uy[:, 1:-1, :] = np.where(_gy, _uy[:, 1:-1, :] * np.minimum(_scale_c[:, :-1, :], _scale_c[:, 1:, :]), _uy[:, 1:-1, :])
        _uy[:, 0, :] = np.where(_pure_gas[:, 0, :], _uy[:, 0, :] * _scale_c[:, 0, :], _uy[:, 0, :])
        _uy[:, -1, :] = np.where(_pure_gas[:, -1, :], _uy[:, -1, :] * _scale_c[:, -1, :], _uy[:, -1, :])
        _gz = _pure_gas[:, :, :-1] & _pure_gas[:, :, 1:]
        _uz[:, :, 1:-1] = np.where(_gz, _uz[:, :, 1:-1] * np.minimum(_scale_c[:, :, :-1], _scale_c[:, :, 1:]), _uz[:, :, 1:-1])
        _uz[:, :, 0] = np.where(_pure_gas[:, :, 0], _uz[:, :, 0] * _scale_c[:, :, 0], _uz[:, :, 0])
        _uz[:, :, -1] = np.where(_pure_gas[:, :, -1], _uz[:, :, -1] * _scale_c[:, :, -1], _uz[:, :, -1])

    # 6. Sub-cycled vectorised PLIC VOF advection + volume-conserving bounds + solid pinning
    co_info = interface_courant(u_new[0], u_new[1], u_new[2], dt, dx, dy, dz)
    n_vof_sub = max(1, int(np.ceil(co_info["max"] / max(flow_cfg.max_vof_cfl, 1e-3))))
    dt_vof = dt / n_vof_sub

    import os as _os_tf
    global _WY_SWEEP_COUNTER
    use_two_fluid_enthalpy = (_os_tf.environ.get("LPBF_TWO_FLUID_ENTHALPY", "0").strip() == "1")
    use_wy = (_os_tf.environ.get("LPBF_VOF_WEYMOUTH_YUE", "0").strip() == "1")
    vof_substep_records = []
    vol_before = float(phi3.sum()) * cell_vol
    phi_adv = phi3.copy()
    for _ in range(n_vof_sub):
        if use_wy:
            _axis_order = _WY_AXIS_ORDERS[_WY_SWEEP_COUNTER % 3]
            _WY_SWEEP_COUNTER += 1
        else:
            _axis_order = (0, 1, 2)
        if str(flow_cfg.vof_backend).lower() == "warp" and VOF_WARP_AVAILABLE:
            phi_adv, _vof_fluxes = plic_flux_step_warp(
                phi_adv, u_new, dt_vof, (dx, dy, dz),
                reuse_normals=(not use_wy),
                warp_precision=flow_cfg.warp_precision,
                return_fluxes=use_two_fluid_enthalpy,
                axis_order=_axis_order,
                weymouth_yue=use_wy,
            )
        else:
            phi_adv, _vof_fluxes = plic_flux_step(
                phi_adv, u_new, dt_vof, (dx, dy, dz),
                reuse_normals=(not use_wy),
                use_warp=flow_cfg.use_warp, warp_precision=flow_cfg.warp_precision,
                axis_order=_axis_order,
                weymouth_yue=use_wy,
            )
        if use_wy:
            phi_adv = np.clip(phi_adv, 0.0, 1.0)
            _phi_raw_sub = phi_adv.copy() if use_two_fluid_enthalpy else None
        else:
            _phi_raw_sub = phi_adv.copy() if use_two_fluid_enthalpy else None
            phi_adv, _ = enforce_bounds(phi_adv)
        if use_two_fluid_enthalpy:
            vof_substep_records.append((_phi_raw_sub, _vof_fluxes))

    vol_after_adv = float(phi_adv.sum()) * cell_vol
    n_metal = flow_cfg.n_metal_layers
    if n_metal is not None and n_metal > 0:
        if flow_cfg.freeze_solid_surface:
            phi_adv = freeze_solid_columns(phi_adv, phi3, fl3, n_metal)
        if flow_cfg.pin_solid_substrate:
            phi_adv = pin_solid(phi_adv, fl3, n_metal)
    # [top-spatter-outflow] Open-top spatter exit BC (prevents k=nz-1 trapped-droplet jet)
    _n_top_exit = int(_os_tf.environ.get("LPBF_TOP_SPATTER_OUTFLOW", "0").strip())
    if _n_top_exit > 0 and n_metal is not None and (nz - _n_top_exit) > n_metal + 2:
        phi_adv[:, :, -_n_top_exit:] = 0.0
    vol_after_pin = float(phi_adv.sum()) * cell_vol
    t_vof_done = time.perf_counter()

    # 7. Thermal conduction (Fo-guarded substepping) + laser source + evaporative cooling + enthalpy advection
    if use_two_fluid_enthalpy:
        cp_gas = float(_os_tf.environ.get("LPBF_CP_GAS", "520.0"))
        k_gas = float(_os_tf.environ.get("LPBF_K_GAS", "0.02"))
        Cg = float(flow_cfg.rho_gas) * cp_gas
        q_laser = power_cell.ravel() / cell_vol

        cp_min = float(np.min(material.cp_nodes))
        _k_max_m = float(np.max(material.k_nodes))
        _kc_s = _os_tf.environ.get("LPBF_K_LIQUID_CLAMP", "").strip()
        if _kc_s:
            _k_max_m = min(_k_max_m, float(_kc_s))
        alpha_metal = _k_max_m / max(material.rho_s * cp_min, 1.0)
        alpha_gas = k_gas / max(Cg, 1.0)
        alpha_max = max(alpha_metal, alpha_gas)
        fo_sum = alpha_max * dt * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz))
        safe_max_fo = min(max(flow_cfg.max_cond_fo, 1e-3), 0.24)
        n_cond_sub = max(1, int(np.ceil(fo_sum / safe_max_fo)))

        use_thermal_warp = (str(flow_cfg.thermal_backend).lower() == "warp" and THERMAL_WARP_AVAILABLE)
        open_top_tf = (_os_tf.environ.get("LPBF_OPEN_TOP_P", "0").strip() == "1")
        T_new, fl_new, evap_power_W = two_fluid_thermal_step_fused(
            T3, phi3, fl3, q_laser, vof_substep_records, u_new,
            dx, dy, dz, dt, dt_vof, n_cond_sub,
            material, Cg, k_gas,
            enable_evaporation=flow_cfg.enable_evaporation,
            evap_factor=flow_cfg.evap_factor,
            bottom_temperature_K=flow_cfg.bottom_temperature_K,
            T_ambient=getattr(flow_cfg, "T_ambient_K", 300.0), open_top=open_top_tf,
            use_warp=use_thermal_warp,
            evap_T_boil_K=flow_cfg.T_boil_K,
            evap_L_vap=getattr(flow_cfg, "L_vap_J_per_kg", 1.05e7),
            evap_M_mol=getattr(flow_cfg, "M_mol_kg_per_mol", 0.047867),
        )
    else:
        k_cell = material.conductivity(T3) * np.clip(phi3, 0.02, 1.0)
        q_laser = power_cell.ravel() / cell_vol      # W/m^3

        # Enforce 3D explicit conduction stability: alpha_max * dt * sum(1/h_i^2) <= max_cond_fo
        cp_min = float(np.min(material.cp_nodes))
        _k_max_m = float(np.max(material.k_nodes))
        _kc_s = _os_tf.environ.get("LPBF_K_LIQUID_CLAMP", "").strip()
        if _kc_s:
            _k_max_m = min(_k_max_m, float(_kc_s))
        alpha_max = _k_max_m / max(material.rho_s * cp_min, 1.0)
        fo_sum = alpha_max * dt * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz))
        safe_max_fo = min(max(flow_cfg.max_cond_fo, 1e-3), 0.24)
        n_cond_sub = max(1, int(np.ceil(fo_sum / safe_max_fo)))
        dt_cond = dt / n_cond_sub

        use_thermal_warp = (str(flow_cfg.thermal_backend).lower() == "warp" and THERMAL_WARP_AVAILABLE)
        if use_thermal_warp:
            H_star = thermal_conduction_warp(
                T3, H3, k_cell, q_laser, dx, dy, dz, dt, n_cond_sub,
                material._H_grid, material._T_grid,
                bottom_temperature_K=flow_cfg.bottom_temperature_K,
            )
        else:
            k_flat = k_cell.ravel()
            k_face = 2.0 * k_flat[mesh.left] * k_flat[mesh.right] / np.maximum(
                k_flat[mesh.left] + k_flat[mesh.right], 1e-30
            )
            L_mat = laplacian(mesh, mobility=k_face)
            H_star = H3.ravel().copy()
            T_sub = T3.ravel().copy()
            cond_faces = None
            if flow_cfg.use_warp:
                from .mg import face_conductance
                from .warp_kernels import mg_apply7_warp_or_cpu
                cond_faces = face_conductance(mesh, k_face, geom)
            for _ in range(n_cond_sub):
                if cond_faces is not None:
                    lt, _ = mg_apply7_warp_or_cpu(
                        T_sub.reshape(shape), cond_faces, nx, ny, nz,
                        precision=flow_cfg.warp_precision,
                    )
                    q_cond = -np.asarray(lt, dtype=float).ravel() / cell_vol
                else:
                    q_cond = -(L_mat @ T_sub) / cell_vol  # W/m^3 into each cell (strictly conservative)
                if flow_cfg.bottom_temperature_K is not None:
                    # Dirichlet wall at z_min: half-cell conductance 2k/dz divided by dz.
                    T_sub3 = T_sub.reshape(shape)
                    q_bottom = np.zeros(shape, dtype=float)
                    q_bottom[:, :, 0] = (2.0 * k_cell[:, :, 0]
                                         * (float(flow_cfg.bottom_temperature_K) - T_sub3[:, :, 0])
                                         / (dz * dz))
                    q_cond = q_cond + q_bottom.ravel()
                H_star = H_star + dt_cond * (q_cond + q_laser)
                if n_cond_sub > 1:
                    T_sub = material.temperature_from_enthalpy(H_star)

        # Evaporative heat loss: Hertz-Knudsen-Langmuir vaporization latent heat sink
        evap_power_W = 0.0
        if flow_cfg.enable_evaporation and flow_cfg.evap_factor > 0.0:
            T_star = material.temperature_from_enthalpy(H_star).reshape(shape)
            T_eval = np.maximum(0.5 * (T3 + T_star), 300.0)
            q_evap_area = evaporative_heat_flux(
                T_eval, beta=flow_cfg.evap_factor,
                T_boil=flow_cfg.T_boil_K,
                L_vap=getattr(flow_cfg, "L_vap_J_per_kg", 1.05e7),
                M=getattr(flow_cfg, "M_mol_kg_per_mol", 0.047867),
            )

            gP = cell_gradient_warp(mesh, phi3.ravel()) if use_forces_warp else cell_gradient(mesh, phi3.ravel())
            mag = np.sqrt((gP * gP).sum(axis=1))
            mag3 = mag.reshape(shape) * phi3
            col = mag3.sum(axis=2) * dz
            good = col > 1e-12
            scale = np.ones_like(col)
            scale[good] = 1.0 / col[good]
            mag3 = mag3 * scale[:, :, None]

            t_fl = np.clip((fl3 - 0.50) / 0.10, 0.0, 1.0)
            mag3 = mag3 * (t_fl * t_fl * (3.0 - 2.0 * t_fl))
            q_evap_vol = (q_evap_area * mag3).ravel()

            H_floor = float(material.enthalpy_from_temperature(material.T_liq))
            avail_excess = np.maximum(0.0, H_star - H_floor)
            dH_evap = np.minimum(q_evap_vol * dt, avail_excess)
            H_flat = H_star - dH_evap
            evap_power_W = float(dH_evap.sum() * cell_vol / dt)
        else:
            H_flat = H_star

        # Advect enthalpy conservatively across MAC faces with CFL substepping
        h_min = min(dx, dy, dz)
        if use_thermal_warp:
            u_max = float(max(np.abs(u_new[0]).max(), np.abs(u_new[1]).max(), np.abs(u_new[2]).max()))
            n_th_sub = max(1, int(np.ceil((u_max * dt / h_min) / 0.8)))
            H_flat = advect_upwind_warp(H_flat, u_new, shape, dx, dy, dz, dt, n_th_sub)
        else:
            u_flat = pack_faces(mesh, u_new, geom)
            u_max = float(np.abs(u_flat).max()) if u_flat.size else 0.0
            n_th_sub = max(1, int(np.ceil((u_max * dt / h_min) / 0.8)))
            for _ in range(n_th_sub):
                H_flat, _ = advect_upwind(mesh, H_flat, u_flat, dt / n_th_sub)

        T_new = material.temperature_from_enthalpy(H_flat).reshape(shape)
        fl_new = material.liquid_fraction(T_new)
    if _n_top_exit > 0 and n_metal is not None and (nz - _n_top_exit) > n_metal + 2:
        T_new[:, :, -_n_top_exit:] = float(getattr(flow_cfg, "T_ambient_K", 300.0))
        fl_new[:, :, -_n_top_exit:] = 0.0
    t_thermal_done = time.perf_counter()

    # Phase-conditioned velocity extraction
    ux_c = 0.5 * (u_new[0][:-1, :, :] + u_new[0][1:, :, :])
    uy_c = 0.5 * (u_new[1][:, :-1, :] + u_new[1][:, 1:, :])
    uz_c = 0.5 * (u_new[2][:, :, :-1] + u_new[2][:, :, 1:])
    u_cell_mag = np.sqrt(ux_c * ux_c + uy_c * uy_c + uz_c * uz_c)
    liquid_mask = (fl_new > 0.5) & (phi_adv > 0.5)
    gas_mask = phi_adv < 0.1
    u_pool_max = float(u_cell_mag[liquid_mask].max()) if np.any(liquid_mask) else 0.0
    u_pool_mean = float(u_cell_mag[liquid_mask].mean()) if np.any(liquid_mask) else 0.0
    u_gas_max = float(u_cell_mag[gas_mask].max()) if np.any(gas_mask) else 0.0
    u_max = float(max(np.abs(u_new[0]).max(), np.abs(u_new[1]).max(), np.abs(u_new[2]).max()))

    diagnostics = {
        "laser": laser_info,
        "evaporative_cooling_W": evap_power_W,
        "marangoni_force_max_N_m3": marangoni_max,
        "recoil_force_max_N_m3": recoil_max,
        "recoil_pressure_max_Pa": (float(np.max(p_rec_for_gfm)) if p_rec_for_gfm is not None else float(_p_rec_lit_max)),
        "recoil_in_gfm": bool(flow_cfg.recoil_in_gfm),
        "capillary_theta": float(flow_cfg.capillary_theta),
        "timings_s": {
            "laser": t_laser_done - t_step_start,
            "forces": t_forces_done - t_laser_done,
            "momentum": t_momentum_done - t_forces_done,
            "viscous": float(fs_info.get("t_viscous_s", 0.0)),
            "projection": float(fs_info.get("t_projection_s", 0.0)),
            "face_jump": float(fs_info.get("t_face_jump_s", 0.0)),
            "projection_assembly": float(fs_info.get("t_assembly_s", 0.0)),
            "projection_h2d": float(fs_info.get("t_h2d_s", 0.0)),
            "projection_cg": float(fs_info.get("t_cg_s", 0.0)),
            "projection_d2h": float(fs_info.get("t_d2h_s", 0.0)),
            "projection_copy": float(fs_info.get("t_copy_s", 0.0)),
            "pcg_iterations": int(fs_info.get("cg_iterations",
                                              fs_info.get("pcg_iterations", 0))),
            "vof": t_vof_done - t_momentum_done,
            "thermal": t_thermal_done - t_vof_done,
            "total": time.perf_counter() - t_step_start,
        },
        "capillary_force_max_N_m3_csf_equiv": capillary_force_max,
        "capillary_jump_max_Pa": capillary_jump_max,
        "gravity_force_max_N_m3": gravity_force_max,
        "u_max_m_s": u_max,
        "u_pool_max_m_s": u_pool_max,
        "u_pool_mean_m_s": u_pool_mean,
        "u_gas_max_m_s": u_gas_max,
        "div_linf": float(fs_info.get("div_linf", 0.0)),
        "vof_courant_max": float(co_info["max"]),
        "vof_substeps": int(n_vof_sub),
        "vof_volume_Before_m3": vol_before,
        "vof_volume_AfterAdv_m3": vol_after_adv,
        "vof_adv_relative_drift": abs(vol_after_adv - vol_before) / max(vol_before, 1e-30),
        "vof_net_relative_drift": abs(vol_after_pin - vol_before) / max(vol_before, 1e-30),
        "cond_substeps": int(n_cond_sub),
        "T_max_K": float(T_new.max()),
        "T_min_K": float(T_new.min()),
        "liquid_cells": int((fl_new > 0.5).sum()),
        "melted_all_cells": int((T_new >= material.T_liq).sum()),
        "melted_metal_cells": int(((T_new >= material.T_liq) & (phi_adv > 0.5)).sum()),
    }
    return phi_adv, T_new, fl_new, u_new, p_new, diagnostics
