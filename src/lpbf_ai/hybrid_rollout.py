"""3-Stage Hybrid Neural-Physics Single-Track Rollout Engine (OS-GeoTransolver & OptiKin-Transolver).

Executes macro-step (e.g. dT = 0.5-4 us) closed-loop prediction on the full 3D domain:
  - Stage 1 (Exact Physics Optics):
      Calls the certified GPU Warp PLIC 16-bounce ray tracer (`void_plic_planes` +
      `trace_keyhole_rays_device`) on the current predicted VOF interface `phi`,
      falling back cleanly to CPU `trace_keyhole_rays` if CUDA Warp is unavailable.
  - Stage 2 (Neural-Physics Active Window + Optional Pillar-2 PC-OS Midpoint Integrator):
      Extracts the beam-centered local window (strictly zero global x), builds 16
      dimensionless features + 6 process scalars, runs `OSGeoTransolver3D` or
      `OptiKinTransolver3D` (with dilated mobile halo, narrow-band volume conservation,
      and optional Predictor-Corrector Midpoint exact optics/evap re-evaluation),
      inverts `H_norm -> (T, fl)` exactly via `EnthalpyConverterTorch`, and scatters
      updated `(phi, T, u)` back into the global 3D grid.
  - Stage 3 (GPU PyTorch Far-Field 3D Thermal Conduction):
      Sub-cycled explicit 3D thermal conduction strictly outside the active window
      running directly on CUDA (< 1 ms/step) so solidified bead & far substrate cool physically.
  - Pillar 4 (Zero-GT Online Physics Self-Audit Residuals):
      Computes energy-balance residual `eps_E`, optical absorptivity jump `delta_eta`,
      and sub-surface keyhole throat width `throat_min_cells` to flag/escalate collapse events.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from lpbf_ops.coupled_step import CoupledLPBFConfig, TC4MaterialCard
from lpbf_ops.faces import build_uniform
from lpbf_ops.gpu_resident import GPUResidentState, can_use_gpu_resident
from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays
from lpbf_ops.recoil import evaporative_heat_flux, recoil_pressure
from lpbf_ops.warp_kernels import WARP_AVAILABLE, trace_keyhole_rays_device

from .features import (
    EnthalpyConverterTorch,
    WindowSpec,
    build_condition_vector_np,
    build_window_features_np,
    extract_moving_window_np,
    material_enthalpy_unclamped,
    phi_to_narrow_sdf,
    scatter_moving_window_np,
    window_bounds,
)
from .optikin import StrangOptiKinTransolver3D, compute_dilated_cold_mask_np
from .dual_manifold import DualManifoldTransolver3D
from .strang_physics import ExactThermalStrangStep, interface_area_density_torch


def _cell_vel_to_mac_faces(u_cell: np.ndarray, half_y: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert cell-centered velocity `(3, nx, ny, nz)` -> MAC staggered faces `(ux_f, uy_f, uz_f)`."""
    _, nx, ny, nz = u_cell.shape
    ux = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    uy = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    uz = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    if nx > 1:
        ux[1:-1, :, :] = 0.5 * (u_cell[0, :-1, :, :] + u_cell[0, 1:, :, :])
    if ny > 1:
        uy[:, 1:-1, :] = 0.5 * (u_cell[1, :, :-1, :] + u_cell[1, :, 1:, :])
    if nz > 1:
        uz[:, :, 1:-1] = 0.5 * (u_cell[2, :, :, :-1] + u_cell[2, :, :, 1:])
    if half_y:
        uy[:, 0, :] = 0.0
    return ux, uy, uz


def _mac_faces_to_cell_vel(u_faces: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Average MAC staggered faces `(ux_f, uy_f, uz_f)` -> cell-centered `(3, nx, ny, nz)` float32."""
    ux_c = 0.5 * (u_faces[0][:-1, :, :] + u_faces[0][1:, :, :])
    uy_c = 0.5 * (u_faces[1][:, :-1, :] + u_faces[1][:, 1:, :])
    uz_c = 0.5 * (u_faces[2][:, :, :-1] + u_faces[2][:, :, 1:])
    return np.stack([ux_c, uy_c, uz_c], axis=0).astype(np.float32)


class WarpCFDEscalator:
    """Breakthrough 3 (PR-AHS): Live GPU Warp Single-Phase Void CFD Escalation Engine.

    Reuses a persistent `GPUResidentState` on CUDA so whenever AI physical self-audit
    residuals trigger an escalation, `(phi, T, u, unmelted_powder)` are handed directly
    into certified PLIC-GFM-VOF CFD for `dt_macro_s` (adaptive micro-steps) and seamlessly
    returned to the neural operator with zero buffer reallocation.
    """

    def __init__(
        self,
        shape: tuple[int, int, int],
        dx: float,
        n_metal: int,
        material: TC4MaterialCard,
        laser_params: RayTraceLaserParameters,
        half_y: bool = True,
        T_boil: float = 3315.0,
        L_vap: float = 9.7e6,
        M_mol: float = 0.042638,
        evap_factor: float = 0.82,
        T_amb: float = 300.0,
        cfl_target: float = 0.30,
        dt_min: float = 1.0e-8,
        dt_max: float = 6.0e-8,
        flow_cfg: CoupledLPBFConfig | None = None,
    ):
        self.shape = tuple(int(v) for v in shape)
        self.dx = float(dx)
        self.n_metal = int(n_metal)
        self.material = material
        self.laser_params = laser_params
        self.half_y = bool(half_y)
        self.cfl_target = float(cfl_target)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.mesh = build_uniform(*self.shape, self.dx, self.dx, self.dx)

        if flow_cfg is not None:
            self.flow_cfg = flow_cfg
        else:
            self.flow_cfg = CoupledLPBFConfig(
                rho_liquid=float(material.rho_s),
                rho_gas=1.6,
                mu_liquid=0.005,
                mu_gas=1.8e-5,
                sigma=1.5,
                dgamma_dT=-0.00026,
                mushy_C=1.0e6,
                mushy_eps=1.0e-4,
                recoil_factor=0.54,
                T_boil_K=float(T_boil),
                L_vap_J_per_kg=float(L_vap),
                M_mol_kg_per_mol=float(M_mol),
                evap_factor=float(evap_factor),
                T_ambient_K=float(T_amb),
                bottom_temperature_K=float(T_amb),
                enable_recoil=True,
                enable_marangoni=True,
                enable_evaporation=True,
                recoil_in_gfm=True,
                capillary_theta=0.25,
                laser_mode="raytrace",
                projection="warp",
                preconditioner="mg",
                use_warp=True,
                warp_precision="fp64",
                mg_precision="fp64",
                projection_rtol=1.0e-11,
                viscous_rtol=1.0e-7,
                warp_graph_block=4,
                vof_backend="warp",
                forces_backend="warp",
                viscous_backend="warp",
                thermal_backend="warp",
                n_metal_layers=int(n_metal),
                freeze_solid_surface=False,
                pin_solid_substrate=True,
                symmetry=(1, -1) if half_y else None,
            )
        self._state: GPUResidentState | None = None

    def _sync_state(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        u_cell: np.ndarray,
        unmelted_powder: np.ndarray,
    ) -> GPUResidentState:
        import warp as wp
        nx, ny, nz = self.shape
        u_faces = _cell_vel_to_mac_faces(u_cell, half_y=self.half_y)
        if self._state is None:
            p0 = np.zeros(self.shape, dtype=np.float64)
            self._state = GPUResidentState.from_numpy(
                phi=phi.astype(np.float64),
                temperature=T.astype(np.float64),
                velocity=u_faces,
                pressure=p0,
                mesh=self.mesh,
                material=self.material,
                flow_cfg=self.flow_cfg,
            )
        else:
            st = self._state
            nc = st.nc
            phi_f64 = np.ascontiguousarray(phi, dtype=np.float64).ravel()
            T_f64 = np.ascontiguousarray(T, dtype=np.float64).ravel()
            fl_f64 = np.ascontiguousarray(self.material.liquid_fraction(T_f64), dtype=np.float64).ravel()
            wp.copy(st.phi, wp.from_numpy(phi_f64, device="cpu"), count=nc)
            wp.copy(st.phi_prev, st.phi, count=nc)
            wp.copy(st.T, wp.from_numpy(T_f64, device="cpu"), count=nc)
            wp.copy(st.fl, wp.from_numpy(fl_f64, device="cpu"), count=nc)
            wp.copy(st.ux, wp.from_numpy(np.ascontiguousarray(u_faces[0], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(st.uy, wp.from_numpy(np.ascontiguousarray(u_faces[1], dtype=np.float64).ravel(), device="cpu"))
            wp.copy(st.uz, wp.from_numpy(np.ascontiguousarray(u_faces[2], dtype=np.float64).ravel(), device="cpu"))
            st.proj.x.zero_()
            if hasattr(st, "_volume"):
                delattr(st, "_volume")

        # Synchronize exact monotonic unmelted-powder mask
        pw_i32 = np.ascontiguousarray(unmelted_powder.astype(np.int32)).ravel()
        if self._state._unmelted_powder is None:
            self._state._unmelted_powder = wp.from_numpy(pw_i32.copy(), device="cuda")
        else:
            wp.copy(self._state._unmelted_powder, wp.from_numpy(pw_i32, device="cpu"), count=self._state.nc)
        return self._state

    def advance_macro_step(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        u_cell: np.ndarray,
        unmelted_powder: np.ndarray,
        beam_x_m: float,
        beam_y_m: float,
        power_w: float,
        speed_m_s: float,
        dt_macro_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance `(phi, T, u)` across `dt_macro_s` using exact adaptive GPU Warp CFD."""
        t0 = time.perf_counter()
        st = self._sync_state(phi, T, u_cell, unmelted_powder)
        step_laser = (
            replace(self.laser_params, power_w=float(power_w), y_symmetry=bool(self.half_y))
            if float(power_w) > 1e-6 else None
        )
        t_el = 0.0
        dt_cur = min(self.dt_max, max(self.dt_min, 0.25 * float(dt_macro_s)))
        n_sub = 0
        last_diag: dict = {}
        while t_el < float(dt_macro_s) - 1e-14 and n_sub < 500:
            dt_step = min(dt_cur, float(dt_macro_s) - t_el)
            bx = float(beam_x_m) + float(speed_m_s) * t_el
            last_diag = st.step(dt=dt_step, laser_params=step_laser, beam_xy=(bx, float(beam_y_m)), need_full_diag=False)
            t_el += dt_step
            n_sub += 1
            rate = float(last_diag.get("momentum_rate_s", last_diag.get("u_max_m_s", 0.0) / self.dx))
            dt_cand = self.cfl_target / max(rate, 1e-12)
            dt_cur = min(self.dt_max, max(self.dt_min, min(dt_cand, 1.25 * dt_step)))

        phi_n, T_n, _, u_f_n, _ = st.snapshot_to_numpy()
        q_n = st.q_laser_vol.numpy().reshape(self.shape).astype(np.float32)
        u_c_n = _mac_faces_to_cell_vel(u_f_n)
        unmelted_n = st._unmelted_powder.numpy().reshape(self.shape) > 0
        wall_ms = (time.perf_counter() - t0) * 1e3
        linfo = last_diag.get("laser", {})
        return (
            phi_n.astype(np.float32),
            T_n.astype(np.float32),
            u_c_n,
            unmelted_n,
            q_n,
            {
                "n_cfd_substeps": n_sub,
                "eta_eff": float(linfo.get("effective_absorptivity", 0.0)),
                "max_bounces": int(linfo.get("max_bounces_observed", 0)),
                "div_linf": float(last_diag.get("div_linf", 0.0)),
                "cfd_wall_ms": wall_ms,
            },
        )


def compute_melt_and_keyhole_metrics(
    phi: np.ndarray,
    T: np.ndarray,
    dx_um: float,
    n_metal: int,
    T_liq: float,
    half_y: bool = True,
) -> dict[str, float]:
    """Compute standard Bayat-aligned keyhole depth, melt depth, melt width, and metal volume."""
    z_sub_um = float(n_metal) * float(dx_um)

    melt = (phi > 0.5) & (T >= float(T_liq))
    if melt.any():
        _, ys, zs = np.nonzero(melt)
        melt_depth_um = max(0.0, z_sub_um - float(zs.min()) * float(dx_um))
        if half_y:
            melt_width_um = 2.0 * (float(ys.max()) + 1.0) * float(dx_um)
        else:
            melt_width_um = (float(ys.max() - ys.min()) + 1.0) * float(dx_um)
    else:
        melt_depth_um = 0.0
        melt_width_um = 0.0

    sub_void = phi[:, :, :n_metal] < 0.5
    if sub_void.any():
        _, _, z_v = np.nonzero(sub_void)
        kh_depth_um = max(0.0, z_sub_um - float(z_v.min()) * float(dx_um))
    else:
        kh_depth_um = 0.0

    return {
        "D_kh_um": float(kh_depth_um),
        "Melt_D_um": float(melt_depth_um),
        "Melt_W_um": float(melt_width_um),
        "T_max_K": float(T.max()) if T.size else 300.0,
        "metal_vol_cells": float(phi.sum()),
    }


def estimate_keyhole_throat_cells(phi: np.ndarray, n_metal: int, half_y: bool = True) -> float:
    """Estimate minimum horizontal x-span [cells] of sub-surface keyhole cavity (excluding bottom tip).

    Returns 0.0 if no sub-surface cavity exists yet, or min throat width in cells (> 0).
    A throat width <= 2.0 cells while depth >= 6 cells warns of imminent keyhole pinch-off.
    """
    sub_void = phi[:, :, :n_metal] < 0.5
    if not sub_void.any():
        return 0.0
    # Inspect centerline plane j=0 (or middle y for full-y)
    j0 = 0 if half_y else phi.shape[1] // 2
    void_xz = sub_void[:, j0, :]
    z_idx = np.flatnonzero(void_xz.any(axis=0))
    if z_idx.size < 4:
        return float(void_xz.sum(axis=0).max()) if z_idx.size else 0.0
    # Exclude very bottom 1-cell tip and top 1-cell opening to measure interior neck width
    interior_z = z_idx[1:-1]
    widths = [float(void_xz[:, k].sum()) for k in interior_z]
    return float(min(widths)) if widths else 0.0


def farfield_thermal_conduction_torch(
    phi: np.ndarray,
    T: np.ndarray,
    material: TC4MaterialCard,
    dx: float,
    dt_macro_s: float,
    active_mask: np.ndarray,
    device: torch.device,
    T_amb: float = 300.0,
    bottom_T: float | None = None,
) -> np.ndarray:
    """Stage 3: GPU-accelerated explicit sub-cycled 3D thermal conduction outside active window (< 1 ms)."""
    outside_metal_np = (~active_mask) & (phi > 0.5)
    if not outside_metal_np.any():
        return T

    rho = float(material.rho_s)
    k_max = float(np.max(material.k_nodes))
    cp_min = float(np.min(material.cp_nodes))
    alpha_max = k_max / max(rho * cp_min, 1.0)
    dt_stable = 0.14 * (dx * dx) / max(alpha_max, 1e-12)
    n_sub = min(64, max(1, int(math.ceil(dt_macro_s / dt_stable))))
    dt_sub = float(dt_macro_s) / float(n_sub)
    inv_dx2 = 1.0 / (dx * dx)

    # Characteristic thermal diffusivity field (piecewise-linear material card)
    k_arr = material.conductivity(T.astype(np.float64)).astype(np.float32)
    cp_arr = np.interp(T.astype(np.float64), material.T_nodes, material.cp_nodes).astype(np.float32)
    alpha_np = np.where(phi > 0.5, k_arr / np.maximum(rho * cp_arr, 1.0), 0.0).astype(np.float32)

    with torch.no_grad():
        T_t = torch.from_numpy(T.astype(np.float32)).to(device)[None, None]
        metal_t = torch.from_numpy((phi > 0.5).astype(np.float32)).to(device)[None, None]
        out_t = torch.from_numpy(outside_metal_np).to(device)[None, None]
        alpha_dt = torch.from_numpy(alpha_np * (dt_sub * inv_dx2)).to(device)[None, None]

        for _ in range(n_sub):
            Tp = F.pad(T_t, (1, 1, 1, 1, 1, 1), mode="replicate")
            mp = F.pad(metal_t, (1, 1, 1, 1, 1, 1), mode="constant", value=0.0)
            lap = (
                mp[:, :, :-2, 1:-1, 1:-1] * (Tp[:, :, :-2, 1:-1, 1:-1] - T_t)
                + mp[:, :, 2:, 1:-1, 1:-1] * (Tp[:, :, 2:, 1:-1, 1:-1] - T_t)
                + mp[:, :, 1:-1, :-2, 1:-1] * (Tp[:, :, 1:-1, :-2, 1:-1] - T_t)
                + mp[:, :, 1:-1, 2:, 1:-1] * (Tp[:, :, 1:-1, 2:, 1:-1] - T_t)
                + mp[:, :, 1:-1, 1:-1, :-2] * (Tp[:, :, 1:-1, 1:-1, :-2] - T_t)
                + mp[:, :, 1:-1, 1:-1, 2:] * (Tp[:, :, 1:-1, 1:-1, 2:] - T_t)
            ) * metal_t
            T_new = torch.clamp(T_t + alpha_dt * lap, min=float(T_amb), max=8000.0)
            T_t = torch.where(out_t, T_new, T_t)
            if bottom_T is not None:
                T_t[:, :, :, :, 0] = torch.where(out_t[:, :, :, :, 0], float(bottom_T), T_t[:, :, :, :, 0])

        return T_t[0, 0].cpu().numpy().astype(np.float32)


# Backward-compatible alias
def farfield_thermal_conduction_np(
    phi: np.ndarray,
    T: np.ndarray,
    material: TC4MaterialCard,
    dx: float,
    dt_macro_s: float,
    active_mask: np.ndarray,
    half_y: bool = True,
    T_amb: float = 300.0,
    bottom_T: float | None = None,
) -> np.ndarray:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return farfield_thermal_conduction_torch(
        phi, T, material, dx, dt_macro_s, active_mask, dev, T_amb=T_amb, bottom_T=bottom_T
    )


class HybridSingleTrackSolver:
    """Closed-loop 3-Stage Hybrid Single-Track Rollout Engine supporting:
      - OS-GeoTransolver (v0.1) & OptiKin-Transolver (v1.0)
      - Optional Pillar-2 PC-OS Predictor-Corrector Midpoint Optics Integration
      - GPU Stage-3 Far-Field Conduction (< 1 ms)
      - Pillar-4 Zero-GT Online Physics Self-Audit Residuals (`eps_E`, `delta_eta`, `throat_min_cells`)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        material: TC4MaterialCard,
        window_spec: WindowSpec,
        laser_params: RayTraceLaserParameters,
        dx: float,
        n_metal: int,
        half_y: bool = True,
        T_boil: float = 3315.0,
        L_vap: float = 9.7e6,
        M_mol: float = 0.042638,
        evap_factor: float = 0.82,
        T_amb: float = 300.0,
        use_optics: bool = True,
        enforce_volume: bool = True,
        pc_midpoint: bool = False,
        strang_split: bool | None = None,
        cold_dilate_cells: int = 4,
        enable_cfd_escalation: bool = False,
        esc_eps_E: float = 0.35,
        esc_delta_eta: float = 0.12,
        esc_throat_cells: float = 2.0,
        esc_t_max_K: float = 5400.0,
        cfd_escalator: WarpCFDEscalator | None = None,
        use_amp: bool = True,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.material = material
        self.spec = window_spec
        self.laser_params = laser_params
        self.dx = float(dx)
        self.n_metal = int(n_metal)
        self.half_y = bool(half_y)
        self.T_boil = float(T_boil)
        self.L_vap = float(L_vap)
        self.M_mol = float(M_mol)
        self.evap_factor = float(evap_factor)
        self.T_amb = float(T_amb)
        self.use_optics = bool(use_optics)
        self.enforce_volume = bool(enforce_volume)
        self.pc_midpoint = bool(pc_midpoint)
        self.strang_split = bool(
            isinstance(model, (StrangOptiKinTransolver3D, DualManifoldTransolver3D))
            if strang_split is None else strang_split
        )
        self.cold_dilate_cells = int(cold_dilate_cells)
        self.enable_cfd_escalation = bool(enable_cfd_escalation)
        self.esc_eps_E = float(esc_eps_E)
        self.esc_delta_eta = float(esc_delta_eta)
        self.esc_throat_cells = float(esc_throat_cells)
        self.esc_t_max_K = float(esc_t_max_K)
        self._cfd_escalator: WarpCFDEscalator | None = cfd_escalator
        self.use_amp = bool(use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.enthalpy = EnthalpyConverterTorch(material, T_amb=T_amb, device=str(self.device))
        self.strang_thermal = (
            ExactThermalStrangStep(
                material, dx=self.dx, T_boil=self.T_boil, L_vap=self.L_vap,
                M_mol=self.M_mol, evap_factor=self.evap_factor, T_amb=self.T_amb,
                half_y=self.half_y, device=str(self.device),
            )
            if self.strang_split else None
        )

        self._prev_eta: float | None = None
        self._cached_q_laser: np.ndarray | None = None
        self._cached_laser_info: dict | None = None
        self._wp_shape: tuple[int, int, int] | None = None
        self._wp_phi = None
        self._wp_fl = None
        self._wp_T = None
        self._wp_q = None
        self._wp_dev = None

    def _ensure_warp_buffers(self, shape: tuple[int, int, int]) -> bool:
        if not WARP_AVAILABLE:
            return False
        import warp as wp
        if not wp.is_cuda_available():
            return False
        if self._wp_shape != shape:
            nc = int(shape[0] * shape[1] * shape[2])
            self._wp_dev = "cuda"
            self._wp_phi = wp.zeros(nc, dtype=wp.float64, device=self._wp_dev)
            self._wp_fl = wp.zeros(nc, dtype=wp.float64, device=self._wp_dev)
            self._wp_T = wp.zeros(nc, dtype=wp.float64, device=self._wp_dev)
            self._wp_q = wp.zeros(nc, dtype=wp.float64, device=self._wp_dev)
            self._wp_shape = shape
        return True

    def compute_exact_laser_source(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        beam_x_m: float,
        beam_y_m: float,
        power_w: float,
    ) -> tuple[np.ndarray, dict]:
        """Stage 1: Exact 3D multi-bounce Fresnel ray-tracing laser source q_laser [W/m^3]."""
        nx, ny, nz = phi.shape
        if (not self.use_optics) or float(power_w) <= 1e-6:
            return np.zeros((nx, ny, nz), dtype=np.float32), {
                "effective_absorptivity": 0.0,
                "max_bounces_observed": 0,
                "absorbed_power_W": 0.0,
                "backend": "off",
            }

        step_params = replace(
            self.laser_params,
            power_w=float(power_w),
            y_symmetry=bool(self.half_y),
        )
        fl = np.clip((T - float(self.material.T_sol)) / max(float(self.material.T_liq) - float(self.material.T_sol), 1.0), 0.0, 1.0)

        if self._ensure_warp_buffers((nx, ny, nz)):
            import warp as wp
            from lpbf_ops.void_mode import void_mode
            from lpbf_ops.vof_warp import void_plic_planes

            nc = nx * ny * nz
            wp.copy(self._wp_phi, wp.from_numpy(np.ascontiguousarray(phi, dtype=np.float64).ravel(), device="cpu"), count=nc)
            wp.copy(self._wp_fl, wp.from_numpy(np.ascontiguousarray(fl, dtype=np.float64).ravel(), device="cpu"), count=nc)
            wp.copy(self._wp_T, wp.from_numpy(np.ascontiguousarray(T, dtype=np.float64).ravel(), device="cpu"), count=nc)
            planes = None
            if void_mode():
                planes = void_plic_planes(
                    self._wp_phi, nx, ny, nz, self.dx, self.dx, self.dx, bool(self.half_y)
                )
            info = trace_keyhole_rays_device(
                self._wp_phi, self._wp_fl, self._wp_q,
                nx, ny, nz, self.dx, self.dx, self.dx,
                float(beam_x_m), float(beam_y_m), step_params,
                device=self._wp_dev, precision="fp64",
                temp_1d_w=self._wp_T, plume_scale=0.0,
                void_planes=planes,
            )
            q_vol = self._wp_q.numpy().reshape((nx, ny, nz)).astype(np.float32)
            info["backend"] = "warp_gpu"
            return q_vol, info

        p_cell, info = trace_keyhole_rays(
            phi=phi.astype(np.float64),
            dx=self.dx, dy=self.dx, dz=self.dx,
            bx=float(beam_x_m), by=float(beam_y_m),
            params=step_params,
            liquid_fraction=fl.astype(np.float64),
            temperature=T.astype(np.float64),
        )
        q_vol = (p_cell / (self.dx ** 3)).astype(np.float32)
        info["backend"] = "cpu"
        return q_vol, info

    def _run_window_model(
        self,
        feats_np: np.ndarray,
        cond_np: np.ndarray,
        phi_w: np.ndarray,
        cold_mask_w: np.ndarray,
        speed_m_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_t = torch.from_numpy(feats_np[None]).to(self.device)
        cond_t = torch.from_numpy(cond_np[None]).to(self.device)
        freeze_t = torch.from_numpy(cold_mask_w[None, None]).to(self.device)
        mobile_t = 1.0 - freeze_t
        target_vol_t = (torch.from_numpy(phi_w[None, None]).to(self.device) * mobile_t).sum(dim=(1, 2, 3, 4), keepdim=True)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
            pred = self.model(
                x_t, cond_t,
                enforce_volume=self.enforce_volume,
                target_vol=target_vol_t,
                freeze_cold_mask=freeze_t,
            )
        phi_next_w = torch.clamp(pred["phi_next"][0, 0].float(), 0.0, 1.0).cpu().numpy().astype(np.float32)
        T_next_t = self.enthalpy.H_norm_to_temp(pred["H_norm_next"][0, 0].float())
        T_next_w = torch.clamp(T_next_t, self.T_amb, 7500.0).cpu().numpy().astype(np.float32)
        T_next_w = np.where(phi_next_w < 0.02, float(self.T_amb), T_next_w).astype(np.float32)

        v_ref = max(abs(float(speed_m_s)), 0.5)
        u_next_w = (pred["u_norm_next"][0].float().cpu().numpy() * v_ref).astype(np.float32)
        u_next_w = np.where(phi_next_w[None] < 0.02, 0.0, u_next_w).astype(np.float32)
        return phi_next_w, T_next_w, u_next_w

    @torch.no_grad()
    def step(
        self,
        phi: np.ndarray,
        T: np.ndarray,
        u: np.ndarray,
        unmelted_powder: np.ndarray,
        beam_x_m: float,
        beam_y_m: float,
        power_w: float,
        speed_m_s: float,
        dt_macro_s: float,
        q_laser_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Advance full 3D single-track state by one macro-step `dt_macro_s`."""
        t0 = time.perf_counter()
        nx, ny, nz = phi.shape

        # Stage 1: Exact multi-bounce PLIC ray tracing at step start (reused from previous Stage C if Strang)
        if q_laser_override is not None:
            q_laser = np.asarray(q_laser_override, dtype=np.float32)
            laser_info = {"effective_absorptivity": float(q_laser.sum() * (self.dx ** 3) / max(power_w, 1e-12)),
                          "max_bounces_observed": -1, "backend": "override"}
        elif self.strang_split and self._cached_q_laser is not None:
            q_laser = self._cached_q_laser
            laser_info = self._cached_laser_info or {"effective_absorptivity": 0.0, "max_bounces_observed": 0, "backend": "cached"}
            self._cached_q_laser = None
            self._cached_laser_info = None
        else:
            q_laser, laser_info = self.compute_exact_laser_source(phi, T, beam_x_m, beam_y_m, power_w)
        t_opt = time.perf_counter()

        # Stage 2: Beam-centered moving active window extraction
        phi_w = extract_moving_window_np(phi, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=1.0, pad_above=0.0)
        T_w = extract_moving_window_np(T, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_w = extract_moving_window_np(u, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        q_w = extract_moving_window_np(q_laser, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        pw_w = extract_moving_window_np(unmelted_powder.astype(np.float32), self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        sdf_w = phi_to_narrow_sdf(phi_w, band_cells=self.spec.sdf_band_cells)

        if self.strang_split and self.strang_thermal is not None:
            # --- Breakthrough 1: 2nd-Order Symmetric Strang Splitting (A -> B -> RayTrace -> C) ---
            dt_half = 0.5 * float(dt_macro_s)
            phi_w_t = torch.from_numpy(phi_w[None, None]).to(self.device)
            T_w_t = torch.from_numpy(T_w[None, None]).to(self.device)
            H_in_t = self.strang_thermal.enthalpy.temp_to_H_norm(T_w_t)
            q_w_t = torch.from_numpy(q_w[None, None]).to(self.device)

            # Strang Stage A (dT/2): Exact GPU Thermal-Optics-Evap half-step
            H_half_t, T_half_t, _ = self.strang_thermal(phi_w_t, H_in_t, q_w_t, dt_s=dt_half)
            T_half_w = T_half_t[0, 0].cpu().numpy().astype(np.float32)
            dH_half_w = (H_half_t - H_in_t)[0, 0].cpu().numpy().astype(np.float32)

            feats16 = build_window_features_np(
                phi_w=phi_w, sdf_w=sdf_w, T_w=T_half_w, u_w=u_w, q_laser_w=q_w,
                powder_mask_w=pw_w, n_metal=self.n_metal, beam_x_m=beam_x_m,
                dx=self.dx, r0_m=float(self.laser_params.r0_m), speed_m_s=speed_m_s,
                dt_macro_s=dt_macro_s, material=self.material, spec=self.spec,
                T_boil=self.T_boil, L_vap=self.L_vap, M_mol=self.M_mol,
                evap_factor=self.evap_factor, T_amb=self.T_amb,
            )
            feats_np = np.concatenate([feats16, dH_half_w[None]], axis=0)
            cond_np = build_condition_vector_np(
                power_w=power_w, speed_m_s=speed_m_s, r0_m=float(self.laser_params.r0_m),
                dt_macro_s=dt_macro_s, dx=self.dx, evap_factor=self.evap_factor,
                material=self.material,
            )
            sub_mask_w = feats16[4] > 0.5
            cold_mask_w = compute_dilated_cold_mask_np(
                sub_mask_w, pw_w, T_half_w, q_w, float(self.material.T_sol), dilate_cells=self.cold_dilate_cells
            )

            # Strang Stage B (dT): OptiKin Neural Hydrodynamics & Interface Advection
            x_t = torch.from_numpy(feats_np[None]).to(self.device)
            cond_t = torch.from_numpy(cond_np[None]).to(self.device)
            freeze_t = torch.from_numpy(cold_mask_w[None, None]).to(self.device)
            mobile_t = 1.0 - freeze_t
            # Restrict volume-conservation level-set shift strictly to MOLTEN liquid free-surface
            # cells so solid/mushy powder overhangs never get artificially thinned!
            fl_half_t = torch.from_numpy(feats16[2:3][None]).to(self.device)
            sdf_in_t = torch.from_numpy(sdf_w[None, None]).to(self.device)
            liq_iface_t = mobile_t * (fl_half_t > 0.20).to(mobile_t.dtype) * (sdf_in_t.abs() <= 2.5).to(mobile_t.dtype)
            if float(liq_iface_t.sum().item()) >= 16.0:
                vol_mask_t = liq_iface_t
            else:
                vol_mask_t = mobile_t
            target_vol_t = (phi_w_t * vol_mask_t).sum(dim=(1, 2, 3, 4), keepdim=True)

            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                pred_b = self.model(
                    x_t, cond_t,
                    enforce_volume=self.enforce_volume,
                    target_vol=target_vol_t,
                    freeze_cold_mask=freeze_t,
                    vol_shift_mask=vol_mask_t,
                )
            phi_next_w = torch.clamp(pred_b["phi_next"][0, 0].float(), 0.0, 1.0).cpu().numpy().astype(np.float32)
            H_mid_t = pred_b["H_norm_next"].float()
            T_mid_w = torch.clamp(self.strang_thermal.enthalpy.H_norm_to_temp(H_mid_t[0, 0]), self.T_amb, 7500.0).cpu().numpy().astype(np.float32)

            # Scatter new geometry and run exact GPU Warp PLIC ray tracing ONCE on phi^{n+1}
            # (reused for BOTH Stage C of step n AND Stage A of step n+1 -> 1 raytrace/step total!)
            phi_next = scatter_moving_window_np(phi, phi_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            phi_next[:, :, :2] = phi[:, :, :2]
            T_mid_full = scatter_moving_window_np(T, T_mid_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            bx_next = float(beam_x_m) + float(speed_m_s) * float(dt_macro_s)
            q_next_full, next_laser_info = self.compute_exact_laser_source(phi_next, T_mid_full, bx_next, beam_y_m, power_w)
            self._cached_q_laser = q_next_full
            self._cached_laser_info = next_laser_info
            q_next_w = extract_moving_window_np(q_next_full, self.n_metal, beam_x_m, self.dx, self.spec)

            # Strang Stage C (dT/2): Exact GPU Thermal-Optics-Evap half-step on NEW geometry phi^{n+1}!
            phi_next_t = torch.from_numpy(phi_next_w[None, None]).to(self.device)
            q_next_w_t = torch.from_numpy(q_next_w[None, None]).to(self.device)
            _, T_final_t, _ = self.strang_thermal(phi_next_t, H_mid_t, q_next_w_t, dt_s=dt_half)
            T_next_w = torch.clamp(T_final_t[0, 0], self.T_amb, 7500.0).cpu().numpy().astype(np.float32)
            T_next_w = np.where(phi_next_w < 0.02, float(self.T_amb), T_next_w).astype(np.float32)

            v_ref = max(abs(float(speed_m_s)), 0.5)
            u_next_w = (pred_b["u_norm_next"][0].float().cpu().numpy() * v_ref).astype(np.float32)
            u_next_w = np.where(phi_next_w[None] < 0.02, 0.0, u_next_w).astype(np.float32)
            T_next = scatter_moving_window_np(T, T_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            u_next = scatter_moving_window_np(u, u_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            u_next[:, :, :, :2] = 0.0
            q_eff_w = 0.5 * (q_w + q_next_w)
            eta_mid = float(next_laser_info.get("effective_absorptivity", 0.0))
            unmelted_next = unmelted_powder & (T_next < float(self.material.T_sol)) & (phi_next > 0.05)
            t_ai = time.perf_counter()
        else:
            feats_np = build_window_features_np(
                phi_w=phi_w, sdf_w=sdf_w, T_w=T_w, u_w=u_w, q_laser_w=q_w,
                powder_mask_w=pw_w, n_metal=self.n_metal, beam_x_m=beam_x_m,
                dx=self.dx, r0_m=float(self.laser_params.r0_m), speed_m_s=speed_m_s,
                dt_macro_s=dt_macro_s, material=self.material, spec=self.spec,
                T_boil=self.T_boil, L_vap=self.L_vap, M_mol=self.M_mol,
                evap_factor=self.evap_factor, T_amb=self.T_amb,
            )
            cond_np = build_condition_vector_np(
                power_w=power_w, speed_m_s=speed_m_s, r0_m=float(self.laser_params.r0_m),
                dt_macro_s=dt_macro_s, dx=self.dx, evap_factor=self.evap_factor,
                material=self.material,
            )

            # Dilated cold static mask (keeps cold substrate 4 cells ahead of keyhole unlocked!)
            sub_mask_w = feats_np[4] > 0.5
            cold_mask_w = compute_dilated_cold_mask_np(
                sub_mask_w, pw_w, T_w, q_w, float(self.material.T_sol), dilate_cells=self.cold_dilate_cells
            )

            # Pillar 2: Optional Predictor-Corrector Optics-Split Midpoint Integration (PC-OS)
            eta_mid = float(laser_info.get("effective_absorptivity", 0.0))
            q_eff_w = q_w
            if self.pc_midpoint and self.use_optics and float(power_w) > 1e-6 and q_laser_override is None:
                phi_p_w, T_p_w, _ = self._run_window_model(feats_np, cond_np, phi_w, cold_mask_w, speed_m_s)
                phi_mid_w = 0.5 * (phi_w + phi_p_w)
                T_mid_w = 0.5 * (T_w + T_p_w)
                phi_mid = scatter_moving_window_np(phi, phi_mid_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
                T_mid = scatter_moving_window_np(T, T_mid_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)

                bx_mid = float(beam_x_m) + 0.5 * float(speed_m_s) * float(dt_macro_s)
                q_mid, mid_info = self.compute_exact_laser_source(phi_mid, T_mid, bx_mid, beam_y_m, power_w)
                eta_mid = float(mid_info.get("effective_absorptivity", eta_mid))
                q_mid_w = extract_moving_window_np(q_mid, self.n_metal, beam_x_m, self.dx, self.spec)
                q_eff_w = 0.5 * (q_w + q_mid_w)

                H_amb = float(material_enthalpy_unclamped(self.material, np.array([self.T_amb]))[0])
                H_liq = float(material_enthalpy_unclamped(self.material, np.array([self.material.T_liq]))[0])
                H_melt = max(H_liq - H_amb, 1.0e6)
                feats_corr = feats_np.copy()
                feats_corr[5] = np.log1p(np.maximum(q_eff_w.astype(np.float64), 0.0) * float(dt_macro_s) / H_melt).astype(np.float32)

                surf_mid = (phi_mid_w >= 0.05) & (T_mid_w >= float(self.material.T_liq))
                p_rec_m = np.zeros_like(T_mid_w, dtype=np.float64)
                q_ev_m = np.zeros_like(T_mid_w, dtype=np.float64)
                if surf_mid.any():
                    T_s = T_mid_w[surf_mid].astype(np.float64)
                    p_rec_m[surf_mid] = recoil_pressure(T_s, T_boil=self.T_boil, L_vap=self.L_vap, M=self.M_mol)
                    q_ev_m[surf_mid] = evaporative_heat_flux(T_s, beta=self.evap_factor, T_boil=self.T_boil, L_vap=self.L_vap, M=self.M_mol)
                p_cap_ref = 1.5 / max(float(self.laser_params.r0_m), 1e-6)
                feats_corr[6] = 0.5 * (feats_np[6] + np.log1p(np.maximum(p_rec_m, 0.0) / p_cap_ref).astype(np.float32))
                feats_corr[7] = 0.5 * (feats_np[7] + np.log1p(np.maximum(q_ev_m, 0.0) * float(dt_macro_s) / (self.dx * H_melt)).astype(np.float32))
                cold_mask_w = compute_dilated_cold_mask_np(
                    sub_mask_w, pw_w, T_w, q_eff_w, float(self.material.T_sol), dilate_cells=self.cold_dilate_cells
                )
                phi_next_w, T_next_w, u_next_w = self._run_window_model(feats_corr, cond_np, phi_w, cold_mask_w, speed_m_s)
            else:
                phi_next_w, T_next_w, u_next_w = self._run_window_model(feats_np, cond_np, phi_w, cold_mask_w, speed_m_s)

            phi_next = scatter_moving_window_np(phi, phi_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            T_next = scatter_moving_window_np(T, T_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
            u_next = scatter_moving_window_np(u, u_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)

            phi_next[:, :, :2] = phi[:, :, :2]
            u_next[:, :, :, :2] = 0.0
            unmelted_next = unmelted_powder & (T_next < float(self.material.T_sol)) & (phi_next > 0.05)
            t_ai = time.perf_counter()

        # Stage 3: GPU PyTorch far-field 3D thermal conduction outside the active window (< 1 ms!)
        ix0, iy0, iz0 = window_bounds((nx, ny, nz), self.n_metal, beam_x_m, self.dx, self.spec)
        wx, wy, wz = self.spec.shape
        active_global = np.zeros((nx, ny, nz), dtype=bool)
        gx0, gx1 = max(0, ix0 + (2 if ix0 > 0 else 0)), min(nx, ix0 + wx)
        gy0, gy1 = max(0, iy0), min(ny, iy0 + wy)
        gz0, gz1 = max(0, iz0), min(nz, iz0 + wz)
        if gx1 > gx0 and gy1 > gy0 and gz1 > gz0:
            active_global[gx0:gx1, gy0:gy1, gz0:gz1] = True
        T_next = farfield_thermal_conduction_torch(
            phi=phi_next, T=T_next, material=self.material,
            dx=self.dx, dt_macro_s=dt_macro_s, active_mask=active_global,
            device=self.device, T_amb=self.T_amb,
        )
        t_end = time.perf_counter()

        # Pillar 4: Zero-GT online physics self-audit residuals for PR-AHS escalation
        # Include exact evaporative energy sink E_evap_J in First-Law window energy balance!
        cell_vol = self.dx ** 3
        H_before = material_enthalpy_unclamped(self.material, T_w.astype(np.float64))
        H_after = material_enthalpy_unclamped(self.material, T_next_w.astype(np.float64))
        dE_win_J = float(((phi_next_w * H_after) - (phi_w * H_before)).sum()) * cell_vol
        E_laser_J = float(q_eff_w.sum()) * cell_vol * float(dt_macro_s)
        T_avg_w = 0.5 * (T_w + T_next_w)
        phi_avg_w = 0.5 * (phi_w + phi_next_w)
        area_w = interface_area_density_torch(
            torch.from_numpy(phi_avg_w[None, None]), self.dx, half_y=self.half_y
        )[0, 0].numpy()
        ev_mask = (phi_avg_w >= 0.05) & (T_avg_w >= float(self.material.T_sol))
        E_evap_J = 0.0
        if ev_mask.any():
            q_ev_arr = evaporative_heat_flux(
                T_avg_w[ev_mask].astype(np.float64),
                beta=self.evap_factor, T_boil=self.T_boil, L_vap=self.L_vap, M=self.M_mol,
            )
            E_evap_J = float((q_ev_arr * area_w[ev_mask]).sum()) * cell_vol * float(dt_macro_s)
        E_net_phys = E_laser_J - E_evap_J
        eps_E = abs(dE_win_J - E_net_phys) / max(abs(E_laser_J), 1e-12) if E_laser_J > 1e-12 else 0.0

        eta_now = float(laser_info.get("effective_absorptivity", 0.0))
        delta_eta = abs(eta_now - self._prev_eta) if self._prev_eta is not None else 0.0
        throat_cells = estimate_keyhole_throat_cells(phi_next, self.n_metal, half_y=self.half_y)
        T_max_pred = float(T_next[phi_next > 0.5].max()) if (phi_next > 0.5).any() else self.T_amb
        escalate_flag = bool(
            (eps_E > self.esc_eps_E)
            or (delta_eta > self.esc_delta_eta)
            or (0.0 < throat_cells <= self.esc_throat_cells)
            or (T_max_pred > self.esc_t_max_K)
        )

        # Breakthrough 3 (PR-AHS): Live GPU Warp CFD Escalation when physical alarm triggers!
        mode = "AI"
        n_cfd_sub = 0
        if self.enable_cfd_escalation and escalate_flag and q_laser_override is None:
            if self._cfd_escalator is None:
                self._cfd_escalator = WarpCFDEscalator(
                    shape=(nx, ny, nz), dx=self.dx, n_metal=self.n_metal,
                    material=self.material, laser_params=self.laser_params,
                    half_y=self.half_y, T_boil=self.T_boil, L_vap=self.L_vap,
                    M_mol=self.M_mol, evap_factor=self.evap_factor, T_amb=self.T_amb,
                )
            phi_next, T_next, u_next, unmelted_next, q_cfd_end, cfd_info = self._cfd_escalator.advance_macro_step(
                phi=phi, T=T, u_cell=u, unmelted_powder=unmelted_powder,
                beam_x_m=beam_x_m, beam_y_m=beam_y_m, power_w=power_w,
                speed_m_s=speed_m_s, dt_macro_s=dt_macro_s,
            )
            # Cache exact CFD laser field for next AI Strang step
            self._cached_q_laser = q_cfd_end
            self._cached_laser_info = {
                "effective_absorptivity": cfd_info["eta_eff"],
                "max_bounces_observed": cfd_info["max_bounces"],
                "backend": "warp_cfd_escalated",
            }
            eta_now = cfd_info["eta_eff"]
            n_cfd_sub = int(cfd_info["n_cfd_substeps"])
            mode = "CFD_ESCALATED"
            t_end = time.perf_counter()

        self._prev_eta = eta_now

        diag = {
            "mode": mode,
            "n_cfd_substeps": n_cfd_sub,
            "eta_eff": eta_now,
            "eta_mid": eta_mid,
            "max_bounces": int(laser_info.get("max_bounces_observed", 0)),
            "optics_backend": str(laser_info.get("backend", "unknown")),
            "eps_E": float(eps_E),
            "delta_eta": float(delta_eta),
            "throat_min_cells": float(throat_cells),
            "escalate_flag": escalate_flag,
            "t_optics_ms": (t_opt - t0) * 1e3,
            "t_ai_ms": (t_ai - t_opt) * 1e3,
            "t_farfield_ms": (t_end - t_ai) * 1e3,
            "t_total_ms": (t_end - t0) * 1e3,
        }
        return phi_next, T_next, u_next, unmelted_next, diag

    def rollout_trajectory(
        self,
        phi0: np.ndarray,
        T0: np.ndarray,
        u0: np.ndarray,
        schedule: list[dict],
        dt_macro_s: float,
        speed_m_s: float,
        initial_unmelted_powder: np.ndarray | None = None,
        store_frames: bool = False,
    ) -> dict:
        """Pure autoregressive blind rollout across a sequence of macro-steps."""
        self._prev_eta = None
        self._cached_q_laser = None
        self._cached_laser_info = None
        phi = np.asarray(phi0, dtype=np.float32).copy()
        T = np.asarray(T0, dtype=np.float32).copy()
        u = np.asarray(u0, dtype=np.float32).copy()
        vol0 = float(phi.sum())

        if initial_unmelted_powder is not None:
            unmelted = np.asarray(initial_unmelted_powder, dtype=bool).copy()
        else:
            unmelted = np.zeros(phi.shape, dtype=bool)
            if self.n_metal < phi.shape[2]:
                unmelted[:, :, self.n_metal:] = (phi[:, :, self.n_metal:] > 0.05) & (T[:, :, self.n_metal:] < float(self.material.T_sol))

        history: list[dict] = []
        frames: list[dict] = []
        if store_frames:
            frames.append({"phi": phi.copy(), "T": T.copy(), "u": u.copy()})

        for step_idx, item in enumerate(schedule):
            phi, T, u, unmelted, sdiag = self.step(
                phi=phi, T=T, u=u, unmelted_powder=unmelted,
                beam_x_m=float(item["beam_x_m"]),
                beam_y_m=float(item["beam_y_m"]),
                power_w=float(item["power_w"]),
                speed_m_s=float(speed_m_s),
                dt_macro_s=float(dt_macro_s),
            )
            m = compute_melt_and_keyhole_metrics(
                phi, T, dx_um=self.dx * 1e6, n_metal=self.n_metal,
                T_liq=float(self.material.T_liq), half_y=self.half_y,
            )
            m["step"] = step_idx + 1
            m["t_us"] = float(item.get("t_us", (step_idx + 1) * dt_macro_s * 1e6))
            m["beam_x_um"] = float(item["beam_x_m"]) * 1e6
            m["dV_V"] = (m["metal_vol_cells"] - vol0) / max(vol0, 1e-12)
            m.update(sdiag)
            history.append(m)
            if store_frames:
                frames.append({"phi": phi.copy(), "T": T.copy(), "u": u.copy()})

        return {
            "phi_final": phi,
            "T_final": T,
            "u_final": u,
            "history": history,
            "frames": frames,
        }
