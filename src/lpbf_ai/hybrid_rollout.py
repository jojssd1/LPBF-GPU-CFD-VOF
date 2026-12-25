"""3-Stage Hybrid Neural-Physics Single-Track Rollout Engine (OS-GeoTransolver).

Executes macro-step (e.g. dT = 4 us) closed-loop prediction on the full 3D domain:
  - Stage 1 (Exact Physics Optics):
      Calls the certified GPU Warp PLIC 16-bounce ray tracer (`void_plic_planes` +
      `trace_keyhole_rays_device`) on the current predicted VOF interface `phi`,
      falling back cleanly to CPU `trace_keyhole_rays` if CUDA Warp is unavailable.
  - Stage 2 (OS-GeoTransolver Active Window):
      Extracts the beam-centered local window (strictly zero global x), builds 16
      dimensionless features + 6 process scalars, runs `OSGeoTransolver3D` with
      Scheme-A narrow-band volume conservation & monotonic unmelted-powder mask,
      inverts `H_norm -> (T, fl)` exactly via `EnthalpyConverterTorch`, and scatters
      updated `(phi, T, u)` back into the global 3D grid.
  - Stage 3 (Fast Far-Field 3D Thermal Conduction):
      Sub-cycled explicit 3D thermal conduction strictly outside the active window
      so the solidified trailing bead and far substrate cool physically.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
import time
import numpy as np
import torch

from lpbf_ops.coupled_step import TC4MaterialCard
from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays
from lpbf_ops.warp_kernels import WARP_AVAILABLE, trace_keyhole_rays_device

from .features import (
    EnthalpyConverterTorch,
    WindowSpec,
    build_condition_vector_np,
    build_window_features_np,
    extract_moving_window_np,
    phi_to_narrow_sdf,
    scatter_moving_window_np,
    window_bounds,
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
    nx, ny, nz = phi.shape
    z_sub_um = float(n_metal) * float(dx_um)

    # Melt region: true metal (phi > 0.5) & T >= T_liq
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

    # Keyhole depth: deepest gas cell (phi < 0.5) below substrate surface connected to top gas
    # (fast column-scan approximation along centerline/melt x-span)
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
    """Stage 3: Fast explicit sub-cycled 3D thermal conduction outside the active AI window.

    Only updates metal cells (`phi > 0.5`) outside `active_mask`, keeping the trailing
    solidified bead and far substrate cooling accurately at sub-millisecond cost.
    """
    outside_metal = (~active_mask) & (phi > 0.5)
    if not outside_metal.any():
        return T

    rho = float(material.rho_s)
    k_max = float(np.max(material.k_nodes))
    cp_min = float(np.min(material.cp_nodes))
    alpha_max = k_max / max(rho * cp_min, 1.0)
    dt_stable = 0.14 * (dx * dx) / max(alpha_max, 1e-12)
    n_sub = max(1, int(math.ceil(dt_macro_s / dt_stable)))
    n_sub = min(n_sub, 64)
    dt_sub = dt_macro_s / float(n_sub)

    T_cur = T.astype(np.float64, copy=True)
    inv_dx2 = 1.0 / (dx * dx)
    metal = phi > 0.5

    # Characteristic thermal diffusivity field (frozen per macro-step for speed)
    k_arr = material.conductivity(T_cur)
    cp_arr = np.interp(T_cur, material.T_nodes, material.cp_nodes)
    alpha = np.where(metal, k_arr / np.maximum(rho * cp_arr, 1.0), 0.0)

    for _ in range(n_sub):
        # Zero-flux Neumann boundary via edge padding (also matches half-Y symmetry at j=0)
        Tp = np.pad(T_cur, 1, mode="edge")
        mp = np.pad(metal, 1, mode="constant", constant_values=False)
        # Only conduct across metal-metal faces (adiabatic metal-gas boundary in far field)
        m_xm = mp[:-2, 1:-1, 1:-1] & metal
        m_xp = mp[2:, 1:-1, 1:-1] & metal
        m_ym = mp[1:-1, :-2, 1:-1] & metal
        m_yp = mp[1:-1, 2:, 1:-1] & metal
        m_zm = mp[1:-1, 1:-1, :-2] & metal
        m_zp = mp[1:-1, 1:-1, 2:] & metal
        lap = (
            np.where(m_xm, Tp[:-2, 1:-1, 1:-1] - T_cur, 0.0)
            + np.where(m_xp, Tp[2:, 1:-1, 1:-1] - T_cur, 0.0)
            + np.where(m_ym, Tp[1:-1, :-2, 1:-1] - T_cur, 0.0)
            + np.where(m_yp, Tp[1:-1, 2:, 1:-1] - T_cur, 0.0)
            + np.where(m_zm, Tp[1:-1, 1:-1, :-2] - T_cur, 0.0)
            + np.where(m_zp, Tp[1:-1, 1:-1, 2:] - T_cur, 0.0)
        ) * inv_dx2
        dT = dt_sub * alpha * lap
        T_cur = np.where(outside_metal, np.clip(T_cur + dT, T_amb, 8000.0), T_cur)
        if bottom_T is not None:
            T_cur[:, :, 0] = np.where(outside_metal[:, :, 0], float(bottom_T), T_cur[:, :, 0])
    return T_cur.astype(np.float32)


class HybridSingleTrackSolver:
    """Closed-loop 3-Stage OS-GeoTransolver Single-Track Rollout Engine."""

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
        self.use_amp = bool(use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.enthalpy = EnthalpyConverterTorch(material, T_amb=T_amb, device=str(self.device))

        # Cached Warp GPU buffers for Stage-1 exact PLIC ray tracing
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

        # CPU fallback if CUDA Warp is not available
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

        # Stage 1: Exact multi-bounce PLIC ray tracing
        if q_laser_override is not None:
            q_laser = np.asarray(q_laser_override, dtype=np.float32)
            laser_info = {"effective_absorptivity": float(q_laser.sum() * (self.dx ** 3) / max(power_w, 1e-12)),
                          "max_bounces_observed": -1, "backend": "override"}
        else:
            q_laser, laser_info = self.compute_exact_laser_source(phi, T, beam_x_m, beam_y_m, power_w)
        t_opt = time.perf_counter()

        # Stage 2: Beam-centered moving active window -> OS-GeoTransolver3D
        phi_w = extract_moving_window_np(phi, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=1.0, pad_above=0.0)
        T_w = extract_moving_window_np(T, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=self.T_amb, pad_above=self.T_amb, pad_side=self.T_amb)
        u_w = extract_moving_window_np(u, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        q_w = extract_moving_window_np(q_laser, self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        pw_w = extract_moving_window_np(unmelted_powder.astype(np.float32), self.n_metal, beam_x_m, self.dx, self.spec, pad_below=0.0, pad_above=0.0, pad_side=0.0)
        sdf_w = phi_to_narrow_sdf(phi_w, band_cells=self.spec.sdf_band_cells)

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

        # Cold undisturbed substrate / cold powder mobility mask (strictly static far from heat)
        sub_mask_w = feats_np[4] > 0.5
        cold_mask_w = (
            (sub_mask_w | (pw_w > 0.5))
            & (T_w < 0.85 * float(self.material.T_sol))
            & (q_w <= 1e-6)
        ).astype(np.float32)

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
        # Keep pure void cells cleanly at ambient temperature to avoid spurious gas heat drift
        T_next_w = np.where(phi_next_w < 0.02, float(self.T_amb), T_next_w).astype(np.float32)

        v_ref = max(abs(float(speed_m_s)), 0.5)
        u_next_w = (pred["u_norm_next"][0].float().cpu().numpy() * v_ref).astype(np.float32)
        u_next_w = np.where(phi_next_w[None] < 0.02, 0.0, u_next_w).astype(np.float32)

        phi_next = scatter_moving_window_np(phi, phi_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
        T_next = scatter_moving_window_np(T, T_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)
        u_next = scatter_moving_window_np(u, u_next_w, self.n_metal, beam_x_m, self.dx, self.spec, margin_x_back=2)

        # Pin bottom 2 substrate layers identically to CFD Gate 2
        phi_next[:, :, :2] = phi[:, :, :2]
        u_next[:, :, :, :2] = 0.0

        # Monotonic unmelted powder decay once heated above solidus
        unmelted_next = unmelted_powder & (T_next < float(self.material.T_sol)) & (phi_next > 0.05)
        t_ai = time.perf_counter()

        # Stage 3: Far-field 3D thermal conduction outside the active window
        ix0, iy0, iz0 = window_bounds((nx, ny, nz), self.n_metal, beam_x_m, self.dx, self.spec)
        wx, wy, wz = self.spec.shape
        active_global = np.zeros((nx, ny, nz), dtype=bool)
        gx0, gx1 = max(0, ix0 + (2 if ix0 > 0 else 0)), min(nx, ix0 + wx)
        gy0, gy1 = max(0, iy0), min(ny, iy0 + wy)
        gz0, gz1 = max(0, iz0), min(nz, iz0 + wz)
        if gx1 > gx0 and gy1 > gy0 and gz1 > gz0:
            active_global[gx0:gx1, gy0:gy1, gz0:gz1] = True
        T_next = farfield_thermal_conduction_np(
            phi=phi_next, T=T_next, material=self.material,
            dx=self.dx, dt_macro_s=dt_macro_s, active_mask=active_global,
            half_y=self.half_y, T_amb=self.T_amb,
        )
        t_end = time.perf_counter()

        diag = {
            "eta_eff": float(laser_info.get("effective_absorptivity", 0.0)),
            "max_bounces": int(laser_info.get("max_bounces_observed", 0)),
            "optics_backend": str(laser_info.get("backend", "unknown")),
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
        """Pure autoregressive blind rollout across a sequence of macro-steps.

        Each entry in `schedule` has keys: `t_us`, `beam_x_m`, `beam_y_m`, `power_w`.
        """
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
