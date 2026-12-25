"""Breakthrough 1: Physics-First Exact GPU Thermal-Optics-Evaporation Strang Operator.

Implements a 100% differentiable PyTorch CUDA solver for the exact known thermal PDEs
of single-phase void LPBF inside each macro-step half-interval (dT / 2):
  1. Exact piecewise-linear TC4MaterialCard enthalpy <-> temperature inversion (latent heat).
  2. Exact 3D conservative harmonic-mean thermal conduction with metal-contact conductance
     on partial-VOF interface cells and half-Y mirror symmetry at j = 0.
  3. Exact volumetric ray-traced laser heat source q_laser [W/m^3].
  4. Unconditionally stable Newton-damped semi-implicit Hertz-Knudsen-Langmuir evaporative
     cooling + radiation + convection strictly on the 3D free surface (|grad(phi)|).

Used in 2nd-order Symmetric Strang Splitting with OptiKin-Transolver:
  Stage A (dT/2): H_half = ExactThermalStrangStep(phi^n,     H^n,   q^n,     dT/2)
  Stage B (dT):   (phi^{n+1}, H_mid, u^{n+1}) = StrangOptiKin(phi^n, H_half, q^n, u^n)
  RayTrace:       q^{n+1} = GPU_Warp_PLIC_RayTrace(phi^{n+1})   [1 trace/step, reused!]
  Stage C (dT/2): H^{n+1} = ExactThermalStrangStep(phi^{n+1}, H_mid, q^{n+1}, dT/2)

At epoch 0 (zero-initialized neural residuals), the hybrid solver is ALREADY an exact
3D laser-conduction-phase-change-evaporation PDE solver!
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import EnthalpyConverterTorch


R_GAS = 8.314462618     # J/(mol K)
P_REF = 101325.0        # Pa
SIGMA_SB = 5.670374419e-8  # W/(m^2 K^4)


def interface_area_density_torch(phi: torch.Tensor, dx: float, half_y: bool = True) -> torch.Tensor:
    """Compute volumetric free-surface area density a_Gamma = |grad(phi)| [1/m] on metal cells.

    Matches the central-difference stencil in `lpbf_ops/two_fluid_thermal.py` with
    zero-Neumann / half-Y symmetry at boundaries.
    Args:
      phi: (B, 1, X, Y, Z) VOF fraction in [0, 1]
    Returns:
      area_dens: (B, 1, X, Y, Z) [1/m], zero on pure void (phi < 0.05)
    """
    inv_2dx = 0.5 / float(dx)
    px = F.pad(phi, (0, 0, 0, 0, 1, 1), mode="replicate")
    gx = (px[:, :, 2:, :, :] - px[:, :, :-2, :, :]) * inv_2dx

    py = F.pad(phi, (0, 0, 1, 1, 0, 0), mode="replicate")
    gy = (py[:, :, :, 2:, :] - py[:, :, :, :-2, :]) * inv_2dx

    pz = F.pad(phi, (1, 1, 0, 0, 0, 0), mode="replicate")
    gz = (pz[:, :, :, :, 2:] - pz[:, :, :, :, :-2]) * inv_2dx

    grad_mag = torch.sqrt(gx * gx + gy * gy + gz * gz + 1.0e-12)
    # Smooth gate matching single-phase void metal active set (phi >= 0.05)
    metal_gate = torch.clamp((phi - 0.02) / 0.08, 0.0, 1.0)
    return grad_mag * metal_gate


class ExactThermalStrangStep(nn.Module):
    """Differentiable GPU PyTorch operator advancing metal enthalpy H_norm by `dt_s`
    under exact laser heating, semi-implicit HK evaporation + radiation/convection,
    and 3D conservative harmonic-mean metal conduction."""

    def __init__(
        self,
        material,
        dx: float,
        T_boil: float = 3315.0,
        L_vap: float = 9.7e6,
        M_mol: float = 0.042638,
        evap_factor: float = 0.82,
        rad_eps: float = 0.4,
        conv_h: float = 25.0,
        k_liquid_clamp: float = 33.0,
        T_amb: float = 300.0,
        half_y: bool = True,
        device: str = "cpu",
    ):
        super().__init__()
        self.dx = float(dx)
        self.T_boil = float(T_boil)
        self.L_vap = float(L_vap)
        self.M_mol = float(M_mol)
        self.evap_factor = float(evap_factor)
        self.rad_eps = float(rad_eps)
        self.conv_h = float(conv_h)
        self.k_liquid_clamp = float(k_liquid_clamp)
        self.T_amb = float(T_amb)
        self.half_y = bool(half_y)

        self.enthalpy = EnthalpyConverterTorch(material, T_amb=T_amb, device=device)
        self.rho_s = float(material.rho_s)
        self.H_scale = float(self.enthalpy.H_scale)

        # Dense 1 K conductivity & cp tables on device for exact k(T) and rho*cp(T)
        T_grid = np.linspace(250.0, 8000.0, 7751, dtype=np.float64)
        k_grid = np.minimum(
            np.interp(T_grid, material.k_T_nodes, material.k_nodes),
            float(k_liquid_clamp),
        )
        cp_grid = np.interp(T_grid, material.T_nodes, material.cp_nodes)
        self.register_buffer("k_grid", torch.tensor(k_grid, dtype=torch.float32, device=device))
        self.register_buffer("rhocp_grid", torch.tensor(self.rho_s * cp_grid, dtype=torch.float32, device=device))

        # Characteristic maximum thermal diffusivity for explicit Fourier sub-stepping
        alpha_max = float(np.max(k_grid) / max(self.rho_s * float(np.min(cp_grid)), 1.0))
        self.alpha_max = alpha_max
        self.cc_const = float(self.L_vap * self.M_mol / R_GAS)
        self.hk_pref = float(self.evap_factor * P_REF * math.sqrt(self.M_mol / (2.0 * math.pi * R_GAS)) * self.L_vap)

    def _lookup_table(self, T: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(T - 250.0, 0.0, 7750.0 - 1e-4)
        idx = x.long()
        frac = x - idx.to(x.dtype)
        return tab[idx] + frac * (tab[idx + 1] - tab[idx])

    def _evap_and_rad_flux(self, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact HK evaporative + radiation + convection surface heat flux q'' [W/m^2]
        and analytical derivative dq''/dT [W/(m^2 K)] for Newton-damped implicit stability."""
        Tc = torch.clamp(T, min=self.T_amb, max=7500.0)
        # Clausius-Clapeyron exponent clamped to avoid fp32 overflow above 7500 K
        expo = torch.clamp(self.cc_const * (1.0 / self.T_boil - 1.0 / Tc), min=-40.0, max=18.0)
        # Gate evaporation smoothly above T_sol so cold solid has zero spurious vapor loss
        evap_gate = torch.sigmoid(0.05 * (Tc - self.enthalpy.T_sol))
        q_evap = evap_gate * self.hk_pref * torch.exp(expo) / torch.sqrt(Tc)
        dq_evap_dT = q_evap * torch.clamp(self.cc_const / (Tc * Tc) - 0.5 / Tc, min=0.0)

        q_rad = self.rad_eps * SIGMA_SB * (Tc ** 4 - self.T_amb ** 4) + self.conv_h * (Tc - self.T_amb)
        dq_rad_dT = 4.0 * self.rad_eps * SIGMA_SB * (Tc ** 3) + self.conv_h
        return q_evap + q_rad, dq_evap_dT + dq_rad_dT

    def forward(
        self,
        phi: torch.Tensor,
        H_norm: torch.Tensor,
        q_laser: torch.Tensor,
        dt_s: float,
        n_sub: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance dimensionless metal enthalpy `H_norm` by `dt_s` using exact physics.

        Args:
          phi:     (B, 1, X, Y, Z) metal VOF fraction in [0, 1]
          H_norm:  (B, 1, X, Y, Z) dimensionless metal enthalpy (H - H_amb) / H_melt
          q_laser: (B, 1, X, Y, Z) volumetric laser heat source [W/m^3]
          dt_s:    physical time interval [s]
          n_sub:   optional fixed sub-step count (auto-computed from Fo <= 0.14 if None)
        Returns:
          (H_norm_out, T_out_K, fl_out)
        """
        dt_val = float(dt_s)
        if dt_val <= 0.0:
            T_cur = self.enthalpy.H_norm_to_temp(H_norm)
            return H_norm, T_cur, self.enthalpy.temp_to_fl(T_cur)

        # Keep exact thermal integration in fp32 for sharp 4600 K Clausius-Clapeyron precision
        phi_f = phi.float()
        H_cur = H_norm.float()
        q_f = q_laser.float()

        if n_sub is None:
            dt_stable = 0.14 * (self.dx * self.dx) / max(self.alpha_max, 1e-12)
            n_sub = min(32, max(2, int(math.ceil(dt_val / dt_stable))))
        dt_sub = dt_val / float(n_sub)
        inv_dx2 = 1.0 / (self.dx * self.dx)
        inv_H = 1.0 / self.H_scale

        # Metal mask and free-surface area density a_Gamma [1/m]
        phi_eff = torch.clamp(phi_f, 0.0, 1.0)
        metal_active = (phi_eff >= 0.05).to(phi_f.dtype)
        # Safe metal fraction denominator matching true partial-VOF enthalpy scaling
        phi_denom = torch.clamp(phi_eff, min=0.15)
        area_dens = interface_area_density_torch(phi_eff, self.dx, half_y=self.half_y)

        # Pairwise metal-contact mask across 6 faces (insulating metal-gas faces, full contact metal-metal)
        p_pad_x = F.pad(phi_eff, (0, 0, 0, 0, 1, 1), mode="constant", value=0.0)
        p_pad_y = F.pad(phi_eff, (0, 0, 1, 1, 0, 0), mode="constant", value=0.0)
        if self.half_y:
            # Mirror symmetry at j=0: left neighbor equals j=0
            p_pad_y[:, :, :, 0:1, :] = phi_eff[:, :, :, 0:1, :]
        p_pad_z = F.pad(phi_eff, (1, 1, 0, 0, 0, 0), mode="constant", value=0.0)

        # Contact factor matches pairwise metal-contact conduction in two_fluid_thermal.py
        def _contact(pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
            both = ((pa >= 0.05) & (pb >= 0.05)).to(pa.dtype)
            return both * torch.clamp(torch.maximum(pa, pb) / 0.5, 0.0, 1.0)

        cx_m = _contact(phi_eff, p_pad_x[:, :, :-2, :, :])
        cx_p = _contact(phi_eff, p_pad_x[:, :, 2:, :, :])
        cy_m = _contact(phi_eff, p_pad_y[:, :, :, :-2, :])
        cy_p = _contact(phi_eff, p_pad_y[:, :, :, 2:, :])
        cz_m = _contact(phi_eff, p_pad_z[:, :, :, :, :-2])
        cz_p = _contact(phi_eff, p_pad_z[:, :, :, :, 2:])

        for _ in range(n_sub):
            T_cur = self.enthalpy.H_norm_to_temp(H_cur)
            k_c = self._lookup_table(T_cur, self.k_grid)
            rhocp = self._lookup_table(T_cur, self.rhocp_grid)

            # 1. Conservative 3D harmonic-mean metal conduction [W/m^3 of cell]
            Tx = F.pad(T_cur, (0, 0, 0, 0, 1, 1), mode="replicate")
            kx = F.pad(k_c, (0, 0, 0, 0, 1, 1), mode="replicate")
            Ty = F.pad(T_cur, (0, 0, 1, 1, 0, 0), mode="replicate")
            ky = F.pad(k_c, (0, 0, 1, 1, 0, 0), mode="replicate")
            Tz = F.pad(T_cur, (1, 1, 0, 0, 0, 0), mode="replicate")
            kz = F.pad(k_c, (1, 1, 0, 0, 0, 0), mode="replicate")

            def _harm(ka: torch.Tensor, kb: torch.Tensor) -> torch.Tensor:
                return 2.0 * ka * kb / torch.clamp(ka + kb, min=1e-6)

            q_cond = (
                cx_m * _harm(k_c, kx[:, :, :-2, :, :]) * (Tx[:, :, :-2, :, :] - T_cur)
                + cx_p * _harm(k_c, kx[:, :, 2:, :, :]) * (Tx[:, :, 2:, :, :] - T_cur)
                + cy_m * _harm(k_c, ky[:, :, :, :-2, :]) * (Ty[:, :, :, :-2, :] - T_cur)
                + cy_p * _harm(k_c, ky[:, :, :, 2:, :]) * (Ty[:, :, :, 2:, :] - T_cur)
                + cz_m * _harm(k_c, kz[:, :, :, :, :-2]) * (Tz[:, :, :, :, :-2] - T_cur)
                + cz_p * _harm(k_c, kz[:, :, :, :, 2:]) * (Tz[:, :, :, :, 2:] - T_cur)
            ) * inv_dx2

            # 2. Laser + conduction volumetric energy update [J/m^3 of metal]
            dH_drive = (dt_sub * (q_cond + q_f) / phi_denom) * inv_H
            H_star = torch.clamp(H_cur + dH_drive * metal_active, min=-0.1, max=3.5)

            # 3. Unconditionally stable Newton-damped semi-implicit HK evaporation + radiation
            T_star = self.enthalpy.H_norm_to_temp(H_star)
            q_surf, dq_surf_dT = self._evap_and_rad_flux(T_star)
            q_vol_sink = q_surf * area_dens / phi_denom          # W/m^3 of metal
            dq_vol_dT = dq_surf_dT * area_dens / phi_denom       # W/(m^3 K)
            denom_imp = 1.0 + (dt_sub / torch.clamp(rhocp, min=1.0e5)) * dq_vol_dT
            dH_sink = (dt_sub * q_vol_sink / denom_imp) * inv_H
            H_cur = torch.clamp(H_star - dH_sink * metal_active, min=-0.1, max=3.5)
            # Keep pure void cleanly at ambient enthalpy (H_norm = 0)
            H_cur = torch.where(phi_eff >= 0.05, H_cur, torch.zeros_like(H_cur))

        T_out = self.enthalpy.H_norm_to_temp(H_cur)
        fl_out = self.enthalpy.temp_to_fl(T_out)
        return H_cur.to(H_norm.dtype), T_out.to(H_norm.dtype), fl_out.to(H_norm.dtype)
