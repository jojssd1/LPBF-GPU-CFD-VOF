"""Physics-constrained multi-objective loss for OS-GeoTransolver (Scheme A).

Combines:
  1. Narrow-band interface-weighted SDF loss (10x weight on |sdf| <= 2 cells)
  2. Sharp keyhole/pore dual-phase Soft-Dice loss on phi & (1 - phi) in interface band
  3. Metal-masked enthalpy loss (3x extra weight on molten/keyhole cells)
  4. Differentiable window global enthalpy conservation residual
  5. Liquid-masked velocity loss
  6. Exact 3D central-difference discrete divergence-free penalty div_h(u) = 0
     inside interior molten liquid cells (respecting half-Y symmetry at j=0)
  7. Frozen-region stability penalty preventing cold substrate / powder creep
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def discrete_divergence_3d(
    u: torch.Tensor,
    half_y: bool = True,
) -> torch.Tensor:
    """Exact 2nd-order central-difference cell divergence on a uniform grid
    (dimensionless cell-spacing units, i.e. dx * div(u)).

    Args:
      u: (B, 3, X, Y, Z) dimensionless velocity field (u_x, u_y, u_z)
      half_y: if True, applies mirror symmetry at j=0 (u_y mirrored odd across y=0)
    Returns:
      div: (B, 1, X, Y, Z) discrete divergence (valid on interior; 0 on outer boundary)
    """
    ux = u[:, 0:1]
    uy = u[:, 1:2]
    uz = u[:, 2:3]

    div = torch.zeros_like(ux)
    # Central difference in x, z on interior [1:-1]
    dux = 0.5 * (ux[:, :, 2:, :, :] - ux[:, :, :-2, :, :])
    duz = 0.5 * (uz[:, :, :, :, 2:] - uz[:, :, :, :, :-2])

    if uy.shape[3] >= 3:
        duy_int = 0.5 * (uy[:, :, :, 2:, :] - uy[:, :, :, :-2, :])
        div[:, :, 1:-1, 1:-1, 1:-1] = dux[:, :, :, 1:-1, 1:-1] + duy_int[:, :, 1:-1, :, 1:-1] + duz[:, :, 1:-1, 1:-1, :]
        if half_y:
            # Mirror cell j=-1 has u_y(-1) = -u_y(0) -> (u_y(1) - (-u_y(0))) / 2 = 0.5*(u_y(1) + u_y(0))
            duy_0 = 0.5 * (uy[:, :, :, 1:2, :] + uy[:, :, :, 0:1, :])
            div[:, :, 1:-1, 0:1, 1:-1] = dux[:, :, :, 0:1, 1:-1] + duy_0[:, :, 1:-1, :, 1:-1] + duz[:, :, 1:-1, 0:1, :]
    return div


def _interior_liquid_mask(phi: torch.Tensor, fl: torch.Tensor, half_y: bool = True) -> torch.Tensor:
    """Erode (phi > 0.85 & fl > 0.5) by 1 cell so central-difference div(u) is
    evaluated strictly inside bulk incompressible liquid (away from free surface)."""
    liq = ((phi > 0.85) & (fl > 0.50)).to(phi.dtype)
    if half_y:
        # Mirror j=0 before 3x3x3 min-pooling so centerline bulk liquid is preserved
        liq_pad = F.pad(liq, (0, 0, 1, 0, 0, 0), mode="replicate")
        eroded = -F.max_pool3d(-liq_pad, kernel_size=3, stride=1, padding=1)
        eroded = eroded[:, :, :, 1:, :]
    else:
        eroded = -F.max_pool3d(-liq, kernel_size=3, stride=1, padding=1)
    # Zero out outer box boundary layers where central diff is not computed
    mask = torch.zeros_like(eroded)
    if half_y:
        mask[:, :, 1:-1, :-1, 1:-1] = eroded[:, :, 1:-1, :-1, 1:-1]
    else:
        mask[:, :, 1:-1, 1:-1, 1:-1] = eroded[:, :, 1:-1, 1:-1, 1:-1]
    return mask


class OSGeoTransolverLoss(nn.Module):
    """Multi-physics loss for Scheme-A OS-GeoTransolver single-step and pushforward training."""

    def __init__(
        self,
        w_sdf: float = 2.0,
        w_dice: float = 1.0,
        w_enthalpy: float = 2.0,
        w_energy_cons: float = 0.25,
        w_velocity: float = 1.0,
        w_div: float = 0.20,
        w_freeze: float = 0.50,
        iface_band: float = 2.0,
        iface_weight: float = 8.0,
        half_y: bool = True,
    ):
        super().__init__()
        self.w_sdf = float(w_sdf)
        self.w_dice = float(w_dice)
        self.w_enthalpy = float(w_enthalpy)
        self.w_energy_cons = float(w_energy_cons)
        self.w_velocity = float(w_velocity)
        self.w_div = float(w_div)
        self.w_freeze = float(w_freeze)
        self.iface_band = float(iface_band)
        self.iface_weight = float(iface_weight)
        self.half_y = bool(half_y)

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        freeze_cold_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute weighted multi-physics loss and per-term diagnostics.

        Expected target keys:
          sdf_gt:    (B, 1, X, Y, Z)
          phi_gt:    (B, 1, X, Y, Z)
          H_norm_gt: (B, 1, X, Y, Z)
          fl_gt:     (B, 1, X, Y, Z)
          u_norm_gt: (B, 3, X, Y, Z)
        """
        sdf_pred = pred["sdf_next"]
        phi_pred = pred["phi_next"]
        H_pred = pred["H_norm_next"]
        u_pred = pred["u_norm_next"]

        sdf_gt = target["sdf_gt"]
        phi_gt = target["phi_gt"]
        H_gt = target["H_norm_gt"]
        fl_gt = target["fl_gt"]
        u_gt = target["u_norm_gt"]

        # 1. Narrow-band interface-weighted SDF loss
        in_iface = (sdf_gt.abs() <= self.iface_band).to(sdf_pred.dtype)
        w_s = 1.0 + self.iface_weight * in_iface
        l_sdf = (F.smooth_l1_loss(sdf_pred, sdf_gt, reduction="none", beta=0.25) * w_s).sum() / w_s.sum().clamp_min(1.0)

        # 2. Dual-phase (metal + keyhole/pore void) Soft-Dice loss inside narrow band
        band_m = (sdf_gt.abs() <= (self.iface_band + 1.0)).to(phi_pred.dtype)
        eps = 1e-4
        p_m = phi_pred * band_m
        g_m = phi_gt * band_m
        dice_metal = 1.0 - (2.0 * (p_m * g_m).sum(dim=(1, 2, 3, 4)) + eps) / (
            p_m.sum(dim=(1, 2, 3, 4)) + g_m.sum(dim=(1, 2, 3, 4)) + eps
        )
        p_v = (1.0 - phi_pred) * band_m
        g_v = (1.0 - phi_gt) * band_m
        dice_void = 1.0 - (2.0 * (p_v * g_v).sum(dim=(1, 2, 3, 4)) + eps) / (
            p_v.sum(dim=(1, 2, 3, 4)) + g_v.sum(dim=(1, 2, 3, 4)) + eps
        )
        l_dice = 0.5 * (dice_metal.mean() + dice_void.mean())

        # 3. Metal-masked enthalpy loss (upweight molten & keyhole hot region)
        metal_w = 0.1 + 0.9 * (phi_gt > 0.25).to(H_pred.dtype)
        hot_w = 1.0 + 3.0 * ((phi_gt > 0.25) & (H_gt > 0.5)).to(H_pred.dtype)
        w_h = metal_w * hot_w
        l_H = (F.smooth_l1_loss(H_pred, H_gt, reduction="none", beta=0.1) * w_h).sum() / w_h.sum().clamp_min(1.0)

        # 4. Window global metal enthalpy conservation loss
        e_pred = (phi_pred * H_pred).sum(dim=(1, 2, 3, 4))
        e_gt = (phi_gt * H_gt).sum(dim=(1, 2, 3, 4))
        e_scale = phi_gt.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
        l_e_cons = F.smooth_l1_loss(e_pred / e_scale, e_gt / e_scale, beta=0.05)

        # 5. Liquid-masked velocity loss
        liq_w = 0.05 + 0.95 * ((phi_gt > 0.5) & (fl_gt > 0.25)).to(u_pred.dtype)
        w_u = liq_w.expand_as(u_pred)
        l_u = (F.smooth_l1_loss(u_pred, u_gt, reduction="none", beta=0.5) * w_u).sum() / w_u.sum().clamp_min(1.0)

        # 6. Exact 3D discrete divergence-free loss inside interior molten metal
        int_liq = _interior_liquid_mask(phi_gt, fl_gt, half_y=self.half_y)
        div_u = discrete_divergence_3d(u_pred, half_y=self.half_y)
        n_int = int_liq.sum()
        if n_int.item() > 0.5:
            l_div = ((div_u ** 2) * int_liq).sum() / n_int.clamp_min(1.0)
        else:
            l_div = div_u.sum() * 0.0

        # 7. Cold solid / undisturbed powder stability loss
        if freeze_cold_mask is not None and freeze_cold_mask.sum().item() > 0.5:
            fm = freeze_cold_mask
            l_freeze_s = (pred["delta_sdf"].abs() * fm).sum() / fm.sum().clamp_min(1.0)
            l_freeze_u = (u_pred.abs() * fm).sum() / (3.0 * fm.sum().clamp_min(1.0))
            l_freeze = l_freeze_s + l_freeze_u
        else:
            l_freeze = sdf_pred.sum() * 0.0

        total = (
            self.w_sdf * l_sdf
            + self.w_dice * l_dice
            + self.w_enthalpy * l_H
            + self.w_energy_cons * l_e_cons
            + self.w_velocity * l_u
            + self.w_div * l_div
            + self.w_freeze * l_freeze
        )

        metrics = {
            "total": float(total.detach().item()),
            "sdf": float(l_sdf.detach().item()),
            "dice": float(l_dice.detach().item()),
            "H": float(l_H.detach().item()),
            "E_cons": float(l_e_cons.detach().item()),
            "u": float(l_u.detach().item()),
            "div": float(l_div.detach().item()),
            "freeze": float(l_freeze.detach().item()),
        }
        return total, metrics
