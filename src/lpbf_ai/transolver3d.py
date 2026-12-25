"""OS-GeoTransolver3D (Scheme A: Narrow-Band SDF + Enthalpy + Velocity).

Combines:
  1. Geometry-Aware Local 3D ResConv Stem (full-resolution sharp interface & powder
     skip features + stride-2 patch token embedding -> ~28k tokens on 64x32x112).
  2. Transolver++ Eidetic Physics-Attention Blocks (Wu et al. ICML 2024 / 2025):
     adaptively partitions N mesh tokens into M learnable physical-state slices
     (e.g., boiling keyhole front wall, bottom thin film, rear melt pool, mushy zone,
     powder bed) with O(N*M*d) linear complexity + FiLM dimensionless process conditioning.
  3. Full-resolution Decoder with Scheme-A physics-constrained output head:
       - Narrow-band SDF increment delta_s (gated to mobile melt/interface region)
       - Normalized metal enthalpy increment delta_H_norm
       - Normalized cell-centered velocity (u_x, u_y, u_z)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import sdf_to_phi_torch, volume_conserving_shift_sdf


class ResBlock3D(nn.Module):
    """Lightweight GroupNorm-SiLU 3D residual block preserving sharp local geometry."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        g_out = min(8, c_out)
        while c_out % g_out != 0 and g_out > 1:
            g_out -= 1
        self.conv1 = nn.Conv3d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_out, c_out)
        self.conv2 = nn.Conv3d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_out, c_out)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Conv3d(c_in, c_out, kernel_size=1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class EideticPhysicsAttention(nn.Module):
    """Transolver++ Eidetic Physics-Attention with O(N * M * d) linear complexity.

    Projects N spatial tokens onto M learnable physical-state slices using temperature-
    sharpened soft assignment weights (eidetic states), computes full global multi-head
    attention across the M physical states, and deslices back to N spatial tokens.
    """

    def __init__(self, dim: int, heads: int = 4, n_slices: int = 64, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.dim_head = dim // heads
        self.n_slices = n_slices
        self.scale = self.dim_head ** -0.5

        # Local feature projection + eidetic slice assignment logits
        self.in_proj_x = nn.Linear(dim, dim)
        self.in_proj_fx = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.dim_head, n_slices)
        # Learnable per-head temperature (clamped positive) for crisp eidetic slicing
        self.log_temp = nn.Parameter(torch.zeros(1, heads, 1, 1))
        nn.init.orthogonal_(self.slice_proj.weight)

        # Global attention over the M physical-state slice tokens
        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        B, N, C = x.shape
        H, Dh, M = self.heads, self.dim_head, self.n_slices

        x_mid = self.in_proj_x(x).view(B, N, H, Dh).transpose(1, 2)    # (B, H, N, Dh)
        fx_mid = self.in_proj_fx(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)

        # (1) Eidetic Slice: N spatial points -> M physical states
        temp = torch.exp(self.log_temp).clamp(min=0.25, max=4.0)
        logits = self.slice_proj(x_mid) / temp                         # (B, H, N, M)
        slice_weights = F.softmax(logits, dim=-1)                      # (B, H, N, M)
        slice_norm = slice_weights.sum(dim=2, keepdim=True).clamp_min(1e-5)  # (B, H, 1, M)
        # Weighted average into M physical-state tokens: (B, H, M, Dh)
        slice_tokens = torch.matmul(slice_weights.transpose(-1, -2), fx_mid) / slice_norm.transpose(-1, -2)

        # (2) Global Physics Interaction across M slices: O(M^2 * Dh)
        q = self.to_q(slice_tokens)
        k = self.to_k(slice_tokens)
        v = self.to_v(slice_tokens)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        out_slices = torch.matmul(attn, v)                             # (B, H, M, Dh)

        # (3) Deslice: M physical states -> N spatial points
        out = torch.matmul(slice_weights, out_slices)                  # (B, H, N, Dh)
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        return self.to_out(out)


class ConditionedTransolverBlock(nn.Module):
    """Transolver++ block with adaLN-Zero FiLM conditioning on dimensionless process vector."""

    def __init__(self, dim: int, cond_dim: int, heads: int = 4, n_slices: int = 64, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = EideticPhysicsAttention(dim, heads=heads, n_slices=n_slices)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )
        # adaLN-Zero modulation: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C), cond_emb: (B, cond_dim)
        s1, g1, a1, s2, g2, a2 = self.ada(cond_emb).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + g1) + s1
        x = x + a1 * self.attn(h1)
        h2 = self.norm2(x) * (1.0 + g2) + s2
        x = x + a2 * self.mlp(h2)
        return x


class OSGeoTransolver3D(nn.Module):
    """Optics-Split GeoTransolver 3D (Scheme A: Narrow-Band SDF + Enthalpy + Velocity).

    Input:
      x:    (B, in_ch=16, wx, wy, wz) dimensionless beam-centered features
      cond: (B, cond_in=6) dimensionless process condition scalars
    Output dict:
      sdf_next:    (B, 1, wx, wy, wz) updated narrow-band SDF [cells]
      phi_next:    (B, 1, wx, wy, wz) sharp differentiable VOF fraction in (0, 1)
      delta_sdf:   (B, 1, wx, wy, wz) predicted SDF increment [cells]
      H_norm_next: (B, 1, wx, wy, wz) updated dimensionless metal enthalpy
      delta_H:     (B, 1, wx, wy, wz) predicted dimensionless enthalpy increment
      u_norm_next: (B, 3, wx, wy, wz) predicted dimensionless cell velocity
    """

    def __init__(
        self,
        in_ch: int = 16,
        cond_in: int = 6,
        stem_ch: int = 32,
        dim: int = 128,
        depth: int = 6,
        heads: int = 4,
        n_slices: int = 64,
        sdf_band_cells: float = 4.0,
        sdf_sharpness: float = 3.0,
    ):
        super().__init__()
        self.sdf_band_cells = float(sdf_band_cells)
        self.sdf_sharpness = float(sdf_sharpness)

        # Geometry-aware local encoder (full-res sharp boundary stem + stride-2 token grid)
        self.stem_full = ResBlock3D(in_ch, stem_ch, stride=1)
        self.stem_down = ResBlock3D(stem_ch, dim, stride=2)
        # Local 3D geometric context mixing at token scale
        self.token_geo_conv = ResBlock3D(dim, dim, stride=1)

        # Process condition encoder
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # Transolver++ global Physics-Attention backbone
        self.blocks = nn.ModuleList([
            ConditionedTransolverBlock(dim=dim, cond_dim=dim, heads=heads, n_slices=n_slices)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim)

        # Full-resolution decoder fusing global physics slices + sharp local geometry skip
        self.dec_fuse = ResBlock3D(dim + stem_ch, stem_ch * 2, stride=1)
        self.dec_refine = ResBlock3D(stem_ch * 2, stem_ch, stride=1)

        # Separate physics heads (zero-initialized residual weights for stable rollout start)
        self.head_dsdf = nn.Conv3d(stem_ch, 1, kernel_size=1)
        self.head_dH = nn.Conv3d(stem_ch, 1, kernel_size=1)
        self.head_du = nn.Conv3d(stem_ch, 3, kernel_size=1)
        for head in (self.head_dsdf, self.head_dH, self.head_du):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        enforce_volume: bool = False,
        target_vol: torch.Tensor | None = None,
        freeze_cold_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, _, wx, wy, wz = x.shape

        # Base states extracted from canonical input channels
        sdf_in = x[:, 1:2] * self.sdf_band_cells     # cells in [-B, +B]
        H_in = x[:, 9:10]                            # dimensionless enthalpy
        u_in = x[:, 10:13]                           # dimensionless velocity

        # 1. Geometry-aware local encoding
        f_full = self.stem_full(x)                   # (B, stem_ch, wx, wy, wz)
        f_tok = self.token_geo_conv(self.stem_down(f_full))  # (B, dim, tx, ty, tz)
        tx, ty, tz = f_tok.shape[2:]

        # 2. Transolver++ Physics-Attention over N = tx*ty*tz spatial tokens
        tokens = f_tok.flatten(2).transpose(1, 2)    # (B, N, dim)
        cond_emb = self.cond_mlp(cond)               # (B, dim)
        for blk in self.blocks:
            tokens = blk(tokens, cond_emb)
        tokens = self.final_norm(tokens)
        f_global = tokens.transpose(1, 2).view(B, -1, tx, ty, tz)

        # 3. Upsample + fuse with full-resolution sharp local geometry skip
        f_up = F.interpolate(f_global, size=(wx, wy, wz), mode="trilinear", align_corners=False)
        h_dec = self.dec_refine(self.dec_fuse(torch.cat([f_up, f_full], dim=1)))

        # 4. Scheme A physical residual updates
        raw_dsdf = self.head_dsdf(h_dec)
        # Bound per-macro-step SDF displacement to prevent unphysical jumps
        delta_sdf = self.sdf_band_cells * torch.tanh(raw_dsdf / self.sdf_band_cells)
        delta_H = self.head_dH(h_dec)
        delta_u = self.head_du(h_dec)

        # Optional frozen solid substrate / cold undisturbed powder mobility mask (1 = mobile, 0 = frozen)
        if freeze_cold_mask is not None:
            mobile = 1.0 - freeze_cold_mask
            delta_sdf = delta_sdf * mobile
            delta_u = delta_u * mobile
        else:
            mobile = torch.ones_like(sdf_in)

        sdf_next = torch.clamp(sdf_in + delta_sdf, -self.sdf_band_cells, self.sdf_band_cells)
        if enforce_volume and target_vol is not None:
            sdf_next = volume_conserving_shift_sdf(
                sdf_next, target_vol, mobile,
                sharpness=self.sdf_sharpness, band_cells=self.sdf_band_cells,
            )

        phi_next = sdf_to_phi_torch(sdf_next, sharpness=self.sdf_sharpness)
        if freeze_cold_mask is not None:
            phi_next = torch.where(freeze_cold_mask > 0.5, x[:, 0:1], phi_next)
        H_norm_next = torch.clamp(H_in + delta_H, min=-0.2)
        u_norm_next = u_in + delta_u

        return {
            "sdf_next": sdf_next,
            "phi_next": phi_next,
            "delta_sdf": delta_sdf,
            "H_norm_next": H_norm_next,
            "delta_H": delta_H,
            "u_norm_next": u_norm_next,
        }


class UNet3DBaseline(nn.Module):
    """Lightweight 3D U-Net baseline sharing the exact same Scheme-A SDF/Enthalpy/Velocity
    head and FiLM conditioning as OSGeoTransolver3D for controlled architecture ablations."""

    def __init__(
        self,
        in_ch: int = 16,
        cond_in: int = 6,
        base_ch: int = 32,
        sdf_band_cells: float = 4.0,
        sdf_sharpness: float = 3.0,
    ):
        super().__init__()
        self.sdf_band_cells = float(sdf_band_cells)
        self.sdf_sharpness = float(sdf_sharpness)
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.enc1 = ResBlock3D(in_ch, c1, stride=1)
        self.enc2 = ResBlock3D(c1, c2, stride=2)
        self.enc3 = ResBlock3D(c2, c3, stride=2)
        self.bot = ResBlock3D(c3, c3, stride=1)
        self.cond_proj = nn.Sequential(nn.Linear(cond_in, c3 * 2), nn.SiLU(), nn.Linear(c3 * 2, c3 * 2))

        self.dec2 = ResBlock3D(c3 + c2, c2, stride=1)
        self.dec1 = ResBlock3D(c2 + c1, c1, stride=1)

        self.head_dsdf = nn.Conv3d(c1, 1, kernel_size=1)
        self.head_dH = nn.Conv3d(c1, 1, kernel_size=1)
        self.head_du = nn.Conv3d(c1, 3, kernel_size=1)
        for head in (self.head_dsdf, self.head_dH, self.head_du):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        enforce_volume: bool = False,
        target_vol: torch.Tensor | None = None,
        freeze_cold_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        sdf_in = x[:, 1:2] * self.sdf_band_cells
        H_in = x[:, 9:10]
        u_in = x[:, 10:13]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        gamma, beta = self.cond_proj(cond).chunk(2, dim=-1)
        b = self.bot(e3) * (1.0 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]

        u2 = F.interpolate(b, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        delta_sdf = self.sdf_band_cells * torch.tanh(self.head_dsdf(d1) / self.sdf_band_cells)
        delta_H = self.head_dH(d1)
        delta_u = self.head_du(d1)

        if freeze_cold_mask is not None:
            mobile = 1.0 - freeze_cold_mask
            delta_sdf = delta_sdf * mobile
            delta_u = delta_u * mobile
        else:
            mobile = torch.ones_like(sdf_in)

        sdf_next = torch.clamp(sdf_in + delta_sdf, -self.sdf_band_cells, self.sdf_band_cells)
        if enforce_volume and target_vol is not None:
            sdf_next = volume_conserving_shift_sdf(
                sdf_next, target_vol, mobile,
                sharpness=self.sdf_sharpness, band_cells=self.sdf_band_cells,
            )

        phi_next = sdf_to_phi_torch(sdf_next, sharpness=self.sdf_sharpness)
        if freeze_cold_mask is not None:
            phi_next = torch.where(freeze_cold_mask > 0.5, x[:, 0:1], phi_next)
        H_norm_next = torch.clamp(H_in + delta_H, min=-0.2)
        u_norm_next = u_in + delta_u

        return {
            "sdf_next": sdf_next,
            "phi_next": phi_next,
            "delta_sdf": delta_sdf,
            "H_norm_next": H_norm_next,
            "delta_H": delta_H,
            "u_norm_next": u_norm_next,
        }
