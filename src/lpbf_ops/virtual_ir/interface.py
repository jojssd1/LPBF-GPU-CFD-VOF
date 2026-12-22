"""PLIC surface reconstruction, metal-side temperature & geometry audit (R0)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage

from lpbf_ops.plic import plic_alpha, plic_normal


@dataclass
class InterfaceGeometry:
    """Per-grid PLIC geometry & metal-side thermal field for ray tracing."""
    shape: tuple[int, int, int]
    dx: float
    dy: float
    dz: float
    phi: np.ndarray                 # (nx, ny, nz) clamped [0, 1]
    fl: np.ndarray                  # (nx, ny, nz) clamped [0, 1]
    T_metal: np.ndarray             # (nx, ny, nz) strictly metal-side T (NaN where no metal)
    T_nearest_metal: np.ndarray     # (nx, ny, nz) nearest-metal baseline for audit
    valid_metal_mask: np.ndarray    # bool (nx, ny, nz): True if cell or 26-neighbor has metal
    fallback_mask: np.ndarray       # bool (nx, ny, nz): mixed cell fell back to box/nearest
    normal_out: np.ndarray          # (nx, ny, nz, 3) outward unit normal (metal -> gas)
    alpha: np.ndarray               # (nx, ny, nz) PLIC plane offset in unit-cell coords [0,1]^3
    is_mixed: np.ndarray            # bool (nx, ny, nz): 0 < phi < 1
    z_ref_m: float                  # undisturbed far-field reference surface height [m]


def reconstruct_metal_side_temperature(
    phi: np.ndarray,
    T_raw: np.ndarray,
    *,
    phi_metal_thr: float = 0.05,
    mode: str = "metal_side",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct interface temperature strictly from the metal side.

    Pure gas cells (phi <= 0) NEVER contribute to interface temperatures.
    Returns (T_metal, T_nearest_metal, valid_mask, fallback_mask).
    """
    nx, ny, nz = phi.shape
    phi_c = np.clip(phi, 0.0, 1.0)
    solid_metal = (phi_c >= 0.5) & np.isfinite(T_raw)
    any_metal = (phi_c > 0.0) & np.isfinite(T_raw)

    T_nearest = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    T_out = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    valid = any_metal.copy()
    fallback = np.zeros((nx, ny, nz), dtype=bool)

    # Full/bulk metal cells directly retain their own temperature
    T_out[any_metal] = T_raw[any_metal]
    T_nearest[solid_metal] = T_raw[solid_metal]

    # For mixed cells below solid threshold, build metal-weighted one-sided average
    # from neighboring cells with phi >= 0.5 (never pure gas!).
    w_src = np.where(solid_metal, phi_c, 0.0)
    tw_src = np.where(solid_metal, phi_c * T_raw, 0.0)
    k3 = np.ones((3, 3, 3), dtype=np.float64)
    w_sum = ndimage.convolve(w_src, k3, mode="nearest")
    tw_sum = ndimage.convolve(tw_src, k3, mode="nearest")
    has_nb = w_sum > 1.0e-12

    if mode == "nearest_metal":
        # Prefer own temperature only if phi >= 0.5; otherwise nearest phi >= 0.5 neighbor
        if np.any(solid_metal):
            _, idx = ndimage.distance_transform_edt(~solid_metal, return_indices=True)
            T_nn = T_raw[tuple(idx)]
            need = any_metal & ~solid_metal
            T_out[need] = T_nn[need]
            T_nearest[need] = T_nn[need]
            fallback[need] = True
        return T_out, T_nearest, valid, fallback

    # One-sided weighted metal-side temperature for thin mixed cells (0 < phi < 0.5)
    thin = (phi_c > 0.0) & (phi_c < 0.5)
    use_nb = thin & has_nb
    T_out[use_nb] = tw_sum[use_nb] / w_sum[use_nb]
    T_nearest[use_nb] = T_out[use_nb]
    # Also fill isolated thin cells with their own value and mark fallback
    iso = thin & ~has_nb & any_metal
    T_out[iso] = T_raw[iso]
    T_nearest[iso] = T_raw[iso]
    fallback[iso] = True
    # Fill missing nearest-metal baseline for cells where phi >= 0.5
    missing_nn = any_metal & ~np.isfinite(T_nearest)
    T_nearest[missing_nn] = T_raw[missing_nn]
    # Mixed cells below phi_metal_thr that relied on neighbors are tagged for audit
    fallback[thin & (phi_c < phi_metal_thr)] = True
    return T_out, T_nearest, valid, fallback


def build_interface_geometry(
    phi_raw: np.ndarray,
    fl_raw: np.ndarray | None,
    T_raw: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    *,
    temp_mode: str = "metal_side",
    flatten_surface: bool = False,
    z_ref_override_m: float | None = None,
    margin_m: float = 40.0e-6,
) -> InterfaceGeometry:
    """Reconstruct PLIC planes (outward normal metal->gas) and metal-side temperature."""
    phi = np.clip(np.asarray(phi_raw, dtype=np.float64), 0.0, 1.0)
    if fl_raw is None:
        fl = np.zeros_like(phi)
    else:
        fl = np.clip(np.asarray(fl_raw, dtype=np.float64), 0.0, 1.0)
    T_arr = np.asarray(T_raw, dtype=np.float64)
    nx, ny, nz = phi.shape

    z_ref = float(z_ref_override_m) if z_ref_override_m is not None else estimate_reference_surface_m(
        phi, dx, dy, dz, margin_m=margin_m
    )

    if flatten_surface:
        # Flat-plane control experiment: preserve column metal height at z_ref,
        # mapping top visible metal temperature & liquid fraction onto the flat plane.
        phi_flat = np.zeros_like(phi)
        T_flat = T_arr.copy()
        fl_flat = fl.copy()
        k_top = int(np.clip(round(z_ref / dz) - 1, 0, nz - 1))
        phi_flat[:, :, : k_top + 1] = 1.0
        # Pull top-most metal cell (phi >= 0.5) properties onto flat top layer
        has_m = phi >= 0.5
        k_idx = np.broadcast_to(np.arange(nz)[None, None, :], (nx, ny, nz))
        top_k = np.max(np.where(has_m, k_idx, -1), axis=2)
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        ok = top_k >= 0
        T_flat[ii[ok], jj[ok], k_top] = T_arr[ii[ok], jj[ok], top_k[ok]]
        fl_flat[ii[ok], jj[ok], k_top] = fl[ii[ok], jj[ok], top_k[ok]]
        phi = phi_flat
        T_arr = T_flat
        fl = fl_flat

    # Reuse repository's exact Youngs/PLIC normal & offset convention.
    # In lpbf_ops.plic, metal occupies n . x <= alpha, so n points OUTWARD (metal -> gas)!
    n_out = plic_normal(phi, dx=dx, dy=dy, dz=dz).astype(np.float64)
    # Normalize & guard zero normals on mixed cells (e.g., sharp 45-deg V-grooves or thin
    # single-layer interfaces where w=phi*(1-phi) weighted LSQ matrix is rank-deficient).
    is_mixed = (phi > 1.0e-9) & (phi < 1.0 - 1.0e-9)
    nrm_len = np.linalg.norm(n_out, axis=-1, keepdims=True)
    bad_nrm = is_mixed & (nrm_len[..., 0] < 1.0e-12)
    n_out = np.where(nrm_len > 1.0e-12, n_out / np.maximum(nrm_len, 1.0e-12), 0.0)
    if np.any(bad_nrm):
        # Fallback: standard Youngs central-difference -grad(phi) over 3x3x3 stencil
        p_pad = np.pad(phi, 1, mode="edge")
        gx = -(p_pad[2:, 1:-1, 1:-1] - p_pad[:-2, 1:-1, 1:-1]) / (2.0 * dx)
        gy = -(p_pad[1:-1, 2:, 1:-1] - p_pad[1:-1, :-2, 1:-1]) / (2.0 * dy)
        gz = -(p_pad[1:-1, 1:-1, 2:] - p_pad[1:-1, 1:-1, :-2]) / (2.0 * dz)
        g_vec = np.stack([gx, gy, gz], axis=-1)
        g_len = np.linalg.norm(g_vec, axis=-1, keepdims=True)
        g_unit = np.where(g_len > 1.0e-12, g_vec / np.maximum(g_len, 1.0e-12), np.array([0.0, 0.0, 1.0]))
        n_out[bad_nrm] = g_unit[bad_nrm]

    # Solve exact PLIC offset alpha in unit-cell coordinates [0, 1]^3
    alpha = np.zeros((nx, ny, nz), dtype=np.float64)
    mx_i, mx_j, mx_k = np.where(is_mixed)
    if mx_i.size > 0:
        for i, j, k in zip(mx_i.tolist(), mx_j.tolist(), mx_k.tolist()):
            alpha[i, j, k] = float(plic_alpha(n_out[i, j, k], float(phi[i, j, k])))

    T_metal, T_nearest, valid_m, fallback_m = reconstruct_metal_side_temperature(
        phi, T_arr, mode=temp_mode
    )
    fallback_m |= bad_nrm

    return InterfaceGeometry(
        shape=(nx, ny, nz),
        dx=float(dx),
        dy=float(dy),
        dz=float(dz),
        phi=np.ascontiguousarray(phi),
        fl=np.ascontiguousarray(fl),
        T_metal=np.ascontiguousarray(T_metal),
        T_nearest_metal=np.ascontiguousarray(T_nearest),
        valid_metal_mask=np.ascontiguousarray(valid_m),
        fallback_mask=np.ascontiguousarray(fallback_m),
        normal_out=np.ascontiguousarray(n_out),
        alpha=np.ascontiguousarray(alpha),
        is_mixed=np.ascontiguousarray(is_mixed),
        z_ref_m=z_ref,
    )


def estimate_reference_surface_m(
    phi: np.ndarray, dx: float, dy: float, dz: float, *, margin_m: float = 40.0e-6
) -> float:
    """Estimate undisturbed substrate height from far-field columns (lower quantile of top height)."""
    nx, ny, nz = phi.shape
    mx = max(2, min(nx // 6, int(round(margin_m / max(dx, 1e-12)))))
    my = max(2, min(ny // 6, int(round(margin_m / max(dy, 1e-12)))))
    col_h = np.sum(np.clip(phi, 0.0, 1.0), axis=2) * dz
    mask = np.zeros((nx, ny), dtype=bool)
    mask[:mx, :] = True
    mask[-mx:, :] = True
    mask[:, :my] = True
    mask[:, -my:] = True
    # Use the 25th percentile to exclude powder bumps while catching flat substrate
    return float(np.percentile(col_h[mask], 25))


def classify_voids_and_audit(
    phi: np.ndarray,
    fl: np.ndarray | None,
    T: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    *,
    T_liq_K: float = 1928.15,
    z_ref_m: float | None = None,
    tau: float = 0.5,
) -> dict:
    """Separate open depression, closed pores, powder gaps, spatter & summarize frame metrics."""
    nx, ny, nz = phi.shape
    phi_c = np.clip(phi, 0.0, 1.0)
    metal = phi_c >= tau
    void = ~metal
    cell_vol = dx * dy * dz

    if z_ref_m is None:
        z_ref_m = estimate_reference_surface_m(phi_c, dx, dy, dz)

    # 6-connected exterior air connected to top face z = nz - 1
    lbl_v, n_v = ndimage.label(void)
    top_labels = np.unique(lbl_v[:, :, -1])
    top_labels = top_labels[top_labels > 0]
    ext_air = np.isin(lbl_v, top_labels)
    closed_void = void & ~ext_air

    # Separate closed voids below z_ref (closed pores) vs above z_ref (inter-particle gaps)
    z_centers = (np.arange(nz) + 0.5) * dz
    sub_mask = (z_centers < z_ref_m)[None, None, :]
    closed_pores_cells = int(np.sum(closed_void & sub_mask))
    powder_gap_cells = int(np.sum(closed_void & ~sub_mask))

    # Spatter: metal connected components NOT touching the main substrate body (bottom face k=0)
    lbl_m, _ = ndimage.label(metal)
    bot_labels = np.unique(lbl_m[:, :, 0])
    bot_labels = bot_labels[bot_labels > 0]
    main_metal = np.isin(lbl_m, bot_labels)
    spatter_cells = int(np.sum(metal & ~main_metal))

    # Open depression depth below reference surface (connected to exterior air!)
    # Use the deepest exterior-air voxel beneath z_ref_m
    ext_below = ext_air & sub_mask
    if np.any(ext_below):
        k_dep = np.min(np.where(ext_below)[2])
        z_dep_min = (k_dep + 0.5) * dz
        depression_depth_um = max(0.0, (z_ref_m - z_dep_min) * 1.0e6)
        # Opening width at z_ref layer
        k_ref = int(np.clip(round(z_ref_m / dz) - 1, 0, nz - 1))
        open_cols = np.any(ext_below[:, :, : k_ref + 1], axis=2)
        if np.any(open_cols):
            ys = np.where(open_cols)[1]
            opening_width_um = float((ys.max() - ys.min() + 1) * dy * 1.0e6)
        else:
            opening_width_um = 0.0
    else:
        depression_depth_um = 0.0
        opening_width_um = 0.0

    # Metallographic melt depth (T >= T_liq & main_metal)
    melted = main_metal & (T >= T_liq_K)
    if np.any(melted):
        k_melt_min = int(np.min(np.where(melted)[2]))
        melt_depth_um = max(0.0, (z_ref_m - (k_melt_min + 0.5) * dz) * 1.0e6)
    else:
        melt_depth_um = 0.0

    fl_arr = np.clip(fl, 0.0, 1.0) if fl is not None else np.zeros_like(phi_c)
    liquid_vol_mm3 = float(np.sum(phi_c * fl_arr) * cell_vol * 1.0e9)
    metal_vol_mm3 = float(np.sum(phi_c) * cell_vol * 1.0e9)
    T_metal_vals = T[metal & np.isfinite(T)]
    T_peak_all = float(np.nanmax(T)) if np.any(np.isfinite(T)) else float("nan")
    T_peak_metal = float(np.max(T_metal_vals)) if T_metal_vals.size > 0 else float("nan")

    # Top visible surface temperature (highest metal voxel in each column)
    k_idx = np.broadcast_to(np.arange(nz)[None, None, :], (nx, ny, nz))
    top_k = np.max(np.where(metal, k_idx, -1), axis=2)
    vis_ok = top_k >= 0
    if np.any(vis_ok):
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        vis_T = T[ii[vis_ok], jj[vis_ok], top_k[vis_ok]]
        T_vis_max = float(np.nanmax(vis_T))
        T_vis_p95 = float(np.nanpercentile(vis_T, 95))
    else:
        T_vis_max = float("nan")
        T_vis_p95 = float("nan")

    return {
        "z_ref_um": round(z_ref_m * 1.0e6, 3),
        "metal_vol_mm3": round(metal_vol_mm3, 6),
        "liquid_vol_mm3": round(liquid_vol_mm3, 6),
        "T_peak_all_K": round(T_peak_all, 2),
        "T_peak_metal_K": round(T_peak_metal, 2),
        "T_visible_max_K": round(T_vis_max, 2),
        "T_visible_p95_K": round(T_vis_p95, 2),
        "depression_depth_um": round(depression_depth_um, 2),
        "opening_width_um": round(opening_width_um, 2),
        "melt_depth_um": round(melt_depth_um, 2),
        "closed_pore_cells": closed_pores_cells,
        "powder_gap_cells": powder_gap_cells,
        "spatter_cells": spatter_cells,
        "n_valid_pixels": int(np.sum(vis_ok)),
    }
