"""R6 temperature inversion, melt-pool geometry & fixed-coordinate TAM metrics."""
from __future__ import annotations

import numpy as np

from .camera import CameraImage
from .config import EmissivityConfig, InversionConfig, SpectralConfig
from .radiometry import invert_radiance_to_temperature


def invert_camera_image(
    img: CameraImage,
    spec: SpectralConfig,
    eps_cfg: EmissivityConfig,
    *,
    eps_override: np.ndarray | float | None = None,
    exposure_s: float = 1.0,
    black_level_dl: float = 0.0,
    saturation_dl: float = 4095.0,
) -> dict[str, np.ndarray]:
    """Invert linear DL (non-saturated only!) back to apparent temperature [K].

    Saturated pixels return NaN in T_app_K and report only a lower bound in
    T_lower_bound_K (never fabricate peak temperatures!).
    """
    denom = max(img.gain_used * max(exposure_s, 1.0e-12), 1.0e-30)
    L_rec = (img.dl_post_clip - float(black_level_dl)) / denom
    L_sat = (float(saturation_dl) - float(black_level_dl)) / denom

    if eps_override is None:
        eps_use = np.full(img.shape_xy, float(eps_cfg.eps_fixed), dtype=np.float64)
    elif np.ndim(eps_override) == 0:
        eps_use = np.full(img.shape_xy, float(eps_override), dtype=np.float64)
    else:
        eps_use = np.asarray(eps_override, dtype=np.float64)

    T_app = invert_radiance_to_temperature(
        np.where(img.valid_mask & (L_rec > 0.0), L_rec, np.nan),
        eps_use,
        spec,
    )
    T_lb = np.full(img.shape_xy, np.nan, dtype=np.float64)
    if np.any(img.saturation_mask):
        T_lb[img.saturation_mask] = invert_radiance_to_temperature(
            np.full(int(np.sum(img.saturation_mask)), max(L_sat, 1.0e-30)),
            eps_use[img.saturation_mask],
            spec,
        )
    return {"T_app_K": T_app, "T_lower_bound_K": T_lb, "L_recovered": L_rec}


def extract_surface_pool_dimensions(
    T_xy: np.ndarray,
    dx_m: float,
    dy_m: float,
    T_thr_K: float,
    *,
    beam_xy_m: tuple[float, float] | None = None,
    scan_dir: int = 1,
    above_thr_mask: np.ndarray | None = None,
) -> dict[str, float | int | str | None]:
    """Extract sub-pixel interpolated melt length (front/rear split) and surface width.

    `scan_dir` is +1 for +X scan, -1 for -X scan.
    `above_thr_mask` optionally marks saturated pixels whose temperature lower bound
    exceeds `T_thr_K`, keeping the geometric melt-pool footprint contiguous without
    fabricating any peak temperature in `T_xy`.
    """
    nx, ny = T_xy.shape
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx_m * 1.0e6
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy_m * 1.0e6
    hot = np.isfinite(T_xy) & (T_xy >= T_thr_K)
    if above_thr_mask is not None:
        hot = hot | np.asarray(above_thr_mask, dtype=bool)
    if not np.any(hot):
        return {
            "length_um": 0.0,
            "front_um": 0.0,
            "rear_um": 0.0,
            "width_um": 0.0,
            "x_min_um": None,
            "x_max_um": None,
            "n_hot_px": 0,
            "note": "no_above_threshold_pixel",
        }

    # Find row containing the beam (or peak temperature)
    if beam_xy_m is not None:
        by_um = beam_xy_m[1] * 1.0e6
        bx_um = beam_xy_m[0] * 1.0e6
        jy = int(np.clip(round(by_um / (dy_m * 1.0e6) - 0.5), 0, ny - 1))
        ix_seed = int(np.clip(round(bx_um / (dx_m * 1.0e6) - 0.5), 0, nx - 1))
    else:
        fin = np.where(np.isfinite(T_xy), T_xy, -1.0)
        ix_seed, jy = np.unravel_index(int(np.argmax(fin)), fin.shape)
        bx_um = float(xs[ix_seed])

    prof = T_xy[:, jy]
    # Select contiguous hot interval containing seed (or nearest hot pixel to seed)
    hot_row = hot[:, jy]
    if not np.any(hot_row):
        # Fallback to max-temperature row
        fin = np.where(np.isfinite(T_xy), T_xy, -1.0)
        ix_seed, jy = np.unravel_index(int(np.argmax(fin)), fin.shape)
        prof = T_xy[:, jy]
        hot_row = hot[:, jy]
        if not np.any(hot_row):
            return {"length_um": 0.0, "front_um": 0.0, "rear_um": 0.0, "width_um": 0.0,
                    "x_min_um": None, "x_max_um": None, "n_hot_px": int(np.sum(hot)), "note": "row_empty"}

    idxs = np.where(hot_row)[0]
    anchor = ix_seed if hot_row[ix_seed] else idxs[int(np.argmin(np.abs(idxs - ix_seed)))]
    lo = anchor
    while lo > 0 and hot_row[lo - 1]:
        lo -= 1
    hi = anchor
    while hi + 1 < nx and hot_row[hi + 1]:
        hi += 1

    # Linear sub-pixel threshold interpolation at leading/trailing edges
    x_lo = float(xs[lo])
    if lo > 0 and np.isfinite(prof[lo - 1]) and np.isfinite(prof[lo]) and prof[lo] != prof[lo - 1]:
        f = np.clip((T_thr_K - prof[lo - 1]) / (prof[lo] - prof[lo - 1]), 0.0, 1.0)
        x_lo = float(xs[lo - 1] + f * (xs[lo] - xs[lo - 1]))
    x_hi = float(xs[hi])
    if hi + 1 < nx and np.isfinite(prof[hi + 1]) and np.isfinite(prof[hi]) and prof[hi] != prof[hi + 1]:
        f = np.clip((T_thr_K - prof[hi]) / (prof[hi + 1] - prof[hi]), 0.0, 1.0)
        x_hi = float(xs[hi] + f * (xs[hi + 1] - xs[hi]))

    length_um = max(0.0, x_hi - x_lo)
    if scan_dir >= 0:
        front_um = max(0.0, x_hi - bx_um)
        rear_um = max(0.0, bx_um - x_lo)
    else:
        front_um = max(0.0, bx_um - x_lo)
        rear_um = max(0.0, x_hi - bx_um)

    # Instantaneous maximum surface width across X (interpolated in Y)
    max_w = 0.0
    for ix in range(lo, hi + 1):
        col = T_xy[ix, :]
        hc = hot[ix, :]
        if not np.any(hc):
            continue
        ys_h = np.where(hc)[0]
        j0, j1 = int(ys_h[0]), int(ys_h[-1])
        y_lo = float(ys[j0])
        if j0 > 0 and np.isfinite(col[j0 - 1]) and np.isfinite(col[j0]) and col[j0] != col[j0 - 1]:
            f = np.clip((T_thr_K - col[j0 - 1]) / (col[j0] - col[j0 - 1]), 0.0, 1.0)
            y_lo = float(ys[j0 - 1] + f * (ys[j0] - ys[j0 - 1]))
        y_hi = float(ys[j1])
        if j1 + 1 < ny and np.isfinite(col[j1 + 1]) and np.isfinite(col[j1]) and col[j1] != col[j1 + 1]:
            f = np.clip((T_thr_K - col[j1]) / (col[j1 + 1] - col[j1]), 0.0, 1.0)
            y_hi = float(ys[j1] + f * (ys[j1 + 1] - ys[j1]))
        max_w = max(max_w, y_hi - y_lo)

    return {
        "length_um": round(length_um, 3),
        "front_um": round(front_um, 3),
        "rear_um": round(rear_um, 3),
        "width_um": round(max_w, 3),
        "x_min_um": round(x_lo, 3),
        "x_max_um": round(x_hi, 3),
        "n_hot_px": int(np.sum(hot)),
        "note": "ok",
    }


def extract_tam_series(
    times_s: np.ndarray,
    T_series: np.ndarray,
    T_thr_K: float,
    *,
    max_reliable_dt_s: float = 40.0e-6,
    occluded_mask: np.ndarray | None = None,
) -> dict[str, float | int | bool | str]:
    """Compute Time-Above-Melt (TAM) at one fixed material coordinate.

    Tracks multiple threshold crossings, missing start/end truncation,
    occlusion and sparse temporal sampling honestly.
    """
    ts = np.asarray(times_s, dtype=np.float64)
    vals = np.asarray(T_series, dtype=np.float64)
    if ts.size < 2:
        return {"tam_us": float("nan"), "status": "insufficient_samples", "n_crossings": 0, "reliable": False}
    if occluded_mask is not None and np.any(occluded_mask):
        n_occ = int(np.sum(occluded_mask))
    else:
        n_occ = 0

    above = np.isfinite(vals) & (vals >= T_thr_K)
    if not np.any(above):
        return {"tam_us": 0.0, "status": "never_above_threshold", "n_crossings": 0, "reliable": True, "n_occluded": n_occ}

    missing_start = bool(above[0])
    missing_end = bool(above[-1])
    total_s = 0.0
    n_cross = 0
    for i in range(ts.size - 1):
        t0, t1 = float(ts[i]), float(ts[i + 1])
        v0, v1 = float(vals[i]), float(vals[i + 1])
        if not (np.isfinite(v0) and np.isfinite(v1)):
            continue
        dt = t1 - t0
        a0, a1 = (v0 >= T_thr_K), (v1 >= T_thr_K)
        if a0 and a1:
            total_s += dt
        elif a0 != a1:
            n_cross += 1
            f = (T_thr_K - v0) / (v1 - v0)
            total_s += (dt * (1.0 - f)) if a1 else (dt * f)

    gaps = np.diff(ts)
    sparse = bool(np.max(gaps) > max_reliable_dt_s)
    status = "ok"
    if missing_start or missing_end:
        status = "truncated_start_or_end"
    elif sparse:
        status = "sparse_sampling_interval_only"
    elif n_cross > 2:
        status = "multiple_crossings"

    return {
        "tam_us": round(total_s * 1.0e6, 3),
        "status": status,
        "n_crossings": n_cross,
        "missing_start": missing_start,
        "missing_end": missing_end,
        "max_dt_us": round(float(np.max(gaps)) * 1.0e6, 3),
        "n_occluded": n_occ,
        "reliable": bool((not missing_start) and (not missing_end) and (not sparse) and n_occ == 0),
    }
