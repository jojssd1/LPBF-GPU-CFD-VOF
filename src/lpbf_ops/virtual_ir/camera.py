"""R5 linear camera optics, exposure integration, PSF, noise and quantization."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy import ndimage

from .config import CameraConfig, EmissivityConfig, SpectralConfig
from .radiometry import band_integrated_radiance


@dataclass
class CameraImage:
    """Output of the R5 optical & digital imaging chain."""
    shape_xy: tuple[int, int]
    pixel_pitch_m: float
    radiance_linear: np.ndarray        # post-PSF, post-downsample linear radiance
    float_signal: np.ndarray           # linear DL before floor/sat clip
    dl_pre_clip: np.ndarray            # after black_level, before floor/sat
    dl_post_clip: np.ndarray           # quantized integer-valued float64 [0, sat]
    saturation_mask: np.ndarray        # bool
    below_floor_mask: np.ndarray       # bool
    valid_mask: np.ndarray             # bool (finite & not saturated)
    gain_used: float
    synthetic_calibration: bool
    exposure_coverage_status: str      # "ok" | "static_frame_only" | "insufficient_cfd_sampling"


def compute_effective_gain(
    cam: CameraConfig,
    spec: SpectralConfig,
    eps_cfg: EmissivityConfig,
) -> float:
    """Return strictly fixed global gain (NEVER adaptive per frame!)."""
    if cam.gain_mode == "fixed":
        return float(cam.gain_dl_per_radiance_s)
    # Anchor gain using a single fixed reference blackbody/greybody temperature
    b_ref = float(band_integrated_radiance(cam.anchor_temp_K, spec))
    eps_ref = float(eps_cfg.eps_fixed if eps_cfg.mode == "fixed" else eps_cfg.eps_liquid)
    L_ref = max(eps_ref * b_ref, 1.0e-30)
    t_exp_s = max(cam.exposure_us * 1.0e-6, 1.0e-12) if cam.enable_exposure else 1.0
    return float(cam.anchor_dl / (L_ref * t_exp_s))


def apply_normalized_psf(radiance: np.ndarray, dx_m: float, dy_m: float, sigma_m: float) -> np.ndarray:
    """Normalized 2D Gaussian PSF on linear radiance (preserves uniform interior exactly)."""
    if sigma_m <= 0.0:
        return radiance.copy()
    sx = sigma_m / max(dx_m, 1.0e-12)
    sy = sigma_m / max(dy_m, 1.0e-12)
    if sx < 1.0e-3 and sy < 1.0e-3:
        return radiance.copy()
    # Normalized discrete kernel via mode='nearest' preserves uniform fields to machine precision!
    return ndimage.gaussian_filter(radiance, sigma=(sx, sy), mode="nearest")


def area_downsample(field: np.ndarray, src_dx: float, src_dy: float, dst_pitch: float) -> np.ndarray:
    """Flux-conserving area average onto sensor pixel pitch."""
    nx, ny = field.shape
    lx = nx * src_dx
    ly = ny * src_dy
    nx_d = max(1, int(round(lx / dst_pitch)))
    ny_d = max(1, int(round(ly / dst_pitch)))
    if nx_d == nx and ny_d == ny:
        return field.copy()
    # Integrate via exact overlap weights along X and Y (separable box filter)
    def _axis_weights(n_s: int, ds: float, n_d: int, dd: float) -> np.ndarray:
        w = np.zeros((n_d, n_s), dtype=np.float64)
        for i_d in range(n_d):
            lo = i_d * dd
            hi = min(n_s * ds, (i_d + 1) * dd)
            if hi <= lo:
                continue
            i0 = max(0, int(math.floor(lo / ds)))
            i1 = min(n_s, int(math.ceil(hi / ds)))
            for i_s in range(i0, i1):
                ov = min(hi, (i_s + 1) * ds) - max(lo, i_s * ds)
                if ov > 0.0:
                    w[i_d, i_s] = ov
            s = w[i_d].sum()
            if s > 0.0:
                w[i_d] /= s
        return w

    wx = _axis_weights(nx, src_dx, nx_d, dst_pitch)
    wy = _axis_weights(ny, src_dy, ny_d, dst_pitch)
    return wx @ field @ wy.T


def integrate_exposure_radiance(
    radiance_frames: list[np.ndarray],
    times_s: list[float],
    exposure_s: float,
    t_center_s: float,
) -> tuple[np.ndarray, str]:
    """Temporal exposure integration over [t_center - t_exp, t_center].

    Flags sparse CFD sampling honestly instead of pretending interpolated frames
    are true 30 kHz data.
    """
    if len(radiance_frames) == 1 or exposure_s <= 0.0:
        return radiance_frames[0].copy(), "static_frame_only"
    ts = np.asarray(times_s, dtype=np.float64)
    gaps = np.diff(np.sort(ts))
    t_lo = t_center_s - exposure_s
    t_hi = t_center_s
    inside = np.where((ts >= t_lo) & (ts <= t_hi))[0]
    if inside.size < 2 or (gaps.size > 0 and float(np.max(gaps)) > 1.5 * exposure_s):
        # Insufficient real CFD frames inside the exposure window
        k_near = int(np.argmin(np.abs(ts - t_center_s)))
        return radiance_frames[k_near].copy(), "insufficient_cfd_sampling"
    order = inside[np.argsort(ts[inside])]
    acc = np.zeros_like(radiance_frames[0], dtype=np.float64)
    w_tot = 0.0
    for a, b in zip(order[:-1], order[1:]):
        dt = float(ts[b] - ts[a])
        acc += 0.5 * dt * (radiance_frames[a] + radiance_frames[b])
        w_tot += dt
    return acc / max(w_tot, 1.0e-30), "ok"


def image_radiance(
    radiance_xy: np.ndarray,
    src_dx_m: float,
    src_dy_m: float,
    cam: CameraConfig,
    spec: SpectralConfig,
    eps_cfg: EmissivityConfig,
    *,
    exposure_coverage_status: str = "static_frame_only",
    override_gain: float | None = None,
    override_enable_psf: bool | None = None,
    override_enable_exposure: bool | None = None,
    override_enable_saturation: bool | None = None,
) -> CameraImage:
    """Apply linear PSF -> pixel area sampling -> exposure -> gain -> noise -> quantization."""
    en_psf = cam.enable_psf if override_enable_psf is None else override_enable_psf
    en_exp = cam.enable_exposure if override_enable_exposure is None else override_enable_exposure
    en_sat = cam.enable_saturation if override_enable_saturation is None else override_enable_saturation

    rad = np.asarray(radiance_xy, dtype=np.float64)
    bad = ~np.isfinite(rad)
    rad_clean = np.where(bad, 0.0, rad)

    # 1. Optical PSF on LINEAR radiance
    if en_psf and cam.psf_sigma_um > 0.0:
        rad_psf = apply_normalized_psf(rad_clean, src_dx_m, src_dy_m, cam.psf_sigma_um * 1.0e-6)
    else:
        rad_psf = rad_clean.copy()

    # 2. Area-preserving spatial sampling onto camera sensor pixel pitch
    pitch_m = cam.pixel_pitch_um * 1.0e-6
    rad_px = area_downsample(rad_psf, src_dx_m, src_dy_m, pitch_m)

    # 3. Exposure integration scaling + fixed global gain
    gain = float(override_gain) if override_gain is not None else compute_effective_gain(cam, spec, eps_cfg)
    t_exp_s = max(cam.exposure_us * 1.0e-6, 1.0e-12) if en_exp else 1.0
    float_sig = rad_px * t_exp_s * gain
    dl_pre = float_sig + float(cam.black_level_dl)

    # Optional seeded sensor noise
    if cam.noise_sigma_dl > 0.0 or cam.enable_shot_noise:
        rng = np.random.default_rng(int(cam.seed))
        if cam.enable_shot_noise:
            dl_pre = rng.poisson(np.maximum(dl_pre, 0.0)).astype(np.float64)
        if cam.noise_sigma_dl > 0.0:
            dl_pre = dl_pre + rng.normal(0.0, float(cam.noise_sigma_dl), size=dl_pre.shape)

    # 4. Quantization, floor-zeroing and saturation clipping
    dl_q = np.floor(dl_pre + 0.5)
    below_floor = dl_q < float(cam.floor_zero_dl)
    if en_sat:
        sat_mask = dl_q >= float(cam.saturation_dl)
        dl_post = np.where(below_floor, 0.0, np.minimum(dl_q, float(cam.saturation_dl)))
    else:
        sat_mask = np.zeros_like(below_floor, dtype=bool)
        dl_post = np.where(below_floor, 0.0, dl_q)

    valid_mask = np.isfinite(dl_post) & ~sat_mask
    return CameraImage(
        shape_xy=rad_px.shape,
        pixel_pitch_m=pitch_m,
        radiance_linear=rad_px,
        float_signal=float_sig,
        dl_pre_clip=dl_pre,
        dl_post_clip=dl_post,
        saturation_mask=sat_mask,
        below_floor_mask=below_floor,
        valid_mask=valid_mask,
        gain_used=gain,
        synthetic_calibration=bool(cam.synthetic_calibration),
        exposure_coverage_status=exposure_coverage_status,
    )
