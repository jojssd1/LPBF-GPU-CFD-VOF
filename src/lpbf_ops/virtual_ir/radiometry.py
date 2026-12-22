"""SI Planck spectral/band radiometry and emissivity models (strictly [0, 1])."""
from __future__ import annotations

import math
import numpy as np

from .config import EmissivityConfig, SpectralConfig

# CODATA 2018 exact SI constants
H_PLANCK = 6.62607015e-34      # J*s
C_LIGHT = 2.99792458e8         # m/s
K_BOLTZ = 1.380649e-23         # J/K
C1_RAD = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT   # W*m^2/sr
C2_RAD = H_PLANCK * C_LIGHT / K_BOLTZ         # m*K


def planck_spectral_radiance(T_K: np.ndarray | float, wavelength_m: np.ndarray | float) -> np.ndarray | float:
    """Spectral radiance B_lambda(T) [W / (m^2 * sr * m)] in exact SI units."""
    is_scalar = np.ndim(T_K) == 0 and np.ndim(wavelength_m) == 0
    T = np.asarray(T_K, dtype=np.float64)
    lam = np.asarray(wavelength_m, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        x = np.where(T > 0.0, C2_RAD / (lam * T), np.inf)
        x_safe = np.minimum(x, 700.0)
        denom = np.expm1(x_safe)
        b = np.where((T > 0.0) & (x < 700.0), (C1_RAD / (lam ** 5)) / denom, 0.0)
    return float(b) if is_scalar else b


def spectral_quadrature(spec: SpectralConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (wavelengths_m, weights) for monochromatic or band integration.

    For monochromatic mode, returns length-1 arrays with weight=1.0 so output
    has unit W/(m^2*sr*m). For band mode, weights include dlambda*R(lambda) so
    output has unit W/(m^2*sr).
    """
    if spec.mode == "monochromatic":
        return np.array([spec.wavelength_nm * 1.0e-9], dtype=np.float64), np.array([1.0], dtype=np.float64)

    n = int(spec.n_quad)
    lams_nm = np.linspace(spec.band_min_nm, spec.band_max_nm, n, dtype=np.float64)
    lams_m = lams_nm * 1.0e-9
    # Trapezoidal rule weights over [band_min_m, band_max_m]
    trap = np.zeros(n, dtype=np.float64)
    dl = np.diff(lams_m)
    trap[:-1] += 0.5 * dl
    trap[1:] += 0.5 * dl

    if spec.response_type == "boxcar":
        resp = np.ones(n, dtype=np.float64)
    elif spec.response_type == "gaussian":
        mu = 0.5 * (spec.band_min_nm + spec.band_max_nm)
        sig = max(1.0, (spec.band_max_nm - spec.band_min_nm) / 4.0)
        resp = np.exp(-0.5 * ((lams_nm - mu) / sig) ** 2)
    else:
        if not spec.response_csv:
            raise ValueError("spectral.response_csv required when response_type='tabulated'")
        data = np.loadtxt(spec.response_csv, delimiter=",", skiprows=1)
        resp = np.interp(lams_nm, data[:, 0], data[:, 1], left=0.0, right=0.0)
        resp = np.clip(resp, 0.0, 1.0)
    return lams_m, trap * resp


def band_integrated_radiance(T_K: np.ndarray | float, spec: SpectralConfig) -> np.ndarray | float:
    """Compute monochromatic or response-weighted band radiance for temperature(s)."""
    lams_m, w = spectral_quadrature(spec)
    is_scalar = np.ndim(T_K) == 0
    T = np.asarray(T_K, dtype=np.float64)
    out = np.zeros_like(T, dtype=np.float64)
    for lm, wt in zip(lams_m, w):
        if wt > 0.0:
            out = out + wt * planck_spectral_radiance(T, float(lm))
    return float(out) if is_scalar else out


def conductor_fresnel_emissivity(cos_theta: np.ndarray | float, n: float, k: float) -> np.ndarray | float:
    """Unpolarized absorptivity/emissivity 1 - 0.5*(Rs + Rp) from complex index n+ik."""
    c = np.clip(np.asarray(cos_theta, dtype=np.float64), 0.0, 1.0)
    s2 = 1.0 - c * c
    eps_r = n * n - k * k - s2
    eps_i = 2.0 * n * k
    mag = np.sqrt(eps_r * eps_r + eps_i * eps_i)
    a = np.sqrt(0.5 * (mag + eps_r))
    b = np.sqrt(np.maximum(0.5 * (mag - eps_r), 0.0))
    rs = ((a - c) ** 2 + b * b) / np.maximum((a + c) ** 2 + b * b, 1e-30)
    rp = rs * (((a - s2 / np.maximum(c, 1e-12)) ** 2 + b * b) /
               np.maximum((a + s2 / np.maximum(c, 1e-12)) ** 2 + b * b, 1e-30))
    # Limit at grazing c -> 0 gives R -> 1, eps -> 0
    eps = np.where(c > 1e-10, 1.0 - 0.5 * (rs + rp), 0.0)
    eps = np.clip(eps, 0.0, 1.0)
    return float(eps) if np.ndim(cos_theta) == 0 else eps


def emissivity_value(
    fl: np.ndarray | float,
    cos_theta: np.ndarray | float,
    cfg: EmissivityConfig,
    *,
    resolidified_mask: np.ndarray | None = None,
) -> np.ndarray | float:
    """Return surface emissivity clamped strictly to [0, 1]."""
    is_scalar = np.ndim(fl) == 0 and np.ndim(cos_theta) == 0 and resolidified_mask is None
    fl_c = np.clip(np.asarray(fl, dtype=np.float64), 0.0, 1.0)
    if cfg.mode == "fixed":
        base = np.full_like(fl_c, float(cfg.eps_fixed), dtype=np.float64)
    else:
        base = (1.0 - fl_c) * float(cfg.eps_solid) + fl_c * float(cfg.eps_liquid)
        if cfg.eps_resolidified is not None and resolidified_mask is not None:
            res = np.asarray(resolidified_mask, dtype=bool)
            base = np.where(res & (fl_c < 0.05), float(cfg.eps_resolidified), base)

    if cfg.angular_law == "isotropic":
        eps = base
    elif cfg.angular_law == "schlick":
        c = np.clip(np.asarray(cos_theta, dtype=np.float64), 0.0, 1.0)
        r0 = 1.0 - base
        r = r0 + (1.0 - r0) * ((1.0 - c) ** 5)
        eps = 1.0 - r
    else:
        eps_dir = conductor_fresnel_emissivity(cos_theta, cfg.angular_n, cfg.angular_k)
        eps_norm = float(conductor_fresnel_emissivity(1.0, cfg.angular_n, cfg.angular_k))
        scale = eps_dir / max(eps_norm, 1e-12)
        eps = base * scale

    eps = np.clip(eps, 0.0, 1.0)
    return float(eps) if is_scalar else eps


def invert_radiance_to_temperature(
    L: np.ndarray | float,
    eps: np.ndarray | float,
    spec: SpectralConfig,
    *,
    T_min_K: float = 100.0,
    T_max_K: float = 12000.0,
) -> np.ndarray | float:
    """Invert radiance L = eps * B(T) -> T [K]. Non-positive or invalid values return NaN."""
    is_scalar = np.ndim(L) == 0 and np.ndim(eps) == 0
    L_arr, e_arr = np.broadcast_arrays(np.asarray(L, dtype=np.float64), np.asarray(eps, dtype=np.float64))
    valid = np.isfinite(L_arr) & np.isfinite(e_arr) & (L_arr > 0.0) & (e_arr > 0.0)
    target = np.zeros_like(L_arr, dtype=np.float64)
    target[valid] = L_arr[valid] / e_arr[valid]

    out = np.full_like(L_arr, np.nan, dtype=np.float64)
    if not np.any(valid):
        return float(out) if is_scalar else out

    if spec.mode == "monochromatic":
        lam = spec.wavelength_nm * 1.0e-9
        tv = target[valid]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            arg = (C1_RAD / (lam ** 5)) / tv + 1.0
            T_inv = (C2_RAD / lam) / np.log(arg)
        out[valid] = np.where(np.isfinite(T_inv) & (T_inv > 0.0), T_inv, np.nan)
    else:
        lo = np.full(int(np.sum(valid)), T_min_K, dtype=np.float64)
        hi = np.full(int(np.sum(valid)), T_max_K, dtype=np.float64)
        tv = target[valid]
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            b_mid = band_integrated_radiance(mid, spec)
            hi = np.where(b_mid >= tv, mid, hi)
            lo = np.where(b_mid < tv, mid, lo)
        out[valid] = 0.5 * (lo + hi)

    return float(out) if is_scalar else out
