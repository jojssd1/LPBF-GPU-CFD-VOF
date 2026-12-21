"""Fresnel absorption of a laser beam on a tilted metal surface.

Flow-3D runs this case with constfresnel = 0, i.e. the absorptivity is computed from
the LOCAL surface normal rather than being a constant.  On a keyhole wall the
incidence angle is large and the absorptivity changes by a factor of two, which
matters exactly where the beam digs in.

A(theta) = 1 - R(theta), R from the Fresnel equations for a complex index n - i k.
For Ti-6Al-4V at 1064 nm, n = 3.5 and k = 4.4, which gives A(0) = 0.3534 - the
value quoted for this alloy in the LPBF literature.
"""
from __future__ import annotations

import os
import numpy as np

# Ti-6Al-4V at 1064 nm (Palik / standard LPBF values)
N_TI64 = 3.5
K_TI64 = 4.4


def fresnel_absorptivity(theta, n=N_TI64, k=K_TI64):
    """Absorptivity A(theta) = 1 - R for incidence angle theta (radians).

    theta is measured from the surface NORMAL.  Returns an array shaped like theta.
    """
    th = np.asarray(theta, dtype=float)
    ct = np.cos(th)
    st = np.sin(th)
    nc = complex(n, -k)
    with np.errstate(invalid="ignore", divide="ignore"):
        s2 = (st/nc)**2
        ctt = np.sqrt(1.0 - s2 + 0j)
        rs = (ct - nc*ctt)/(ct + nc*ctt)
        rp = (nc*ct - ctt)/(nc*ct + ctt)
        R = 0.5*(np.abs(rs)**2 + np.abs(rp)**2)
    A = 1.0 - R
    # beyond 90 degrees there is no illumination
    A = np.where(np.abs(th) >= 0.5*np.pi, 0.0, A)
    return A


def fresnel_normal(n=N_TI64, k=K_TI64):
    """A(0) in closed form: 1 - ((n-1)^2+k^2)/((n+1)^2+k^2)."""
    return 1.0 - ((n - 1.0)**2 + k*k)/((n + 1.0)**2 + k*k)


def incidence_cos(normal, beam_dir):
    """cos(theta) between the surface normal and the beam direction (both unit)."""
    return np.abs(np.sum(np.asarray(normal)*np.asarray(beam_dir), axis=-1))


def read_temp_optics_config() -> dict:
    """Keep metal optics active, but ignore all plume controls in single-phase void."""
    from .void_mode import void_mode
    single = void_mode()
    enabled = os.environ.get("LPBF_OPT_TEMP_DRUDE", "0").strip().lower() not in (
        "", "0", "false", "no", "off"
    )
    return {
        "enabled": enabled,
        "t_solid": float(os.environ.get("LPBF_OPT_T_SOLID", "1878.0")),
        "t_hot": float(os.environ.get("LPBF_OPT_T_HOT", "3560.0")),
        "n_solid": float(os.environ.get("LPBF_OPT_N_SOLID", "3.5")),
        "n_hot": float(os.environ.get("LPBF_OPT_N_HOT", "3.5")),
        "k_solid": float(os.environ.get("LPBF_OPT_K_SOLID", "5.2")),
        "k_hot": float(os.environ.get("LPBF_OPT_K_HOT", "3.0")),
        "plume_atten": 0.0 if single else max(0.0, float(os.environ.get("LPBF_PLUME_ATTEN_M", "0.0"))),
        "plume_t_min": 0.0 if single else float(os.environ.get("LPBF_PLUME_T_MIN", "2200.0")),
        "plume_pevap_lo": 0.0 if single else max(0.0, float(os.environ.get("LPBF_PLUME_PEVAP_LO", "0.0"))),
        "plume_pevap_hi": 0.0 if single else max(0.0, float(os.environ.get("LPBF_PLUME_PEVAP_HI", "0.0"))),
    }


def compute_plume_gate(p_evap_w: float, p_lo: float, p_hi: float) -> float:
    """C^1 smoothstep gate for vapor-plume attenuation based on evaporative power [W].

    Disabled (returns 1.0) when p_hi <= p_lo or p_hi <= 0 so legacy configs are unchanged.
    """
    if p_hi <= 0.0 or p_hi <= p_lo:
        return 1.0
    u = (float(p_evap_w) - float(p_lo)) / (float(p_hi) - float(p_lo))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)
