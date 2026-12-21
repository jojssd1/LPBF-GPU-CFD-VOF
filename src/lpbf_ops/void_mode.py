"""Shared options for the resident free-surface solver."""
import os


def void_mode():
    value = os.environ.get("LPBF_SINGLE_PHASE_VOID", "0").strip()
    if value not in ("0", "1"):
        raise ValueError("LPBF_SINGLE_PHASE_VOID must be 0 or 1")
    return value == "1"


def void_baseline():
    """Select the paired optical and curvature algorithms for a resident void run."""
    if not void_mode():
        return False
    value = os.environ.get("LPBF_VOID_BASELINE", "plic").strip()
    if value not in ("plic", "2280832"):
        raise ValueError("LPBF_VOID_BASELINE must be plic or 2280832")
    return value == "2280832"


def void_threshold():
    value = float(os.environ.get("LPBF_VOID_PHI_THR", "0.05") or "0.05") if void_mode() else 0.05
    if not 0.0 < value <= 0.5:
        raise ValueError("LPBF_VOID_PHI_THR must be in (0, 0.5] for Weymouth-Yue")
    return value


def check_void_options(resident, open_top, condensation):
    if not void_mode():
        return
    if not resident:
        raise ValueError("Single-phase void requires resident Warp MG, two-fluid enthalpy and Weymouth-Yue")
    if open_top or condensation:
        raise ValueError("Single-phase void requires LPBF_OPEN_TOP_P=0 and no vapor condensation")
