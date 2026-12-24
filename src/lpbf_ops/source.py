"""Structured (mixed surface + volume) laser source for LPBF single tracks.

Ported from the calibration runner's XTensorSource83
(clean_d3/results_P250_V2900_temperature_only/phase13_83_moving_x_gpu/moving_x_83.py)
with the same conventions so calibrated parameters stay valid:

* absorbed power        etaP = eta * P
* surface share         chi      -> deposited entirely in the TOP cell layer
* volume share          1 - chi  -> elliptical Gaussian x Beer-Lambert in depth
* lateral profile       exp(-2 r^2 / r0^2)   (r0 is the 1/e^2 radius)
* cell integration      exact product of erf differences (conserves power on a
                        non-uniform x grid too)
* depth                 exact integral of exp(-z/ell) over each cell's depth,
                        normalised by ell*(1-exp(-H/ell)); H truncates absorption

Array index convention matches clean_solver.CartesianGrid: k = 0 is the bottom,
k = nz-1 is the top surface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:                     # scipy is the fast path
    from scipy.special import erf as _erf
except Exception:        # pragma: no cover - fallback for stripped environments
    _erf = np.vectorize(math.erf)


def _erf_array(x, xp=np):
    xp = np if xp is np else xp
    if xp is np:
        return _erf(np.asarray(x, dtype=float))
    return xp.asarray(_erf(np.asarray(x, dtype=float)))


@dataclass(frozen=True)
class StructuredSourceParameters:
    """Calibrated parameters for one working point."""

    case_id: str
    power_w: float
    eta: float
    chi: float
    r_surface_um: float
    a_x_um: float
    a_y_um: float
    ell_um: float
    depth_um: float = 150.0

    def __post_init__(self):
        for name in ("power_w", "eta", "chi", "r_surface_um", "a_x_um",
                     "a_y_um", "ell_um", "depth_um"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite")
        if self.power_w <= 0.0:
            raise ValueError("power_w must be positive")
        if not 0.0 < self.eta <= 1.0:
            raise ValueError("eta must lie in (0, 1]")
        if not 0.0 <= self.chi <= 1.0:
            raise ValueError("chi must lie in [0, 1]")
        for name in ("r_surface_um", "a_x_um", "a_y_um", "ell_um", "depth_um"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")

    @property
    def etaP_w(self) -> float:
        return self.eta * self.power_w

    @property
    def surface_target_w(self) -> float:
        return self.chi * self.etaP_w

    @property
    def volume_target_w(self) -> float:
        return (1.0 - self.chi) * self.etaP_w

    def as_dict(self) -> dict:
        return {"case_id": self.case_id, "power_W": self.power_w, "eta": self.eta,
                "chi": self.chi, "r_surface_um": self.r_surface_um,
                "a_x_um": self.a_x_um, "a_y_um": self.a_y_um,
                "ell_um": self.ell_um, "depth_um": self.depth_um,
                "etaP_W": self.etaP_w, "surface_target_W": self.surface_target_w,
                "volume_target_W": self.volume_target_w}


def depth_fractions(nz: int, dz: float, ell_m: float, depth_m: float) -> np.ndarray:
    """Beer-Lambert power fractions per cell, returned bottom -> top."""
    if nz < 1 or dz <= 0.0 or ell_m <= 0.0 or depth_m <= 0.0:
        raise ValueError("invalid depth geometry")
    z_norm = ell_m * (-math.expm1(-depth_m / ell_m))
    edges = np.arange(nz + 1, dtype=float) * dz          # 0 at the surface, downward
    a = np.clip(edges[:-1], 0.0, depth_m)
    b = np.clip(edges[1:], 0.0, depth_m)
    top_first = ell_m * (np.exp(-a / ell_m) - np.exp(-b / ell_m)) / z_norm
    top_first = np.where(b > a, np.maximum(top_first, 0.0), 0.0)
    return top_first[::-1].copy()                        # bottom -> top


class StructuredSource:
    """Mixed surface + Beer-Lambert volume source with exact cell integration."""

    def __init__(self, parameters: StructuredSourceParameters):
        self.p = parameters
        self._r_s = parameters.r_surface_um * 1e-6
        self._a_x = parameters.a_x_um * 1e-6
        self._a_y = parameters.a_y_um * 1e-6
        self._ell = parameters.ell_um * 1e-6
        self._depth = parameters.depth_um * 1e-6

    # -- lateral exact cell fractions ------------------------------------
    def _lateral(self, sigma_x: float, sigma_y: float, bx: float, by: float,
                 grid) -> tuple[np.ndarray, np.ndarray]:
        ex = np.arange(grid.nx + 1, dtype=float) * grid.dx
        ey = np.arange(grid.ny + 1, dtype=float) * grid.dy
        sx, sy = sigma_x / math.sqrt(2.0), sigma_y / math.sqrt(2.0)
        fx = 0.5 * (_erf_array((ex[1:] - bx) / sx) - _erf_array((ex[:-1] - bx) / sx))
        fy = 0.5 * (_erf_array((ey[1:] - by) / sy) - _erf_array((ey[:-1] - by) / sy))
        return fx, fy

    # -- analytic domain power -------------------------------------------
    def analytic_domain_power(self, grid, bx: float, by: float) -> tuple[float, float]:
        def lateral(sigma, length, b):
            s = sigma / math.sqrt(2.0)
            return 0.5 * (math.erf((length - b) / s) - math.erf((0.0 - b) / s))

        depth = float(np.sum(depth_fractions(grid.nz, grid.dz, self._ell, self._depth)))
        surface = (self.p.surface_target_w
                   * lateral(self._r_s, grid.lx, bx) * lateral(self._r_s, grid.ly, by))
        volume = (self.p.volume_target_w
                  * lateral(self._a_x, grid.lx, bx) * lateral(self._a_y, grid.ly, by)
                  * depth)
        return float(surface), float(volume)

    # -- discrete power ---------------------------------------------------
    def cell_powers(self, grid, bx: float, by: float) -> tuple[np.ndarray, dict]:
        """Per-cell absorbed power [W] on a clean_solver-style CartesianGrid."""
        fx_s, fy_s = self._lateral(self._r_s, self._r_s, bx, by, grid)
        fx_v, fy_v = self._lateral(self._a_x, self._a_y, bx, by, grid)
        surface = self.p.surface_target_w * fx_s[:, None] * fy_s[None, :]
        depth = depth_fractions(grid.nz, grid.dz, self._ell, self._depth)
        volume = (self.p.volume_target_w * fx_v[:, None, None]
                  * fy_v[None, :, None] * depth[None, None, :])

        cells = volume.copy()
        cells[:, :, -1] += surface                       # surface share -> top layer

        surface_total = float(surface.sum())
        volume_total = float(volume.sum())
        total = surface_total + volume_total
        surface_an, volume_an = self.analytic_domain_power(grid, bx, by)
        analytic = surface_an + volume_an
        info = {
            "case_id": self.p.case_id,
            "etaP_W": self.p.etaP_w,
            "surface_total_W": surface_total,
            "volume_total_W": volume_total,
            "total_W": total,
            "surface_analytic_W": surface_an,
            "volume_analytic_W": volume_an,
            "total_analytic_W": analytic,
            "surface_split": surface_total / max(self.p.etaP_w, 1e-300),
            "volume_split": volume_total / max(self.p.etaP_w, 1e-300),
            "power_relative_error": abs(total - self.p.etaP_w) / max(self.p.etaP_w, 1e-300),
            "analytic_relative_error": abs(total - analytic) / max(analytic, 1e-300),
            "depth_fraction_sum": float(np.sum(depth)),
            "parameters": self.p.as_dict(),
        }
        return cells, info

    def flat_cell_powers(self, grid, bx: float, by: float) -> tuple[np.ndarray, dict]:
        cells, info = self.cell_powers(grid, bx, by)
        return cells.ravel(), info


class ScanStructuredSource:
    """Adapter to the clean_solver source protocol: cell_powers(grid, scan, t).

    clean_solver calls source.cell_powers(grid, scan, t) and
    source.domain_power(grid, scan, t); scan.position(t) gives the beam centre.
    This wrapper keeps the ported source drop-in compatible without touching the
    calibrated definition.
    """

    def __init__(self, source: StructuredSource):
        self.source = source
        self.p = source.p

    def _beam(self, scan, t):
        position = np.asarray(scan.position(t), dtype=float)
        return float(position[0]), float(position[1])

    def cell_powers(self, grid, scan, t) -> tuple[np.ndarray, dict]:
        bx, by = self._beam(scan, t)
        powers, info = self.source.flat_cell_powers(grid, bx, by)
        # clean_solver audit keys (same names and signed convention as the
        # built-in Gaussian sources)
        info["domain_power_W"] = info["total_analytic_W"]
        info["cell_power_W"] = info["total_W"]
        info["raw_cell_integral_power_W"] = info["total_W"]
        info["relative_audit_error"] = info["total_W"] / max(info["total_analytic_W"], 1e-30) - 1.0
        return powers, info

    def domain_power(self, grid, scan, t) -> float:
        bx, by = self._beam(scan, t)
        surface, volume = self.source.analytic_domain_power(grid, bx, by)
        return float(surface + volume)

    def cell_powers_gpu(self, grid, scan, t, cp) -> tuple[object, dict]:
        powers, info = self.cell_powers(grid, scan, t)
        return cp.asarray(powers), info


def compute_beer_lambert_vof_source(
    phi: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
    bx: float,
    by: float,
    power_w: float,
    r0_m: float,
    eta: float = 0.35,
    d_p: float = 8.0e-6,
    half_y: bool = False,
) -> tuple[np.ndarray, dict]:
    """Volumetric Beer-Lambert laser source coupled to a dynamic VOF free surface.

    Energy attenuates exponentially with optical depth accumulated from the TOP
    cell downward: dtau = phi*dz/d_p.  Only liquid volume absorbs, so a pure-gas
    cell receives zero power and a gas bubble under a liquid cap is not heated.

    Parameters
    ----------
    phi : (nx, ny, nz) VOF volume fraction array
    dx, dy, dz : cell dimensions [m]
    bx, by : laser beam center coordinates [m]
    power_w : full-domain incident laser power [W]
    r0_m : 1/e^2 beam radius [m] (lateral intensity ~ exp(-2 r^2 / r0^2))
    eta : effective absorptivity (default 0.35 for Ti-6Al-4V)
    d_p : optical/radiation penetration depth [m] (default 8.0 um)
    half_y : True when y in [0, Ly] is a symmetry half-domain centered on y=0

    Returns
    -------
    power_cell : (nx, ny, nz) absorbed power per cell [W]
    info : diagnostic dictionary
    """
    nx, ny, nz = phi.shape
    ex = np.arange(nx + 1, dtype=float) * dx
    ey = np.arange(ny + 1, dtype=float) * dy

    # exp(-2 r^2 / r0^2) has Gaussian std sigma = r0 / 2, so sqrt(2)*sigma = r0 / sqrt(2)
    denom = r0_m / math.sqrt(2.0)
    fx = 0.5 * (_erf_array((ex[1:] - bx) / denom) - _erf_array((ex[:-1] - bx) / denom))
    fy = 0.5 * (_erf_array((ey[1:] - by) / denom) - _erf_array((ey[:-1] - by) / denom))

    # Exact physical Beer-Lambert optical attenuation from the TOP cell downward.
    # Optically thick columns naturally absorb 1 - exp(-tau_tot) -> 1.0, while
    # stray optically thin micro-dust (phi ~ 1e-8) absorbs O(phi) instead of 100%.
    dtau = np.clip(phi, 0.0, 1.0) * dz / d_p
    tau_bot = np.cumsum(dtau[:, :, ::-1], axis=2)[:, :, ::-1]
    tau_top = tau_bot - dtau
    w_k = np.exp(-tau_top) - np.exp(-tau_bot)

    etaP = eta * power_w
    power_cell = etaP * fx[:, None, None] * fy[None, :, None] * w_k
    absorbed_w = float(power_cell.sum())
    incident_w = 0.5 * float(power_w) if half_y else float(power_w)

    info = {
        "incident_power_W": incident_w,
        "absorbed_power_W": absorbed_w,
        "effective_absorptivity": float(absorbed_w / max(incident_w, 1e-30)),
        "optical_penetration_depth_um": float(d_p * 1e6),
        "max_bounces_observed": 0,
        "laser_mode": "beer_lambert_vof",
    }
    return power_cell, info

