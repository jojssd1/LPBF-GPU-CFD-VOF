"""Recoil pressure and the keyhole closure.

The closure used here is the standard one:

  * the cavitated wall sits at the boiling temperature T_b (evaporation buffers it),
  * the recoil pressure there balances the capillary pressure of the curved wall,
  * so the required wall curvature is kappa = p_rec(T_b) / sigma.

Iterating "isotherm -> cavity shape -> curvature -> wall temperature" gives a fixed
point when a self-consistent cavitated state exists.

Whether a cavity can exist at all is then a question the thermal field answers: it
must reach T_b somewhere.  Nothing here deforms the surface or adds multiple
reflections - those are named explicitly as missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R_GAS = 8.31446261815324


class SaturationPressure:
    """Multi-species Raoult saturation pressure from the JANAF/NASA card."""

    def __init__(self, card_path, branch: str = "janaf_nasa", p_amb: float | None = None):
        card = json.loads(Path(card_path).read_text(encoding="utf-8-sig"))
        if branch not in card["branches"]:
            raise ValueError("unknown evaporation branch %r" % (branch,))
        block = card["branches"][branch]
        self.p_amb = float(card["chamber_absolute_pressure_Pa"] if p_amb is None else p_amb)
        self.species = []
        for name, sp in block["species"].items():
            nodes = sp["nodes"]
            self.species.append((float(sp["nominal_mole_fraction"]),
                                 np.array([n["T_K"] for n in nodes], dtype=float),
                                 np.array([n["p_pure_Pa"] for n in nodes], dtype=float)))
        lo = min(t[0] for _, t, _ in self.species)
        hi = max(t[-1] for _, t, _ in self.species)
        self.range_K = (lo, hi)

    def __call__(self, temperature):
        T = np.clip(np.asarray(temperature, dtype=float), self.range_K[0], self.range_K[1])
        total = np.zeros_like(T)
        for x, tn, pn in self.species:
            total += x * np.exp(np.interp(T, tn, np.log(pn)))
        return total

    def boiling_temperature(self, lo: float = 2000.0, hi: float | None = None) -> float:
        """Temperature where the alloy saturation pressure equals p_amb."""
        hi = self.range_K[1] if hi is None else hi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if float(self(mid)) < self.p_amb:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def recoil_pressure(temperature, psat: SaturationPressure, coefficient: float = 0.54):
    """p_rec = coefficient * p_sat(T); the ambient back pressure is subtracted."""
    if not 0.0 < coefficient <= 1.0:
        raise ValueError("recoil coefficient must be within (0, 1]")
    return coefficient * psat(temperature)


def net_recoil(temperature, psat: SaturationPressure, coefficient: float = 0.54):
    """Driving pressure on the free surface (positive pushes the surface in)."""
    return recoil_pressure(temperature, psat, coefficient) - psat.p_amb


def required_curvature(pressure, sigma: float):
    """Young-Laplace: kappa = (p - p_amb) / sigma  [1/m]."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    p = np.asarray(pressure, dtype=float)
    return np.maximum(p, 0.0) / sigma


def cap_curvature(half_width: float, depth: float) -> float:
    """Mean curvature 2/R of the spherical cap that fits (a, d); R = (a^2+d^2)/(2d)."""
    if half_width <= 0.0 or depth <= 0.0:
        raise ValueError("half_width and depth must be positive")
    radius = (half_width ** 2 + depth ** 2) / (2.0 * depth)
    return 2.0 / radius


def wall_temperature(kappa: float, psat: SaturationPressure, sigma: float,
                     coefficient: float = 0.54):
    """Solve sigma*kappa = net_recoil(T) for the wall temperature (monotone in T)."""
    if kappa <= 0.0 or sigma <= 0.0:
        return float("nan")
    target = sigma * float(kappa)
    lo, hi = psat.range_K
    if float(net_recoil(lo, psat, coefficient)) > target:
        return float(lo)
    if float(net_recoil(hi, psat, coefficient)) < target:
        return float("nan")          # the closure cannot be satisfied in the table
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(net_recoil(mid, psat, coefficient)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def effective_surface_temperature(temperature, psat: SaturationPressure,
                                   overshoot: float = 0.0):
    """Cap the surface temperature at the alloy boiling point (+overshoot).

    Evaporation buffers a free surface near T_b: a moving spot cannot sustain a
    large superheat.  Without this cap a model that under-resolves evaporation
    reports thousands of kelvin and then invents a keyhole from the recoil.
    """
    T_b = psat.boiling_temperature()
    return np.minimum(np.asarray(temperature, dtype=float), T_b + float(overshoot))


def is_keyhole_regime(depth_over_width: float, surface_temperature, psat: SaturationPressure,
                      sigma: float, pool_radius: float) -> tuple[bool, str]:
    """Two independent gates: a deep aspect ratio AND enough recoil at the wall."""
    need = sigma * 2.0 / pool_radius
    t_need = wall_temperature(2.0 / pool_radius, psat, sigma)
    if depth_over_width < 0.8:
        return False, ("D/W = %.2f < 0.8 -> conduction mode" % depth_over_width)
    if not np.isfinite(t_need) or float(surface_temperature) < t_need:
        return False, ("surface %.0f K < %.0f K needed for sigma*kappa = %.2e Pa"
                       % (surface_temperature, t_need, need))
    return True, "D/W %.2f and surface %.0f K >= %.0f K" % (depth_over_width,
                                                            surface_temperature, t_need)


def boiling_mask(temperature, psat: SaturationPressure, margin: float = 0.0):
    """Cells whose temperature is at or above the alloy boiling point."""
    T_b = psat.boiling_temperature()
    return np.asarray(temperature) >= (T_b - margin), T_b
