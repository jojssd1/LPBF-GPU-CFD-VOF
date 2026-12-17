"""Free-surface relief from thermal dilatation.

A melt column cannot expand laterally against its neighbours, so the volume it
gains on heating (and on melting) has to go into height.  With the column mass
conserved per unit area,

    h(x, y) = sum_k [ rho(T_ref) / rho(T_k) - 1 ] * dz

which is the leading order surface relief: no VOF, no interface transport, but a
real, conservative height field.  It is NOT a full free-surface solve - Marangoni
transport and powder consolidation are separate effects.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class TabulatedDensity:
    """Piecewise-linear density from a material card (clamped outside its range)."""

    def __init__(self, card_path):
        card = json.loads(Path(card_path).read_text(encoding="utf-8-sig"))
        table = card["tables"]["rho"]
        self.T = np.asarray(table["T"], dtype=float)
        self.rho = np.asarray(table["v"], dtype=float)
        if self.T.ndim != 1 or self.T.shape != self.rho.shape or self.T.size < 2:
            raise ValueError("density table must be two equal 1-D arrays")
        if np.any(np.diff(self.T) <= 0.0) or np.any(self.rho <= 0.0):
            raise ValueError("density table must increase in T and stay positive")

    def __call__(self, temperature):
        return np.interp(np.asarray(temperature, dtype=float), self.T, self.rho)


def smoothstep_liquid_fraction(temperature, solidus: float, liquidus: float):
    """f_l = s^2 (3 - 2 s) with s = clip((T - Ts)/(Tl - Ts), 0, 1)."""
    if liquidus <= solidus:
        raise ValueError("liquidus must exceed solidus")
    s = np.clip((np.asarray(temperature, dtype=float) - solidus) / (liquidus - solidus), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def thermal_expansion_height(temperature, dz: float, density, T_ref: float, weight=None):
    """Column height gained by dilatation, in the field's own length units.

    weight (usually the liquid fraction) marks the material that is free to
    expand: the solid is elastically constrained by its colder neighbours, so a
    flat plate stays flat away from the melt.  Omitting it treats every cell as
    free, which warps the whole heat-affected zone.
    """
    T = np.asarray(temperature, dtype=float)
    if T.ndim != 3:
        raise ValueError("temperature must be a 3-D (x, y, z) field")
    if dz <= 0.0:
        raise ValueError("dz must be positive")
    rho_ref = float(density(np.array([T_ref]))[0])
    rho = density(T)
    if np.any(rho <= 0.0):
        raise ValueError("density must stay positive")
    delta = rho_ref / rho - 1.0
    if weight is not None:
        w = np.asarray(weight, dtype=float)
        if w.shape != T.shape:
            raise ValueError("weight must have the temperature's shape")
        if np.any(w < 0.0) or np.any(w > 1.0):
            raise ValueError("weight must lie in [0, 1]")
        delta = delta * w
    return np.sum(delta, axis=2) * dz


def height_from_field(temperature, dz: float, card_path, T_ref: float = 300.0):
    """Convenience wrapper: card -> density -> height field."""
    return thermal_expansion_height(temperature, dz, TabulatedDensity(card_path), T_ref)
