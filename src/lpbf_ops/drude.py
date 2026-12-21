"""Single-phase free-electron optics in SI. No fitted Ti64 defaults."""
from dataclasses import dataclass
from functools import lru_cache
import cmath
import math

import numpy as np


@dataclass(frozen=True)
class Drude:
    electron_density_m3: float
    resistivity_ohm_m: float | None = None
    resistivity_table_K_ohm_m: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        table = tuple((float(t), float(r)) for t, r in self.resistivity_table_K_ohm_m)
        object.__setattr__(self, "resistivity_table_K_ohm_m", table)
        if bool(table) == (self.resistivity_ohm_m is not None):
            raise ValueError("Drude requires exactly one resistivity constant or table")
        if table and (len(table) < 2 or any(a[0] >= b[0] for a,b in zip(table,table[1:]))):
            raise ValueError("Drude table needs at least two increasing temperatures")
        values = [self.electron_density_m3]
        if table:
            values.extend(x for row in table for x in row)
        else:
            values.append(self.resistivity_ohm_m)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Drude inputs must be positive and finite in SI")

    def coefficients(self, wavelength_nm):
        if not math.isfinite(wavelength_nm) or wavelength_nm <= 0:
            raise ValueError("Invalid optical wavelength")
        eps0 = 8.8541878128e-12
        plasma2 = self.electron_density_m3 * (1.602176634e-19)**2 / (9.1093837015e-31 * eps0)
        omega = 2*math.pi*299792458.0/(wavelength_nm*1.e-9)
        return plasma2/omega**2, plasma2*eps0/omega

    def nk(self, wavelength_nm, temperature_K=None):
        a, b = self.coefficients(wavelength_nm)
        rho = self.resistivity_ohm_m
        if rho is None:
            if temperature_K is None or not math.isfinite(temperature_K):
                raise ValueError("Drude table requires finite temperature")
            rho = np.interp(temperature_K, *zip(*self.resistivity_table_K_ohm_m))
        index = cmath.sqrt(1-a/complex(1, b*rho))
        return index.real, index.imag


@lru_cache(maxsize=8)
def device_table(model, device):
    import warp as wp
    return wp.from_numpy(np.asarray(model.resistivity_table_K_ohm_m,
                                    dtype=np.float64).ravel(), device=device)


def read_drude(case, card):
    model = case.get("optical_model", card.get("optical_model", "legacy"))
    if model == "legacy":
        return None
    if model != "drude":
        raise ValueError("optical_model must be legacy or drude")
    params = case.get("drude", card.get("drude"))
    if not isinstance(params, dict) or "electron_density_m3" not in params:
        raise ValueError("Missing drude material parameters")
    return Drude(**params)
