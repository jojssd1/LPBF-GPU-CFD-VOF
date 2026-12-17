#!/usr/bin/env python3
"""Compare IN625_CaseB pure-conduction simulation (job 2134778) against Eagar-Tsai (1983) 3D analytical solution."""
import json
import math
import numpy as np
from scipy.integrate import quad

# Load IN625 parameters
with open("configs/NIST_AMB2018_02_AMMT_CaseB.json") as f:
    cfg = json.load(f)
with open("data/in625_amb2018_v1.json") as f:
    mat = json.load(f)

P = cfg["power_W"]          # 179.2 W
V = cfg["speed_mm_s"] * 1e-3  # 0.8 m/s
eta_cfg = cfg["eta"]      # 0.2802
r0 = cfg["r_surface_um"] * 1e-6    # 85e-6 m (1/e^2 radius)
sigma = r0 / 2.0                            # 42.5e-6 m (Gaussian std dev: exp(-2r^2/r0^2) = exp(-r^2/(2*sigma^2)))
T0 = cfg["T0_K"]                 # 298.15 K
T_sol = mat["parameters"]["T_solidus"]      # 1563.0 K
T_liq = mat["parameters"]["T_liquidus"]     # 1623.0 K

# Evaluate with liquid properties (k_l, cp_l, rho_l) and solid/effective properties
# Effective enthalpy-adjusted cp for latent heat L_f = 290e3 J/kg over DeltaT ~ (T_liq - T0):
rho_l = mat["parameter_status"]["liquid_density_kg_per_m3"]  # 7640
rho_s = mat["parameters"]["rho_solid"]      # 8440
cp_l = 709.25
k_l = 30.078
L_f = mat["parameters"]["latent_heat"]      # 290000

# Also compute solid/mean properties from table in data/in625_amb2018_v1.json
cp_eff_liq = cp_l + L_f / (T_liq - T0)

def eagar_tsai_dT(xi, y, z, P_abs, V, sigma, rho, cp, k, t_max=600e-6):
    alpha = k / (rho * cp)
    pref = P_abs / (2.0 * (math.pi ** 1.5) * math.sqrt(alpha) * rho * cp)
    # Use substitution u = sqrt(t') => dt' = 2 u du, dt'/sqrt(t') = 2 du to remove integrable 1/sqrt(t') singularity!
    def integrand(u):
        t = u * u
        denom = 2.0 * alpha * t + sigma * sigma
        arg = -(((xi + V * t) ** 2 + y * y) / (2.0 * denom))
        if z > 0.0 and t > 0.0:
            arg -= (z * z) / (4.0 * alpha * t)
        elif z > 0.0 and t == 0.0:
            return 0.0
        if arg < -700.0:
            return 0.0
        return 2.0 * math.exp(arg) / denom
    val, _ = quad(integrand, 0.0, math.sqrt(t_max), limit=200, epsabs=1e-9, epsrel=1e-7)
    return pref * val

def find_melt_pool(P_abs, rho, cp, k, T_melt=T_liq, t_max=600e-6):
    # Find max width (max y where max_xi T(xi, y, 0) >= T_melt) and max depth (max z where max_xi T(xi, 0, z) >= T_melt)
    xis = np.linspace(-300e-6, 50e-6, 141)
    def max_T_y(y):
        return T0 + max(eagar_tsai_dT(xi, y, 0.0, P_abs, V, sigma, rho, cp, k, t_max) for xi in xis)
    def max_T_z(z):
        return T0 + max(eagar_tsai_dT(xi, 0.0, z, P_abs, V, sigma, rho, cp, k, t_max) for xi in xis)

    T_peak = max_T_z(0.0)
    if T_peak < T_melt:
        return 0.0, 0.0, T_peak

    # Bisection for half-width
    lo, hi = 0.0, 200e-6
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if max_T_y(mid) >= T_melt:
            lo = mid
        else:
            hi = mid
    W = 2.0 * lo * 1e6

    # Bisection for depth
    lo, hi = 0.0, 150e-6
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if max_T_z(mid) >= T_melt:
            lo = mid
        else:
            hi = mid
    D = lo * 1e6
    return W, D, T_peak

print(f"IN625_CaseB: P={P} W, V={V} m/s, r0(1/e^2)={r0*1e6:.1f} um, sigma={sigma*1e6:.2f} um, T0={T0} K, T_sol={T_sol} K, T_liq={T_liq} K")
print(f"Sim (job 2134778, Marangoni=0.0x, eta=0.2802): W = 129.00 um, D = 25.50 um, T_max = 3225.6 K")
print(f"NIST Ref (EXP): W = 123.5 +- 6.5 um, D = 36.0 +- 1.9 um\n")

for label, eta_val, rho, cp, k in [
    ("ET liquid (eta=0.2802, no L_f)", 0.2802, rho_l, cp_l, k_l),
    ("ET liquid + L_f_eff (eta=0.2802)", 0.2802, rho_l, cp_eff_liq, k_l),
    ("ET solid-liq avg (eta=0.2802, rho=8040, cp=600, k=22)", 0.2802, 8040.0, 600.0, 22.0),
    ("ET liquid + L_f_eff (eta=0.3600)", 0.3600, rho_l, cp_eff_liq, k_l),
]:
    W, D, Tp = find_melt_pool(P * eta_val, rho, cp, k, T_melt=T_liq)
    W_sol, D_sol, _ = find_melt_pool(P * eta_val, rho, cp, k, T_melt=T_sol)
    print(f"[{label}] T_peak={Tp:.1f} K | T>=T_liq: W={W:.2f} um, D={D:.2f} um | T>=T_sol: W={W_sol:.2f} um, D={D_sol:.2f} um")
