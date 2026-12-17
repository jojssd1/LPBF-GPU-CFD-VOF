#!/usr/bin/env python3
"""Quantitative root-cause audit of why Ti64 keyhole stalls at ~75 um in job 2159370."""
import csv
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from plot_meltpool_morphology import read_lpbf_vtk
from lpbf_ops.recoil import recoil_pressure, evaporative_heat_flux, evaporative_mass_flux, saturation_pressure

print("=== 1. EVAPORATION MODEL COMPARISON: tc4_3comp vs single (T_boil=3560 K) ===")
Ts = np.array([2500, 2800, 3000, 3200, 3400, 3560, 3800, 4000, 4500, 5000], dtype=float)
os.environ["LPBF_RECOIL_NET"] = "1"
os.environ["LPBF_EVAP_MODEL"] = "tc4_3comp"
p_3c = recoil_pressure(Ts)
ps_3c = saturation_pressure(Ts)
q_3c = evaporative_heat_flux(Ts)
j_3c = evaporative_mass_flux(Ts)

os.environ["LPBF_EVAP_MODEL"] = "single"
p_1c = recoil_pressure(Ts, T_boil=3560.0)
ps_1c = saturation_pressure(Ts, T_boil=3560.0)
q_1c = evaporative_heat_flux(Ts, T_boil=3560.0)
j_1c = evaporative_mass_flux(Ts, T_boil=3560.0)

print(f"{'T[K]':>6} | {'psat_3c[atm]':>12} {'psat_1c[atm]':>12} | {'prec_3c[kPa]':>12} {'prec_1c[kPa]':>12} | {'qev_3c[GW/m2]':>13} {'qev_1c[GW/m2]':>13}")
for i, T in enumerate(Ts):
    print(f"{T:6.0f} | {ps_3c[i]/101325:12.4f} {ps_1c[i]/101325:12.4f} | {p_3c[i]/1e3:12.2f} {p_1c[i]/1e3:12.2f} | {q_3c[i]/1e9:13.4f} {q_1c[i]/1e9:13.4f}")

print("\n=== 2. NIST INPUT POWER WAVEFORM CHECK (t = 0 .. 300 us) ===")
nist_rows = list(csv.DictReader(open(ROOT / "data/nist_amb2022/Scan_on_Bare_Metal_Calibrated_Absorption_Data.csv")))
t_n = np.array([float(r["Time"]) for r in nist_rows])
p_n = np.array([float(r["InputLaser"]) for r in nist_rows])
eta_n = np.array([float(r["RelativeAbsorption"]) for r in nist_rows])
# Find laser-on t0 (same logic as run_coupled_case)
on_idx = np.where(p_n > 10.0)[0][0]
t0_n = t_n[on_idx]
t_rel = (t_n - t0_n) * 1e6
for t_lo, t_hi in [(0, 25), (25, 50), (50, 100), (100, 200), (200, 300)]:
    m = (t_rel >= t_lo) & (t_rel < t_hi)
    print(f"  NIST [{t_lo:3d}-{t_hi:3d} us]: P_in mean={p_n[m].mean():.2f} W (max={p_n[m].max():.2f}), eta_NIST mean={eta_n[m].mean()/100:.4f}")

def audit_run(label: str, run_dir: Path):
    csvs = sorted(run_dir.glob("*_diag.csv"))
    vtks = sorted((run_dir / "vtk").glob("frame_*.vtk"))
    rows = list(csv.DictReader(csvs[0].open()))
    t = np.array([float(r["t_us"]) for r in rows])
    P_in = np.array([float(r["P_in_W"]) for r in rows]) * 2.0
    P_abs = np.array([float(r["P_absorbed_W"]) for r in rows]) * 2.0
    P_evap = np.array([float(r["P_evap_W"]) for r in rows]) * 2.0
    eta = np.array([float(r["eta_eff"]) for r in rows])
    kh = np.array([float(r["keyhole_depth_um"]) for r in rows])
    dm = np.array([float(r["melt_depth_um"]) for r in rows])
    wm = np.array([float(r["melt_width_um"]) for r in rows])
    Tmax = np.array([float(r["T_max_K"]) for r in rows])
    ul = np.array([float(r["u_liquid_max_m_s"]) for r in rows])
    ug = np.array([float(r["u_gas_max_m_s"]) for r in rows])
    prec = np.array([float(r["P_recoil_max_Pa"]) for r in rows])
    sigk = np.array([float(r["sigma_kappa_max_Pa"]) for r in rows])

    E_in = np.trapz(P_in, t * 1e-6)
    E_abs = np.trapz(P_abs, t * 1e-6)
    E_evap = np.trapz(P_evap, t * 1e-6)
    # Equivalent evaporated liquid Ti64 volume if evaporative mass loss were active (L_vap ~ 9.5e6 J/kg, rho_l ~ 4405)
    m_evap_kg = E_evap / 9.5e6
    V_evap_um3 = (m_evap_kg / 4405.0) * 1e18

    # Analyze final VTK cavity volume, wall temperatures, front wall tilt
    d = read_lpbf_vtk(vtks[-1])
    phi = d["fields"]["phi"]
    T = d["fields"]["temperature_K"]
    vel = d["fields"]["velocity_m_s"]
    dx, dy, dz = d["spacing"]
    nx, ny, nz = phi.shape
    n_metal = 48
    cell_vol_um3 = (dx * 1e6) ** 3

    # Keyhole cavity below original metal surface (k < n_metal and phi < 0.5), full-domain (*2)
    kh_mask = (phi[:, :, :n_metal] < 0.5)
    V_kh_um3 = float(np.sum(1.0 - phi[:, :, :n_metal][kh_mask])) * cell_vol_um3 * 2.0
    # Metal displaced above original surface (k >= n_metal and phi > 0.5), full-domain (*2)
    V_above_um3 = float(np.sum(phi[:, :, n_metal:])) * cell_vol_um3 * 2.0

    # Keyhole interface cells inside cavity (k < n_metal - 1, 0.05 < phi < 0.95)
    kh_iface = (phi[:, :, :n_metal - 1] > 0.05) & (phi[:, :, :n_metal - 1] < 0.95)
    T_kh_wall = T[:, :, :n_metal - 1][kh_iface]

    # Measure keyhole opening width & length at z = z_surf - 15 um (k = n_metal - 5) and bottom depth profile along y=0
    k_open = n_metal - 5
    open_mask = phi[:, :, k_open] < 0.5
    if np.any(open_mask):
        ix_o, iy_o = np.where(open_mask)
        kh_len_um = (ix_o.max() - ix_o.min() + 1) * dx * 1e6
        kh_wid_um = 2.0 * (iy_o.max() + 1) * dy * 1e6
    else:
        kh_len_um = kh_wid_um = 0.0

    # Centerline keyhole profile z_kh(x) at j=0
    col_h = np.sum(phi[:, 0, :n_metal], axis=1) * dz * 1e6
    depth_x = n_metal * dz * 1e6 - col_h
    ix_deep = int(np.argmax(depth_x))
    # Front wall slope ahead of deepest point (scanning in +x)
    front_x = np.where((np.arange(nx) > ix_deep) & (depth_x < 10.0))[0]
    ix_front = int(front_x[0]) if front_x.size else min(ix_deep + 10, nx - 1)
    dx_front = max((ix_front - ix_deep) * dx * 1e6, 1e-6)
    front_angle_deg = float(np.degrees(np.arctan2(depth_x[ix_deep], dx_front)))

    # Dynamic pressure comparison at late stage (150-300 us)
    late = t >= 150.0
    q_dyn_liq = 0.5 * 4405.0 * (ul[late] ** 2)
    q_dyn_gas = 0.5 * 15.0 * (ug[late] ** 2)

    print(f"\n================ {label} ({vtks[-1].name}) ================")
    print(f"  Full-domain Power (150-300us): P_in={P_in[late].mean():.2f} W | P_abs={P_abs[late].mean():.2f} W (eta={eta[late].mean():.4f}) | P_evap={P_evap[late].mean():.2f} W ({100*P_evap[late].mean()/P_abs[late].mean():.1f}% of P_abs)")
    print(f"  Total Energy (0-300us): E_in={E_in*1e3:.2f} mJ, E_abs={E_abs*1e3:.2f} mJ, E_evap={E_evap*1e3:.2f} mJ ({100*E_evap/E_abs:.1f}% of E_abs)")
    print(f"  Keyhole Geometry @ 300us: D_kh={depth_x[ix_deep]:.1f} um, L_open={kh_len_um:.1f} um, W_open={kh_wid_um:.1f} um (D/W_open={depth_x[ix_deep]/max(kh_wid_um,1):.2f}), FrontWallAngle={front_angle_deg:.1f} deg")
    print(f"  Volumes (full-domain): V_kh={V_kh_um3:.0f} um3, V_above_pileup={V_above_um3:.0f} um3 | MISSING Evap Vol V_evap={V_evap_um3:.0f} um3 ({100*V_evap_um3/max(V_kh_um3,1):.1f}% of V_kh!)")
    print(f"  KH Wall T percentiles (p50/p75/p90/p95/max): {np.percentile(T_kh_wall, [50, 75, 90, 95, 100]).round(0)}")
    print(f"  Pressures (150-300us mean/max): P_rec={prec[late].mean()/1e3:.1f}/{prec[late].max()/1e3:.1f} kPa | sigma*k={sigk[late].mean()/1e3:.1f} kPa | 0.5*rho_l*u_l^2={q_dyn_liq.mean()/1e3:.1f} kPa | 0.5*rho_g*u_g^2={q_dyn_gas.mean()/1e3:.1f} kPa (u_g mean={ug[late].mean():.1f} m/s)")

audit_run("1. Baseline (tc4_3comp, sm=1 | 2159370)", ROOT / "runs/nist_amb2022_scan_300us_D15_p1a_constk")
audit_run("2. RecFix   (Fix A+B,   sm=1 | 2159914)", ROOT / "runs/nist_amb2022_scan_300us_D15_p1a_recfix")
