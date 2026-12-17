#!/usr/bin/env python3
"""Offline audit: NIST Beam_Profile_5p5um.csv & IN625/Ti64 Marangoni/Peclet physics."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_meltpool_morphology import read_lpbf_vtk


def audit_beam_profile():
    bp_path = ROOT / "data/nist_amb2022/Beam_Profile_5p5um.csv"
    bp = np.loadtxt(bp_path, delimiter=",")
    bp = np.maximum(bp, 0.0)
    bp /= bp.sum()
    px = 5.5  # um
    ny, nx = bp.shape
    y = (np.arange(ny) + 0.5) * px
    x = (np.arange(nx) + 0.5) * px
    X, Y = np.meshgrid(x, y)
    x0 = float((bp * X).sum())
    y0 = float((bp * Y).sum())
    r2 = (X - x0) ** 2 + (Y - y0) ** 2
    sx = float(np.sqrt((bp * (X - x0) ** 2).sum()))
    sy = float(np.sqrt((bp * (Y - y0) ** 2).sum()))
    d4sig_x = 4.0 * sx
    d4sig_y = 4.0 * sy
    # Peak intensity ratio vs ideal Gaussian of same D4sigma:
    # For ideal Gaussian, peak pixel fraction ~ dx*dy / (2*pi*sx*sy)
    ideal_peak = (px * px) / (2.0 * np.pi * sx * sy)
    actual_peak = float(bp.max())
    # Encircled energy fractions within r <= 1*sigma_r and 2*sigma_r (where 2*sigma_r = 1/e^2 radius)
    r_1e2 = 2.0 * np.sqrt(0.5 * (sx ** 2 + sy ** 2))
    ee_half = float(bp[r2 <= (0.5 * r_1e2) ** 2].sum())
    ee_1e2 = float(bp[r2 <= r_1e2 ** 2].sum())
    # Ideal Gaussian encircled energy at 0.5*w0 is 1 - exp(-0.5) = 0.3935; at 1.0*w0 is 1 - exp(-2) = 0.8647
    # Excess kurtosis in x and y
    kx = float((bp * (X - x0) ** 4).sum() / (sx ** 4)) - 3.0
    ky = float((bp * (Y - y0) ** 4).sum() / (sy ** 4)) - 3.0
    print("=== 1. NIST Beam_Profile_5p5um.csv (focal plane, 5.5 um/px) ===")
    print(f"  shape={bp.shape} | D4sigma_x={d4sig_x:.2f} um, D4sigma_y={d4sig_y:.2f} um (mean={0.5*(d4sig_x+d4sig_y):.2f} um, README waist=49.5+/-5 um)")
    print(f"  actual_peak/ideal_gaussian_peak = {actual_peak/ideal_peak:.3f} (actual={actual_peak:.5f}, ideal={ideal_peak:.5f})")
    print(f"  encircled energy @ 0.5*w0: {ee_half:.4f} (ideal Gauss=0.3935) | @ 1.0*w0: {ee_1e2:.4f} (ideal Gauss=0.8647)")
    print(f"  excess kurtosis: kx={kx:.3f}, ky={ky:.3f} (ideal Gauss=0.0)")


def audit_meltpool_convection(name: str, vtk_path: Path, rho: float, cp: float, k_l: float, mu: float, dgamma_dT: float, T_liq: float, T_max_ref: float, L_char_um: float):
    d = read_lpbf_vtk(vtk_path)
    phi = d["fields"]["phi"]
    T = d["fields"]["temperature_K"]
    vel = d["fields"]["velocity_m_s"]  # (nx, ny, nz, 3)
    dx, dy, dz = d["spacing"]
    liq = (phi > 0.5) & (T >= T_liq)
    spd = np.linalg.norm(vel, axis=-1)
    u_liq_max = float(spd[liq].max()) if np.any(liq) else 0.0
    u_liq_mean = float(spd[liq].mean()) if np.any(liq) else 0.0
    u_y_liq_max = float(np.abs(vel[..., 1])[liq].max()) if np.any(liq) else 0.0
    u_x_liq_max = float(np.abs(vel[..., 0])[liq].max()) if np.any(liq) else 0.0
    u_z_liq_max = float(np.abs(vel[..., 2])[liq].max()) if np.any(liq) else 0.0
    # Interface liquid cells (0.1 < phi < 0.9, T >= T_liq)
    iface = (phi > 0.1) & (phi < 0.9) & (T >= T_liq)
    u_iface_max = float(spd[iface].max()) if np.any(iface) else 0.0
    u_y_iface_max = float(np.abs(vel[..., 1])[iface].max()) if np.any(iface) else 0.0

    alpha = k_l / (rho * cp)
    L_m = L_char_um * 1e-6
    Pe_max = u_liq_max * L_m / alpha
    Pe_mean = u_liq_mean * L_m / alpha
    dT = max(float(T[liq].max()) - T_liq, 1.0) if np.any(liq) else 100.0
    Ma = abs(dgamma_dT) * dT * L_m / (mu * alpha)
    Re_max = rho * u_liq_max * L_m / mu

    print(f"\n=== 2. Melt-Pool Convection Audit: {name} ({vtk_path.name}) ===")
    print(f"  alpha_l = {alpha:.3e} m^2/s | dT_pool = {dT:.1f} K | L_char = {L_char_um:.1f} um")
    print(f"  u_liq: max={u_liq_max:.3f} m/s, mean={u_liq_mean:.3f} m/s | (|ux|, |uy|, |uz|)_max = ({u_x_liq_max:.2f}, {u_y_liq_max:.2f}, {u_z_liq_max:.2f}) m/s")
    print(f"  u_iface (0.1<phi<0.9): max={u_iface_max:.3f} m/s, |uy|_max={u_y_iface_max:.3f} m/s")
    print(f"  Dimensionless: Pe(u_max)={Pe_max:.2f}, Pe(u_mean)={Pe_mean:.2f} | Ma={Ma:.1f} | Re(u_max)={Re_max:.1f}")


def main():
    audit_beam_profile()
    audit_meltpool_convection(
        "IN625_CaseB_hybrid3d",
        ROOT / "runs/nist_amb2018_in625_caseB_hybrid3d/vtk/frame_12005.vtk",
        rho=7640.0, cp=709.25, k_l=30.078, mu=0.0053, dgamma_dT=-3.7e-4, T_liq=1623.0, T_max_ref=2871.0, L_char_um=69.0,
    )
    audit_meltpool_convection(
        "Ti64_const_k44_3um",
        ROOT / "runs/nist_amb2022_scan_300us_D15_hybrid3d_gpures/vtk/frame_09960.vtk",
        rho=4405.0, cp=831.0, k_l=34.02, mu=0.0045, dgamma_dT=-2.6e-4, T_liq=1928.15, T_max_ref=5153.0, L_char_um=84.0,
    )


if __name__ == "__main__":
    main()
