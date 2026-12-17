#!/usr/bin/env python3
"""Deep physics & energy budget audit on saved runs (no guessing)."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from plot_meltpool_morphology import read_lpbf_vtk
from lpbf_ops.raytrace_laser import RayTraceLaserParameters, trace_keyhole_rays


def audit_case(name: str, run_dir: Path, ks: float, kl: float, T0: float, T_liq: float):
    vtks = sorted((run_dir / "vtk").glob("frame_*.vtk"))
    csvs = sorted(run_dir.glob("*_diag.csv"))
    if not vtks or not csvs:
        print(f"[{name}] missing vtk or csv")
        return
    rows = list(csv.DictReader(csvs[0].open()))
    t = np.array([float(r["t_us"]) for r in rows])
    P_in = np.array([float(r["P_in_W"]) for r in rows]) * 2.0  # full-domain equivalent
    P_abs = np.array([float(r["P_absorbed_W"]) for r in rows]) * 2.0
    P_evap = np.array([float(r["P_evap_W"]) for r in rows]) * 2.0
    eta = np.array([float(r["eta_eff"]) for r in rows])
    kh = np.array([float(r["keyhole_depth_um"]) for r in rows])
    dm = np.array([float(r["melt_depth_um"]) for r in rows])
    wm = np.array([float(r["melt_width_um"]) for r in rows])

    last = read_lpbf_vtk(vtks[-1])
    T = last["fields"]["temperature_K"]
    phi = last["fields"]["phi"]
    dx, dy, dz = last["spacing"]
    nx, ny, nz = T.shape

    # Exact bottom boundary flux audit (Dirichlet T0 at z=0 cell face or cell center)
    T_k0 = T[:, :, 0]
    T_k1 = T[:, :, 1]
    T_k2 = T[:, :, 2]
    dT_k0 = T_k0 - T0
    # Flux across bottom boundary face assuming T(z=0)=T0 at half-cell below k=0 center, and flux between k=0 & k=1
    Q_bot_half = 2.0 * ks * float(np.sum(dT_k0) / (0.5 * dz)) * dx * dy
    Q_bot_01 = 2.0 * ks * float(np.sum(T_k1 - T_k0) / dz) * dx * dy
    # Also check vertical temperature profile directly under the hottest pool spot
    ix_deep = int(np.argmax(np.sum((phi > 0.5) & (T >= T_liq), axis=(1, 2))))
    iz_col = np.where((phi[ix_deep, 0, :] > 0.5) & (T[ix_deep, 0, :] >= T_liq))[0]
    iz_bot = int(iz_col.min()) if iz_col.size else 0

    print(f"\n================ {name} ({vtks[-1].name}, dx={dx*1e6:.1f}um) ================")
    print(f"  t_end={t[-1]:.2f} us | late(150-300us): eta={eta[t>=150].mean():.4f}, KH={kh[t>=150].mean():.1f}um (max {kh.max():.1f}), D={dm[t>=150].mean():.1f}um (max {dm.max():.1f}), W={wm[t>=150].mean():.1f}um")
    print(f"  Bottom T[k=0]: min={T_k0.min():.2f} K, max={T_k0.max():.2f} K (dT_max={dT_k0.max():.2f} K) | T[k=1] max={T_k1.max():.2f} K | T[k=2] max={T_k2.max():.2f} K")
    print(f"  Bottom conductive heat loss (full-domain): Q_bot(half-cell)={Q_bot_half:.3f} W ({100*Q_bot_half/max(P_abs[-1],1e-9):.2f}% of P_abs={P_abs[-1]:.2f} W), Q(0->1)={Q_bot_01:.3f} W")
    print(f"  Integral Energy over run (trapezoidal): E_in={np.trapz(P_in, t*1e-6)*1e3:.3f} mJ, E_abs={np.trapz(P_abs, t*1e-6)*1e3:.3f} mJ, E_evap={np.trapz(P_evap, t*1e-6)*1e3:.3f} mJ ({100*np.trapz(P_evap,t)/max(np.trapz(P_abs,t),1e-9):.1f}% of E_abs)")
    print(f"  Final row forces: P_abs={P_abs[-1]:.2f}W, P_evap={P_evap[-1]:.2f}W, F_sig={float(rows[-1]['F_sigma_max_N_m3']):.2e}, F_mar={float(rows[-1]['F_marangoni_max_N_m3']):.2e}, F_rec={float(rows[-1]['F_recoil_max_N_m3']):.2e}, P_rec={float(rows[-1]['P_recoil_max_Pa']):.2e} Pa")

    # Raytrace breakdown on middle/late VTK if Ti64
    if "Ti64" in name and len(vtks) >= 2:
        v_mid = vtks[len(vtks) // 2]
        dm_mid = read_lpbf_vtk(v_mid)
        phi_m = dm_mid["fields"]["phi"]
        T_m = dm_mid["fields"]["temperature_K"]
        r_m = rows[len(rows) // 2]
        bx = 60e-6 + 0.7 * float(r_m["t_us"]) * 1e-6
        lp = RayTraceLaserParameters(
            power_w=98.1, r0_m=61.25e-6, rays_per_axis=32, max_bounces=16,
            n_refract=3.5, k_extinct=4.4,
            beam_dir=(np.sin(np.radians(7.0)), 0.0, -np.cos(np.radians(7.0))),
            y_symmetry=True,
        )
        _, info = trace_keyhole_rays(phi_m, dx, dy, dz, bx, 0.0, lp, use_warp=False)
        print(f"  Raytrace breakdown @ {v_mid.name} (k=4.4 test): eta_eff={info['effective_absorptivity']:.4f}, eta_1st={info['first_bounce_absorptivity']:.4f}, mean_bounces={info['mean_bounces']:.2f}, max_bounces={info['max_bounces_observed']}")


def main():
    audit_case("Ti64_const_k44_3um", ROOT / "runs/nist_amb2022_scan_300us_D15_hybrid3d_gpures", 5.15, 34.02, 300.0, 1928.15)
    audit_case("Ti64_drude1878_3um", ROOT / "runs/nist_amb2022_scan_300us_D15_temp_optics", 5.15, 34.02, 300.0, 1928.15)
    audit_case("Ti64_boil3560_3um", ROOT / "runs/nist_amb2022_scan_300us_D15_boil_optics", 5.15, 34.02, 300.0, 1928.15)
    audit_case("Ti64_plume_2um", ROOT / "runs/nist_amb2022_scan_300us_D17_2um_plume", 5.15, 34.02, 300.0, 1928.15)
    audit_case("IN625_hyb3d_3um", ROOT / "runs/nist_amb2018_in625_caseB_hybrid3d", 12.0, 29.0, 298.15, 1623.0)


if __name__ == "__main__":
    main()
