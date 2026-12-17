"""P0-4: the surface trend and the usable-time window.

WHAT THIS LOCKS
  Every run now reports
      summary["surface_trend"]        per-snapshot range/grid_energy/roughness
      summary["surface_ok_until_us"]  FIRST time grid_energy crosses 0.3
  so the answer is a WINDOW ("the surface is usable for t < X"), not the vague
  verdict "the surface is unusable".  The old report had to be re-derived by
  hand from the snapshot file every time.

THE RULER
  range = max-min is an extremum statistic and cannot be the ruler: on the gs0
  field 94.7% of the variance sits at |k| >= 20.  grid_energy says how much of
  the field is grid-scale at all; roughness_cells scales it by the cell size so
  a nearly flat field does not read as "100% noisy".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.metrics import (grid_energy, interface_height_um,  # noqa: E402
                              range_smooth_um, roughness_cells,
                              surface_trend)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def wave_phi(nx=200, ny=20, nz=20, amp_um=0.5, wavelength=32.0, dirty=False,
             dirty_amp_um=0.5):
    """A metal block whose top surface is a clean wave, optionally with a
    grid-scale (2-cell) ripple on top of it."""
    z = (np.arange(nz) + 0.5)
    x = np.arange(nx)
    h_um = (nz*1.0)/nz            # dz in um, chosen as 1.0 for the metric
    # interface height in cells
    zif = (nz - 3.0) + amp_um*np.sin(2*np.pi*x/wavelength)[:, None]*np.ones((1, ny))
    if dirty:
        zif = zif + dirty_amp_um*((-1.0)**x)[:, None]*np.ones((1, ny))
    phi = np.clip(zif[:, :, None] - z[None, None, :] + 0.5, 0.0, 1.0)
    return phi, h_um


def main():
    ok = True
    dz_m = 1e-6                    # 1 um in METRES: interface_height_um returns um
    h_cell_um = dz_m*1e6           # = 1.0 um

    # ---- 1. clean wave: grid_energy ~ 0, no crossing ---------------------
    phi_c, _ = wave_phi(dirty=False)
    h = interface_height_um(phi_c, dz_m)
    ge_c = grid_energy(h)
    ok &= report("clean wave: grid_energy small", ge_c < 0.02,
                 "grid_energy = %.4f" % ge_c)
    ok &= report("clean wave: range_smooth ~ 2*A0",
                 abs(range_smooth_um(h) - 1.0) < 0.15,
                 "range_smooth = %.3f um (target 1.0)" % range_smooth_um(h))

    # ---- 2. dirty wave: grid_energy ~ 1 ---------------------------------
    phi_d, _ = wave_phi(dirty=True, dirty_amp_um=1.0)
    h2 = interface_height_um(phi_d, dz_m)
    ge_d = grid_energy(h2)
    ok &= report("dirty wave: grid_energy large", ge_d > 0.5,
                 "grid_energy = %.4f" % ge_d)
    ok &= report("roughness_cells sees the ripple",
                 roughness_cells(h2, h_cell_um) > 0.1,
                 "roughness = %.3f cells" % roughness_cells(h2, h_cell_um))

    # ---- 3. surface_trend reports a window ------------------------------
    snaps, steps = [], []
    for k, dirty in enumerate([False, False, True, True]):
        p, _ = wave_phi(dirty=dirty, dirty_amp_um=1.0)
        snaps.append(p)
        steps.append((k + 1)*10)
    t = surface_trend(snaps, steps, dt=1e-6, dz=dz_m, threshold=0.3)
    ok &= report("trend has one point per snapshot",
                 len(t["points"]) == len(snaps),
                 "%d points" % len(t["points"]))
    ok &= report("ok_until_us is the FIRST crossing",
                 t["ok_until_us"] is not None and abs(t["ok_until_us"] - 30.0) < 1e-9,
                 "ok_until_us = %s (expected 30.0)" % t["ok_until_us"])
    ok &= report("points are ordered in time",
                 all(t["points"][i]["t_us"] < t["points"][i+1]["t_us"]
                     for i in range(len(t["points"]) - 1)),
                 "t_us = %s" % [p["t_us"] for p in t["points"]])

    # ---- 4. a never-dirty run reports None, not 0 -----------------------
    snaps2 = [wave_phi(dirty=False)[0] for _ in range(3)]
    t2 = surface_trend(snaps2, [10, 20, 30], dt=1e-6, dz=dz_m, threshold=0.3)
    ok &= report("clean run: ok_until_us is None (not 0)",
                 t2["ok_until_us"] is None,
                 "ok_until_us = %s" % t2["ok_until_us"])

    # ---- 5. every point carries the full ruler set ----------------------
    keys = {"step", "t_us", "range_raw_um", "range_smooth_um",
            "grid_energy", "roughness_cells", "std_um"}
    ok &= report("every point names its ruler",
                 all(keys <= set(p) for p in t["points"]),
                 "keys = %s" % sorted(t["points"][0].keys()))

    # ---- 6. THE RELIEF FLOOR (found on base800_p0) ----------------------
    # While the surface is still flat, grid_energy is a fraction of ~zero
    # variance and can read 0.65 on a field with 0.011 um of relief.  Those
    # points must not be allowed to set ok_until_us.
    flat = np.clip(1.0 + 1e-6*np.random.default_rng(0).standard_normal((60, 8, 20)),
                   0.0, 1.0)                       # ~0 relief, tiny noise
    noisy = wave_phi(dirty=True, dirty_amp_um=1.0)[0]   # real relief + ripple
    snaps3 = [flat, flat, noisy, noisy]
    steps3 = [10, 20, 30, 40]
    t3 = surface_trend(snaps3, steps3, dt=1e-6, dz=dz_m, threshold=0.3)
    ok &= report("near-flat snapshots are not scored",
                 t3["unscored_count"] == 2,
                 "unscored = %d, floor = %.3f um"
                 % (t3["unscored_count"], t3["min_std_um"]))
    ok &= report("flat points cannot set ok_until_us",
                 t3["ok_until_us"] is not None and abs(t3["ok_until_us"] - 30.0) < 1e-9,
                 "ok_until_us = %s (expected 30.0, not 10.0)" % t3["ok_until_us"])
    ok &= report("unscored points carry grid_energy = None",
                 all(p["grid_energy"] is None for p in t3["points"][:2]),
                 "first two points unscored")
    ok &= report("scoring_started_us is recorded",
                 t3["scoring_started_us"] is not None
                 and abs(t3["scoring_started_us"] - 30.0) < 1e-6,
                 "scoring_started_us = %s" % t3["scoring_started_us"])

    # ---- 7. TRACK SEGMENT (P0-D, 2026-10-27) ---------------------------
    # A dirty ENTRY and a clean TRACK: the domain-wide fraction is high, the
    # track fraction is low.  This is base800_hnorm in miniature: 0.718 global
    # vs 0.169 for x >= 200 um.
    def banded_phi(nx=200, ny=20, nz=20, dirty_x=80):
        x = np.arange(nx)
        z = np.arange(nz) + 0.5
        zif = (nz - 3.0) + 0.5*np.sin(2*np.pi*x/32.0)[:, None]*np.ones((1, ny))
        zif = zif + 0.8*((-1.0)**x * (x < dirty_x))[:, None]*np.ones((1, ny))
        return np.clip(zif[:, :, None] - z[None, None, :] + 0.5, 0.0, 1.0)

    pb = banded_phi()
    full = surface_trend([pb], [10], dt=1e-6, dz=dz_m, threshold=0.3)
    track = surface_trend([pb], [10], dt=1e-6, dz=dz_m, threshold=0.3,
                          x0_cells=80)
    ge_full = full["points"][0]["grid_energy"]
    ge_track = track["points"][0]["grid_energy"]
    ok &= report("entry artifact makes the domain fraction high",
                 ge_full > 0.5, "global grid_energy = %.3f" % ge_full)
    ok &= report("track fraction excludes the entry artifact",
                 ge_track < 0.1, "track grid_energy = %.4f" % ge_track)
    ok &= report("track crossing is None, global crossing is set",
                 full["ok_until_us"] == 10.0 and track["ok_until_us"] is None,
                 "global %s, track %s" % (full["ok_until_us"],
                                          track["ok_until_us"]))
    ok &= report("kcut is rescaled to keep the physical cutoff",
                 abs(full["kcut"] - 20.0) < 1e-12
                 and abs(track["kcut"] - 12.0) < 1e-12,
                 "full %.2f, track %.2f" % (full["kcut"], track["kcut"]))
    ok &= report("the trim is recorded",
                 full["x0_cells"] == 0 and track["x0_cells"] == 80
                 and full["kcut_full"] == 20.0 and track["kcut_full"] == 20.0,
                 "full x0=%d, track x0=%d" % (full["x0_cells"],
                                              track["x0_cells"]))
    ok &= report("track relief excludes the entry ripple",
                 track["points"][0]["range_raw_um"]
                 < 0.6*full["points"][0]["range_raw_um"],
                 "track %.2f vs full %.2f um"
                 % (track["points"][0]["range_raw_um"],
                    full["points"][0]["range_raw_um"]))
    ok &= report("x0=0 is bit-identical to the whole-domain ruler",
                 ge_full == grid_energy(interface_height_um(pb, dz_m)),
                 "max|diff| = %.1e" % abs(ge_full - grid_energy(
                     interface_height_um(pb, dz_m))))
    try:
        surface_trend([pb], [10], dt=1e-6, dz=dz_m, x0_cells=198)
        raised = False
    except ValueError:
        raised = True
    ok &= report("a trim that leaves <4 columns raises", raised, "ValueError")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
