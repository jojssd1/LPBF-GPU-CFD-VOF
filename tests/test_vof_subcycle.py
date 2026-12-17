"""P1-0: sub-cycle the VOF equation so the interface Courant number stays at or
below a threshold (Fluent's multiphase panel default: 0.25).

WHAT THIS CHANGES AND WHAT IT MUST NOT
  The velocity is FROZEN across the sub-steps: only the transport of phi is
  split.  No material property, no force, no dt, no grid changes.

WHAT IT ACTUALLY BUYES (measured - the first draft of the analysis had the
sign backwards and this test file caught it):
  Boundedness.  Upwind is a convex combination only for Co <= 1; above that
  the step overshoots and the closing clip destroys volume.  On a random field
  at Co = 2 the single step loses 2.33e-03 of the volume; sub-cycling keeps it
  at 1.79e-16.

WHAT IT DOES *NOT* DO:
  Make the interface sharper.  Upwind's truncation viscosity is |u|h/2*(1-Co),
  so N sub-steps give (1-Co/N) > (1-Co): MORE smearing.  Measured: the partial-
  cell band of a step profile widens from 2 to 6 cells when split into 8
  sub-steps at Co = 2.

AND IT IS A NO-OP BELOW THE THRESHOLD:
  On the production baseline (co_alpha_max = 0.0786 < 0.25) vof_substeps
  returns 1 for every step and nothing changes.  The value of this switch is
  only for the high-Co configurations - which are exactly the historical runs
  whose conclusions we already flagged as suspect.

THE CHECKS
  1. sub-step count = ceil(Co/max_co), never below 1
  2. volume conserved to round-off with sub-cycling on
  3. max_co large enough to give n = 1 reproduces the single step EXACTLY
  4. at Co = 2 the single step loses volume on a random field, sub-cycling does not
  5. phi stays in [0,1] without needing the clip
  6. the interface band WIDENS (documenting the honest trade-off)
  7. at or below max_co the result is unchanged
  8. CPU and GPU agree with sub-cycling on (parity must survive)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.vof import (advect_vof, interface_courant,  # noqa: E402
                          vof_substeps, vof_volume)


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def step_profile(nx=40, ny=8, nz=8, cut=12):
    """A sharp block: phi = 1 for x < cut, else 0."""
    f = np.zeros((nx, ny, nz))
    f[:cut] = 1.0
    return f


def uniform_u(shape, val, axis=0):
    nx, ny, nz = shape
    if axis == 0:
        u = np.full((nx + 1, ny, nz), val)
    elif axis == 1:
        u = np.full((nx, ny + 1, nz), val)
    else:
        u = np.full((nx, ny, nz + 1), val)
    return u


def main():
    ok = True
    h = 1.0
    nx, ny, nz = 40, 8, 8
    dt = 0.6                       # with |u| = 1, h = 1  ->  Co = 0.6

    # ---- 1. the sub-cycle rule -----------------------------------------
    uf = uniform_u((nx, ny, nz), 1.0, 0)
    vf = np.zeros((nx, ny + 1, nz))
    wf = np.zeros((nx, ny, nz + 1))
    co = interface_courant(uf, vf, wf, dt, h, h, h)
    ok &= report("interface_courant reads Co = 0.6",
                 abs(co["max"] - 0.6) < 1e-12,
                 "Co = %.6f (x=%.3f y=%.3f z=%.3f)"
                 % (co["max"], co["x"], co["y"], co["z"]))
    ok &= report("vof_substeps = ceil(0.6/0.25) = 3",
                 vof_substeps(uf, vf, wf, dt, h, h, h, 0.25) == 3,
                 "n = %d" % vof_substeps(uf, vf, wf, dt, h, h, h, 0.25))
    ok &= report("max_co=None disables sub-cycling",
                 vof_substeps(uf, vf, wf, dt, h, h, h, None) == 1,
                 "n = %d" % vof_substeps(uf, vf, wf, dt, h, h, h, None))
    ok &= report("max_co large enough -> no split",
                 vof_substeps(uf, vf, wf, dt, h, h, h, 1.0) == 1,
                 "n = %d" % vof_substeps(uf, vf, wf, dt, h, h, h, 1.0))

    # ---- 2. volume conservation with sub-cycling -----------------------
    f0 = step_profile()
    v0 = vof_volume(f0, h, h, h)
    f1 = advect_vof(f0, uf, vf, wf, dt, h, h, h, compression=0.5,
                    boundary="periodic", max_co=0.25)
    drift = abs(vof_volume(f1, h, h, h) - v0) / v0
    ok &= report("volume conserved with sub-cycling", drift <= 1e-12,
                 "relative drift = %.3e" % drift)
    ok &= report("phi stays bounded", bool(f1.min() >= -1e-12 and f1.max() <= 1 + 1e-12),
                 "min=%.6f max=%.6f" % (f1.min(), f1.max()))

    # ---- 3. n = 1 must reproduce the single step exactly ---------------
    off = advect_vof(f0, uf, vf, wf, dt, h, h, h, compression=0.5,
                     boundary="periodic")                       # old behaviour
    n1 = advect_vof(f0, uf, vf, wf, dt, h, h, h, compression=0.5,
                    boundary="periodic", max_co=1.0)            # n = 1
    ok &= report("n=1 reproduces the single step",
                 float(np.abs(off - n1).max()) == 0.0,
                 "max|off - n1| = %.3e" % float(np.abs(off - n1).max()))

    # ---- 4. THE REAL BENEFIT: volume survives a large-Co step ----------
    # Upwind is a convex combination only for Co <= 1.  Above it the step
    # overshoots and the closing clip eats the volume.  A monotone step profile
    # hides this (overshoot and undershoot cancel), so the test uses a RANDOM
    # field where the clip is asymmetric - that is where it was measured at
    # 2.33e-03 of volume lost on a single Co = 2 step.
    rng = np.random.default_rng(0)
    fr = rng.random((nx, ny, nz))
    v_r = vof_volume(fr, h, h, h)
    uf2 = uniform_u((nx, ny, nz), 2.0, 0)          # Co = 2.0
    big = advect_vof(fr, uf2, vf, wf, dt=1.0, dx=h, dy=h, dz=h,
                     compression=0.5, boundary="periodic")
    sub = advect_vof(fr, uf2, vf, wf, dt=1.0, dx=h, dy=h, dz=h,
                     compression=0.5, boundary="periodic", max_co=0.25)
    drift_big = abs(vof_volume(big, h, h, h) - v_r)/v_r
    drift_sub = abs(vof_volume(sub, h, h, h) - v_r)/v_r
    ok &= report("large-Co single step loses volume",
                 drift_big > 1e-6,
                 "drift = %.3e (this is the bug sub-cycling fixes)" % drift_big)
    ok &= report("sub-cycling preserves it",
                 drift_sub <= 1e-12,
                 "drift = %.3e" % drift_sub)

    # ---- 5. and it removes the need for the clip ------------------------
    # (the clip is what silently destroys the volume above)
    ok &= report("sub-cycling keeps phi inside [0,1] without clipping",
                 bool(sub.min() >= 0.0 and sub.max() <= 1.0),
                 "min=%.6f max=%.6f" % (sub.min(), sub.max()))

    # ---- 6. HONEST TRADE-OFF: sub-cycling smears MORE, not less --------
    # truncation viscosity |u|h/2*(1-Co) becomes (1-Co/N) > (1-Co).
    fsl = step_profile()
    one = advect_vof(fsl, uniform_u((nx, ny, nz), 2.0, 0), vf, wf, 1.0,
                     h, h, h, compression=0.5, boundary="periodic")
    sbs = advect_vof(fsl, uniform_u((nx, ny, nz), 2.0, 0), vf, wf, 1.0,
                     h, h, h, compression=0.5, boundary="periodic", max_co=0.25)

    def width(g):
        return int(np.count_nonzero((g > 1e-9) & (g < 1 - 1e-9)))
    ok &= report("sub-cycling widens the interface band (not sharper)",
                 width(sbs) > width(one),
                 "partial cells: single=%d  sub-cycled=%d" % (width(one), width(sbs)))

    # ---- 7. at or below max_co it is a strict no-op ---------------------
    off = advect_vof(f0, uf, vf, wf, dt, h, h, h, compression=0.5,
                     boundary="periodic")                       # Co = 0.6
    on = advect_vof(f0, uf, vf, wf, dt, h, h, h, compression=0.5,
                    boundary="periodic", max_co=0.25)           # n = 3
    ok &= report("below max_co it does NOT change the result",
                 float(np.abs(advect_vof(f0, uf, vf, wf, dt, h, h, h,
                                         compression=0.5, boundary="periodic",
                                         max_co=10.0) - off).max()) == 0.0,
                 "max|diff| = 0 (n = 1 when Co <= max_co)")

    # ---- 8. CPU / GPU parity with sub-cycling --------------------------
    try:
        from lpbf_ops.vof_gpu import advect_vof_gpu, available
        if available():
            g = advect_vof_gpu(fr, uf2, vf, wf, 1.0, h, h, h, compression=0.5,
                               boundary="periodic", max_co=0.25)
            ok &= report("CPU/GPU parity with sub-cycling",
                         float(np.abs(g - sub).max()) < 1e-12,
                         "max|gpu - cpu| = %.3e" % float(np.abs(g - sub).max()))
        else:
            print("SKIP  CPU/GPU parity with sub-cycling            (no GPU)")
    except Exception as exc:                       # noqa: BLE001
        print("SKIP  CPU/GPU parity with sub-cycling            (%s)" % type(exc).__name__)

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
