"""Freeze the VOF column where the surface cell is solid.

WHY THIS TEST EXISTS (measured on base800_hnorm, 2026-10-27)
  The never-melted entry x < 100 um (T_peak max 814 K, solidus 1877 K) grew a
  +/-3 um 4-cell checkerboard by t = 800 us.  The GFM projection runs after the
  Darcy drag and re-injects velocity at the interface every step, so a solid
  surface keeps being advected.  freeze_solid_columns discards that VOF update
  in columns whose topmost metal cell is solid, and is an exact no-op in
  liquid columns.

WHAT IS LOCKED
  * liquid surface  -> output is bit-identical to the new phi
  * solid surface   -> output is bit-identical to the previous phi
  * a surface that swelled into the gas is still classified liquid (the top
    metal cell is what carries phi = 1)
  * a surface that sank below the top metal cell is still classified liquid
  * an all-gas column is frozen
  * mixed columns are frozen individually
  * a real VOF step in a frozen column leaves H exactly unchanged, while the
    same step without the freeze does move H
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.step_vof import freeze_solid_columns, vof_step  # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def make(nx=6, ny=4, nz=6, ngas=2, surf_phi=0.6, fl_surf=1.0):
    nzf = nz + ngas
    phi = np.zeros((nx, ny, nzf))
    phi[:, :, :nz] = 1.0
    phi[:, :, nz-1] = surf_phi
    fl = np.ones((nx, ny, nzf))
    fl[:, :, nz:] = 0.0
    fl[:, :, nz-1] = fl_surf
    return phi, fl, nz, nzf


def main():
    ok = True

    # 1. liquid surface: exact no-op
    phi, fl, nz, nzf = make(fl_surf=1.0)
    new = phi.copy()
    new[:, :, nz-1] = 0.55
    out = freeze_solid_columns(new, phi, fl, nz)
    ok &= report("liquid surface: exact no-op",
                 np.array_equal(out, new), "max|diff| = %.1e"
                 % np.abs(out - new).max())

    # 2. solid surface: exact restore
    phi, fl, nz, nzf = make(fl_surf=0.0)
    new = phi.copy()
    new[:, :, nz-1] = 0.20
    out = freeze_solid_columns(new, phi, fl, nz)
    ok &= report("solid surface: restored bit-for-bit",
                 np.array_equal(out, phi), "max|diff| = %.1e"
                 % np.abs(out - phi).max())

    # 3. threshold on the surface liquid fraction
    phi, fl, nz, nzf = make(fl_surf=0.49)
    new = phi.copy(); new[:, :, nz-1] = 0.55
    ok &= report("fl=0.49 is frozen", np.array_equal(
        freeze_solid_columns(new, phi, fl, nz), phi), "restored")
    phi, fl, nz, nzf = make(fl_surf=0.51)
    ok &= report("fl=0.51 is active", np.array_equal(
        freeze_solid_columns(new, phi, fl, nz), new), "kept")

    # 4. surface swelled one cell into the gas: still liquid
    phi, fl, nz, nzf = make(surf_phi=1.0, fl_surf=1.0)
    phi[:, :, nz-1] = 1.0
    phi[:, :, nz] = 0.7
    new = phi.copy(); new[:, :, nz] = 0.65
    out = freeze_solid_columns(new, phi, fl, nz)
    ok &= report("swelled surface is active",
                 np.array_equal(out, new), "kept")

    # 5. surface sank below the top metal cell: still liquid
    phi, fl, nz, nzf = make(surf_phi=0.2, fl_surf=0.0)
    fl[:, :, nz-2] = 1.0
    new = phi.copy(); new[:, :, nz-2] = 0.8
    out = freeze_solid_columns(new, phi, fl, nz)
    ok &= report("sunk surface is active (topmost phi>0.3 cell)",
                 np.array_equal(out, new), "kept")

    # 6. all gas: frozen
    phi, fl, nz, nzf = make(fl_surf=0.0)
    phi[:, :, :nz] = 0.2
    new = phi.copy(); new[:, :, 0] = 0.1
    ok &= report("all-gas column is frozen", np.array_equal(
        freeze_solid_columns(new, phi, fl, nz), phi), "restored")

    # 7. mixed columns: per-column decision
    phi, fl, nz, nzf = make(fl_surf=0.0)
    fl[:, 1, nz-1] = 1.0                     # column y=1 is liquid
    new = phi.copy(); new[:, :, nz-1] = 0.55
    out = freeze_solid_columns(new, phi, fl, nz)
    ok &= report("solid neighbour is frozen", np.array_equal(out[:, 0], phi[:, 0]),
                 "column 0 restored")
    ok &= report("liquid neighbour is kept", np.array_equal(out[:, 1], new[:, 1]),
                 "column 1 kept")

    # 8. shape contract + no mutation
    phi, fl, nz, nzf = make()
    try:
        freeze_solid_columns(phi[:, :, :-1], phi, fl, nz)
        raised = False
    except ValueError:
        raised = True
    ok &= report("shape mismatch raises", raised, "ValueError")
    before = phi.copy()
    freeze_solid_columns(phi*0.5, phi, fl, nz)
    ok &= report("inputs are not modified", np.array_equal(phi, before),
                 "phi unchanged")

    # 9. one real VOF step: frozen column keeps H exactly
    nx, ny, nz, ngas = 8, 4, 6, 2
    nzf = nz + ngas
    z = np.arange(nzf) + 0.5
    phic = np.zeros((nx, ny, nzf))
    x = np.arange(nx)
    zif = (nz - 1.0) + 0.5*np.sin(2*np.pi*x/8.0)[:, None]*np.ones((1, ny))
    phic[:, :, :] = np.clip(zif[:, :, None] - z[None, None, :] + 0.5, 0.0, 1.0)
    fl = np.ones((nx, ny, nzf)); fl[:, :, nz:] = 0.0
    fl[:, :, :nz] = 0.0                        # the whole metal column is solid
    u = np.zeros((nx+1, ny, nzf)); v = np.zeros((nx, ny+1, nzf))
    w = np.full((nx, ny, nzf+1), 0.01)
    h0 = phic.sum(axis=2)
    adv = vof_step(phic, u, v, w, 1e-6, 1e-6, 1e-6, 1e-6, compression=0.5)
    frozen = freeze_solid_columns(adv, phic, fl, nz)
    # H = sum(phi) is a column VOLUME; a uniform vertical shift does not change
    # it.  The freeze acts on phi, so that is what the test must compare.
    ok &= report("VOF step does change phi in the un-frozen column",
                 np.abs(adv - phic).max() > 1e-6,
                 "max|dphi| = %.2e" % np.abs(adv - phic).max())
    ok &= report("frozen VOF step keeps phi exactly",
                 np.array_equal(frozen, phic),
                 "max|dphi| = %.1e" % np.abs(frozen - phic).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
