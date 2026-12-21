"""Pool-size metrics that do not depend on where the beam happens to be.

clean_solver.run_case reports W_iso_max_um / D_iso_max_um from pool_metrics(),
which interpolates the y-z plane *at the beam centre*.  For a moving source the
deepest section sits behind the beam, so that metric under-reports both W and D
and is mesh-quantised.  The envelope of the per-cell peak field is the quantity
that matches a cross-section measurement made after the track is complete.
"""
from __future__ import annotations

import numpy as np


def pool_envelope_um(peak_temperature, centers, iso_K, y_symmetry=True,
                     z_top=None, mask=None, cell_width_m=None) -> dict:
    """Width and depth of the region that ever exceeded iso_K.

    peak_temperature : per-cell maximum over the whole run [K]
    centers          : (n, 3) cell centres [m]
    mask             : optional boolean mask (e.g. phi > 0.5 for true metal)
    cell_width_m     : if given, measure width to cell edges, like instantaneous CSV
    """
    T = np.asarray(peak_temperature, dtype=float).ravel()
    C = np.asarray(centers, dtype=float)
    if T.shape[0] != C.shape[0]:
        raise ValueError("peak_temperature and centers must have the same length")
    if not np.all(np.isfinite(T)):
        raise ValueError("peak_temperature must be finite")
    melt = T >= float(iso_K)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.shape != T.shape:
            raise ValueError("mask must match peak_temperature")
        melt = melt & m
    if not np.any(melt):
        return {"W_um": 0.0, "D_um": 0.0, "n_cells_ever_melted": 0}
    top = float(C[:, 2].max()) if z_top is None else float(z_top)
    y = C[melt, 1]
    if y_symmetry:
        half = float(np.max(np.abs(y)))
        width = 2.0 * half
    else:
        width = float(y.max() - y.min())
    depth = top - float(C[melt, 2].min())
    if cell_width_m is not None:
        width += float(cell_width_m)
        depth = max(0.0, depth)
    return {"W_um": width * 1e6, "D_um": depth * 1e6,
            "n_cells_ever_melted": int(np.count_nonzero(melt))}


# ---------------------------------------------------------------------------
# Interface quality metrics (P0-4).  These live here so a run can score its own
# surface in memory instead of only after the snapshot file exists.
#
# WHY range=max-min IS NOT the ruler (independent review, 2026-10-23):
#   on the gs0 field 94.7% of the variance sits at |k| >= 20 (grid scale), so
#   max-min is an EXTREMUM statistic - it measures which run happened to throw a
#   spike.  range_smooth filters first; grid_energy says how much of the field
#   is grid-scale at all; roughness_cells scales the grid part by the cell size
#   so a nearly flat field does not read as "100% noisy".
# ---------------------------------------------------------------------------

def interface_height_um(phi3, dz):
    """Liquid depth per column H(x, y) in um: sum(phi) over z times dz."""
    return np.sum(np.asarray(phi3, dtype=float), axis=2) * float(dz) * 1e6


def binomial_filter_2d(h, passes: int = 2):
    """2D binomial [1,2,1]/4 spatial filter to eliminate Nyquist (2*dx) checkerboard noise.

    Preserves volume/mean and macroscopic curvature while removing odd-even decoupling.
    """
    out = np.asarray(h, dtype=float).copy()
    for _ in range(max(0, int(passes))):
        p = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = 0.5 * p[1:-1, :] + 0.25 * (p[:-2, :] + p[2:, :])
        p = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = 0.5 * p[:, 1:-1] + 0.25 * (p[:, :-2] + p[:, 2:])
    return out


def box_filter(h, radius=2):
    """(2r+1)^2 box filter with edge replication."""
    h = np.asarray(h, dtype=float)
    r = int(radius)
    p = np.pad(h, r, mode="edge")
    out = np.zeros_like(h)
    for i in range(2*r + 1):
        for j in range(2*r + 1):
            out += p[i:i + h.shape[0], j:j + h.shape[1]]
    return out/float((2*r + 1)**2)


def range_raw_um(h):
    return float(np.asarray(h, dtype=float).max() - np.asarray(h, dtype=float).min())


def range_smooth_um(h, radius=2):
    """max-min AFTER a box filter - the physical relief [um]."""
    s = box_filter(h, radius)
    return float(s.max() - s.min())


def grid_energy(h, kcut=20.0):
    """Fraction of the height-field variance at horizontal |k| >= kcut.

    kcut is in MODE INDEX units on the (nx, ny) field, i.e. it is wavenumber
    times the domain length, not 1/m.
    """
    d = np.asarray(h, dtype=float)
    d = d - d.mean()
    F = np.fft.rfft2(d)
    P = np.abs(F)**2
    kx = np.fft.fftfreq(d.shape[0])*d.shape[0]
    ky = np.fft.rfftfreq(d.shape[1])*d.shape[1]
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kmag = np.sqrt(KX*KX + KY*KY)
    tot = P.sum()
    if tot <= 0:
        return 0.0
    return float(P[kmag >= kcut].sum()/tot)


def roughness_cells(h, h_cell_um=5.0, kcut=20.0):
    """Grid-scale RMS of the interface height, in CELLS.

    A nearly flat field has grid_energy ~ 1 by construction (there is no other
    energy), so the number only means something once it is scaled by the actual
    amplitude and by the cell size.
    """
    h = np.asarray(h, dtype=float)
    return float(np.sqrt(grid_energy(h, kcut))*h.std()/float(h_cell_um))


def surface_trend(phi_snaps, steps, dt, dz, kcut=20.0, threshold=0.3,
                  min_std_um=None, x0_cells=0, times_s=None):
    """Score a list of interface snapshots and say how long the surface stays
    usable.

    phi_snaps : sequence of (nx, ny, nz) volume-fraction fields or 2D heights in um
    steps     : the step index of each snapshot
    dt        : time step [s]
    dz        : cell size [m] (used for the height field; dy is assumed equal)
    min_std_um: relief floor below which grid_energy is NOT scored
    x0_cells  : score only columns x >= x0_cells (0 = the whole domain).
                kcut is rescaled by the remaining fraction so the physical
                cutoff stays the same number of cells, not the same number of
                FFT modes.

    WHY x0_cells EXISTS (base800_hnorm, 2026-10-27)
      The domain-wide grid_energy was dominated by the entry zone: at
      t = 800 us the never-melted x < 100 um region had a +/-3 um 4-cell
      checkerboard while the scanned track was clean.  The global number said
      0.718; the track x >= 200 um said 0.169.  A domain-wide spectral
      fraction cannot tell a localized artifact from a global one, so the
      caller needs to be able to ask "how is the TRACK surface" separately
      from "how is the whole box".

    Returns {"points": [...], "ok_until_us": float or None, ...}.
    ok_until_us is the FIRST time grid_energy exceeds `threshold` among the
    SCORED points; None means it never did.  Everything before that time is the
    usable window.

    WHY THE RELIEF FLOOR EXISTS (found on the base800_p0 baseline run)
      grid_energy is a FRACTION of the variance.  While the surface is still
      essentially flat there is no variance to take a fraction of, and the
      ratio is meaningless - it can read 0.65 on a field whose total relief is
      0.011 um.  Scoring those points made the baseline report a usable window
      of "t < 3.75 us" when the real crossing is at t = 510 us.

      The floor defaults to 1% of a cell of RMS relief (0.05 um on a 5 um
      grid).  Points below it are still REPORTED (so the ramp-up is visible)
      but carry scored=False and are excluded from ok_until_us.

      This is the same class of error as RULER.md's "wrong denominator": a
      ratio whose denominator is ~0 has no ruler at all.
    """
    h_cell_um = float(dz)*1e6
    floor = (0.01*h_cell_um) if min_std_um is None else float(min_std_um)
    x0 = int(x0_cells)
    if x0 < 0:
        raise ValueError("x0_cells must be >= 0")
    points = []
    ok_until = None
    scored_started = None
    kcut_used = float(kcut)
    if times_s is not None and len(times_s) != len(steps):
        raise ValueError("one physical time required per snapshot")
    for i, (phi, step) in enumerate(zip(phi_snaps, steps)):
        h_full = phi if np.ndim(phi) == 2 else interface_height_um(phi, dz)
        if x0:
            if x0 >= h_full.shape[0] - 3:
                raise ValueError("x0_cells leaves fewer than 4 columns")
            h = h_full[x0:]
            kcut_used = float(kcut) * h.shape[0] / float(h_full.shape[0])
        else:
            h = h_full
            kcut_used = float(kcut)
        std = float(h.std())
        scored = std >= floor
        ge = grid_energy(h, kcut_used) if scored else None
        t_us = (float(step)*float(dt) if times_s is None else float(times_s[i]))*1e6
        if scored and scored_started is None:
            scored_started = t_us
        points.append({"step": int(step), "t_us": t_us,
                       "range_raw_um": range_raw_um(h),
                       "range_smooth_um": range_smooth_um(h),
                       "grid_energy": ge,
                       "roughness_cells": roughness_cells(h, h_cell_um, kcut_used) if scored else None,
                       "std_um": std,
                       "scored": bool(scored)})
        if scored and ok_until is None and ge > threshold:
            ok_until = t_us
    return {"points": points, "ok_until_us": ok_until,
            "threshold": float(threshold), "kcut": kcut_used,
            "kcut_full": float(kcut), "x0_cells": x0,
            "min_std_um": floor,
            "scoring_started_us": scored_started,
            "unscored_count": sum(1 for p in points if not p["scored"])}


