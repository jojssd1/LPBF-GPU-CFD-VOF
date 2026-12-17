"""Per-step melt-pool diagnostics: the time series an independent verifier needs.

The final field alone cannot tell when a pool reached quasi-steady state, so these
scalars are recorded every step.

MEASUREMENT CONVENTIONS (read this before quoting a number - the old version of
this module mixed two conventions for W and that is exactly how a 55 um and a
105 um width ended up in the same summary block):

    D_um        z-extent of the melted region: highest melted cell centre minus
                lowest.  Equals summary["D_env_um"] (metrics.pool_envelope_um)
                whenever the melt reaches the top of the metal grid.  When the
                free surface dips below that top, D_env_um (measured from the
                grid top) is LARGER - see D_top_um.

    D_top_um    (z_top - lowest melted cell centre), i.e. the depth measured
                from the top of the METAL grid.  Pass z_top = (nz_metal-0.5)*dz
                to make this identical to metrics.pool_envelope_um's depth.
                If z_top is not given it falls back to the melted extent, so
                D_top_um == D_um.

    W_um        FULL width, 2 * max|y| of the melted cells, y_symmetry=True.
                Same convention as metrics.pool_envelope_um, so it is directly
                comparable with summary["W_env_um"].

    W_half_um   max|y| of the melted cells = the half width (the thermal grid is
                a symmetry half-domain).  W_um == 2 * W_half_um.

    S_um        free-surface relief RMS about the MEDIAN surface level,
                measured over the WHOLE domain including the solidified trail
                behind the beam.  It is NOT restricted to the live pool.

    kmax_1m     max |curvature| by the 5x5 least-squares estimator.

Note on kmax: the estimator matters by an order of magnitude (central differences
read grid-scale noise and give kappa*h up to 2.4 where the LSQ fit gives 0.26 on
the SAME field).  This records the LSQ one because that is the estimator the
solver itself uses; any report must state which one it quotes.

Note on dy: W is measured along y, so it needs the y spacing.  It defaults to dz
for backward compatibility; pass dy explicitly whenever dy != dz or W is wrong
by the ratio dz/dy.
"""
from __future__ import annotations

import numpy as np

from .curvature import curvature_lsq, surface_height

_EMPTY = dict(D_um=0.0, D_top_um=0.0, W_um=0.0, W_half_um=0.0,
              S_um=0.0, kmax_1m=0.0)


def pool_diag(T3, phi3, dz, T_solidus=1878.15, dy=None, z_top=None):
    """One step of the per-step diagnostics.  See the module docstring for the
    measurement conventions - every number returned here names its own ruler.
    """
    nx, ny, nzf = phi3.shape
    # T3 may carry more gas layers than phi3; the diagnostics live on the phi grid
    nzf = min(nzf, T3.shape[2])
    dy = float(dz) if dy is None else float(dy)
    liq = T3[..., :nzf] > T_solidus
    if not liq.any():
        return dict(_EMPTY)
    zc = (np.arange(nzf) + 0.5)*dz

    # z indices where ANY (x, y) is liquid.
    #
    # The old code did  iz = np.where(liq.any(axis=2))[0]  and then
    # iz = iz[iz < nzf].  liq.any(axis=2) reduces over z and leaves (nx, ny), so
    # np.where(...)[0] is the list of x indices; filtering those by nzf (a z
    # count) then kept nothing whenever the pool sat at x >= nzf columns - which
    # is every production run, since the beam starts at x = 150 um = column 30
    # while nzf = 28.  D_um therefore came out 0.0 on every run.
    iz = np.where(liq.any(axis=(0, 1)))[0]
    iy = np.where(liq.any(axis=(0, 2)))[0]

    D = float(zc[iz.max()] - zc[iz.min()]) if iz.size else 0.0
    top = float(z_top) if z_top is not None else (float(zc[iz.max()]) if iz.size else 0.0)
    D_top = float(top - zc[iz.min()]) if iz.size else 0.0

    # y: the thermal grid is a symmetry half-domain (y_symmetry=True), so the
    # melted cells lie on one side only.  max|y| is the half width and the full
    # width is twice that, which is what metrics.pool_envelope_um reports.
    yc = (np.arange(ny) + 0.5)*dy
    y_half = float(np.abs(yc[iy]).max()) if iy.size else 0.0
    W_full = 2.0*y_half

    H = surface_height(phi3, dz)
    ok = np.isfinite(H)
    S = 0.0
    if ok.sum() > 4:
        S = float(np.sqrt(np.mean((H[ok] - np.median(H[ok]))**2)))*1e6
    kk = curvature_lsq(phi3, dz, dz, dz)
    fin = np.isfinite(kk)
    km = float(np.max(np.abs(kk[fin]))) if fin.any() else 0.0

    return dict(D_um=abs(D)*1e6, D_top_um=abs(D_top)*1e6,
                W_um=W_full*1e6, W_half_um=y_half*1e6,
                S_um=S, kmax_1m=km)
