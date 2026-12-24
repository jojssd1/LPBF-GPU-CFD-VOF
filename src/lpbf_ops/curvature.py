"""Curvature of a nearly horizontal free surface from a height function.

For the LPBF free surface the interface is close to horizontal, so the height
function H(x, y) = integral of phi over the column is the accurate route to the
curvature (far less noisy than div(grad(phi)/|grad(phi)|) on a coarse grid).

Two estimators are provided:

* curvature_from_height - the textbook three-point second difference.
* curvature_lsq          - a least-squares quadratic fit over a patch, which is
                           markedly better when the curvature is small, because
                           the second difference of H is then a tiny difference
                           of large numbers and the fit averages the noise.

Resolution limit: a discrete interface can only resolve kappa down to about
    kappa * dx^2  >~  0.3 cell
Below that the fit returns ~zero no matter which estimator is used.  For the
LPBF bulge (kappa ~ 0.02 1/um, dx = 5 um) kappa*dx^2 ~ 0.1 cell, so the
curvature has to be validated through the equilibrium drop test rather than an
analytic sphere at this resolution.

Sign: kappa > 0 for a surface that bulges up (convex liquid), matching the
capillary pressure p = sigma * kappa inside the liquid.
"""
from __future__ import annotations

import numpy as np


def surface_height(fl, dz: float):
    """Liquid depth per column H(x, y)."""
    return np.sum(np.asarray(fl, dtype=float), axis=2) * dz


def height_normal(fl, dx: float, dy: float, dz: float):
    """Unit normal of the interface from the FIRST derivatives of the height field.

    For a surface that is a graph z = H(x, y) the normal is

        n = (-dH/dx, -dH/dy, 1) / sqrt(1 + |grad H|^2)

    WHY THIS EXISTS (measured on base800_p0, 2026-10-26)
      The other way to get the normal is n = grad(phi)/|grad(phi)|, read off the
      volume fraction field.  On a smeared, noisy interface that direction is
      garbage: the x-component of that normal jumps by RMS 0.51 between
      adjacent cells at t = 200 us (31% of adjacent pairs flip sign), and the
      normal tilts up to 66 deg away from vertical.  The same quantity from the
      height field jumps by RMS 0.016 - 31x less - because H is a COLUMN
      INTEGRAL of phi, so it averages the cell-level noise away.

      The tangential Marangoni traction is  f = dgamma/dT * delta *
      [grad(T) - (grad(T).n) n], and the projection uses n.  A normal that
      jitters by half a unit vector injects a spurious normal component of
      grad(T) straight into the tangential force.

    WHAT IT IS NOT
      surface_height is the COLUMN SUM of phi - the VOLUME height, not the
      geometric graph height.  For a tilted interface the staircase cuts
      corners, so this normal is not exact: on a plane tilted 0.3 in x and 0.2
      in y it is off by 0.28 in the normal components, where the gP normal
      read off the smeared band is off by 1.94.  It is the volume-height
      normal: much closer to the truth as well as much smoother.

    Returns (n, tilt) where n has shape (nx, ny, 3) and tilt = sqrt(1+|grad H|^2)
    is the factor by which a tilted interface lengthens its column path.

    LIMITATION: the graph assumption breaks if the interface folds (a hole or a
    keyhole would do it).  |grad H| close to 1 means a 45 deg tilt, which is
    still a graph; much larger means the height function is ill-defined.
    """
    H = surface_height(fl, dz)
    hx = np.zeros_like(H)
    hy = np.zeros_like(H)
    hx[1:-1] = (H[2:] - H[:-2]) / (2.0 * dx)
    hy[:, 1:-1] = (H[:, 2:] - H[:, :-2]) / (2.0 * dy)
    tilt = np.sqrt(1.0 + hx*hx + hy*hy)
    n = np.stack([-hx, -hy, np.ones_like(H)], axis=-1)/tilt[:, :, None]
    return n, tilt


def curvature_from_height(fl, dx: float, dy: float, dz: float):
    """Three-point second difference of the height function."""
    H = surface_height(fl, dz)
    hx = np.zeros_like(H)
    hy = np.zeros_like(H)
    hx[1:-1] = (H[2:] - H[:-2]) / (2.0 * dx)
    hy[:, 1:-1] = (H[:, 2:] - H[:, :-2]) / (2.0 * dy)
    hxx = np.zeros_like(H)
    hyy = np.zeros_like(H)
    hxx[1:-1] = (H[2:] - 2.0 * H[1:-1] + H[:-2]) / (dx * dx)
    hyy[:, 1:-1] = (H[:, 2:] - 2.0 * H[:, 1:-1] + H[:, :-2]) / (dy * dy)
    denom = np.power(1.0 + hx * hx + hy * hy, 1.5)
    return -(hxx + hyy) / np.maximum(denom, 1e-30)


def smooth_kappa(kappa, passes: int = 1, axis_weights=None):
    """Low-pass the curvature before it drives an interface force.

    A height-function curvature is a SECOND difference, so it amplifies the
    2-cell (Nyquist) mode by 4/dx^2 - by far the largest gain of any mode.  A
    tiny alternation in the interface therefore becomes a huge curvature, which
    drives a strong capillary force, which creates more alternation: that
    positive feedback is what filled the P4 surface with a checkerboard, with an
    amplitude 5x the physical relief and velocities of 17 m/s instead of 2.

    One [1,2,1]/4 pass removes 96% of the Nyquist mode and leaves the smooth
    curvature essentially untouched, so the force keeps its physical content.
    """
    k = np.asarray(kappa, dtype=float).copy()
    for _ in range(int(passes)):
        g = k.copy()
        k[1:-1] = 0.5 * g[1:-1] + 0.25 * (g[2:] + g[:-2])
        g = k.copy()
        k[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
    return k


def curvature_from_normal_divergence(fl, dx: float, dy: float, dz: float,
                                     smooth: int = 2):
    """kappa = -div(n) with n = grad(phi)/|grad(phi)| on the full 3-D surface.

    Valid everywhere, unlike the height function which only sees the upper
    surface, but noisier: the truncation error of a central difference on a
    one-cell interface is of the order of the curvature itself.  The smooth
    argument applies [1,2,1]/4 passes to phi first, the standard CSF remedy.

    Sign: n points into the liquid, so a convex droplet has div(n) < 0 and
    kappa = -div(n) > 0.
    """
    f = np.asarray(fl, dtype=float).copy()
    for _ in range(smooth):
        g = f.copy()
        f[1:-1] = 0.5 * g[1:-1] + 0.25 * (g[2:] + g[:-2])
        g = f.copy()
        f[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
        g = f.copy()
        f[:, :, 1:-1] = 0.5 * g[:, :, 1:-1] + 0.25 * (g[:, :, 2:] + g[:, :, :-2])

    gx = np.zeros_like(f); gy = np.zeros_like(f); gz = np.zeros_like(f)
    gx[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)
    gy[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2.0 * dy)
    gz[:, :, 1:-1] = (f[:, :, 2:] - f[:, :, :-2]) / (2.0 * dz)
    mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    safe = np.where(mag > 1e-12, mag, 1.0)
    nx, ny, nz = gx / safe, gy / safe, gz / safe

    div = np.zeros_like(f)
    div[1:-1] += (nx[2:] - nx[:-2]) / (2.0 * dx)
    div[:, 1:-1] += (ny[:, 2:] - ny[:, :-2]) / (2.0 * dy)
    div[:, :, 1:-1] += (nz[:, :, 2:] - nz[:, :, :-2]) / (2.0 * dz)
    return np.where(mag > 1e-9, -div, 0.0)


def curvature_lsq(fl, dx: float, dy: float, dz: float, radius: int = 2):
    """Least-squares quadratic fit of H over a (2r+1)^2 patch.

    H = c0 + c1 x + c2 y + c3 x^2 + c4 y^2 + c5 xy  ->  kappa = -(2 c3 + 2 c4).
    """
    H = surface_height(fl, dz)
    offs = [(i, j) for i in range(-radius, radius + 1)
            for j in range(-radius, radius + 1)]
    design = np.array([[1.0, i * dx, j * dy, (i * dx) ** 2, (j * dy) ** 2,
                        i * dx * j * dy] for i, j in offs])
    pseudo = np.linalg.pinv(design)
    # Edge replication, NOT periodic wrap: a wrapped patch invents a slope
    # discontinuity at the boundary whenever the domain is not a whole number of
    # wavelengths, which produced |kappa| ~ 2e5 on a 9e3 wave.
    pad = np.pad(H, radius, mode="edge")
    nx, ny = H.shape
    acc = np.zeros((6,) + H.shape)
    for k, (i, j) in enumerate(offs):
        shifted = pad[radius + i: radius + i + nx, radius + j: radius + j + ny]
        acc += pseudo[:, k][:, None, None] * shifted[None, :, :]
    return -(2.0 * acc[3] + 2.0 * acc[4])


def capillary_pressure(fl, dx, dy, dz, sigma: float, method: str = "lsq"):
    """sigma * kappa, the pressure the surface can sustain."""
    if method == "lsq":
        return sigma * curvature_lsq(fl, dx, dy, dz)
    return sigma * curvature_from_height(fl, dx, dy, dz)


def _smooth_2d_step(arr: np.ndarray, passes: int, mirror_y: bool = False) -> np.ndarray:
    """Separable [1,2,1]/4 2-D smoother (X edge-clamped, Y optionally y=0 mirrored)."""
    k = np.array(arr, dtype=np.float64, copy=True)
    nx, ny = k.shape
    for _ in range(max(0, int(passes))):
        if nx >= 3:
            g = k.copy()
            k[1:-1, :] = 0.5 * g[1:-1, :] + 0.25 * (g[2:, :] + g[:-2, :])
        if ny >= 2:
            g = k.copy()
            if ny >= 3:
                k[:, 1:-1] = 0.5 * g[:, 1:-1] + 0.25 * (g[:, 2:] + g[:, :-2])
            if mirror_y:
                k[:, 0] = 0.75 * g[:, 0] + 0.25 * g[:, 1]
    return k


def curvature_psd(fl, dx: float, dy: float, dz: float,
                  pre: int = 1, post: int = 2, mirror_y: bool = False):
    """Positive semi-definite column-height curvature across all 2-D wavenumbers.

    Pre-smooths the column height H with a [1,2,1]/4 filter, evaluates the
    compact 3-point Laplacian -(H_xx + H_yy), and post-smooths kappa. Unlike
    5x5 unweighted quadratic LSQ, the discrete symbol is >= 0 everywhere on
    [0, pi]^2 (no sign flip on 2-D 4x4 checkerboards or 5x5 blind spots).
    """
    h = surface_height(fl, dz)
    hs = _smooth_2d_step(h, pre, mirror_y=mirror_y)
    px = np.pad(hs, ((1, 1), (0, 0)), mode="edge")
    hxx = (px[2:, :] - 2.0 * px[1:-1, :] + px[:-2, :]) / (dx * dx)
    if mirror_y:
        py = np.concatenate([hs[:, :1], hs, hs[:, -1:]], axis=1)
    else:
        py = np.pad(hs, ((0, 0), (1, 1)), mode="edge")
    hyy = (py[:, 2:] - 2.0 * py[:, 1:-1] + py[:, :-2]) / (dy * dy)
    return _smooth_2d_step(-(hxx + hyy), post, mirror_y=mirror_y)


def extract_main_height_and_overhang(fl, dz: float):
    """Scan each (i, j) column upward to separate main-pool height from overhangs."""
    p = np.asarray(fl, dtype=np.float64)
    nx, ny, nz = p.shape
    h_main = np.zeros((nx, ny), dtype=np.float64)
    k_gap = np.full((nx, ny), nz, dtype=np.int32)
    oh_raw = np.zeros((nx, ny, nz), dtype=np.int32)
    for i in range(nx):
        for j in range(ny):
            seen_gap = False
            h_acc = 0.0
            h_total = 0.0
            kg = nz
            any_oh = False
            for k in range(nz):
                val = p[i, j, k]
                h_total += val * dz
                if not seen_gap:
                    if val < 0.05:
                        seen_gap = True
                        kg = k
                    else:
                        h_acc += val * dz
                else:
                    if val > 0.05:
                        oh_raw[i, j, k] = 1
                        any_oh = True
            if any_oh:
                h_main[i, j] = h_acc
                k_gap[i, j] = kg
            else:
                h_main[i, j] = h_total
                k_gap[i, j] = nz
    return h_main, k_gap, oh_raw


def curvature_3d_presmoothed(fl, dx: float, dy: float, dz: float,
                             mirror_y: bool = False, smooth_passes: int = 2) -> np.ndarray:
    """3D normal-divergence curvature from 2x [1,2,1]/4 pre-smoothed phi."""
    phi_s = np.array(fl, dtype=np.float64, copy=True)
    nx, ny, nz = phi_s.shape
    for _ in range(max(0, int(smooth_passes))):
        if nx >= 3:
            g = phi_s.copy()
            phi_s[1:-1, :, :] = 0.5 * g[1:-1, :, :] + 0.25 * (g[2:, :, :] + g[:-2, :, :])
        if ny >= 2:
            g = phi_s.copy()
            if ny >= 3:
                phi_s[:, 1:-1, :] = 0.5 * g[:, 1:-1, :] + 0.25 * (g[:, 2:, :] + g[:, :-2, :])
            if mirror_y:
                phi_s[:, 0, :] = 0.75 * g[:, 0, :] + 0.25 * g[:, 1, :]
        if nz >= 3:
            g = phi_s.copy()
            phi_s[:, :, 1:-1] = 0.5 * g[:, :, 1:-1] + 0.25 * (g[:, :, 2:] + g[:, :, :-2])

    px = np.pad(phi_s, ((1, 1), (0, 0), (0, 0)), mode="edge")
    gx = (px[2:, :, :] - px[:-2, :, :]) / (2.0 * dx)
    py = np.pad(phi_s, ((0, 0), (1, 1), (0, 0)), mode="edge")
    gy = (py[:, 2:, :] - py[:, :-2, :]) / (2.0 * dy)
    pz = np.pad(phi_s, ((0, 0), (0, 0), (1, 1)), mode="edge")
    gz = (pz[:, :, 2:] - pz[:, :, :-2]) / (2.0 * dz)

    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
    thresh = 1.0e-6 / dx
    valid = gmag > thresh
    inv_g = np.where(valid, 1.0 / np.maximum(gmag, 1.0e-300), 0.0)
    nx_a = gx * inv_g
    ny_a = gy * inv_g
    nz_a = gz * inv_g

    pnx = np.pad(nx_a, ((1, 1), (0, 0), (0, 0)), mode="edge")
    dnx = (pnx[2:, :, :] - pnx[:-2, :, :]) / (2.0 * dx)
    pny = np.pad(ny_a, ((0, 0), (1, 1), (0, 0)), mode="edge")
    dny = (pny[:, 2:, :] - pny[:, :-2, :]) / (2.0 * dy)
    if mirror_y and ny >= 2:
        dny[:, 0, :] = (ny_a[:, 1, :] + ny_a[:, 0, :]) / (2.0 * dy)
    pnz = np.pad(nz_a, ((0, 0), (0, 0), (1, 1)), mode="edge")
    dnz = (pnz[:, :, 2:] - pnz[:, :, :-2]) / (2.0 * dz)

    k3 = -(dnx + dny + dnz)
    lim = 1.0 / dx
    return np.clip(k3, -lim, lim)


def curvature_psd_hybrid(fl, dx: float, dy: float, dz: float,
                         pre: int = 1, post: int = 2, mirror_y: bool = False,
                         mode: str = "psd", radius: int = 2) -> np.ndarray:
    """Hybrid curvature: 2D main-pool height curvature + 3D overhang droplet curvature."""
    p = np.asarray(fl, dtype=np.float64)
    nx, ny, nz = p.shape
    h_main, k_gap, oh_raw = extract_main_height_and_overhang(p, dz)
    has_oh = bool(np.any(oh_raw))
    if not has_oh:
        h_main = surface_height(p, dz)
    steep_mask = None
    if mode == "nonlinear" and nx >= 3 and ny >= 3:
        hs = _smooth_2d_step(h_main, pre, mirror_y=mirror_y)
        p2 = np.pad(hs, ((1, 1), (0, 0)), mode="edge")
        if mirror_y:
            p2 = np.concatenate([p2[:, :1], p2, p2[:, -1:]], axis=1)
        else:
            p2 = np.pad(p2, ((0, 0), (1, 1)), mode="edge")
        hc = p2[1:-1, 1:-1]
        hx = (p2[2:, 1:-1] - p2[:-2, 1:-1]) / (2.0 * dx)
        hy = (p2[1:-1, 2:] - p2[1:-1, :-2]) / (2.0 * dy)
        hxx = (p2[2:, 1:-1] - 2.0 * hc + p2[:-2, 1:-1]) / (dx * dx)
        hyy = (p2[1:-1, 2:] - 2.0 * hc + p2[1:-1, :-2]) / (dy * dy)
        hxy = (p2[2:, 2:] - p2[2:, :-2] - p2[:-2, 2:] + p2[:-2, :-2]) / (4.0 * dx * dy)
        g2 = hx * hx + hy * hy
        den = 1.0 + g2
        num = (1.0 + hy * hy) * hxx + (1.0 + hx * hx) * hyy - 2.0 * hx * hy * hxy
        k2 = _smooth_2d_step(-num / (den * np.sqrt(den)), post, mirror_y=mirror_y)
        steep_mask = (g2 > 1.0)
    elif mode == "psd" or nx < 5 or ny < 5:
        hs = _smooth_2d_step(h_main, pre, mirror_y=mirror_y)
        px = np.pad(hs, ((1, 1), (0, 0)), mode="edge")
        hxx = (px[2:, :] - 2.0 * px[1:-1, :] + px[:-2, :]) / (dx * dx)
        if mirror_y:
            py = np.concatenate([hs[:, :1], hs, hs[:, -1:]], axis=1)
        else:
            py = np.pad(hs, ((0, 0), (1, 1)), mode="edge")
        hyy = (py[:, 2:] - 2.0 * py[:, 1:-1] + py[:, :-2]) / (dy * dy)
        k2 = _smooth_2d_step(-(hxx + hyy), post, mirror_y=mirror_y)
    else:
        # Run LSQ on a synthetic 3D column matching h_main
        z_idx = np.arange(nz, dtype=np.float64)[None, None, :]
        phi_syn = np.clip(h_main[:, :, None] / dz - z_idx, 0.0, 1.0)
        k2 = _smooth_2d_step(curvature_lsq(phi_syn, dx, dy, dz, radius=radius), post, mirror_y=mirror_y)
    lim = 1.0 / dx
    k3_out = np.repeat(np.clip(k2, -lim, lim)[:, :, None], nz, axis=2)

    has_steep = bool(steep_mask is not None and np.any(steep_mask))
    if np.any(oh_raw) or has_steep:
        k3_3d = curvature_3d_presmoothed(p, dx, dy, dz, mirror_y=mirror_y, smooth_passes=2)
        if has_steep:
            sh = steep_mask.copy()
            sh[1:, :] |= steep_mask[:-1, :]
            sh[:-1, :] |= steep_mask[1:, :]
            sh[:, 1:] |= steep_mask[:, :-1]
            sh[:, :-1] |= steep_mask[:, 1:]
            k3_out[sh, :] = k3_3d[sh, :]
        if np.any(oh_raw):
            halo = oh_raw.copy()
            halo[1:, :, :] |= oh_raw[:-1, :, :]
            halo[:-1, :, :] |= oh_raw[1:, :, :]
            halo[:, 1:, :] |= oh_raw[:, :-1, :]
            halo[:, :-1, :] |= oh_raw[:, 1:, :]
            halo[:, :, 1:] |= oh_raw[:, :, :-1]
            halo[:, :, :-1] |= oh_raw[:, :, 1:]
            k_idx = np.arange(nz, dtype=np.int32)[None, None, :]
            mask = (halo != 0) & (k_idx >= k_gap[:, :, None])
            k3_out[mask] = k3_3d[mask]
    return k3_out


def curvature_lsq_slope(fl, dx: float, dy: float, dz: float, radius: int = 2):
    """LSQ quadratic fit WITH the slope factor - the missing piece.

    curvature_lsq returns kappa = -(2c3 + 2c4), the small-slope value.  The exact
    mean curvature of a height field carries a factor:

        kappa = -(hxx(1+hy^2) - 2 hx hy hxy + hyy(1+hx^2)) / (1+hx^2+hy^2)^{3/2}

    The fit already has hx = c1, hy = c2, hxy = c5, so the factor costs nothing and
    keeps the patch averaging that makes LSQ robust to interface noise.  The plain
    three-point second difference amplified that noise by 1/dx^2 and measured 7x
    worse on the real LPBF field; on the analytic cap this removes a 4.8% bias.
    """
    H = surface_height(fl, dz)
    offs = [(i, j) for i in range(-radius, radius + 1)
            for j in range(-radius, radius + 1)]
    design = np.array([[1.0, i * dx, j * dy, (i * dx) ** 2, (j * dy) ** 2,
                        i * dx * j * dy] for i, j in offs])
    pseudo = np.linalg.pinv(design)
    pad = np.pad(H, radius, mode="edge")
    nx, ny = H.shape
    acc = np.zeros((6,) + H.shape)
    for k, (i, j) in enumerate(offs):
        shifted = pad[radius + i: radius + i + nx, radius + j: radius + j + ny]
        acc += pseudo[:, k][:, None, None] * shifted[None, :, :]
    hx, hy = acc[1], acc[2]
    hxy = acc[5]
    hxx, hyy = 2.0 * acc[3], 2.0 * acc[4]
    num = hxx * (1.0 + hy * hy) - 2.0 * hx * hy * hxy + hyy * (1.0 + hx * hx)
    den = np.power(1.0 + hx * hx + hy * hy, 1.5)
    return -num / np.maximum(den, 1e-30)
