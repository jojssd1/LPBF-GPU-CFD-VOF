# -*- coding: utf-8 -*-
"""Particle-resolved powder bed generator -- library.

The ballistic packing core is a verbatim copy of scripts/gen_powder_30um.py
(same RNG call order, same rejection rules), so the historical 30 um bed is
reproduced bit for bit with the same seed.  What is new here is the size
distribution, three ways to specify it:

  quantile (DEFAULT when D10/D50/D90 are given)
      The measured percentiles ARE the distribution: a monotone interpolation
      in ln D through (D10, 10%) (D50, 50%) (D90, 90%), with tails from a
      log-normal fitted to the same three points.  The nominal sieve range is a
      LABEL, not a support: real 53-150 um Al powder has D10 = 51-60 and
      D90 = 139-146 (e.g. AlSi10Mg 50-150 um -> 51.4/92.1/145.9; a DED 7075
      53-150 um -> 59.7/91.3/139), i.e. a few percent of the volume sits
      outside the sieve opening in both directions.  --sieve hard pins the
      support at dmin/dmax instead, but then the measured percentiles CANNOT
      all be reproduced (a smooth density cannot put 10 % of the volume into
      the last 1.3 um before the cut).

  lognormal
      Smooth analytic curve.  With three targets for two parameters it is a
      least-squares compromise, and applying the sieve cut afterwards shifts
      the percentiles; the report shows both.

  rosin-rammler
      F(D) = 1 - exp(-(D/X)^n), the classic sieve / comminution curve.

WEIGHTING.  Laser diffraction (ASTM B822) and sieve reports give VOLUME-
weighted percentiles, while a packing is a list of particles.  For a lognormal
the conversion is analytic (mu_v = mu + 3 sigma^2), for the interpolated curve
the number density is obtained numerically from  n(D) ~ f_v(D) / D^3  so that
the sampled particles do have the requested VOLUME percentiles.  Getting this
wrong is not a detail: for the 30 um bed the volume-weighted D50 is 50 um while
the number-weighted one is 30 um.

RETARGETING (--retarget N).  The blade rejects grains that poke too far out of
the layer and the box walls reject grains that do not fit, so the REALISED bed
distribution is not exactly the requested one.  Retargeting re-runs the packing
with shifted anchors until the bed matches.

DERIVED UDF CONSTANTS.  Porosity, the Gusarov optical depth
      beta = 3 (1 - gamma) / (2 gamma D),   delta = 1 / beta
and the LAYER_H / POWDER_D50 / POWDER_POROSITY block the UDF needs, so the
header and the UDF can never drift apart silently.

Geometry conventions (unchanged from the 30 um script)
  * half domain: mirror plane y = 0, laser scans along x
  * ballistic drop, spheres never overlap beyond the compaction tolerance f
  * every sphere is registered in every bin its surface touches
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from _npmath import Pchip, close_pairs, norm_cdf, norm_ppf

UM = 1e-6
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT / "post" / "marangoni_gradient_rebuild_manual_20261017" / "udf_src"

QUANT = (0.10, 0.50, 0.90)
ZQ = {q: norm_ppf(q) for q in QUANT}


def _f(v):
    return "inf" if v is None else "%.1f" % v


# ===========================================================================
# 1. SIZE DISTRIBUTIONS
# ===========================================================================
def _trunc_window(lo, hi, mu, sigma):
    """CDF values at the sieve bounds for a lognormal in ln D."""
    flo = norm_cdf((np.log(lo) - mu) / sigma) if lo and lo > 0 else 0.0
    fhi = norm_cdf((np.log(hi) - mu) / sigma) if hi and np.isfinite(hi) else 1.0
    if fhi - flo <= 1e-12:
        raise ValueError("sieve range holds no mass: lo=%g hi=%g mu=%g sigma=%g"
                         % (lo, hi, mu, sigma))
    return flo, fhi


def lognormal_quantile(q, mu, sigma, lo=None, hi=None):
    """Number-weighted quantile of the lognormal truncated to [lo, hi]."""
    flo, fhi = _trunc_window(lo, hi, mu, sigma)
    u = min(max(flo + q * (fhi - flo), 1e-12), 1.0 - 1e-12)
    return float(np.exp(mu + sigma * norm_ppf(u)))


def lognormal_vol_quantile(q, mu, sigma, lo=None, hi=None):
    """VOLUME-weighted quantile of the same truncated lognormal.

    int D^3 f(D) dD over [a,b] telescopes because D^3 f(D) is proportional to
    another lognormal with location mu + 3 sigma^2.
    """
    m3 = mu + 3.0 * sigma * sigma
    g_lo = norm_cdf((np.log(lo) - m3) / sigma) if lo and lo > 0 else 0.0
    g_hi = norm_cdf((np.log(hi) - m3) / sigma) if hi and np.isfinite(hi) else 1.0
    den = g_hi - g_lo
    if den <= 1e-12:
        raise ValueError("no volume inside the sieve window")
    u = min(max(g_lo + q * den, 1e-12), 1.0 - 1e-12)
    return float(np.exp(m3 + sigma * norm_ppf(u)))


class Lognormal:
    """Truncated lognormal on diameters; mu/sigma describe the raw curve."""

    family = "lognormal"

    def __init__(self, mu, sigma, lo=None, hi=None, weighting="volume"):
        self.mu, self.sigma, self.lo, self.hi = mu, sigma, lo, hi
        self.weighting = weighting
        # mu describes the RAW curve in the requested weighting space; the
        # particles are always number-sampled, so convert once here.
        self.mu_num = mu - 3.0 * sigma ** 2 if weighting == "volume" else mu

    # raw curve (the thing the fit targeted)
    def raw_quantile(self, q):
        m3 = self.mu if self.weighting == "volume" else self.mu_num + 3 * self.sigma ** 2
        return float(np.exp(m3 + self.sigma * norm_ppf(q)))

    # distribution of the grains actually present (sieve window applied)
    def quantile(self, q):
        if self.weighting == "volume":
            return lognormal_vol_quantile(q, self.mu_num, self.sigma, self.lo, self.hi)
        return lognormal_quantile(q, self.mu_num, self.sigma, self.lo, self.hi)

    def sample_diameters(self, n, rng):
        flo, fhi = _trunc_window(self.lo, self.hi, self.mu_num, self.sigma)
        u = np.clip(flo + rng.random(n) * (fhi - flo), 1e-12, 1.0 - 1e-12)
        return np.exp(self.mu_num + self.sigma * norm_ppf(u))

    def describe(self):
        return ("lognormal(%s)  raw mu=%.4f sigma=%.4f  ->  number mu=%.4f, "
                "support %s..%s um"
                % (self.weighting, self.mu, self.sigma, self.mu_num,
                   _f(self.lo), _f(self.hi)))


class RosinRammler:
    """Truncated Rosin-Rammler F(D) = 1 - exp(-(D/X)^n)."""

    family = "rosin-rammler"

    def __init__(self, n, x, lo=None, hi=None, weighting="number"):
        self.n, self.x, self.lo, self.hi = n, x, lo, hi
        self.weighting = weighting
        self._tab = None

    def quantile(self, q):
        flo = self._f(self.lo) if self.lo else 0.0
        fhi = self._f(self.hi) if self.hi else 1.0
        u = min(max(flo + q * (fhi - flo), 1e-12), 1.0 - 1e-12)
        return float(self.x * (-np.log(1.0 - u)) ** (1.0 / self.n))

    def _f(self, d):
        if not d:
            return 0.0
        return float(1.0 - np.exp(-((d / self.x) ** self.n)))

    def raw_quantile(self, q):
        u = min(max(q, 1e-12), 1.0 - 1e-12)
        return float(self.x * (-np.log(1.0 - u)) ** (1.0 / self.n))

    def _table(self):
        """Volume -> number conversion table (RR is not closed under 1/D^3)."""
        if self._tab is None:
            u = np.linspace(0.0, 1.0, 6001)
            D = np.array([self.quantile(x) for x in u])
            fv = 1.0 / np.maximum(np.gradient(D, u), 1e-30)
            w = np.maximum(fv / np.maximum(D, 1e-12) ** 3, 0.0)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(D))])
            self._tab = (D, c / c[-1])
        return self._tab

    def sample_diameters(self, n, rng):
        if self.weighting == "volume":
            D, cdf = self._table()
            return np.interp(rng.random(n), cdf, D)
        flo = self._f(self.lo) if self.lo else 0.0
        fhi = self._f(self.hi) if self.hi else 1.0
        u = np.clip(flo + rng.random(n) * (fhi - flo), 1e-12, 1.0 - 1e-12)
        return self.x * (-np.log(1.0 - u)) ** (1.0 / self.n)

    def describe(self):
        return "rosin-rammler  n=%.4f X=%.2f um  support %s..%s um" % (
            self.n, self.x, _f(self.lo), _f(self.hi))


class QuantileDist:
    """Distribution defined BY the percentiles, monotone interpolation in ln D.

    Passes exactly through (lo, 0), (D10, .1), (D50, .5), (D90, .9), (hi, 1).
    PCHIP keeps it monotone (no overshoot, no negative density) and the inverse
    is a direct evaluation, so sampling costs one draw per grain.

    If a sieve range is given it becomes the support.  If none is given, the
    tails are extrapolated with the end slopes of a lognormal fitted to the
    three points, so the range is still finite but not artificially cut.
    """

    family = "quantile"

    def __init__(self, anchors, weighting="volume", ntab=6001):
        q = np.array([a[0] for a in anchors], dtype=float)
        d = np.array([a[1] for a in anchors], dtype=float)
        self.weighting = weighting
        self.anchors = anchors
        self._pchip = Pchip(q, np.log(d))
        self.lo, self.hi = float(d[0]), float(d[-1])

        # number density table:  n(D) ~ f_v(D) / D^3
        self.q0, self.q1 = float(q[0]), float(q[-1])
        u = np.linspace(self.q0, self.q1, ntab)
        D = np.exp(self._pchip(u))
        fv = 1.0 / np.maximum(np.gradient(D, u), 1e-30)      # dF/dD
        w = fv / np.maximum(D, 1e-12) ** 3
        w = np.maximum(w, 0.0)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(D))])
        if cdf[-1] <= 0:
            raise ValueError("degenerate size distribution")
        self._tab_D, self._tab_cdf = D, cdf / cdf[-1]

    # ---- percentages -----------------------------------------------------
    def raw_quantile(self, q):
        return float(np.exp(self._pchip(min(max(q, self.q0), self.q1))))

    def quantile(self, q):
        """Volume-weighted (or number-weighted) quantile of the population."""
        if self.weighting == "volume":
            return self.raw_quantile(q)
        return float(np.interp(q, self._tab_cdf, self._tab_D))

    def sample_diameters(self, n, rng):
        if self.weighting == "volume":
            # u uniform on the NUMBER cdf table (it is normalised to [0, 1] by
            # construction).  Drawing u inside the anchor quantiles instead
            # silently removed the top 0.13 % of the particles -- which carry
            # ~2.5 % of the VOLUME, so D90 came out 5 um low.
            return np.interp(rng.random(n), self._tab_cdf, self._tab_D)
        u = self.q0 + rng.random(n) * (self.q1 - self.q0)
        return np.exp(self._pchip(u))

    def describe(self):
        return ("quantile-interpolated (%s-weighted)  5 anchors, support "
                "%.1f..%.1f um" % (self.weighting, self.lo, self.hi))


# --------------------------------------------------------------------- fitters
def fit_lognormal(d10, d50, d90, lo=None, hi=None, weighting="volume"):
    """Least squares in ln D on the RAW curve (the sieve cut is applied later)."""
    tgt = np.log(np.array([d10, d50, d90], dtype=float))
    z = np.array([ZQ[q] for q in QUANT])
    slope, intercept = np.polyfit(z, tgt, 1)
    sigma = float(slope)
    mu = float(intercept)          # location in the requested weighting space
    dist = Lognormal(mu, sigma, lo, hi, weighting)
    res = np.array([np.log(dist.raw_quantile(q)) - t for q, t in zip(QUANT, tgt)])
    return dist, res


def fit_rosin(d10, d50, d90, lo=None, hi=None, weighting="number"):
    """Least squares on ln(-ln(1-F)) = n ln D - n ln X."""
    d = np.array([d10, d50, d90], dtype=float)
    y = np.log(-np.log(1.0 - np.array(QUANT)))
    n0, a0 = np.polyfit(np.log(d), y, 1)
    dist = RosinRammler(float(n0), float(np.exp(-a0 / n0)), lo, hi, weighting)
    res = np.array([np.log(dist.raw_quantile(q)) - t for q, t in zip(QUANT, np.log(d))])
    return dist, res


def make_quantile(d10, d50, d90, lo=None, hi=None, weighting="volume",
                  hard=False, tail_sigma=3.0, tail_cap=1.0):
    """Distribution defined BY the percentiles (monotone PCHIP in ln D).

    hard=False (default)
        The three percentiles are matched EXACTLY and the tails are taken from a
        log-normal fitted to the same three points, at +-4 sigma (0.3 ppm and
        99.9997 %).  A nominal sieve range [lo, hi] is then only a LABEL: real
        sieved powder does contain a few percent outside it (laser diffraction
        vs sieve disagree systematically), so forcing a hard knee at the sieve
        opening is what creates the unphysical corner.

    hard=True
        Pin the ends at (lo, 0) and (hi, 1) -- only use this when the powder was
        classified with a genuinely sharp cut and D10/D90 were measured on that
        same classified fraction.
    """
    sigma = (np.log(d90) - np.log(d10)) / (ZQ[0.90] - ZQ[0.10])
    if hard:
        if lo is None or hi is None:
            raise ValueError("hard sieve mode needs both dmin and dmax")
        anchors = [(0.0, lo), (0.10, d10), (0.50, d50), (0.90, d90), (1.0, hi)]
    else:
        q_lo = float(norm_cdf(-tail_sigma))
        d_lo = float(d50 * np.exp(-tail_sigma * sigma))
        d_hi = float(d50 * np.exp(+tail_sigma * sigma))
        # A log-normal tail 3 sigma out is not physical for atomised powder: the
        # largest droplet is bounded.  Anchor the tails a little outside the
        # NOMINAL sieve range when one is given (real sieved powder keeps a few
        # percent oversize -- laser diffraction even reports >5 % above the
        # opening for a powder that passed that sieve).
        if lo:
            d_lo = max(d_lo, 0.60 * lo)
        if hi:
            # Do NOT let the tail run past the sieve opening.  1.35x (the old
            # value) put D99.9 at 202 um for a 53-150 powder, so the bed ended
            # up with a 165-187 um grain -- taller than the 175 um layer, which
            # a real blade could not spread.  The sieve is the physical cut.
            d_hi = min(d_hi, float(tail_cap) * hi)
        anchors = [(q_lo, d_lo), (0.10, d10), (0.50, d50), (0.90, d90),
                   (1.0 - q_lo, d_hi)]
    return QuantileDist(anchors, weighting)

# ===========================================================================
# 2. PACKING (verbatim core of gen_powder_30um.py, with a radius-pool hook)
# ===========================================================================
def drop_bed(args, radius_pool=None):
    """Ballistic packing with a recoater compaction tolerance.

    Compaction is modelled as an allowed INTERPENETRATION fraction f: two grains
    whose centres are d apart are admissible when d >= (1-f)(r1+r2).  The grain
    is dropped until it first touches a neighbour at that REDUCED separation,
    which is the physical meaning of "the blade pressed the loose bed down".
    """
    rng = np.random.default_rng(args.seed)
    xmin, xmax = args.xmin, args.xmax
    ymax = args.ymax
    h = args.layer
    f = args.overlap
    f_inv = 1.0 - f

    r50 = 0.5 * args.d50
    vol_box = (xmax - xmin) * ymax * h
    target = args.solid_fraction * vol_box

    # Radii are drawn ONCE, sorted LARGEST FIRST, and then given positions.
    if radius_pool is None:
        n_pool = int(min(args.pool_factor * target
                         / (4.0 / 3.0 * np.pi * r50 ** 3), args.max_pool))
        radii = np.clip(rng.lognormal(np.log(r50), args.sigma_log, n_pool),
                        args.rmin, args.rmax)
        radii = np.sort(radii)[::-1]
    else:
        radii = np.asarray(radius_pool, dtype=float)
        if getattr(args, 'order', 'desc') == 'random':
            # Big-first is what keeps the realised d50 from drifting small in a
            # THIN bed, but in a bed only 2 grain-layers thick it over-populates
            # the large end.  'random' is available for that case.
            radii = radii[rng.permutation(len(radii))]
        else:
            radii = np.sort(radii)[::-1]

    cap = len(radii)
    cx = np.empty(cap); cy = np.empty(cap); cz = np.empty(cap); cr = np.empty(cap)
    n = 0
    vol_metal = 0.0
    tries = 0
    rej_high = 0     # would sit so high the blade would shear away most of it
    rej_ovl = 0      # would still interpenetrate a neighbour by more than f
    trimmed = 0
    hard_cap = args.max_fill * vol_box

    def try_place(r):
        """One grain: up to `attempts` random (x, y).  True when it is placed."""
        nonlocal n, vol_metal, tries, rej_high, rej_ovl, trimmed
        for _ in range(args.attempts):
            tries += 1
            # centres may sit slightly outside y=0 so grains straddle the mirror plane
            x = rng.uniform(xmin + r, xmax - r)
            y = rng.uniform(-r, ymax - r)
            z = r                      # resting on the substrate at z = 0

            if n:
                d2 = (cx[:n] - x) ** 2 + (cy[:n] - y) ** 2
                # Reduced contact radius: this is where compaction enters.
                Rc = f_inv * (cr[:n] + r)
                m = d2 < Rc * Rc
                if m.any():
                    dz = np.sqrt(Rc[m] ** 2 - d2[m])       # >= 0 by construction
                    z = max(z, float(np.max(cz[:n][m] + dz)))

            # Recoater blade: the grain may poke above LAYER_H by at most
            # trim_max*r before the cut becomes unphysical (a sliver of a grain).
            if z - r < -1e-12 or z + r - h > args.trim_max * r:
                rej_high += 1
                continue

            if n:
                dist2 = d2 + (cz[:n] - z) ** 2
                if np.any(dist2 < (f_inv * (cr[:n] + r)) ** 2 * (1.0 - 1e-9)):
                    rej_ovl += 1
                    continue

            cx[n] = x; cy[n] = y; cz[n] = z; cr[n] = r
            n += 1
            v_full = 4.0 / 3.0 * np.pi * r ** 3
            # Grains may poke above LAYER_H; the recoater blade shears them flat
            # and particle_indicator() returns 0 above LAYER_H, so the metal that
            # actually exists is the sphere minus the cap.
            if z + r > h:
                d = z + r - h
                vol_metal += v_full - np.pi * d * d * (3.0 * r - d) / 3.0
                trimmed += 1
            else:
                vol_metal += v_full
            return True
        return False

    for r in radii:
        if vol_metal >= hard_cap:
            break
        try_place(float(r))


    return (np.stack([cx[:n], cy[:n], cz[:n], cr[:n]], axis=1),
            vol_metal, vol_box, tries, rej_high, rej_ovl, trimmed)


def overlap_volume(sph):
    """Total pairwise lens volume (spheres counted twice where they interpenetrate)."""
    pos, rad = sph[:, :3], sph[:, 3]
    i, j, d = close_pairs(pos, 2.0 * rad.max())
    if i.size == 0:
        return 0.0
    r1, r2 = rad[i], rad[j]
    m = d < (r1 + r2) * (1.0 - 1e-12)
    if not m.any():
        return 0.0
    d, r1, r2 = d[m], r1[m], r2[m]
    v = (np.pi / (12.0 * d) * (r1 + r2 - d) ** 2
         * (d * d + 2.0 * d * (r1 + r2) - 3.0 * (r1 - r2) ** 2))
    return float(v.sum())


def settle_depth(sph):
    """Per-grain sink caused by compaction [um]."""
    pos, rad = sph[:, :3], sph[:, 3]
    n = len(rad)
    out = np.zeros(n)
    for i in range(n):
        dx = pos[:, 0] - pos[i, 0]
        dy = pos[:, 1] - pos[i, 1]
        reach = rad + rad[i]
        d2 = dx * dx + dy * dy
        m = ((d2 < reach * reach) & (np.arange(n) < i))
        off = 0.0
        if m.any():
            off = float(np.max(pos[m, 2] + np.sqrt(reach[m] ** 2 - d2[m])))
        out[i] = max(0.0, off - pos[i, 2])
    return out


def build_bins(sph, xmin, ymin, zmin, bh, nx, ny, nz):
    """Register each sphere in every bin its surface touches (18/26-neighbour safe)."""
    buckets: list[list[int]] = [[] for _ in range(nx * ny * nz)]
    for i, (x, y, z, r) in enumerate(sph):
        ix0 = int(np.floor((x - r - xmin) / bh)); ix1 = int(np.floor((x + r - xmin) / bh))
        iy0 = int(np.floor((y - r - ymin) / bh)); iy1 = int(np.floor((y + r - ymin) / bh))
        iz0 = int(np.floor((z - r - zmin) / bh)); iz1 = int(np.floor((z + r - zmin) / bh))
        for iz in range(max(0, iz0), min(nz - 1, iz1) + 1):
            for iy in range(max(0, iy0), min(ny - 1, iy1) + 1):
                for ix in range(max(0, ix0), min(nx - 1, ix1) + 1):
                    buckets[ix + nx * (iy + ny * iz)].append(i)
    offsets = [0]
    ids: list[int] = []
    for b in buckets:
        ids.extend(b)
        offsets.append(len(ids))
    return np.asarray(offsets, dtype=np.int64), np.asarray(ids, dtype=np.int64)


# ===========================================================================
# 3. HEADER WRITER
# ===========================================================================
def header_guard(name):
    return re.sub(r"\W", "_", Path(name).stem).upper() + "_H"


def write_header(path: Path, sph, args, meta):
    xmin, ymin, zmin = args.xmin, 0.0, 0.0
    bh, nx, ny, nz = args.bin, *meta["bins"]
    off, ids = build_bins(sph, xmin, ymin, zmin, bh, nx, ny, nz)

    L = []
    L.append("/* Generated by scripts/make_powder_bed.py -- DO NOT EDIT BY HAND.")
    L.append(" * Ballistic random packing, half domain (mirror plane y = 0).")
    if meta.get("dist_desc"):
        L.append(" * %s" % meta["dist_desc"])
    L.append(" * target D10/D50/D90 = %s um  (%s-weighted), sieve %s..%s um"
             % (meta.get("target_str", "-"), meta.get("weighting", "-"),
                _f(args.rmin * 2), _f(args.rmax * 2)))
    pool = meta.get("pool") or {}
    L.append(" * pool: d50 = %g um, radii clipped to [%g, %g] um,"
             % (pool.get("d50", args.d50), pool.get("dmin", 2 * args.rmin),
                pool.get("dmax", 2 * args.rmax)))
    L.append(" * layer = %g um, solid fraction = %.4f (measured %.4f), N = %d."
             % (args.layer, args.solid_fraction, meta["solid_fraction"], len(sph)))
    L.append(" * Each sphere is registered in every bin its surface touches, so the")
    L.append(" * single-bin lookup in particle_indicator() is complete.  */")
    L.append("#ifndef " + header_guard(path.name))
    L.append("#define " + header_guard(path.name))
    L.append("")
    L.append("#define POWDER_N %d" % len(sph))
    L.append("#define POWDER_BIN_H %.12g" % (bh * UM))
    L.append("#define POWDER_XMIN %.12g" % (xmin * UM))
    L.append("#define POWDER_YMIN %.12g" % (ymin * UM))
    L.append("#define POWDER_ZMIN %.12g" % (zmin * UM))
    L.append("#define POWDER_NX %d" % nx)
    L.append("#define POWDER_NY %d" % ny)
    L.append("#define POWDER_NZ %d" % nz)
    L.append("")
    L.append("static const real powder_spheres[POWDER_N][4] = {")
    for x, y, z, r in sph:
        L.append("{%.6e,%.6e,%.6e,%.6e}," % (x * UM, y * UM, z * UM, r * UM))
    L.append("};")
    L.append("")
    L.append("static const int powder_bin_offsets[%d] = {" % len(off))
    for i in range(0, len(off), 16):
        L.append(",".join(str(int(v)) for v in off[i:i + 16]) + ",")
    L.append("};")
    L.append("")
    L.append("static const int powder_bin_ids[%d] = {" % len(ids))
    for i in range(0, len(ids), 20):
        L.append(",".join(str(int(v)) for v in ids[i:i + 20]) + ",")
    L.append("};")
    L.append("")
    L.append("#endif")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ===========================================================================
# 4. STATISTICS
# ===========================================================================
def pct(values, weights=None):
    """(D10, D50, D90) of a diameter list, optionally weighted (w ~ D^3)."""
    v = np.asarray(values, dtype=float)
    if weights is None:
        w = np.ones_like(v)
    else:
        w = np.asarray(weights, dtype=float)
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) / w.sum()
    return tuple(float(np.interp(q, c, v)) for q in QUANT)


def optics(porosity, d50_um):
    """Gusarov optical extinction: beta = 3(1-g)/(2 g D), delta = 1/beta."""
    g = max(1e-6, min(1.0 - 1e-6, porosity))
    beta = 3.0 * (1.0 - g) / (2.0 * g * d50_um * UM)
    return beta, 1.0 / beta


def expected_n(args):
    r50 = 0.5 * args.d50
    target = args.solid_fraction * (args.xmax - args.xmin) * args.ymax * args.layer
    return max(1, int(args.pool_factor * target / (4.0 / 3.0 * np.pi * r50 ** 3)))


# ===========================================================================
# 5. ONE FULL GENERATION
# ===========================================================================
def build(args, dist=None, radius_pool=None):
    """Run one packing.  `dist` drives the radius pool when given."""
    packing = getattr(args, "packing", "ballistic")
    pool = None
    if radius_pool is None and dist is not None:
        n_pool = expected_n(args)
        if packing == "dem":
            # the DEM pours 2.2x the filling amount and then lets the blade cut
            # it back, so the pool has to be big enough to allow that
            n_pool = int(2.6 * n_pool)
        radius_pool = 0.5 * dist.sample_diameters(n_pool,
                                                 np.random.default_rng(args.seed + 17))
        pool = dict(n_pool=n_pool,
                    d50=2.0 * float(np.median(radius_pool)),
                    dmin=2.0 * float(radius_pool.min()),
                    dmax=2.0 * float(radius_pool.max()))
        lo_n, hi_n = getattr(args, "dmin", None), getattr(args, "dmax", None)
        if lo_n or hi_n:
            dp, wp = 2.0 * radius_pool, (2.0 * radius_pool) ** 3
            m = np.zeros(len(dp), dtype=bool)
            if lo_n:
                m |= dp < lo_n
            if hi_n:
                m |= dp > hi_n
            pool["outside_frac"] = float(wp[m].sum() / wp.sum())
            pool["below_frac"] = float(wp[dp < (lo_n or 0.0)].sum() / wp.sum())
            pool["above_frac"] = float(wp[dp > (hi_n or 1e9)].sum() / wp.sum())

    if packing == "dem":
        import dem_pack
        pool_r = radius_pool
        if pool_r is None:
            n_pool = expected_n(args)
            r50 = 0.5 * args.d50
            pool_r = np.clip(np.random.default_rng(args.seed).lognormal(
                np.log(r50), args.sigma_log, n_pool), args.rmin, args.rmax)
        sph, vol_metal, vol_box, tries, rej_high, rej_ovl, trimmed = \
            dem_pack.pack(args, pool_r)
    else:
        sph, vol_metal, vol_box, tries, rej_high, rej_ovl, trimmed = \
            drop_bed(args, radius_pool)

    if len(sph) == 0:
        raise SystemExit("no spheres placed -- layer %.0f um cannot hold grains up to "
                         "%.0f um" % (args.layer, 2 * args.rmax))

    cstats = None
    if getattr(args, "compact", 0):
        sph, cstats = compact_bed(sph, args, passes=int(args.compact),
                                  slips=getattr(args, "compact_slips", 8),
                                  global_tries=getattr(args, "compact_global", 0))
        # the grains moved, so the volumes have to be recomputed
        r3 = (4.0 / 3.0) * np.pi * sph[:, 3] ** 3
        over = sph[:, 2] + sph[:, 3] - args.layer
        cap = np.where(over > 0, over, 0.0)
        vcap = np.where(cap > 0,
                        np.pi * cap ** 2 * (3.0 * sph[:, 3] - cap) / 3.0, 0.0)
        vol_metal = float((r3 - vcap).sum())

    v_lens = overlap_volume(sph)
    vol_union = vol_metal - v_lens
    settle = settle_depth(sph)

    nx = int(np.ceil((args.xmax - args.xmin) / args.bin))
    ny = int(np.ceil(args.ymax / args.bin))
    nz = max(1, int(np.ceil(args.layer / args.bin)))

    meta = dict(
        bins=(nx, ny, nz),
        solid_fraction=vol_union / vol_box,
        solid_fraction_sum=vol_metal / vol_box,
        overlap_lens_frac=v_lens / max(vol_metal, 1e-30),
        n=len(sph),
        tries=tries, rej_high=rej_high, rej_ovl=rej_ovl, trimmed=trimmed,
        settle=dict(mean=float(settle.mean()), p50=float(np.median(settle)),
                    p95=float(np.percentile(settle, 95)), max=float(settle.max())),
        coordination=coordination(sph, 1.0 if packing == "dem"
                                  else 1.0 - args.overlap),
        compact=(cstats or {}),
        packing=packing,
        dem=(getattr(args, "_dem_info", {}) or {}),
    )
    d = 2.0 * sph[:, 3]
    meta["realised_number"] = pct(d)
    meta["realised_volume"] = pct(d, weights=d ** 3)
    if pool:
        meta["pool"] = pool
        meta["pool"]["realised_number"] = meta["realised_number"]
        meta["pool"]["realised_volume"] = meta["realised_volume"]
    return sph, settle, meta

def make_from_table(ds, ws, weighting="volume", lo=None, hi=None):
    """Distribution taken DIRECTLY from a measured PSD table.

    ds : diameters (um), ws : weight of each bin -- volume % off a laser
    diffraction report, mass % off a sieve stack, or raw counts.  The weights
    are normalised to a cumulative curve and used as the anchor points of a
    monotone interpolation, so nothing is assumed about the shape.

    The last row is pinned at 100 %: appending an artificial tail on top of a
    table that already reaches 100 % squeezes the real top bin into a vertical
    segment and drags D90 down by several percent (measured: 102.7 instead of
    108 um).
    """
    ds = np.asarray(ds, dtype=float)
    ws = np.asarray(ws, dtype=float)
    if ds.size < 2 or ds.size != ws.size:
        raise ValueError("PSD table needs at least two (diameter, weight) rows")
    o = np.argsort(ds)
    ds, ws = ds[o], np.maximum(ws[o], 0.0)
    if ws.sum() <= 0:
        raise ValueError("PSD table has no positive weight")
    c = np.cumsum(ws) / ws.sum()
    cn = c / c[-1]

    anchors = [(0.0, float(max(ds[0] * 0.6, 1e-3)))]
    seen = -1.0
    for i in range(len(ds) - 1):
        if cn[i] - seen < 1e-9:
            continue
        anchors.append((float(min(cn[i], 1.0 - 1e-9)), float(ds[i])))
        seen = cn[i]
    anchors.append((1.0, float(ds[-1])))
    if lo:
        anchors[0] = (0.0, min(anchors[0][1], float(lo)))
    if hi:
        anchors[-1] = (1.0, max(anchors[-1][1], float(hi)))
    return QuantileDist(anchors, weighting)

def table_percentiles(ds, ws, quant=(0.10, 0.50, 0.90)):
    """D10/D50/D90 implied by a table, so the report can quote a target."""
    ds = np.asarray(ds, dtype=float)
    ws = np.maximum(np.asarray(ws, dtype=float), 0.0)
    o = np.argsort(ds)
    ds, ws = ds[o], ws[o]
    c = np.cumsum(ws) / ws.sum()
    return tuple(float(np.interp(q, c, ds)) for q in quant)

# ===========================================================================
# 4b. GRAVITY + LATERAL-SLIP COMPACTION
# ===========================================================================
def _rest_height(i, xy, pos, rad, f_inv):
    """Lowest centre height for grain i at (x, y) without overlapping anyone.

    Taking the MAX over all neighbours of the "just touching" height guarantees
    no interpenetration beyond the allowed fraction, for every neighbour, not
    just the ones in the drop column.
    """
    dx = pos[:, 0] - xy[0]
    dy = pos[:, 1] - xy[1]
    d2 = dx * dx + dy * dy
    Rc = f_inv * (rad + rad[i])
    m = d2 < Rc * Rc
    m[i] = False
    if not m.any():
        return float(rad[i])
    z = pos[m, 2] + np.sqrt(np.maximum(Rc[m] ** 2 - d2[m], 0.0))
    return float(max(rad[i], z.max()))


def compact_bed(sph, args, passes=4, slips=6, global_tries=0, rng=None):
    """Vibration / recoater compaction: drop each grain and let it slide sideways.

    Ballistic deposition leaves grains BRIDGING over voids: each one rests on the
    first neighbour it touches, so the bed is loose (phi ~ 0.46) and the surface
    is rough.  A real recoater, and any tapping of the bed, lets grains slip
    sideways into the holes and drop further.

    One pass = for every grain (random order) try a straight drop, then a few
    small lateral offsets, and keep whichever combination puts it lowest.  z is
    only ever decreased, so the process is monotone: no oscillation, no grain is
    pushed back up, and the layer height can only shrink.

    Returns (sph, stats).  Cost is O(passes * slips * N^2) with numpy broadcasting.
    """
    rng = rng or np.random.default_rng(args.seed + 991)
    pos = sph[:, :3].copy()
    rad = sph[:, 3].copy()
    f_inv = 1.0 - args.overlap
    n = len(rad)
    xmin, xmax, ymax = args.xmin, args.xmax, args.ymax
    z0 = pos[:, 2].copy()
    drops = 0

    for _ in range(passes):
        moved = 0
        for i in rng.permutation(n):
            r = rad[i]
            bx, by = pos[i, 0], pos[i, 1]
            bz = _rest_height(i, (bx, by), pos, rad, f_inv)
            for _k in range(slips):
                ang = rng.uniform(0.0, 2.0 * np.pi)
                step = rng.uniform(0.12, 1.0) * r
                nx = min(max(bx + step * np.cos(ang), xmin + r), xmax - r)
                ny = min(max(by + step * np.sin(ang), -r), ymax - r)
                zc = _rest_height(i, (nx, ny), pos, rad, f_inv)
                if zc < bz - 1e-9:
                    bz, bx, by = zc, nx, ny
            # full-box reseat: the local slip cannot escape a bridge, this can
            for _k in range(global_tries):
                nx = rng.uniform(xmin + r, xmax - r)
                ny = rng.uniform(-r, ymax - r)
                zc = _rest_height(i, (nx, ny), pos, rad, f_inv)
                if zc < bz - 1e-9:
                    bz, bx, by = zc, nx, ny
            if bz < pos[i, 2] - 1e-9:
                pos[i, 2] = bz
                pos[i, 0], pos[i, 1] = bx, by
                moved += 1
        drops += moved
        if moved == 0:
            break

    out = sph.copy()
    out[:, :3] = pos
    stats = dict(passes=passes, moved=drops,
                 dz_mean=float(np.mean(z0 - pos[:, 2])),
                 dz_max=float(np.max(z0 - pos[:, 2])),
                 top_before=float(np.max(z0 + rad)),
                 top_after=float(np.max(pos[:, 2] + rad)))
    return out, stats


def coordination(sph, f_inv=1.0):
    """Mean number of touching neighbours (a standard packing-quality index)."""
    pos, rad = sph[:, :3], sph[:, 3]
    i, j, d = close_pairs(pos, 2.0 * rad.max())
    if i.size == 0:
        return 0.0
    touch = d <= f_inv * (rad[i] + rad[j]) * 1.02
    return float(2.0 * touch.sum() / len(rad))
