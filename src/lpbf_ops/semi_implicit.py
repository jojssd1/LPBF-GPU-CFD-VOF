"""Semi-implicit capillary: step 1, the data the operator needs.

Popinet (2009) makes the capillary term implicit by linearising the curvature
about the CURRENT interface:

    kappa(phi^{n+1}) = kappa(phi^n) + (dkappa/dphi) * dphi ,   dphi = -dt u^{n+1}.grad(phi)

Everything in the resulting operator is built from (dkappa/dphi).  This module
computes that Jacobian NUMERICALLY (no hand-waved closed form) and reports its
SIGN, because the sign decides whether the modified pressure operator is SPD:

    dkappa/dphi < 0   =>  the extra term is a positive diffusion  =>  A = L + M is SPD
    dkappa/dphi > 0   =>  A can become indefinite                =>  the scheme is unusable

Step 1 deliberately stops here: get the data and validate it before assembling
anything.  The operator assembly is step 2 and gets its own acceptance test.
"""
from __future__ import annotations
import numpy as np


def dkappa_dphi(phi3, kappa_fn, h, dy, dz, eps=1e-3):
    """Numerical dkappa/dphi at cell centres, by a one-sided-safe central difference.

    kappa_fn(phi3) must return a cell-centred curvature with the same shape.
    eps is applied to phi itself; the curvature is a second difference of phi so
    it scales like 1/h^2, and eps must be small enough that the response stays
    linear but large enough to beat round-off.  1e-3 is 0.1% of the full range.
    """
    p = np.array(phi3, dtype=float)
    base = np.asarray(kappa_fn(p), dtype=float)
    if base.ndim == 2 and p.ndim == 3:
        # curvature_lsq returns one value per COLUMN, not per cell
        ok = True
    ap = np.clip(p + eps, 0.0, 1.0)
    am = np.clip(p - eps, 0.0, 1.0)
    kp = np.asarray(kappa_fn(ap), dtype=float)
    km = np.asarray(kappa_fn(am), dtype=float)
    den = (ap - am)
    if base.ndim == 2:
        den2 = den.max(axis=2)
        out = np.zeros_like(base)
        good = den2 > 1e-12
        out[good] = (kp[good] - km[good]) / den2[good]
    else:
        out = np.zeros_like(base)
        good = den > 1e-12
        out[good] = (kp[good] - km[good]) / den[good]
    return out, base


def spd_report(A, n_probe=40, seed=0, label=""):
    """Is A symmetric and positive definite?  A is a scipy sparse matrix."""
    rng = np.random.default_rng(seed)
    As = (A + A.T)*0.5
    asym = abs(A - A.T).max() if hasattr((A - A.T), "max") else None
    d = np.zeros(n_probe)
    n = A.shape[0]
    for k in range(n_probe):
        x = rng.normal(size=n)
        d[k] = float(x @ (A @ x))
    print("%-28s symmetry: max|A-A^T| = %.3e   min x^T A x over %d probes = %.6e" %
          (label, asym if asym is not None else 0.0, n_probe, d.min()))
    return bool(d.min() > 0)


def _selftest():
    from lpbf_ops.curvature import curvature_lsq, smooth_kappa
    from lpbf_ops.faces import build_uniform
    ok = True
    nx, ny, nz = 60, 8, 40
    h = 2e-6
    mesh = build_uniform(nx, ny, nz, h, h, h)
    x = (np.arange(nx)+0.5)*h
    z = (np.arange(nz)+0.5)*h
    H, A0, lam = 30e-6, 0.5e-6, 160e-6
    k = 2*np.pi/lam
    eta = A0*np.cos(k*x)
    prof = 0.5*(1.0 - np.tanh((z[None, :] - (H + eta[:, None]))/(1.0*h)))
    phi3 = np.clip(np.broadcast_to(prof[:, None, :], (nx, ny, nz)).copy(), 0.0, 1.0)

    def kap(p):
        return smooth_kappa(curvature_lsq(p, h, h, h), 1)

    J, base = dkappa_dphi(phi3, kap, h, h, h)
    # curvature_lsq is per COLUMN, so the band mask is 2-D: a column is on
    # the interface if it contains partial volume at all
    band = ((phi3 > 0.05) & (phi3 < 0.95)).any(axis=2)
    jb = J[band]
    print("dkappa/dphi on the interface band (%d cells):" % band.sum())
    print("   median %.4e   mean %.4e   frac negative %.3f" %
          (np.median(jb), jb.mean(), (jb < 0).mean()))
    print("   expected sign: NEGATIVE (phi up -> surface up -> curvature decreases)")
    neg = (jb < 0).mean()
    ok &= neg > 0.8
    print("   =>", "PASS" if neg > 0.8 else "FAIL", "(need > 80%% negative)")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    raise SystemExit(_selftest())
