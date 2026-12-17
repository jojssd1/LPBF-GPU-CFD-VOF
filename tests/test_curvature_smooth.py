"""Curvature smoothing: kill the Nyquist mode, keep the physical curvature."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.curvature import curvature_lsq, smooth_kappa      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(52) + detail)
    return ok


def wave_field(nx, nz, A, lam, h0, nyq=0.0, h=1.0):
    z = (np.arange(nz) + 0.5) * h
    x = (np.arange(nx) + 0.5) * h
    eta = A * np.cos(2 * np.pi * x / lam)
    if nyq:
        eta = eta + nyq * (-1.0) ** np.arange(nx)
    phi = np.clip(0.5 - (z[None, :] - (h0 + eta)[:, None]) / h, 0.0, 1.0)
    return phi[:, None, :], x


def main():
    ok = True
    nx, nz, h = 80, 32, 1.0
    A, lam, h0 = 1.5, 40.0, 20.0
    k_true = A * (2 * np.pi / lam) ** 2

    # a clean wave: smoothing must not damage the physical curvature
    phi, x = wave_field(nx, nz, A, lam, h0)
    k0 = smooth_kappa(curvature_lsq(phi, h, h, h), 0)
    k1 = smooth_kappa(curvature_lsq(phi, h, h, h), 1)
    ok &= report("smoothing preserves a clean wave",
                 abs(k1.max() - k0.max()) / abs(k0.max()) < 0.10,
                 "peak %.3e -> %.3e (true %.3e)" % (k0.max(), k1.max(), k_true))

    # a clean wave with a strong 2-cell perturbation (the amplification test)
    phi_n, _ = wave_field(nx, nz, A, lam, h0, nyq=0.5)
    kn0 = smooth_kappa(curvature_lsq(phi_n, h, h, h), 0)
    kn1 = smooth_kappa(curvature_lsq(phi_n, h, h, h), 1)
    ok &= report("unsmoothed curvature is wrecked by Nyquist",
                 abs(kn0.max()) > 2.0 * abs(k0.max()),
                 "peak %.3e vs clean %.3e (%.1fx)" % (kn0.max(), k0.max(),
                                                      abs(kn0.max() / k0.max())))
    # at a realistic noise level one pass brings the peak back near the clean value
    phi_s, _ = wave_field(nx, nz, A, lam, h0, nyq=0.1)
    ks0 = smooth_kappa(curvature_lsq(phi_s, h, h, h), 0)
    ks1 = smooth_kappa(curvature_lsq(phi_s, h, h, h), 1)
    e0 = abs(ks0.max() - k0.max()) / abs(k0.max())
    e1 = abs(ks1.max() - k0.max()) / abs(k0.max())
    # One pass cuts the single-snapshot error about 3x (156% -> 49%).  It does
    # NOT make a stair-stepped interface accurate: the least-squares fit mixes
    # the step into lower frequencies, which the [1,2,1] kernel cannot remove.
    # The time-dependent gain is much larger (13x on the P4 checkerboard)
    # because the feedback loop is what actually blows it up.
    ok &= report("one pass cuts the error at least 2x", e1 < 0.5 * e0,
                 "err %.1f%% -> %.1f%% (clean peak %.3e)"
                 % (100 * e0, 100 * e1, k0.max()))

    # zero passes is the identity
    ok &= report("zero passes is the identity",
                 np.array_equal(smooth_kappa(k0, 0), k0), "exact")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
