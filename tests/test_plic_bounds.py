"""enforce_bounds: push phi into [0,1] without losing a drop of liquid.

The directional-split PLIC flux overshoots when the velocity varies along the
sweep axis (its admissible class is a constant sweep velocity).  On P300 that gave
phi up to 1.0724 in 30.6% of the cells, with an excess of 16.2 cell volumes.  Plain
clipping would destroy conservation, so the excess is redistributed into the cells
with room, weighted by phi(1-phi), and iterated.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.plic_flux import enforce_bounds      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(56) + detail)
    return ok


def main():
    ok = True
    rng = np.random.default_rng(0)

    # 1) a field already in range must come back unchanged
    p = rng.uniform(0.0, 1.0, (8, 6, 10))
    q, info = enforce_bounds(p)
    d = float(np.abs(q - p).max())
    ok &= report("an in-range field is untouched", d == 0.0, "max |change| = %.2e" % d)

    # 2) a field with a real overshoot: the P300 shape of the problem
    p = np.zeros((10, 6, 12))
    p[2:8, :, 3:9] = 1.0
    band = np.zeros_like(p)
    band[3:7, :, 4:8] = 1.0
    p = p + 0.07*band                      # overshoot in the interface band
    over0 = int((p > 1.0 + 1e-12).sum())
    s0 = p.sum()
    q, info = enforce_bounds(p)
    ok &= report("the overshoot is removed", q.max() <= 1.0 + 1e-12,
                 "over-range cells %d -> %d, range [%.6f, %.6f]"
                 % (over0, int((q > 1.0 + 1e-12).sum()), q.min(), q.max()))
    ds = abs(q.sum() - s0)/s0
    ok &= report("the total liquid volume is preserved exactly", ds < 1e-14,
                 "dsum/sum = %.2e" % ds)
    ok &= report("no cell went negative", q.min() >= -1e-15, "min = %.2e" % q.min())

    # 3) a full cell everywhere stays full
    p = np.ones((5, 5, 5))
    q, info = enforce_bounds(p)
    ok &= report("a full field stays full", bool(np.allclose(q, 1.0)), "max |1-q| = %.1e" % np.abs(1-q).max())

    # 4) an empty field stays empty
    p = np.zeros((5, 5, 5))
    q, info = enforce_bounds(p)
    ok &= report("an empty field stays empty", bool(np.allclose(q, 0.0)), "max |q| = %.1e" % np.abs(q).max())

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
