"""Solid pinning: the interface must not recede into solid metal."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lpbf_ops.step_vof import pin_solid      # noqa: E402


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(50) + detail)
    return ok


def main():
    ok = True
    nx, ny, nz, ngas = 4, 3, 5, 2
    nzf = nz + ngas
    phi = np.ones((nx, ny, nzf))
    phi[:, :, nz-1] = 0.4
    phi[:, :, nz:] = 0.0
    fl = np.ones((nx, ny, nzf))
    fl[:, :, nz-1] = 0.0
    fl[:, :, nz:] = 0.0

    out = pin_solid(phi, fl, nz)
    ok &= report("solid cells are filled", np.all(out[:, :, nz-1] == 1.0),
                 "%.2f -> %.2f" % (phi[0, 0, nz-1], out[0, 0, nz-1]))
    ok &= report("gas cells are untouched", np.all(out[:, :, nz:] == 0.0),
                 "max %.2f" % out[:, :, nz:].max())
    ok &= report("liquid cells are untouched", np.all(out[:, :, :nz-1] == 1.0),
                 "min %.2f" % out[:, :, :nz-1].min())

    phi2 = phi.copy()
    fl2 = np.ones((nx, ny, nzf))
    fl2[:, :, nz:] = 0.0
    out2 = pin_solid(phi2, fl2, nz)
    ok &= report("a liquid cell keeps its receded value",
                 abs(out2[0, 0, nz-1] - 0.4) < 1e-12, "%.2f" % out2[0, 0, nz-1])
    ok &= report("the input array is not modified", abs(phi[0, 0, nz-1] - 0.4) < 1e-12,
                 "input still %.2f" % phi[0, 0, nz-1])

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
