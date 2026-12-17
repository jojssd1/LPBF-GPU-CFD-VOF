"""Acceptance tests for the structured surface + volume source.

Exactness is asserted on a domain large enough that the Gaussian tail beyond the
boundary is below 1e-23; domain truncation is then measured separately on a
small domain instead of being mistaken for a numerical error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.source import (StructuredSource, StructuredSourceParameters,  # noqa: E402
                             depth_fractions)


class G:
    def __init__(self, lx, ly, lz, nx, ny, nz):
        self.lx, self.ly, self.lz = lx, ly, lz
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy, self.dz = lx / nx, ly / ny, lz / nz


def report(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name.ljust(44) + detail)
    return ok


def main():
    ok = True
    p = json.loads((ROOT / "configs" / "P100_V1700.json").read_text(encoding="utf8"))
    src = StructuredSource(StructuredSourceParameters(
        case_id=p["case_id"], power_w=p["power_W"], eta=p["eta"], chi=p["chi"],
        r_surface_um=p["r_surface_um"], a_x_um=p["a_x_um"], a_y_um=p["a_y_um"],
        ell_um=p["ell_um"], depth_um=p["depth_um"]))

    # ---- large domain: no truncation, so we can assert exactness ----------
    big = G(2000e-6, 2000e-6, 160e-6, 200, 200, 32)     # 10 um lateral, 5 um depth
    bx, by = big.lx / 2, big.ly / 2
    cells, info = src.cell_powers(big, bx, by)
    ok &= report("total power == eta*P", info["power_relative_error"] < 1e-12,
                 f"rel err = {info['power_relative_error']:.2e} (etaP = {info['etaP_W']:.6f} W)")
    ok &= report("surface / volume == chi / 1-chi",
                 abs(info["surface_split"] - p["chi"]) < 1e-12
                 and abs(info["volume_split"] - (1 - p["chi"])) < 1e-12,
                 f"split = {info['surface_split']:.12f} / {info['volume_split']:.12f}")
    ok &= report("discrete == analytic", info["analytic_relative_error"] < 1e-12,
                 f"rel err = {info['analytic_relative_error']:.2e}")
    ok &= report("depth fractions normalised", abs(info["depth_fraction_sum"] - 1.0) < 1e-12,
                 f"sum = {info['depth_fraction_sum']:.15f}")

    # ---- resolution independence -----------------------------------------
    fine = G(2000e-6, 2000e-6, 160e-6, 400, 400, 64)
    _, info_fine = src.cell_powers(fine, bx, by)
    ok &= report("power independent of dx", abs(info_fine["total_W"] - info["total_W"]) / info["total_W"] < 1e-12,
                 f"dP/P = {abs(info_fine['total_W']-info['total_W'])/info['total_W']:.2e}")

    # ---- chi limits -------------------------------------------------------
    for chi, tag in ((1.0, "chi=1 -> top layer only"), (0.0, "chi=0 -> volume only")):
        s2 = StructuredSource(StructuredSourceParameters(
            case_id="limit", power_w=100.0, eta=0.332, chi=chi,
            r_surface_um=40.0, a_x_um=40.0, a_y_um=63.7, ell_um=12.3))
        c2, i2 = s2.cell_powers(big, bx, by)
        if chi == 1.0:
            top_share = c2[:, :, -1].sum() / i2["total_W"]
            good = abs(top_share - 1.0) < 1e-12 and i2["volume_total_W"] == 0.0
            detail = f"top-layer share = {top_share:.12f}"
        else:
            good = i2["surface_total_W"] == 0.0
            detail = f"surface = {i2['surface_total_W']:.1e}, volume = {i2['volume_total_W']:.6f} W"
        ok &= report(tag, good and i2["power_relative_error"] < 1e-12, detail)

    # ---- physical truncation on a small domain ---------------------------
    small = G(400e-6, 400e-6, 160e-6, 80, 80, 32)
    _, sm = src.cell_powers(small, small.lx / 2, small.ly / 2)
    loss = 1.0 - sm["total_W"] / sm["etaP_W"]
    ok &= report("small-domain truncation is analytic",
                 sm["analytic_relative_error"] < 1e-12 and 0.0 < loss < 1e-8,
                 f"loss = {loss:.2e} (tail beyond 200 um), analytic err {sm['analytic_relative_error']:.1e}")

    # ---- Beer-Lambert law -------------------------------------------------
    f_short = depth_fractions(32, 5e-6, 12.3e-6, 150e-6)
    f_long = depth_fractions(32, 5e-6, 60e-6, 150e-6)
    ok &= report("ell controls the decay length", f_short[-1] > f_long[-1],
                 f"top fraction {f_short[-1]:.4f} (ell=12.3 um) vs {f_long[-1]:.4f} (ell=60 um)")
    ok &= report("absorption stops at depth H", f_short[:2].sum() < 1e-15,
                 f"cells below H: {f_short[:2].sum():.1e}, first cell above H: {f_short[2]:.2e}")

    # ---- flat and 3-D agree ----------------------------------------------
    flat, _ = src.flat_cell_powers(small, small.lx / 2, small.ly / 2)
    cells_small, _ = src.cell_powers(small, small.lx / 2, small.ly / 2)
    ok &= report("flat == 3-D", np.array_equal(flat, cells_small.ravel()), "bitwise identical")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
