#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""6-neighbor connected-component spatter & trapped-pore quantifier for LPBF VTKs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label

for cand in [Path.cwd() / "tools", Path(__file__).resolve().parent]:
    if (cand / "plot_meltpool_morphology.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from plot_meltpool_morphology import read_lpbf_vtk


def analyze_vtk(vtk_path: Path, n_metal: int = 48) -> dict:
    data = read_lpbf_vtk(vtk_path)
    phi = data["fields"]["phi"]
    dx, dy, dz = data["spacing"]
    cell_vol_um3 = float(dx * dy * dz) * 1e18

    metal = phi >= 0.5
    struct6 = np.zeros((3, 3, 3), dtype=int)
    struct6[1, 1, 1] = 1
    struct6[0, 1, 1] = struct6[2, 1, 1] = 1
    struct6[1, 0, 1] = struct6[1, 2, 1] = 1
    struct6[1, 1, 0] = struct6[1, 1, 2] = 1

    lbl, n_comp = label(metal, structure=struct6)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    main_lbl = int(np.argmax(counts)) if n_comp > 0 else 0

    detached_sizes = [int(counts[i]) for i in range(1, n_comp + 1) if i != main_lbl and counts[i] >= 2]
    above_cells = int(metal[:, :, n_metal:].sum())

    # Sub-surface closed gas cavities (gas components not touching top boundary k=nz-1)
    gas = ~metal
    glbl, gn = label(gas, structure=struct6)
    top_gas_labels = set(np.unique(glbl[:, :, -1]).tolist()) - {0}
    closed_pores = sum(1 for g in range(1, gn + 1) if g not in top_gas_labels)

    return {
        "vtk": vtk_path.name,
        "above_surface_liquid_cells": above_cells,
        "above_surface_volume_um3": round(above_cells * cell_vol_um3, 1),
        "detached_droplet_count_ge2": len(detached_sizes),
        "detached_droplet_volume_um3": round(sum(detached_sizes) * cell_vol_um3, 1),
        "max_detached_blob_cells": max(detached_sizes) if detached_sizes else 0,
        "closed_subsurface_pores": int(closed_pores),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vtk-dir", required=True)
    ap.add_argument("--n-metal", type=int, default=48)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    vtks = sorted(Path(args.vtk_dir).glob("frame_*.vtk"))
    if not vtks:
        print(f"[WARN] No frame_*.vtk found in {args.vtk_dir}")
        return
    # Sample up to 4 evenly spaced frames including last
    if len(vtks) > 4:
        idxs = sorted(set([len(vtks) // 4, len(vtks) // 2, (3 * len(vtks)) // 4, len(vtks) - 1]))
        sel = [vtks[i] for i in idxs]
    else:
        sel = vtks

    results = [analyze_vtk(p, n_metal=args.n_metal) for p in sel]
    Path(args.out_json).write_text(json.dumps({"frames": results}, indent=2), encoding="utf-8")
    for r in results:
        print(f"  {r['vtk']}: above={r['above_surface_liquid_cells']} cells ({r['above_surface_volume_um3']} um3), "
              f"detached={r['detached_droplet_count_ge2']} (max={r['max_detached_blob_cells']}), pores={r['closed_subsurface_pores']}")


if __name__ == "__main__":
    main()
