#!/usr/bin/env python3
"""Zoomed Y-Z comb-stripe check for Scan job 2050354."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from plot_meltpool_morphology import read_lpbf_vtk, _metrics, _plot_yz  # noqa: E402

vtk_dir = Path("runs/nist_amb2022_scan_300us_3um_v3_paper/vtk")
vtks = sorted(vtk_dir.rglob("*.vtk"))
idxs = np.unique(np.linspace(max(1, len(vtks) // 4), len(vtks) - 1, 4).astype(int))
chosen = [vtks[i] for i in idxs]

fig, axes = plt.subplots(1, 4, figsize=(16, 5), dpi=180,
                         gridspec_kw={"wspace": 0.18})
for ax, vp in zip(axes, chosen):
    data = read_lpbf_vtk(vp)
    m = _metrics(data, t_liq=1928.15, half_y=True)
    _plot_yz(ax, data, m, 1928.15, 3560.0, True, vp.name)
    ax.set_xlim(-65, 65)
    ax.set_ylim(-65, 20)
    ax.set_title(f"Y-Z | {vp.name}", fontsize=10)

fig.suptitle("Scan 2050354 | mirrored Y-Z zoom | white phi=0.5, cyan T_liq, yellow T_boil",
             fontsize=12, fontweight="bold")
fig.savefig("scan_yz_comb_zoom.png", bbox_inches="tight")
plt.close(fig)
print("Saved scan_yz_comb_zoom.png")
for vp in chosen:
    print(vp.name)
