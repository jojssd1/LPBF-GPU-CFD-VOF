#!/usr/bin/env python3
"""CLI entrypoint for the offline GPU-VOF Virtual Infrared Camera.

Examples:
    python tools/virtual_ir.py inspect --input <case.pvd> --out <audit>
    python tools/virtual_ir.py render --input <case.pvd> --config <json> --frames all --stages R0-R5 --device cuda:0 --out <run>
    python tools/virtual_ir.py evaluate --run <run> --out <report>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lpbf_ops.virtual_ir.config import load_config
from lpbf_ops.virtual_ir.pipeline import evaluate_run, inspect_pvd, render_pvd


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline Virtual Infrared (IR) Camera for GPU-VOF LPBF")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Audit PVD/VTK sequence geometry and temperatures")
    p_ins.add_argument("--input", required=True, help="Path to vtk/case.pvd")
    p_ins.add_argument("--out", required=True, help="Output directory for audit CSV/JSON/PNG")
    p_ins.add_argument("--T-liq", type=float, default=1928.15, help="Liquidus threshold [K]")
    p_ins.add_argument("--scan-path", default=None, help="Optional scan_path JSON for laser_off metadata")
    p_ins.add_argument("--max-frames", type=int, default=None)

    p_ren = sub.add_parser("render", help="Render R0-R5 stages with resumable per-frame cache")
    p_ren.add_argument("--input", required=True, help="Path to vtk/case.pvd")
    p_ren.add_argument("--config", required=True, help="Path to Virtual IR JSON config")
    p_ren.add_argument("--frames", default="all", help="'all' or comma/range list e.g. '0,5,10-15'")
    p_ren.add_argument("--stages", default="R0-R5")
    p_ren.add_argument("--device", default="cuda:0", help="'cuda:0' or 'cpu' (no silent fallback)")
    p_ren.add_argument("--no-resume", action="store_true")
    p_ren.add_argument("--out", required=True, help="Output run directory")

    p_eva = sub.add_parser("evaluate", help="Run Q1-Q5 ablations, convergence sweep, plots & report")
    p_eva.add_argument("--run", required=True, help="Rendered run directory")
    p_eva.add_argument("--out", required=True, help="Output report directory")
    p_eva.add_argument("--diffuse-samples", type=int, default=32)
    p_eva.add_argument("--key-frame", type=int, default=None, help="Optional explicit key frame index")

    args = ap.parse_args()
    if args.cmd == "inspect":
        res = inspect_pvd(
            args.input, args.out,
            T_liq_K=args.T_liq, scan_path_json=args.scan_path, max_frames=args.max_frames,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "render":
        cfg = load_config(args.config)
        res = render_pvd(
            args.input, cfg, args.out,
            frames_arg=args.frames, stages=args.stages,
            device=args.device, resume=not args.no_resume,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "evaluate":
        res = evaluate_run(args.run, args.out, diffuse_samples=args.diffuse_samples, key_frame_idx=args.key_frame)
        print(json.dumps({"outputs": res["outputs"], "q1": res["q1_reflection_regions"]}, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
