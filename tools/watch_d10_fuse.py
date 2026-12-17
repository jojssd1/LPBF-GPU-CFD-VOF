#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic in-job safety fuse watchdog for LPBF diag CSV.

Polls the streaming diag CSV and terminates the solver PID cleanly if any
stability threshold is breached for `--streak` consecutive diag rows
(default 10 rows * 30 audit_stride = 300 steps), writing a JSON record.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import time
from pathlib import Path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--u-liq-max", type=float, default=150.0)
    ap.add_argument("--u-max", type=float, default=250.0)
    ap.add_argument("--cfl-max", type=float, default=0.8)
    ap.add_argument("--div-max", type=float, default=1e-5)
    ap.add_argument("--streak", type=int, default=10)
    ap.add_argument("--poll-s", type=float, default=15.0)
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_path = Path(args.out_json)
    status = {
        "triggered": False,
        "reason": None,
        "thresholds": {
            "u_liq_max": args.u_liq_max,
            "u_max": args.u_max,
            "cfl_max": args.cfl_max,
            "div_max": args.div_max,
            "streak_rows": args.streak,
        },
        "max_streaks": {"u_liq": 0, "u_max": 0, "cfl": 0, "div": 0},
    }

    while _pid_alive(args.pid):
        if csv_path.exists():
            try:
                with csv_path.open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
            except Exception:
                rows = []

            st = {"u_liq": 0, "u_max": 0, "cfl": 0, "div": 0}
            for r in rows:
                try:
                    ul = float(r.get("u_liquid_max_m_s", 0.0))
                    um = float(r.get("u_max_m_s", 0.0))
                    cf = float(r.get("CFL_adv", 0.0))
                    dv = float(r.get("div_linf", 0.0))
                except ValueError:
                    continue
                checks = {
                    "u_liq": ul > args.u_liq_max,
                    "u_max": um > args.u_max,
                    "cfl": cf > args.cfl_max,
                    "div": dv > args.div_max,
                }
                for k, bad in checks.items():
                    st[k] = st[k] + 1 if bad else 0
                    if st[k] > status["max_streaks"][k]:
                        status["max_streaks"][k] = st[k]
                    if st[k] >= args.streak:
                        status["triggered"] = True
                        status["reason"] = f"{k} exceeded threshold for {st[k]} consecutive diag rows"
                        status["trigger_row"] = {
                            "step": r.get("step"),
                            "t_us": r.get("t_us"),
                            "u_liquid_max_m_s": ul,
                            "u_max_m_s": um,
                            "CFL_adv": cf,
                            "div_linf": dv,
                        }
                        out_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                        print(f"[FUSE TRIGGERED] {status['reason']} at t={r.get('t_us')} us -> SIGTERM pid {args.pid}", flush=True)
                        try:
                            os.kill(args.pid, signal.SIGTERM)
                        except OSError:
                            pass
                        return
        time.sleep(args.poll_s)

    out_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"[FUSE CLEAR] solver exited cleanly; max_streaks={status['max_streaks']}", flush=True)


if __name__ == "__main__":
    main()
