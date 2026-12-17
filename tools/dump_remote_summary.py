#!/usr/bin/env python3
"""Dump concise final metrics from all recent runs on weqiao."""
import glob, json, os

print("=== FRAGMENTATION / AUDIT METRICS ===")
for f in sorted(glob.glob("runs/*/*metrics*.json")):
    print(f"\n[{f}]")
    print(open(f).read().strip())

print("\n=== RECENT BENCHMARK LOG TAILS ===")
pats = [
    "runs/*_2134*.log",
    "runs/*_2090298.log",
    "runs/*_2090291.log",
    "runs/*_2089588.log",
    "runs/*_2089576.log",
    "runs/*_2088985.log",
    "runs/*_2088685.log",
    "runs/*_2087804.log",
    "runs/*_2087803.log",
]
files = []
for p in pats:
    files.extend(glob.glob(p))
for f in sorted(set(files)):
    lines = open(f, errors="replace").readlines()
    print(f"\n--- {f} ({len(lines)} lines) ---")
    for ln in lines[:12]:
        if any(k in ln for k in ("LPBF_", "case=", "dt=", "grid=", "t_end=", "ray", "OPT", "MARANGONI", "PLUME")):
            print("  HDR:", ln.rstrip())
    for ln in lines[-22:]:
        print(" ", ln.rstrip())
