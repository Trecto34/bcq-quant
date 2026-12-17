#!/usr/bin/env python3
"""Pre-flight disk hygiene guard (ROADMAP Step 0.5) — stdlib only.

Checks free space on a filesystem against a floor. Fails closed (exit 1)
if below the floor; prints a tiny JSON report.
"""
import argparse
import json
import os
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=".")
    ap.add_argument("--min-free-gib", type=float, default=15.0)
    ap.add_argument("--min-free-pct", type=float, default=10.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    u = shutil.disk_usage(a.path)
    free_gib = u.free / 2**30
    free_pct = 100.0 * u.free / u.total if u.total else 0.0
    ok = free_gib >= a.min_free_gib and free_pct >= a.min_free_pct
    out = {
        "path": os.path.abspath(a.path),
        "total_gib": round(u.total / 2**30, 3),
        "used_gib": round(u.used / 2**30, 3),
        "free_gib": round(free_gib, 3),
        "free_pct": round(free_pct, 3),
        "min_free_gib": a.min_free_gib,
        "min_free_pct": a.min_free_pct,
        "ok": ok,
    }
    if a.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"{out['path']}: free {free_gib:.2f} GiB ({free_pct:.1f}%), "
              f"floor {a.min_free_gib:.1f} GiB/{a.min_free_pct:.1f}% -> "
              f"{'OK' if ok else 'ABORT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
