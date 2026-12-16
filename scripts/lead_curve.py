#!/usr/bin/env python3
"""
lead_curve.py -- How many minutes of warning before a PUB drain alert can each method give?
(tasks/plan_test2_replication.md, amendment 6; exploratory, nothing is tuned on it.)

For X = 60, 55, ... 5, 0 min: the share of drain alerts (FLOOD_RISK, first per site per storm day)
that each method -- the 30-min model, watching the radar, DIS extrapolation -- warned at least X
min before the alert, from the per-alert leads drain_alert_benchmark.py already wrote.
Storms 30 Sep - 14 Dec 2026. 95% CIs bootstrap over storm days (2,000 resamples, seed 0).

Sweet spot = the longest X at which a method meets the D1 bar (share >= 0.67 and CI lower
bound >= 0.5) on both seeds (7000, 8000; radar and extrapolation do not depend on the seed).
Storm size = drain alerts that day, 1-2 ("small") or >= 3 ("large"): defined after the D1-D4
results were seen, so it is exploratory.

Usage:  python scripts/lead_curve.py   ->  results/test2/lead_curve.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "results" / "test2" / "drain_alert_benchmark_seed{}.json"
OUT = ROOT / "results" / "test2" / "lead_curve.json"
if "--junctions" in sys.argv:                  # sensitivity run with junction alerts (plan_junctions.md)
    IN = ROOT / "results" / "test2" / "drain_alert_benchmark_junctions_seed{}.json"
    OUT = ROOT / "results" / "test2" / "lead_curve_junctions.json"
SEEDS, START, END = (7000, 8000), "2026-09-30", "2026-12-14"
XS = list(range(60, -1, -5))
METHODS = {"model": "model_lead_min", "radar": "radar_lead_min", "extrap": "extrap_lead_min"}


def alerts(seed):
    A = pd.DataFrame(json.loads(Path(str(IN).format(seed)).read_text(encoding="utf-8"))["alerts"])
    A = A[(A.type == "FLOOD_RISK") & (A.day >= START) & (A.day <= END)].copy()
    A["size"] = np.where(A.groupby("day").day.transform("size") >= 3, "large", "small")
    return A


def curve(A, col):
    by = {d: g[col].to_numpy(float) for d, g in A.groupby("day")}
    days = sorted(by)
    rng = np.random.default_rng(0)
    samples = [rng.choice(days, len(days)) for _ in range(2000)]
    out = {}
    for x in XS:
        share = lambda ds: float(np.mean(np.concatenate([by[d] >= x for d in ds])))  # NaN (never) -> False
        vals = [share(s) for s in samples]
        out[x] = {"share": share(days), "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
    return out


def meets(c):
    return c["share"] >= 0.67 and c["ci"][0] >= 0.5


def main():
    data = {s: alerts(s) for s in SEEDS}
    res = {"definitions": __doc__.strip(), "storm_days": int(data[7000].day.nunique()),
           "alerts": int(len(data[7000])), "groups": {}}
    for group in ("all", "large", "small"):
        g = {s: (A if group == "all" else A[A["size"] == group]) for s, A in data.items()}
        block = {"storm_days": int(g[7000].day.nunique()), "alerts": int(len(g[7000])), "methods": {}}
        for m, col in METHODS.items():
            c = {s: curve(g[s], col) for s in SEEDS}
            ok = [x for x in XS if all(meets(c[s][x]) for s in SEEDS)]
            block["methods"][m] = {"curve_seed7000": c[7000], "curve_seed8000": c[8000],
                                   "sweet_spot_min": max(ok) if ok else None}
        res["groups"][group] = block
        print(f"\n{group}: {block['storm_days']} storm days, {block['alerts']} alerts "
              "(share warned >= X min ahead, seed 7000)")
        print("   X  " + "  ".join(f"{m:>16s}" for m in METHODS))
        for x in XS:
            row = []
            for m in METHODS:
                c = block["methods"][m]["curve_seed7000"][x]
                row.append(f"{c['share']:.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]")
            print(f"  {x:2d}  " + "  ".join(f"{r:>16s}" for r in row))
        print("   sweet spot (min): " + ", ".join(f"{m} {block['methods'][m]['sweet_spot_min']}" for m in METHODS))
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
