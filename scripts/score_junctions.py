#!/usr/bin/env python3
"""
score_junctions.py -- The junction sensitivity check (tasks/plan_junctions.md, section 2):
the drain-alert results with the junction alerts placed on 16 Dec, beside the original ones.

Reads the outputs of the junction run and of the original run:
  drain_verdicts[_junctions].json, lead_curve[_junctions].json, warning_rules_dev[_junctions].json,
  drain_alert_benchmark_junctions_seed7000.json (for the subsets).

Change of conclusion (fixed in the plan): any D1-D3 verdict flips, OR a sweet spot moves by
>= 5 min, OR the W1 choice changes. Also reported, from the junction run on seed 7000: share of
drain alerts warned >= 30 and >= 20 min ahead, for the original alerts and the added junction
alerts separately (30 Sep - 14 Dec).

Usage:  python scripts/score_junctions.py
Output: results/test2/junctions_sensitivity.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results" / "test2"
OUT = R / "junctions_sensitivity.json"


def load(name):
    return (json.loads((R / f"{name}.json").read_text(encoding="utf-8")),
            json.loads((R / f"{name}_junctions.json").read_text(encoding="utf-8")))


def main():
    res, changes = {"definitions": __doc__.strip()}, []

    d0, d1 = load("drain_verdicts")
    res["verdicts"] = {}
    for block in d0["blocks"]:
        v0, v1 = d0["blocks"][block]["verdicts"], d1["blocks"][block]["verdicts"]
        a0 = d0["blocks"][block]["by_seed"]["7000"]["alerts"]
        a1 = d1["blocks"][block]["by_seed"]["7000"]["alerts"]
        res["verdicts"][block] = {"original": v0, "with_junctions": v1, "alerts": [a0, a1]}
        changes += [f"{block} {k}: {v0[k]} -> {v1[k]}" for k in v0 if v0[k] != v1[k]]

    l0, l1 = load("lead_curve")
    res["sweet_spots_min"] = {}
    for g in l0["groups"]:
        s0 = {m: v["sweet_spot_min"] for m, v in l0["groups"][g]["methods"].items()}
        s1 = {m: v["sweet_spot_min"] for m, v in l1["groups"][g]["methods"].items()}
        res["sweet_spots_min"][g] = {"original": s0, "with_junctions": s1,
                                     "alerts": [l0["groups"][g]["alerts"], l1["groups"][g]["alerts"]]}
        for m in s0:
            a, b = s0[m], s1[m]
            if (a is None) != (b is None) or (a is not None and abs(a - b) >= 5):
                changes.append(f"sweet spot {g}/{m}: {a} -> {b} min")

    w0, w1 = load("warning_rules_dev")
    res["w1_choice"] = {"original": w0["choice"], "with_junctions": w1["choice"],
                        "rules_seed7000_with_junctions": w1["seeds"]["7000"]["rules"]}
    if w0["choice"] != w1["choice"]:
        changes.append(f"W1 choice: {w0['choice']} -> {w1['choice']}")

    A = pd.DataFrame(json.loads((R / "drain_alert_benchmark_junctions_seed7000.json")
                                .read_text(encoding="utf-8"))["alerts"])
    A = A[(A.type == "FLOOD_RISK") & (A.day >= "2026-09-30") & (A.day <= "2026-12-14")]
    res["subsets_seed7000"] = {}
    for name, sub in (("original alerts", A[~A.junction_added]), ("added junction alerts", A[A.junction_added])):
        res["subsets_seed7000"][name] = {
            "alerts": int(len(sub)), "storm_days": int(sub.day.nunique()),
            **{f"{m}_ahead_{x}": (float(np.mean(sub[f"{m}_lead_min"].to_numpy(float) >= x)) if len(sub) else None)
               for m in ("model", "radar", "extrap") for x in (30, 20)}}

    res["changes_of_conclusion"] = changes
    res["conclusion_changed"] = bool(changes)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "definitions"}, indent=1)[:6000])
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
