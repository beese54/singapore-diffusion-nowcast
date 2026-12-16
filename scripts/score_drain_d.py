#!/usr/bin/env python3
"""
score_drain_d.py -- The pre-registered drain-alert verdicts D1-D4
(tasks/plan_test2_replication.md, amendments 4 and 5), read from the outputs of
drain_alert_benchmark.py. CPU only, seconds.

Drain sensors only (FLOOD_RISK alerts, first per site per storm day). Blocks:
  seen     18, 22, 27 Sep -- already looked at in RESULTS section 3b (context only)
  test2    30 Sep - 4 Nov -- primary, not looked at before amendment 4
  test2b   5 Nov - 14 Dec -- amendment 5, scored on its own; not pooled with test2 here
Unit: SGT storm day. 95% CIs bootstrap over storm days (2,000 resamples, seed 0).

  D1  share of alerts the model warned >= 30 min ahead >= 0.67, CI lower bound >= 0.5
  D2  that share, model - radar: CI lower bound > 0
  D3  that share, model - extrapolation: CI lower bound > 0, AND the model's quiet-site
      warnings without heavy rain observed are not more frequent than extrapolation's
  D4  reported, not a verdict: quiet sensor sites warned without heavy rain observed

Verdicts are read on seed 7000; seed 8000 must agree, otherwise "fragile (seeds disagree)".

Usage:  python scripts/score_drain_d.py
Input:  results/test2/drain_alert_benchmark_seed{7000,8000}.json
Output: results/test2/drain_verdicts.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "results" / "test2" / "drain_alert_benchmark_seed{}.json"
OUT = ROOT / "results" / "test2" / "drain_verdicts.json"
if "--junctions" in sys.argv:                  # sensitivity run with junction alerts (plan_junctions.md)
    IN = ROOT / "results" / "test2" / "drain_alert_benchmark_junctions_seed{}.json"
    OUT = ROOT / "results" / "test2" / "drain_verdicts_junctions.json"
SEEDS = (7000, 8000)
BLOCKS = {"seen": ("2026-09-18", "2026-09-27"), "test2": ("2026-09-30", "2026-11-04"),
          "test2b": ("2026-11-05", "2026-12-14")}
NBOOT = 2000


def boot(days, fn):
    """Point value and 95% CI of fn(list of days), resampling days with replacement."""
    rng = np.random.default_rng(0)
    point = fn(days)
    vals = [fn(list(rng.choice(days, len(days)))) for _ in range(NBOOT)]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return {"value": point, "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def score_block(rep, lo, hi):
    A = pd.DataFrame(rep["alerts"])
    A = A[(A.type == "FLOOD_RISK") & (A.day >= lo) & (A.day <= hi)]
    Q = {d: q for d, q in rep["quiet_sites"].items() if lo <= d <= hi}
    days = sorted(A.day.unique())
    if not days:
        return None
    by = {d: g for d, g in A.groupby("day")}

    def share(col):
        return lambda ds: float(pd.concat([by[d] for d in ds])[col].mean())

    def diff(c1, c2):
        return lambda ds: float((pd.concat([by[d] for d in ds])[c1].astype(int)
                                 - pd.concat([by[d] for d in ds])[c2].astype(int)).mean())

    def qrate(key):
        def f(ds):
            n = sum(Q[d]["quiet_sites"] for d in ds if d in Q)
            return sum(Q[d][key] for d in ds if d in Q) / n if n else None
        return f

    s = {"storm_days": days, "alerts": int(len(A)),
         "per_storm": {d: {"alerts": int(len(g)), "model_ahead_30": int(g.model_ahead_30.sum()),
                           "radar_ahead_30": int(g.radar_ahead_30.sum()),
                           "extrap_ahead_30": int(g.extrap_ahead_30.sum()),
                           "median_model_lead_min": (float(g.model_lead_min.median())
                                                     if g.model_lead_min.notna().any() else None),
                           "median_extrap_lead_min": (float(g.extrap_lead_min.median())
                                                      if g.extrap_lead_min.notna().any() else None),
                           "median_radar_lead_min": (float(g.radar_lead_min.median())
                                                     if g.radar_lead_min.notna().any() else None)}
                       for d, g in by.items()},
         "ahead_30": {m: boot(days, share(f"{m}_ahead_30")) for m in ("model", "radar", "extrap")},
         "model_minus_radar": boot(days, diff("model_ahead_30", "radar_ahead_30")),
         "model_minus_extrap": boot(days, diff("model_ahead_30", "extrap_ahead_30")),
         "quiet_false_warning_rate": {
             "model": qrate("warned_no_heavy_rain_observed")(days),
             "extrap": qrate("extrap_warned_no_heavy_rain_observed")(days),
             "quiet_site_days": sum(Q[d]["quiet_sites"] for d in days if d in Q)},
         "quiet_per_storm": {d: {k: Q[d][k] for k in ("quiet_sites", "warned_no_heavy_rain_observed",
                                                     "extrap_warned_no_heavy_rain_observed")}
                             for d in days if d in Q}}
    q = s["quiet_false_warning_rate"]
    s["verdicts"] = {
        "D1": s["ahead_30"]["model"]["value"] >= 0.67 and s["ahead_30"]["model"]["ci"][0] >= 0.5,
        "D2": s["model_minus_radar"]["ci"][0] > 0,
        "D3": s["model_minus_extrap"]["ci"][0] > 0 and q["model"] is not None and q["extrap"] is not None
              and q["model"] <= q["extrap"],
    }
    return s


def main():
    reps = {seed: json.loads(Path(str(IN).format(seed)).read_text(encoding="utf-8")) for seed in SEEDS}
    out = {"plan": "tasks/plan_test2_replication.md (amendments 4, 5)", "definitions": __doc__.strip(),
           "blocks": {}}
    for name, (lo, hi) in BLOCKS.items():
        per_seed = {seed: score_block(reps[seed], lo, hi) for seed in SEEDS}
        if per_seed[SEEDS[0]] is None:
            continue
        v0, v1 = per_seed[SEEDS[0]]["verdicts"], per_seed[SEEDS[1]]["verdicts"]
        verdicts = {k: ("holds" if v0[k] and v1[k] else "does not hold" if not v0[k] and not v1[k]
                        else "fragile (seeds disagree)") for k in v0}
        out["blocks"][name] = {"verdicts": verdicts, "by_seed": {str(k): v for k, v in per_seed.items()}}
        s = per_seed[SEEDS[0]]
        print(f"{name}: {len(s['storm_days'])} storm days, {s['alerts']} drain alerts")
        for m in ("model", "radar", "extrap"):
            a = s["ahead_30"][m]
            print(f"  warned >= 30 min ahead, {m:6s}: {a['value']:.2f} [{a['ci'][0]:.2f}, {a['ci'][1]:.2f}]")
        print(f"  quiet-site false warnings: {s['quiet_false_warning_rate']}")
        print(f"  verdicts: {verdicts}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
