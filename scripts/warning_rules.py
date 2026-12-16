#!/usr/bin/env python3
"""
warning_rules.py -- W1 development step (tasks/plan_warning_next.md): score the
candidate warning rules on the storms already seen (30 Sep - 14 Dec 2026) and pick
one by the rule fixed in the plan. CPU only: it reads the 30-min model forecasts that
drain_alert_benchmark.py cached overnight and recomputes extrapolation from the archive.

Rules, checked in the 7x7 px site box at each issue time (heavy = >= 10 mm/hr):
  M2, M3, M4   >= 2 (3, 4) of 8 model futures heavy        (M2 = the current rule)
  E            extrapolation heavy
  M2&E, M3&E   the model rule and extrapolation, same issue time
  M2|E         either (context only: more coverage, more false warnings)

Per rule, exactly as drain_alert_benchmark.py / score_drain_d.py / lead_curve.py:
  coverage     share of drain alerts (FLOOD_RISK, first per site per storm day) warned
               >= 20 min ahead, 95% CI by bootstrap over storm days (2,000, seed 0)
  false rate   quiet sensor sites warned at least once that day with no heavy rain
               observed there, divided by all quiet sensor site-days

Choice (plan W1, fixed before scoring): among rules whose false rate is no higher than
E's, the highest coverage; ties go to the simpler rule; if none beats E's coverage, E.
Interpretation written down before running: "simpler" is the order E, M2, M3, M4, M2&E,
M3&E, M2|E (no model < one model rule < a combination); comparisons use point
estimates; the choice is read on seed 7000 and must be the same on seed 8000, otherwise
it is reported as "fragile (seeds disagree)" and E is kept.

Check before anything is scored: M2 and E must reproduce the leads and quiet-site counts
in results/test2/drain_alert_benchmark_seed{7000,8000}.json exactly.

Usage:  python scripts/warning_rules.py
Output: results/test2/warning_rules_dev.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from drain_alert_benchmark import (BOX_R, CACHE, HEAVY, SGT, STEP, WINDOW,  # noqa: E402
                                   box_max, first_lead, load_alerts, usable_issue)
from src.data.motion import FLOW_GAP_FRAMES, motion_forecast  # noqa: E402
from src.data.radar_dataset import ZARR_PATH  # noqa: E402

SEEDS = (7000, 8000)
START, END, END_UTC = "2026-09-30", "2026-12-14", "2026-12-14T15:55"   # END_UTC as the overnight run
AHEAD = 20
CONTEXT_FRAMES, TARGET_OFFSET = 6, 6                                    # the 30-min model
RULES = ["E", "M2", "M3", "M4", "M2&E", "M3&E", "M2|E"]                 # simplest first
BENCH = ROOT / "results" / "test2" / "drain_alert_benchmark_seed{}.json"
OUT = ROOT / "results" / "test2" / "warning_rules_dev.json"
JUNCTIONS = "--junctions" in sys.argv          # sensitivity run with junction alerts (plan_junctions.md)
TAG = ""
if JUNCTIONS:
    BENCH = ROOT / "results" / "test2" / "drain_alert_benchmark_junctions_seed{}.json"
    OUT = ROOT / "results" / "test2" / "warning_rules_dev_junctions.json"
    TAG = "_j"


def flags(share, ex):
    """Per-rule warning flags from member share (n,) and extrapolation-heavy (n,)."""
    m = {k: share >= k / 8 for k in (2, 3, 4)}
    return {"E": ex, "M2": m[2], "M3": m[3], "M4": m[4],
            "M2&E": m[2] & ex, "M3&E": m[3] & ex, "M2|E": m[2] | ex}


def score_seed(seed, da, times, alerts, sensor_sites):
    bench = json.loads(Path(str(BENCH).format(seed)).read_text(encoding="utf-8"))
    ref = {(a["day"], a["type"], a["i"], a["j"]): a for a in bench["alerts"]}
    rows, quiet = [], []
    valid_after = np.timedelta64((TARGET_OFFSET + 1) * 5, "m")
    ex_min = int(valid_after / np.timedelta64(1, "m"))
    for day, g in alerts.groupby("day"):
        t0 = np.datetime64(g.t.min(), "m") - np.timedelta64(WINDOW, "m")
        t1 = np.datetime64(g.t.max(), "m")
        t0 -= np.timedelta64(int(t0.astype("int64") % 5), "m")
        issue = np.arange(t0, t1 + np.timedelta64(1, "m"), STEP)
        issue = issue[np.isin(issue, times)]
        issue, _ = usable_issue(da, times, issue, CONTEXT_FRAMES)
        z = None
        for c in dict.fromkeys([CACHE / f"drain_bench_{day}_s{seed}{TAG}.npz", CACHE / f"drain_bench_{day}_s{seed}.npz"]):
            if c.exists() and np.array_equal(np.load(c)["issue"], issue):
                z = np.load(c)
                break
        if z is None or int(z["lead_steps"]) != TARGET_OFFSET:
            sys.exit(f"{day} s{seed}: cached forecasts do not match this day's issue times")
        ens = z["ens"].astype(np.float32)
        obs_idx = np.searchsorted(times, issue)
        valid_idx = np.minimum(np.searchsorted(times, issue + valid_after), len(times) - 1)
        valid_obs = da.isel(time=valid_idx).values.astype(np.float32)
        valid_obs[times[valid_idx] != issue + valid_after] = 0.0
        valid_obs = np.nan_to_num(valid_obs, nan=0.0)
        lo = obs_idx.min() - FLOW_GAP_FRAMES
        block = da.isel(time=slice(lo, obs_idx.max() + 1)).values.astype(np.float32)
        dex = np.stack([motion_forecast(block[k - FLOW_GAP_FRAMES - lo:k + 1 - lo], ex_min)
                        for k in obs_idx])
        for _, r in g.iterrows():
            i, j = r.site
            ta = np.datetime64(r.t, "m")
            win = (issue >= ta - np.timedelta64(WINDOW, "m")) & (issue <= ta)
            f = flags((box_max(ens[win], i, j) >= HEAVY).mean(1), box_max(dex[win], i, j) >= HEAVY)
            leads = {k: first_lead(v, issue[win], ta)[0] for k, v in f.items()}
            a = ref[(day, r.message_type, i, j)]
            if (leads["M2"], leads["E"]) != (a["model_lead_min"], a["extrap_lead_min"]):
                sys.exit(f"reproduction failed {day} {a['site']} s{seed}: "
                         f"{leads['M2']},{leads['E']} vs {a['model_lead_min']},{a['extrap_lead_min']}")
            rows.append({"day": day, "type": r.message_type, "site": a["site"], **leads})
        if (g.message_type == "FLOOD_RISK").any():
            alerted = set(g[g.message_type == "FLOOD_RISK"].site)
            for (i, j), name in sensor_sites.items():
                if (i, j) in alerted:
                    continue
                f = flags((box_max(ens, i, j) >= HEAVY).mean(1), box_max(dex, i, j) >= HEAVY)
                rained = bool((box_max(valid_obs, i, j) >= HEAVY).any())
                quiet.append({"day": day, "site": name, "rained": rained,
                              **{k: bool(v.any()) for k, v in f.items()}})
            q = pd.DataFrame([x for x in quiet if x["day"] == day])
            b = bench["quiet_sites"][day]
            got = (int((q["M2"] & ~q.rained).sum()), int((q["E"] & ~q.rained).sum()), len(q))
            want = (b["warned_no_heavy_rain_observed"], b["extrap_warned_no_heavy_rain_observed"],
                    b["quiet_sites"])
            if got != want:
                sys.exit(f"quiet-site reproduction failed {day} s{seed}: {got} vs {want}")
        del ens, dex
    return pd.DataFrame(rows), pd.DataFrame(quiet)


def summarise(A, Q):
    A = A[A.type == "FLOOD_RISK"]
    days = sorted(A.day.unique())
    rng = np.random.default_rng(0)
    samples = [rng.choice(days, len(days)) for _ in range(2000)]
    by = {d: g for d, g in A.groupby("day")}
    out = {}
    for rule in RULES:
        hit = {d: (g[rule].to_numpy(float) >= AHEAD) for d, g in by.items()}   # NaN (never) -> False
        share = lambda ds: float(np.mean(np.concatenate([hit[d] for d in ds])))
        vals = [share(s) for s in samples]
        out[rule] = {"coverage_20": share(days),
                     "coverage_20_ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                     "false_rate": float((Q[rule] & ~Q.rained).sum() / len(Q)),
                     "false_warnings": int((Q[rule] & ~Q.rained).sum()),
                     "median_lead_min": (float(A[rule].median()) if A[rule].notna().any() else None)}
    return out, {"storm_days": len(days), "alerts": int(len(A)), "quiet_site_days": int(len(Q))}


def choose(s):
    e = s["E"]
    ok = [r for r in RULES if s[r]["false_rate"] <= e["false_rate"]]
    best = max(ok, key=lambda r: (s[r]["coverage_20"], -RULES.index(r)))
    return best if s[best]["coverage_20"] > e["coverage_20"] else "E"


def main():
    alerts = load_alerts(END_UTC, junctions=JUNCTIONS)
    alerts = alerts[(alerts.day >= START) & (alerts.day <= END)]
    known = load_alerts(END_UTC, all_time=True, junctions=JUNCTIONS)
    known = known[known.message_type == "FLOOD_RISK"].drop_duplicates("site")
    sensor_sites = dict(zip(known.site, known["name"]))
    da = xr.open_zarr(ZARR_PATH, consolidated=True)["rain_rate"]
    times = da.time.values.astype("datetime64[m]")
    res = {"definitions": __doc__.strip(), "box_radius_px": BOX_R, "seeds": {}}
    for seed in SEEDS:
        A, Q = score_seed(seed, da, times, alerts, sensor_sites)
        s, n = summarise(A, Q)
        res["seeds"][seed] = {"counts": n, "rules": s, "choice": choose(s)}
        print(f"\nseed {seed}: {n}  (M2 and E reproduce the overnight run exactly)")
        print(f"  {'rule':6} {'warned>=20':>10} {'95% CI':>14} {'false rate':>10} {'median lead':>11}")
        for r in RULES:
            x = s[r]
            print(f"  {r:6} {x['coverage_20']:10.2f} {str([round(v, 2) for v in x['coverage_20_ci']]):>14} "
                  f"{x['false_rate']:10.3f} {str(x['median_lead_min']):>11}")
        print(f"  choice: {res['seeds'][seed]['choice']}")
    c = [res["seeds"][s]["choice"] for s in SEEDS]
    res["choice"] = c[0] if c[0] == c[1] else "E"
    res["choice_note"] = ("same on both seeds" if c[0] == c[1]
                          else f"fragile (seeds disagree: {c[0]} vs {c[1]}); E kept")
    print(f"\nW1 development choice: {res['choice']} ({res['choice_note']})")
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
