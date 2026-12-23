#!/usr/bin/env python3
"""
live_nowcast_report.py -- Phase 5: score the live forecast log (live_nowcast_log.py) against
the drain alerts that came in after it started. Private: written to
data/processed/live_nowcast/reports/ (gitignored), nothing is published.

Definitions (fixed 2026-12-23, before any live alert was scored; as drain_alert_benchmark.py):
  alert        PUB FLOOD_RISK (drain sensor at 90%), geocoded, junction points included,
               first per site per SGT day, at or after the log's first tick
  site box     7 x 7 px (~2 x 2 km) around the alert's grid cell
  rules        M2 / M3: >= 2 / >= 3 of the 8 futures have >= 10 mm/hr in the site box
               E: sliding the map has >= 10 mm/hr in the site box
  lead         alert time - the earliest logged forecast (by its radar image time) in the
               120 min before the alert at which the rule warned
  warned in time   lead >= 20 min (the dashboard's fair-race measure); >= 30 also given
  logger state for an alert: "forecasting" (>= 1 forecast in the window), "dry" (ticks ran
               but nothing triggered a forecast), "off" (no ticks: laptop off, asleep or on
               battery). Only "forecasting" alerts are a fair test of the rules.
  false warning  a known sensor site that did NOT alert that SGT day, warned at least once by
               the rule, where the radar never showed >= 10 mm/hr in its box at the valid time
               of any of that day's forecasts (a warning where heavy rain fell but no drain
               alerted is not a forecast error). Rate = such site-days / quiet site-days, over
               days with at least one forecast.
Forced test forecasts (--force) are left out.

Before scoring, the label pipeline is brought up to date (unless --no-refresh):
collect is done daily by its own task; this runs geocode_flood_labels.py (new places) and
build_flood_eval_dataset.py (lessons: a backfill does not re-join labels by itself).

Usage:  python scripts/live_nowcast_report.py [--no-refresh]
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from live_nowcast_log import BOX_R, HEAVY, OUT, RADAR_DIR, RULES, RUNS  # noqa: E402

REPORTS = OUT / "reports"
WINDOW, IN_TIME = 120, 20
SGT = timedelta(hours=8)


def refresh():
    for s in ("geocode_flood_labels.py", "build_flood_eval_dataset.py"):
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / s)], cwd=ROOT,
                           capture_output=True, text=True, timeout=1800)
        print(f"{s}: exit {r.returncode}")


def load_masks(issue):
    p = OUT / "masks" / issue.strftime("%Y%m%d") / (issue.strftime("%H%M") + ".npz")
    if not p.exists():
        return None
    z = np.load(p)
    w = int(z["shape"][-1])
    m = np.unpackbits(z["members"], axis=-1)[..., :w].astype(bool)
    e = np.unpackbits(z["extrap"], axis=-1)[..., :w].astype(bool)
    return m, e


def box(a, i, j):
    return a[..., max(i - BOX_R, 0):i + BOX_R + 1, max(j - BOX_R, 0):j + BOX_R + 1].any(axis=(-2, -1))


_obs = {}


def observed_heavy(t):
    """>= 10 mm/hr mask of the radar image at t (UTC), or None if there is no image."""
    if t not in _obs:
        from preprocess_radar import process_png
        p = RADAR_DIR / t.strftime("%Y%m%d_%H%M.png")
        a = process_png(p) if p.exists() else None
        _obs[t] = None if a is None else np.nan_to_num(a, nan=0.0) >= HEAVY
    return _obs[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true", help="skip geocoding and the eval-table rebuild")
    args = ap.parse_args()
    if not RUNS.exists():
        sys.exit("no live log yet")
    recs = [json.loads(x) for x in RUNS.read_text(encoding="utf-8").splitlines() if x.strip()]
    start = min(datetime.fromisoformat(r["tick_utc"].rstrip("Z")) for r in recs)
    ticks = sorted(datetime.fromisoformat(r["tick_utc"].rstrip("Z")) for r in recs)
    fc = sorted({datetime.fromisoformat(r["issue_utc"]): r for r in recs
                 if r.get("action") == "forecast" and not r.get("forced")}.items())
    issues = [t for t, _ in fc]
    valid_min = {t: int((datetime.fromisoformat(r["valid_utc"]) - t).total_seconds() // 60) for t, r in fc}
    masks = {t: load_masks(t) for t in issues}
    issues = [t for t in issues if masks[t] is not None]
    if not args.no_refresh:
        refresh()
    from drain_alert_benchmark import load_alerts
    known = load_alerts(all_time=True, junctions=True)
    al = known[(known.message_type == "FLOOD_RISK") & (known.t >= pd.Timestamp(start))]
    sites = known[known.message_type == "FLOOD_RISK"].drop_duplicates("site")
    sites = dict(zip(sites.site, sites["name"]))
    rules = [*RULES, "E"]

    def flags(t, i, j):
        m, e = masks[t]
        n = int(box(m, i, j).sum())
        return {**{r: n >= need for r, need in RULES.items()}, "E": bool(box(e, i, j))}

    rows = []
    for _, a in al.iterrows():
        ta = a.t.to_pydatetime()
        i, j = a.site
        win = [t for t in issues if ta - timedelta(minutes=WINDOW) <= t <= ta]
        state = "forecasting" if win else ("dry" if any(ta - timedelta(minutes=WINDOW) <= k <= ta for k in ticks) else "off")
        lead = {}
        for r in rules:
            hit = [t for t in win if flags(t, i, j)[r]]
            lead[r] = int((ta - hit[0]).total_seconds() // 60) if hit else None
        rows.append({"day": a.day, "time_sgt": (ta + SGT).strftime("%H:%M"), "site": a["name"],
                     "logger": state, "lead": lead})

    # quiet sites, per SGT day with forecasts
    by_day = {}
    for t in issues:
        by_day.setdefault((t + SGT).strftime("%Y-%m-%d"), []).append(t)
    alerted = {(r["day"], r["site"]) for r in rows}
    quiet = {r: {"site_days": 0, "warned": 0, "false": 0} for r in rules}
    for day, ts in by_day.items():
        for (i, j), name in sites.items():
            if (day, name) in alerted:
                continue
            for r in rules:
                quiet[r]["site_days"] += 1
            fl = [(t, flags(t, i, j)) for t in ts]
            rained = False
            for t, _ in fl:
                o = observed_heavy(t + timedelta(minutes=valid_min[t]))
                if o is not None and bool(box(o, i, j)):
                    rained = True
                    break
            for r in rules:
                if any(f[r] for _, f in fl):
                    quiet[r]["warned"] += 1
                    quiet[r]["false"] += not rained

    fair = [r for r in rows if r["logger"] == "forecasting"]
    summary = {}
    for r in rules:
        n = len(fair)
        k20 = sum(1 for x in fair if x["lead"][r] is not None and x["lead"][r] >= IN_TIME)
        k30 = sum(1 for x in fair if x["lead"][r] is not None and x["lead"][r] >= 30)
        q = quiet[r]
        summary[r] = {"alerts": n, "warned_20": k20, "warned_30": k30,
                      "share_20": round(k20 / n, 3) if n else None,
                      "false_site_days": q["false"], "quiet_site_days": q["site_days"],
                      "false_rate": round(q["false"] / q["site_days"], 3) if q["site_days"] else None}
    now = datetime.now()
    out = {"made": now.isoformat(timespec="minutes"), "log_start_utc": start.isoformat(),
           "forecasts": len(issues), "forecast_days": len(by_day), "ticks": len(ticks),
           "alerts": rows, "summary": summary,
           "definitions": __doc__.split("Definitions")[1].split("Usage")[0].strip()}
    REPORTS.mkdir(parents=True, exist_ok=True)
    stem = REPORTS / f"report_{now:%Y%m%d}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    name = {"M2": "AI, 2 of 8 futures", "M3": "AI, 3 of 8 futures", "E": "sliding the map"}
    md = [f"# Live forecast log: report of {now:%d %b %Y}", "",
          f"Log started {(start + SGT):%d %b %Y %H:%M} SGT. {len(ticks)} checks, {len(issues)} forecasts on "
          f"{len(by_day)} days. Drain alerts since the start: {len(rows)}, of which {len(fair)} came while the "
          f"logger was forecasting (the fair test).", "",
          "| Method | Warned >= 20 min ahead | >= 30 min | False warnings at quiet sites |", "|---|---|---|---|"]
    for r in rules:
        s = summary[r]
        pct = "" if s["share_20"] is None else f" ({s['share_20']:.0%})"
        md.append(f"| {name[r]} | {s['warned_20']} of {s['alerts']}{pct} | {s['warned_30']} "
                  f"| {s['false_site_days']} of {s['quiet_site_days']} site-days |")
    md += ["", "Alerts (lead in minutes; blank = no warning in the 120 min before):", "",
           "| Day | Time SGT | Site | Logger | " + " | ".join(name[r] for r in rules) + " |",
           "|---|---|---|---|" + "---|" * len(rules)]
    for x in rows:
        md.append(f"| {x['day']} | {x['time_sgt']} | {x['site']} | {x['logger']} | "
                  + " | ".join("" if x["lead"][r] is None else str(x["lead"][r]) for r in rules) + " |")
    if len(fair) < 20:
        md += ["", f"Only {len(fair)} alerts so far: too few to say whether either method is better."]
    stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten: {stem.with_suffix('.md')}")


if __name__ == "__main__":
    main()
