#!/usr/bin/env python3
"""
score_test2.py -- Score the frozen models of record on Test 1 and Test 2 with the
pre-registered H1-H7 verdicts (tasks/plan_test2_replication.md). CPU only.

Reads the ensemble caches written by evaluate_probabilistic.py:
    Test 1  ens_<model>_n200_m8.npz          (14-25 Sep, the pinned test period)
    Test 2  ens_<model>_n400_m8_test2.npz    (26 Sep - 4 Nov, the second holdout)
and re-uses the existing metric code: CRPS and pooled FSS from evaluate.py, the 2 x 2 km
box warning counts from warning_calibration.py, DIS extrapolation from src/data/motion.py.
Every rule (thresholds, the calibrated 60-min rule) is read from results/, never chosen here.

Confidence intervals: 95%, bootstrap over SGT CALENDAR DAYS (2,000 resamples), for both
periods, because one storm spans many forecast times (LIMITATIONS 6). Every statistic is a
ratio of sums, so a resample is a day-weighted sum of per-day totals.

Usage:  python scripts/score_test2.py [--periods test test2]
Output: results/test2/replication.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import crps_pixelwise, fss_parts  # noqa: E402
from src.data.motion import _u8, motion_forecast  # noqa: E402
from src.data.radar_dataset import RadarDataset  # noqa: E402
from warning_calibration import CACHE, HEAVY, UNCAL, box_max, counts  # noqa: E402

LEADS = {  # lead: (cache stem, target offset)
    "30": ("ens_nowcaster_ckpt_step_300000_s300000", 6),
    "60": ("ens_lead60_warm_ckpt_step_100000_s100000", 12),
    "90": ("ens_lead90_warm_ckpt_step_100000_s100000", 18),
}
PERIODS = {"test": (200, ""), "test2": (400, "_test2")}   # forecasts, cache suffix
FSS_WIN, FSS_THR = 41, (2.0, 10.0)                         # 11.9 km
REL_BINS = [0.0, 0.01, 0.25, 0.5, 1.01]                    # as in notebook 03
REPS, SEED = 2000, 0
SGT = np.timedelta64(8, "h")


def columns(ens, obs, per, ex, cal_rule):
    """Per-forecast additive quantities (n, K) and their names."""
    names, cols = [], []

    def add(name, v):
        names.append(name)
        cols.append(np.asarray(v, np.float64))

    rel = (obs >= 0.5) | (per >= 0.5) | (ens.max(1) >= 0.5)
    cm = np.array([crps_pixelwise(e, o)[r].sum() for e, o, r in zip(ens, obs, rel)])
    add("crps_model", cm)
    add("crps_pers", [np.abs(p - o)[r].sum() for p, o, r in zip(per, obs, rel)])
    for thr in FSS_THR:
        pm = [fss_parts((e >= thr).mean(0), o >= thr, FSS_WIN) for e, o in zip(ens, obs)]
        pp = [fss_parts((p >= thr).astype(np.float32), o >= thr, FSS_WIN) for p, o in zip(per, obs)]
        add(f"fss{thr:g}_model_num", [a for a, _ in pm]); add(f"fss{thr:g}_model_den", [b for _, b in pm])
        add(f"fss{thr:g}_pers_num", [a for a, _ in pp]); add(f"fss{thr:g}_pers_den", [b for _, b in pp])
    O, P = box_max(obs) >= HEAVY, box_max(per) >= HEAVY
    bm = box_max(ens)
    E = box_max(ex) >= HEAVY
    Mc = (bm >= cal_rule[0]).sum(1) >= cal_rule[1]
    rules = {"uncal": (bm >= UNCAL[0]).sum(1) >= UNCAL[1], "cal": Mc, "extrap": E,
             "hybrid": E | Mc, "naive": P}
    for k, W in rules.items():
        c = counts(W, O, P)                                # hits, FA, misses, inc hits, inc boxes
        for j, part in enumerate(("h", "f", "m", "hi", "ni")):
            add(f"{k}_{part}", c[:, j])
    prob = (bm >= HEAVY).mean(1)
    for b in range(len(REL_BINS) - 1):
        inb = (prob >= REL_BINS[b]) & (prob < REL_BINS[b + 1])
        add(f"rel{b}_n", inb.sum((-2, -1)))
        add(f"rel{b}_wet", (inb & O).sum((-2, -1)))
    add("boxes", np.full(len(obs), O[0].size))
    add("heavy_boxes", O.sum((-2, -1)))
    return names, np.stack(cols, 1)


def stats(s):
    """All reported statistics from a dict of column totals."""
    out = {"crps_skill": 1 - s["crps_model"] / s["crps_pers"]}
    for thr in FSS_THR:
        t = f"{thr:g}"
        fm = 1 - s[f"fss{t}_model_num"] / s[f"fss{t}_model_den"]
        fp = 1 - s[f"fss{t}_pers_num"] / s[f"fss{t}_pers_den"]
        out[f"fss{t}_model"], out[f"fss{t}_pers"], out[f"fss{t}_diff"] = fm, fp, fm - fp
    for k in ("uncal", "cal", "extrap", "hybrid", "naive"):
        h, f, m, hi, ni = (s[f"{k}_{p}"] for p in ("h", "f", "m", "hi", "ni"))
        out[f"{k}_catch"] = h / max(h + m, 1)
        out[f"{k}_precision"] = h / max(h + f, 1)
        out[f"{k}_csi"] = h / max(h + f + m, 1)
        out[f"{k}_incoming_catch"] = hi / max(ni, 1)
        out[f"{k}_warnings"] = h + f
    for a, b in (("cal", "uncal"), ("cal", "extrap"), ("hybrid", "extrap"), ("uncal", "naive")):
        out[f"csi_{a}_minus_{b}"] = out[f"{a}_csi"] - out[f"{b}_csi"]
    for b in range(len(REL_BINS) - 1):
        out[f"rel{b}_freq"] = s[f"rel{b}_wet"] / max(s[f"rel{b}_n"], 1)
        out[f"rel{b}_n"] = s[f"rel{b}_n"]
    out["base_rate"] = s["heavy_boxes"] / s["boxes"]
    out["uncal_times_chance"] = out["uncal_precision"] / max(out["base_rate"], 1e-12)
    return out


def day_bootstrap(names, Q, days):
    """Point values and 95% CIs, resampling whole SGT days."""
    ud, inv = np.unique(days, return_inverse=True)
    S = np.zeros((len(ud), Q.shape[1]))
    np.add.at(S, inv, Q)
    point = stats(dict(zip(names, S.sum(0))))
    rng = np.random.default_rng(SEED)
    Wt = rng.multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=REPS)
    B = Wt @ S
    boot = [stats(dict(zip(names, b))) for b in B]
    res = {}
    for k, v in point.items():
        vals = np.array([d[k] for d in boot], float)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        res[k] = {"value": float(v), "ci": [float(lo), float(hi)]}
    return res, len(ud)


def motion_px(frames):
    """Median rainy-pixel DIS displacement t-4 -> t-1 (px per 15 min), or None if dry."""
    prev, now = frames[-4], frames[-1]
    w = (prev > 0) | (now > 0)
    if w.sum() < 200:
        return None
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(_u8(prev), _u8(now), None)
    return np.median(flow[w], axis=0)


def score_period(period, cal_rule):
    n, suffix = PERIODS[period]
    out, context = {}, {}
    for lead, (stem, off) in LEADS.items():
        cache = CACHE / f"{stem}_n{n}_m8{suffix}.npz"
        if not cache.exists():
            sys.exit(f"missing {cache.name}: run evaluate_probabilistic.py --split {period} --n-samples {n} first")
        ds = RadarDataset(period, target_offset=off)
        z = np.load(cache)
        a_times = z["anchor_times"].astype("datetime64[m]")
        anchors = np.searchsorted(ds.times.astype("datetime64[m]"), a_times)
        if not np.array_equal(ds.times[anchors].astype("datetime64[m]"), a_times) \
                or not set(anchors.tolist()) <= set(ds.indices):
            sys.exit(f"{cache.name}: anchors not in the pinned {period} split")
        ens = z["ens"].astype(np.float32)
        dec = lambda i: ds._decode(ds.codes[i])  # noqa: E731
        obs = np.stack([dec(t + off) for t in anchors]).astype(np.float32)
        per = np.stack([dec(t - 1) for t in anchors]).astype(np.float32)
        ex = np.stack([motion_forecast(dec(np.arange(t - 6, t)), (off + 1) * 5) for t in anchors])
        names, Q = columns(ens, obs, per, ex, cal_rule)
        days = (a_times + SGT).astype("datetime64[D]")
        res, nd = day_bootstrap(names, Q, days)
        out[lead] = {"cache": cache.name, "forecasts": int(len(anchors)), "days": nd,
                     "period_utc": [str(a_times[0]), str(a_times[-1])], "scores": res}
        print(f"  [{period} lead {lead}] CRPS skill {res['crps_skill']['value']:+.3f} "
              f"{np.round(res['crps_skill']['ci'], 3)} | FSS2 diff {res['fss2_diff']['value']:+.3f} "
              f"{np.round(res['fss2_diff']['ci'], 3)} | FSS10 diff {res['fss10_diff']['value']:+.3f} "
              f"{np.round(res['fss10_diff']['ci'], 3)} | CSI cal {res['cal_csi']['value']:.3f} "
              f"extrap {res['extrap_csi']['value']:.3f}", flush=True)
        if lead == "30":                                   # context, once per period
            O = box_max(obs) >= HEAVY
            hrs = ((a_times + SGT).astype("datetime64[h]").astype(int) % 24)
            mv = [motion_px(dec(np.arange(t - 6, t))) for t in anchors]
            mv = np.array([m for m in mv if m is not None])
            # px per 15 min -> km/h; image x = east, y = south
            kmh = mv * 0.29 * 4 if len(mv) else np.zeros((0, 2))
            toward = (np.degrees(np.arctan2(kmh[:, 0], -kmh[:, 1])) % 360) if len(mv) else []
            context = {
                "forecast_times": int(len(anchors)),
                "usable_issue_times_in_split": int(len(ds.indices)),
                "share_of_pixels_raining_0.5": float((obs >= 0.5).mean()),
                "share_of_boxes_heavy_10": float(O.mean()),
                "forecast_times_with_any_heavy_box": float(O.any((-2, -1)).mean()),
                "heavy_boxes_by_sgt_hour_block": {f"{h:02d}-{h + 3:02d}": int(O[(hrs >= h) & (hrs < h + 3)].sum())
                                                  for h in range(0, 24, 3)},
                "motion_raining_times": int(len(mv)),
                "motion_median_speed_kmh": float(np.median(np.hypot(*kmh.T))) if len(mv) else None,
                "motion_toward_deg_counts_by_octant": (
                    {d: int(c) for d, c in zip(("N", "NE", "E", "SE", "S", "SW", "W", "NW"),
                                               np.bincount(((np.asarray(toward) + 22.5) // 45 % 8).astype(int),
                                                           minlength=8))} if len(mv) else {}),
            }
        del ens, obs, per, ex
    return out, context


def verdicts(r):
    """The pre-registered H1-H7 rules (plan table), applied to one period's scores."""
    s = {lead: r[lead]["scores"] for lead in r}
    lo = lambda lead, k: s[lead][k]["ci"][0]  # noqa: E731
    hi = lambda lead, k: s[lead][k]["ci"][1]  # noqa: E731
    p6 = s["30"]["uncal_precision"]["ci"]
    v = {
        "H1": lo("30", "crps_skill") > 0,
        "H2": hi("30", "fss2_diff") >= 0,
        "H3": all(lo(lead, "fss10_diff") <= 0 for lead in s),
        "H4": lo("60", "csi_cal_minus_uncal") > 0,
        "H5": lo("60", "csi_cal_minus_extrap") <= 0,
        "H6": p6[0] <= 1 / 3 <= p6[1],
        "H7": lo("30", "rel2_freq") > 0.5,
    }
    return {k: "holds" if ok else "does not hold" for k, ok in v.items()}


RULES = {
    "H1": "30-min CRPS skill vs persistence: 95% CI lower bound > 0",
    "H2": "30-min FSS >=2 mm/hr @ 11.9 km, model - persistence: CI upper bound >= 0",
    "H3": "FSS >=10 mm/hr @ 11.9 km, model - persistence: no lead with CI lower bound > 0",
    "H4": "60-min CSI, calibrated rule - old rule (>=2 of 8 >=10 mm/hr): CI lower bound > 0",
    "H5": "60-min CSI, calibrated model - extrapolation: CI lower bound <= 0 (extrapolation stays)",
    "H6": "30-min old-rule heavy-rain warning precision: CI covers 1/3",
    "H7": "30-min box probability 0.25-0.5 of >=10 mm/hr: observed frequency CI lower bound > 0.5",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", default=list(PERIODS), choices=list(PERIODS))
    args = ap.parse_args()
    cal = json.loads((ROOT / "results/warning_calibration.json").read_text(encoding="utf-8"))
    cal_rule = (cal["by_lead"]["60"]["chosen"]["X"], cal["by_lead"]["60"]["chosen"]["k"])
    report = {"plan": "tasks/plan_test2_replication.md", "rules": RULES,
              "definitions": {"box": "2 x 2 km (7 x 7 px), 17 x 31 boxes", "heavy_mm_hr": HEAVY,
                              "old_rule": f">= {UNCAL[1]} of 8 futures >= {UNCAL[0]:g} mm/hr",
                              "calibrated_rule": f">= {cal_rule[1]} of 8 futures >= {cal_rule[0]:g} mm/hr "
                                                 "(chosen on validation, results/warning_calibration.json; "
                                                 "applied at every lead for context, verdict at 60)",
                              "extrapolation": "DIS optical flow of the last frame (t-4 -> t-1), lead + 5 min",
                              "ci": "95%, bootstrap over SGT calendar days, 2,000 resamples"},
              "periods": {}}
    for period in args.periods:
        print(f"{period}:")
        res, ctx = score_period(period, cal_rule)
        report["periods"][period] = {"by_lead": res, "context": ctx, "verdicts": verdicts(res)}
        print(f"  verdicts: {report['periods'][period]['verdicts']}", flush=True)
    out = ROOT / "results" / "test2" / "replication.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
