#!/usr/bin/env python3
"""
small_storm_signals.py -- W2 spike (tasks/plan_warning_next.md): on small-storm days, do
lightning or satellite show a storm near a drain sensor earlier than the radar shows heavy
rain there? No training, no GPU.

Alerts: drain alerts (FLOOD_RISK, first per site per storm day) on the storm days 30 Sep -
14 Dec 2026 with 1-2 drain alerts ("small", as RESULTS section 7c): 15 days, 22 alerts.
Read from results/test2/drain_alert_benchmark_seed7000.json (radar leads do not depend on
the seed).

Per alert, within the 120 min before the alert (all times UTC):
  radar lead      minutes from the first issue time whose radar frame has >= 10 mm/hr in the
                  7x7 px site box to the alert (benchmark radar_lead_min); 0 if never
  lightning lead  minutes from the first strike (any type) within 10 km of the site, plus
                  2 min publication delay, to the alert
  satellite lead  minutes from the first usable Himawari band-13 scan showing a sign within
                  10 km of the site to the alert. Usable = scan start + 20 min (as
                  src/data/satellite.usable_scan). Sign = the coldest pixel in the 10 km disc
                  is <= 235 K, OR it is >= 4 K colder than in the scan 10 min before.
                  No parallax shift is applied (the plan fixed none).
  a sign gives "10+ min more" when sign lead - radar lead >= 10.

Quiet sites: every known drain sensor site (FLOOD_RISK alert at any time up to 14 Dec) that
did not alert that day, over the day's window (first alert -120 min to last alert, as the
benchmark). "Fires" = a sign is available at any time in the window. Context only: the
same, excluding sites where the radar showed >= 10 mm/hr in the box in the window +35 min.

Verdict per source (fixed in the plan): YES if 10+ min more for >= half of the 22 alerts
AND it fires at <= 1 in 4 quiet site-days (all firings counted); otherwise NO.
95% CIs by bootstrap over storm days (2,000, seed 0), reported, not part of the verdict.

Satellite scans are fetched only for each day's window and cached in
data/processed/sat/B13_windows/<SGT day>.npz.

Usage:  python scripts/small_storm_signals.py
Output: results/test2/small_storm_signals.json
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
from drain_alert_benchmark import BOX_R, HEAVY, SGT, WINDOW, box_max, load_alerts  # noqa: E402
from src.data import satellite as S  # noqa: E402
from src.data.radar_dataset import ZARR_PATH  # noqa: E402

BENCH = ROOT / "results" / "test2" / "drain_alert_benchmark_seed7000.json"
OUT = ROOT / "results" / "test2" / "small_storm_signals.json"
LIGHTNING = ROOT / "data" / "raw" / "lightning"
SATWIN = S.SAT_DIR / "B13_windows"
START, END, END_UTC = "2026-09-30", "2026-12-14", "2026-12-14T15:55"
RADIUS_KM, LIGHTNING_DELAY, COLD_K, COOL_K, MORE = 10.0, 2, 235.0, 4.0, 10
M = np.timedelta64(1, "m")


def km(lat0, lon0, lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    dy = (lat - lat0) * 111.2
    dx = (lon - lon0) * 111.2 * np.cos(np.radians(lat0))
    return np.hypot(dx, dy)


def sat_window(day, t0, t1):
    """Band-13 scans (start times, BT) covering usable times t0..t1 for one SGT day; cached."""
    p = SATWIN / f"{day}.npz"
    first = t0 - S.PUBLISH_DELAY - 2 * S.SCAN                      # one earlier scan for cooling
    first -= np.timedelta64(int(first.astype("int64") % 10), "m")
    slots = np.arange(first, t1 - S.PUBLISH_DELAY + M, S.SCAN)
    if p.exists():
        z = np.load(p)
        if np.array_equal(z["slots"], slots):
            return z["times"].astype("datetime64[m]"), z["bt"].astype(np.float32)
    times, bts = [], []
    part = SATWIN / f"{day}.parts"                                # one file per scan: a stop loses
    part.mkdir(parents=True, exist_ok=True)                       # at most the scan in hand
    for t in slots:
        f = part / (str(t).replace(":", "") + ".npy")
        miss = f.with_suffix(".missing")
        if miss.exists():
            continue
        if not f.exists():
            raw = S.fetch(t, "B13")
            if raw is None:
                miss.touch()
                continue
            tmp = f.with_name(f.stem + ".tmp.npy")
            np.save(tmp, S.crop(raw, t, "B13").astype(np.float16))
            tmp.replace(f)
        times.append(t)
        bts.append(np.load(f))
    SATWIN.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, slots=slots, times=np.array(times, "datetime64[m]"),
                        bt=np.stack(bts) if bts else np.empty((0, S.N, S.N), np.float16))
    tmp.replace(p)
    for f in part.iterdir():
        f.unlink()
    part.rmdir()
    print(f"  satellite {day}: {len(times)}/{len(slots)} scans", flush=True)
    return np.array(times, "datetime64[m]"), np.stack(bts).astype(np.float32)


def sat_sign_times(times, bt, lat0, lon0):
    """Usable times (scan start + 20 min) of scans showing a sign in the 10 km disc."""
    LA, LO = np.meshgrid(S.LAT, S.LON, indexing="ij")
    disc = km(lat0, lon0, LA, LO) <= RADIUS_KM
    cold = np.nanmin(np.where(disc, bt, np.nan), axis=(1, 2))           # (T,)
    sign = cold <= COLD_K
    gap_ok = np.diff(times) == S.SCAN
    sign[1:] |= gap_ok & (cold[:-1] - cold[1:] >= COOL_K)
    return times[sign] + S.PUBLISH_DELAY


def lightning_times(day_strikes, lat0, lon0):
    near = km(lat0, lon0, day_strikes.lat.values, day_strikes.lon.values) <= RADIUS_KM
    return np.sort(day_strikes.time_utc.values[near].astype("datetime64[m]")) + LIGHTNING_DELAY * M


def first_in(ts, a, b):
    ts = ts[(ts >= a) & (ts <= b)]
    return ts[0] if len(ts) else None


def strikes_for(day):
    prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    parts = [pd.read_csv(LIGHTNING / f"{d}.csv", parse_dates=["time_utc"])
             for d in (prev, day) if (LIGHTNING / f"{d}.csv").exists()]
    if not (LIGHTNING / f"{day}.csv").exists():
        sys.exit(f"lightning for {day} missing: run scripts/download_lightning.py {day}")
    return pd.concat(parts, ignore_index=True)


def boot(days, fn):
    rng = np.random.default_rng(0)
    vals = [fn(rng.choice(days, len(days))) for _ in range(2000)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    A = pd.DataFrame(bench["alerts"])
    A = A[(A.type == "FLOOD_RISK") & (A.day >= START) & (A.day <= END)]
    A = A[A.groupby("day").day.transform("size") <= 2].copy()
    ev = load_alerts(END_UTC)
    ev = ev[ev.message_type == "FLOOD_RISK"]
    tmap = {(d, i, j): np.datetime64(t, "m") for d, (i, j), t in zip(ev.day, ev.site, ev.t)}
    A["t"] = [tmap[(d, i, j)] for d, i, j in zip(A.day, A.i, A.j)]
    known = load_alerts(END_UTC, all_time=True)
    known = known[known.message_type == "FLOOD_RISK"].drop_duplicates("site")
    sensor_sites = dict(zip(known.site, known["name"]))

    ds = xr.open_zarr(ZARR_PATH, consolidated=True)
    da = ds["rain_rate"]
    lats, lons = ds.lat.values.astype(float), ds.lon.values.astype(float)
    rtimes = da.time.values.astype("datetime64[m]")

    rows, quiet = [], []
    for day, g in A.groupby("day"):
        t0 = np.datetime64(g.t.min(), "m") - np.timedelta64(WINDOW, "m")
        t1 = np.datetime64(g.t.max(), "m")
        sat_t, sat_bt = sat_window(day, t0, t1)
        strikes = strikes_for(day)
        for _, r in g.iterrows():
            lat0, lon0 = lats[r.i], lons[r.j]
            ta = np.datetime64(r.t, "m")
            a = ta - np.timedelta64(WINDOW, "m")
            lt = first_in(lightning_times(strikes, lat0, lon0), a, ta)
            st = first_in(sat_sign_times(sat_t, sat_bt, lat0, lon0), a, ta)
            lead = lambda x: int((ta - x) / M) if x is not None else None
            radar = r.radar_lead_min if pd.notna(r.radar_lead_min) else 0
            rows.append({"day": day, "site": r.site, "alert_sgt": r.alert_sgt, "radar_lead_min": int(radar),
                         "lightning_lead_min": lead(lt), "satellite_lead_min": lead(st),
                         "lightning_more_10": lt is not None and lead(lt) - radar >= MORE,
                         "satellite_more_10": st is not None and lead(st) - radar >= MORE})
        # quiet sites over the day's window
        alerted = set(zip(g.i, g.j))
        k = (rtimes >= t0 + 35 * M) & (rtimes <= t1 + 35 * M)
        obs = np.nan_to_num(da.isel(time=np.flatnonzero(k)).values.astype(np.float32), nan=0.0)
        for (i, j), name in sensor_sites.items():
            if (i, j) in alerted:
                continue
            lat0, lon0 = lats[i], lons[j]
            quiet.append({"day": day, "site": name,
                          "lightning": first_in(lightning_times(strikes, lat0, lon0), t0, t1) is not None,
                          "satellite": first_in(sat_sign_times(sat_t, sat_bt, lat0, lon0), t0, t1) is not None,
                          "heavy_rain": bool((box_max(obs, i, j) >= HEAVY).any())})
    R, Q = pd.DataFrame(rows), pd.DataFrame(quiet)
    days = sorted(R.day.unique())
    res = {"definitions": __doc__.strip(), "box_radius_px": BOX_R, "storm_days": len(days),
           "alerts": int(len(R)), "quiet_site_days": int(len(Q)), "sources": {}, "per_alert": rows}
    print(R.to_string(index=False))
    for src in ("lightning", "satellite"):
        more = lambda ds: float(np.mean(np.concatenate([R[R.day == d][f"{src}_more_10"].to_numpy() for d in ds])))
        fires = lambda ds: float(np.mean(np.concatenate([Q[Q.day == d][src].to_numpy() for d in ds])))
        dry = Q[~Q.heavy_rain]
        s = {"share_10_more": more(days), "share_10_more_ci": boot(days, more),
             "quiet_fire_rate": fires(days), "quiet_fire_rate_ci": boot(days, fires),
             "quiet_fire_rate_no_heavy_rain": float(dry[src].mean()) if len(dry) else None,
             "sign_before_alert": int(R[f"{src}_lead_min"].notna().sum()),
             "median_lead_min": (float(R[f"{src}_lead_min"].median()) if R[f"{src}_lead_min"].notna().any()
                                 else None),
             "median_radar_lead_min": float(R.radar_lead_min.median())}
        s["verdict"] = "YES" if s["share_10_more"] >= 0.5 and s["quiet_fire_rate"] <= 0.25 else "NO"
        res["sources"][src] = s
        print(f"\n{src}: {json.dumps(s)}")
    OUT.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
