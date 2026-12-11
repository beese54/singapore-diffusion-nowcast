#!/usr/bin/env python3
"""
audit_collection.py -- What is in the archive we are collecting? Read-only. CPU only, ~1 min.
Written for the data-collection audit of 2026-12-11 (tasks/data_audit.md).

Definitions (fixed here, so a later run is comparable):
  slot        one 5-min time step. Coverage = PNGs on disk / slots between the first and last PNG
  gap         two consecutive PNGs more than 5 min apart
  wet pixel   rain_rate > 0 (the lowest of NEA's 33 levels is 0.5 mm/hr)
  heavy frame a frame with >= 50 px (~4 km2 at 0.29 km/px) at or above the threshold
  storm day   an SGT day with >= 3 frames that have >= 50 px at >= 30 mm/hr
  speckle     wet pixels in 8-connected groups of <= 3 px, in 1,500 frames drawn with seed 0
  hotspot     a pixel that is wet in more than 3x the median pixel's share of frames
  flood day   an SGT day with at least one FLASH_FLOOD report (several reports, one storm)

Inputs: data/raw/radar/, data/raw/radar_240km/, data/raw/gauges/, data/processed/radar.zarr,
        data/processed/flood_labels.parquet
Usage:  python scripts/audit_collection.py
Output: results/data_audit.json
"""

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.radar_dataset import ZARR_PATH  # noqa: E402

RAW = ROOT / "data" / "raw"
SGT = pd.Timedelta(hours=8)
AREA_PX = 50
SPECKLE_FRAMES, SPECKLE_SEED, SPECKLE_MAX_PX = 1500, 0, 3
BATCH = 2000


def png_times(folder: Path) -> list[datetime]:
    return sorted(datetime.strptime(p.name[:13], "%Y%m%d_%H%M") for p in folder.glob("*.png"))


def coverage(folder: Path) -> dict:
    ts = png_times(folder)
    slots = int((ts[-1] - ts[0]).total_seconds() // 300) + 1
    per_day = Counter(t.date() for t in ts)
    by_month = defaultdict(list)
    for day, n in per_day.items():
        by_month[day.strftime("%Y-%m")].append(n)
    gaps = [(a, b, (b - a).total_seconds() / 60) for a, b in zip(ts, ts[1:]) if b - a > timedelta(minutes=5)]
    return {
        "first_utc": ts[0].isoformat(), "last_utc": ts[-1].isoformat(),
        "slots": slots, "present": len(ts), "coverage": len(ts) / slots,
        "per_month": {m: {"frames": sum(v), "days": len(v), "days_ge_280": sum(n >= 280 for n in v),
                          "days_lt_240": sum(n < 240 for n in v), "min_per_day": min(v)}
                      for m, v in sorted(by_month.items())},
        "gaps": len(gaps), "gaps_ge_30min": sum(g[2] >= 30 for g in gaps),
        "gaps_ge_3h": [{"from_utc": a.isoformat(), "to_utc": b.isoformat(), "hours": round(m / 60, 1)}
                       for a, b, m in gaps if m >= 180],
    }


def radar_content(last_png: datetime) -> dict:
    ds = xr.open_zarr(ZARR_PATH)
    rr = ds["rain_rate"]
    t = pd.DatetimeIndex(ds.time.values)
    n = len(t)
    wet_count = np.zeros(rr.shape[1:], np.int64)
    rows = []
    for i in range(0, n, BATCH):
        a = rr.isel(time=slice(i, i + BATCH)).values
        flat = a.reshape(len(a), -1)
        wet_count += (a > 0).sum(0)
        rows.append(pd.DataFrame({
            "all_nan": np.isnan(flat).all(1), "wet_px": (flat > 0).sum(1),
            "a10": (flat >= 10).sum(1), "a30": (flat >= 30).sum(1), "a60": (flat >= 60).sum(1),
            "cap": (flat >= 99.9).sum(1)}))
    df = pd.concat(rows, ignore_index=True)
    sgt = t + SGT
    df["month"], df["day"], df["hour"] = sgt.strftime("%Y-%m"), sgt.date, sgt.hour
    heavy = df[df.a30 >= AREA_PX]
    per_day = heavy.groupby("day").size()
    storm_days = Counter(str(d)[:7] for d in per_day[per_day >= 3].index)
    per_month = {}
    for m, g in df.groupby("month"):
        per_month[m] = {"frames": len(g), "frames_ge10": int((g.a10 >= AREA_PX).sum()),
                        "frames_ge30": int((g.a30 >= AREA_PX).sum()), "frames_ge60": int((g.a60 >= AREA_PX).sum()),
                        "frames_with_px_at_cap": int((g.cap > 0).sum()), "storm_days": storm_days.get(m, 0)}

    freq = wet_count / n
    med = float(np.median(freq))
    hot = np.argwhere(freq > 3 * med)
    hot = sorted(hot.tolist(), key=lambda rc: -freq[rc[0], rc[1]])
    lat, lon = ds.lat.values, ds.lon.values

    rng = np.random.default_rng(SPECKLE_SEED)
    per_frame, values, total_wet = [], [], 0
    for i in np.sort(rng.choice(n, SPECKLE_FRAMES, replace=False)):
        a = rr.isel(time=int(i)).values
        wet = a > 0
        lab, k = ndi.label(wet, structure=np.ones((3, 3)))
        if k == 0:
            per_frame.append((0, 0.0, 0))
            continue
        sizes = ndi.sum(wet, lab, np.arange(1, k + 1))
        small = np.isin(lab, np.where(sizes <= SPECKLE_MAX_PX)[0] + 1)
        total_wet += int(wet.sum())
        values.append(a[small])
        per_frame.append((int(small.sum()), small.sum() / wet.sum(), int((a[small] >= 10).sum())))
    pf = np.array(per_frame, dtype=float)
    v = np.concatenate(values)
    return {
        "zarr": {"frames": n, "first_utc": str(t[0]), "last_utc": str(t[-1]),
                 "strictly_increasing": bool(t.is_monotonic_increasing and t.is_unique),
                 "all_nan_frames": int(df.all_nan.sum()), "frames_with_no_wet_pixel": int((df.wet_px == 0).sum()),
                 "minutes_behind_last_png": int((last_png - t[-1].to_pydatetime()).total_seconds() // 60)},
        "wet_px_per_frame": {"grid_px": int(rr.shape[1] * rr.shape[2]),
                             **{f"p{q}": float(np.percentile(df.wet_px, q)) for q in (1, 10, 50, 90, 99)}},
        "per_month_sgt": per_month,
        "heavy_frames_ge30_by_sgt_hour": {int(h): int(c) for h, c in heavy.hour.value_counts().sort_index().items()},
        "speckle": {"frames_sampled": SPECKLE_FRAMES, "seed": SPECKLE_SEED, "max_group_px": SPECKLE_MAX_PX,
                    "px_per_frame_p10_p50_p90": [float(np.percentile(pf[:, 0], q)) for q in (10, 50, 90)],
                    "share_of_all_wet_px": float(v.size / total_wet),
                    "median_share_of_a_frames_wet_px": float(np.median(pf[:, 1])),
                    "mm_hr_p50_p90_p99": [float(np.percentile(v, q)) for q in (50, 90, 99)],
                    "share_ge10_mm_hr": float((v >= 10).mean()),
                    "frames_with_speckle_px_ge10": float((pf[:, 2] > 0).mean())},
        "hotspots": {"median_pixel_wet_share": med, "pixels_above_3x_median": len(hot),
                     "top": [{"row": r, "col": c, "lat": round(float(lat[r]), 4), "lon": round(float(lon[c]), 4),
                              "wet_share": round(float(freq[r, c]), 4)} for r, c in hot[:10]]},
    }


def labels() -> dict:
    fl = pd.read_parquet(ROOT / "data" / "processed" / "flood_labels.parquet")
    sgt = fl.event_datetime.dt.tz_convert(None) + SGT
    tab = pd.crosstab(sgt.dt.strftime("%Y-%m"), fl.message_type)
    ff = fl[fl.message_type == "FLASH_FLOOD"]
    ff_sgt = sgt[ff.index]
    return {
        "messages": len(fl), "last_message_sgt": str(sgt.max()),
        "by_type": {k: int(v) for k, v in fl.message_type.value_counts().items()},
        "by_month_sgt": {m: {k: int(v) for k, v in row.items() if v} for m, row in tab.iterrows()},
        "flash_flood_reports": [{"sgt": str(t), "where": "; ".join(json.loads(loc) if isinstance(loc, str) else list(loc))}
                                for t, loc in zip(ff_sgt, ff.locations)],
        "flash_flood_days": sorted({str(t.date()) for t in ff_sgt}),
    }


def main():
    out = {"definitions": __doc__.split("Definitions")[1].split("Inputs:")[0].strip(),
           "run_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ")}
    out["radar_70km"] = coverage(RAW / "radar")
    out["radar_240km"] = coverage(RAW / "radar_240km")
    out["radar_content_70km"] = radar_content(datetime.fromisoformat(out["radar_70km"]["last_utc"]))
    days = sorted(p.stem for p in (RAW / "gauges").glob("2*.parquet"))
    out["gauges"] = {"days_on_disk": len(days), "first": days[0], "last": days[-1]} if days else {"days_on_disk": 0}
    out["flood_labels"] = labels()
    path = ROOT / "results" / "data_audit.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "definitions"}, indent=1, default=float))
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
