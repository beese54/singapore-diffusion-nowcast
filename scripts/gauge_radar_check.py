#!/usr/bin/env python3
"""
gauge_radar_check.py -- Does NEA's radar product under-read heavy rain? Rain gauges vs the
radar at each gauge's pixel (tasks/plan_test2_replication.md S0). CPU only.

Pairs (definitions fixed before looking):
  gauge   data.gov.sg 5-min total (mm) for the 5 min ENDING at its timestamp, x 12 = mm/hr;
          tipping-bucket steps of 0.2 mm, so rates come in steps of 2.4 mm/hr
  radar   rain_rate (mm/hr) of the radar frame at that timestamp, over the 3 x 3 px
          (~0.9 x 0.9 km) around the gauge: mean and max. NEA's product has 33 levels and
          stops at 100 mm/hr
  scope   gauges inside the 70 km grid; frames present in radar.zarr; 22 May - 4 Nov 2026
Reported:
  - by gauge-intensity bin: pairs, median radar (mean / max of 3 x 3), median radar / gauge
  - heavy rain: gauge >= 10 mm/hr (in practice >= 1.0 mm in 5 min = 12 mm/hr): share the
    radar also shows >= 10 mm/hr (3 x 3 max)
  - gauge readings >= 100 mm/hr (above the radar's cap)
  - 30-min totals (6 gauge intervals vs radar mean rate x 0.5 h) where the gauge has >= 5 mm
  - timing check: correlation of the 3 x 3 mean with the gauge rate at radar lags -10..+10 min
  - the 5 flash-flood reports: nearest gauge, its peak 5-min rate within +-60 min, and the radar there

Inputs: data/raw/gauges/*.parquet (scripts/download_gauges.py), data/processed/radar.zarr
Usage:  python scripts/gauge_radar_check.py
Output: results/gauge_radar_check.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.radar_dataset import ZARR_PATH  # noqa: E402

GAUGES = ROOT / "data" / "raw" / "gauges"
END = np.datetime64("2026-11-04T23:55")
BINS = [0.1, 2.4, 10.0, 30.0, 60.0, 100.0, 1e9]
LAGS = range(-2, 3)                                    # radar frame offset, 5-min steps


def load_gauges():
    files = sorted(p for p in GAUGES.glob("2026*.parquet"))
    if not files:
        sys.exit("no gauge files: run scripts/download_gauges.py first")
    g = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    g = g[g.time_utc <= pd.Timestamp(END)]
    st = pd.read_parquet(GAUGES / "stations.parquet")
    return g, st, (files[0].stem, files[-1].stem)


def main():
    g, st, span = load_gauges()
    ds = xr.open_zarr(ZARR_PATH, consolidated=True)
    lats, lons = ds.lat.values.astype(float), ds.lon.values.astype(float)
    H, W = len(lats), len(lons)
    inside = st[(st.lat <= lats.max()) & (st.lat >= lats.min()) & (st.lon >= lons.min()) & (st.lon <= lons.max())].copy()
    inside["i"] = [int(np.abs(lats - y).argmin()) for y in inside.lat]
    inside["j"] = [int(np.abs(lons - x).argmin()) for x in inside.lon]
    inside = inside[(inside.i >= 1) & (inside.i < H - 1) & (inside.j >= 1) & (inside.j < W - 1)]
    sid = inside.station.tolist()
    ii, jj = inside.i.values, inside.j.values

    # radar 3 x 3 mean/max at every gauge for every frame, one daily chunk at a time
    times = ds.time.values.astype("datetime64[m]")
    rr = ds.rain_rate
    rmean = np.full((len(times), len(sid)), np.nan, np.float32)
    rmax = np.full_like(rmean, np.nan)
    chunk = rr.encoding.get("chunks", (288,))[0]
    for a in range(0, len(times), chunk):
        blk = rr.isel(time=slice(a, a + chunk)).values           # (n, H, W)
        win = np.stack([blk[:, i - 1:i + 2, j - 1:j + 2] for i, j in zip(ii, jj)], 1)  # (n, S, 3, 3)
        rmean[a:a + len(blk)] = win.mean((-2, -1))
        rmax[a:a + len(blk)] = win.max((-2, -1))
    ds.close()

    # gauge rate matrix on the radar's time axis
    g = g[g.station.isin(sid)]
    gm = g.pivot_table(index="time_utc", columns="station", values="mm", aggfunc="first").reindex(columns=sid)
    gtimes = gm.index.values.astype("datetime64[m]")
    G = gm.values.astype(np.float32) * 12.0                         # mm/hr
    pos = np.searchsorted(times, gtimes)
    pos = np.minimum(pos, len(times) - 1)
    has = times[pos] == gtimes                                      # radar frame exists
    out = {"definitions": __doc__.split("Pairs (definitions fixed before looking):")[1].split("Inputs:")[0].strip(),
           "gauge_days": list(span), "stations_in_grid": len(sid), "stations_total": int(len(st))}

    def pairs(lag):
        p = pos[has] + lag
        ok = (p >= 0) & (p < len(times))
        gg, rm, rx = G[has][ok], rmean[p[ok]], rmax[p[ok]]
        good = ~np.isnan(gg) & ~np.isnan(rm)
        return gg[good], rm[good], rx[good]

    # timing check
    corr = {}
    for lag in LAGS:
        gg, rm, _ = pairs(lag)
        wet = (gg > 0) | (rm > 0)
        corr[f"{lag * 5:+d} min"] = float(np.corrcoef(gg[wet], rm[wet])[0, 1])
    out["timing_corr_radar_lag"] = corr

    gg, rm, rx = pairs(0)
    out["pairs"] = int(len(gg))
    out["wet_pairs_gauge_gt0"] = int((gg > 0).sum())
    tab = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (gg >= lo) & (gg < hi)
        if not m.any():
            continue
        tab.append({"gauge_mm_hr": f"{lo:g}-{hi:g}" if hi < 1e8 else f">={lo:g}", "pairs": int(m.sum()),
                    "median_gauge": float(np.median(gg[m])),
                    "median_radar_mean3x3": float(np.median(rm[m])), "median_radar_max3x3": float(np.median(rx[m])),
                    "median_ratio_radar_mean_to_gauge": float(np.median(rm[m] / gg[m])),
                    "share_radar_max_ge10": float((rx[m] >= 10).mean())})
    out["by_gauge_intensity"] = tab
    heavy = gg >= 10
    out["heavy_rain"] = {
        "gauge_ge10_pairs": int(heavy.sum()),
        "radar_max3x3_ge10_share": float((rx[heavy] >= 10).mean()),
        "radar_mean3x3_ge10_share": float((rm[heavy] >= 10).mean()),
        "radar_ge10_pairs": int((rx >= 10).sum()),
        "of_which_gauge_ge10_share": float((gg[rx >= 10] >= 10).mean()),
        "gauge_ge100_pairs": int((gg >= 100).sum()),
        "gauge_ge100_share_of_gauge_ge10": float((gg >= 100).sum() / max(heavy.sum(), 1)),
        "gauge_max_mm_hr": float(gg.max()),
    }

    # 30-min totals: non-overlapping blocks aligned on :00/:30, complete in both sources
    T = pd.DatetimeIndex(gtimes[has])
    blk_id = T.floor("30min")
    Gh = pd.DataFrame(G[has], index=blk_id)
    Rh = pd.DataFrame(rmean[pos[has]], index=blk_id)
    n = Gh.notna().groupby(level=0).sum()
    gs = (Gh / 12.0).groupby(level=0).sum(min_count=1)
    rs = (Rh / 12.0).groupby(level=0).sum(min_count=1)                # rate x 5 min, summed
    full = (n == 6).values & (Rh.notna().groupby(level=0).sum() == 6).values
    g30, r30 = gs.values[full], rs.values[full]
    m = g30 >= 5
    out["totals_30min"] = {"blocks_gauge_ge5mm": int(m.sum()),
                           "median_gauge_mm": float(np.median(g30[m])) if m.any() else None,
                           "median_radar_mm": float(np.median(r30[m])) if m.any() else None,
                           "median_ratio_radar_to_gauge": float(np.median(r30[m] / g30[m])) if m.any() else None,
                           "share_radar_below_half_of_gauge": float((r30[m] < 0.5 * g30[m]).mean()) if m.any() else None}

    # flash-flood reports
    ev = pd.read_parquet(ROOT / "data" / "processed" / "flood_eval_dataset.parquet")
    ev = ev[(ev.message_type == "FLASH_FLOOD") & ev.geocoded]
    ff = []
    for _, r in ev.iterrows():
        t = pd.Timestamp(r.event_datetime)
        t = t.tz_convert(None) if t.tzinfo else t
        d = np.hypot((inside.lat - r.location_lat) * 111.0, (inside.lon - r.location_lon) * 111.0)
        k = int(np.argmin(d.values))
        s = sid[k]
        sel = (gm.index >= t - pd.Timedelta("60min")) & (gm.index <= t + pd.Timedelta("60min"))
        col = gm.loc[sel, s] * 12.0
        if col.notna().any():
            tp = col.idxmax()
            p = int(np.searchsorted(times, np.datetime64(tp, "m")))
            rad = (float(rmean[p, k]), float(rmax[p, k])) if p < len(times) and times[p] == np.datetime64(tp, "m") else (None, None)
        else:
            tp, rad = None, (None, None)
        ff.append({"report_sgt": str(t + pd.Timedelta("8h"))[:16], "site": r.location_str, "gauge": s,
                   "gauge_km_away": round(float(d.values[k]), 2),
                   "gauge_peak_mm_hr": float(col.max()) if col.notna().any() else None,
                   "gauge_peak_sgt": str(tp + pd.Timedelta("8h"))[11:16] if tp is not None else None,
                   "radar_mean3x3_at_peak": rad[0], "radar_max3x3_at_peak": rad[1]})
    out["flash_floods"] = ff

    path = ROOT / "results" / "gauge_radar_check.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "definitions"}, indent=1, default=float))
    print("->", path)


if __name__ == "__main__":
    main()
