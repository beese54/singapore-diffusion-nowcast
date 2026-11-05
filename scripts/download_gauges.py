#!/usr/bin/env python3
"""
download_gauges.py -- Rain-gauge 5-min totals from data.gov.sg (tasks/plan_test2_replication.md S0).

Source: https://api-open.data.gov.sg/v2/real-time/api/rainfall?date=YYYY-MM-DD
(~89 stations, 5-min totals in mm, history back to >= 2017; 25 readings per page).
No API key: the server answers HTTP 429 after a few rapid calls, so pages are spaced
and a 429 waits and retries.

One file per SGT day (the API's `date` is the Singapore calendar day):
    data/raw/gauges/<YYYYMMDD>.parquet   columns time_utc, station, mm
    data/raw/gauges/stations.parquet     station, name, lat, lon (union over days)
A finished day is skipped, so an interrupted run resumes by re-running the same
command (only the day in progress is redone, ~45 s).

Usage:  python scripts/download_gauges.py --start 2026-05-22 --end 2026-11-04
"""

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "gauges"
URL = "https://api-open.data.gov.sg/v2/real-time/api/rainfall"
UA = {"User-Agent": "sg-weather-research/1.0"}
PAGE_GAP_S = 2.5


def get(params: dict) -> dict:
    for attempt in range(10):
        req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(params), headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["data"]
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(11 * (attempt + 1))
    raise RuntimeError(f"gave up on {params}")


def fetch_day(day: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, stations, token = [], {}, None
    while True:
        q = {"date": day}
        if token:
            q["paginationToken"] = token
        d = get(q)
        for s in d["stations"]:
            stations[s["id"]] = (s["name"], s["location"]["latitude"], s["location"]["longitude"])
        for rd in d["readings"]:
            t = pd.Timestamp(rd["timestamp"]).tz_convert("UTC").tz_localize(None)
            rows += [(t, x["stationId"], float(x["value"])) for x in rd["data"]]
        token = d.get("paginationToken")
        if not token:
            break
        time.sleep(PAGE_GAP_S)
    obs = pd.DataFrame(rows, columns=["time_utc", "station", "mm"]).drop_duplicates(["time_utc", "station"])
    st = pd.DataFrame([(k, *v) for k, v in stations.items()], columns=["station", "name", "lat", "lon"])
    return obs.sort_values(["time_utc", "station"]), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first SGT day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last SGT day, inclusive")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st_path = OUT / "stations.parquet"
    all_st = pd.read_parquet(st_path) if st_path.exists() else pd.DataFrame(columns=["station", "name", "lat", "lon"])
    days = np.arange(np.datetime64(args.start, "D"), np.datetime64(args.end, "D") + 1)
    for day in days:
        path = OUT / f"{str(day).replace('-', '')}.parquet"
        if path.exists():
            continue
        t0 = time.time()
        obs, st = fetch_day(str(day))
        tmp = path.with_suffix(".tmp")
        obs.to_parquet(tmp, index=False)
        tmp.replace(path)  # atomic: a half-written day never looks finished
        all_st = pd.concat([all_st, st]).drop_duplicates("station", keep="last")
        all_st.to_parquet(st_path, index=False)
        n_t = obs.time_utc.nunique()
        print(f"{day}: {n_t} times, {obs.station.nunique()} stations, max {obs.mm.max():.1f} mm/5min "
              f"({time.time() - t0:.0f} s)", flush=True)
        time.sleep(PAGE_GAP_S)
    print("done", flush=True)


if __name__ == "__main__":
    main()
