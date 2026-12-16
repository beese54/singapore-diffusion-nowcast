#!/usr/bin/env python3
"""
download_lightning.py -- data.gov.sg lightning observations, one CSV per SGT day
(W2 spike, tasks/plan_warning_next.md).

Source: https://api-open.data.gov.sg/v2/real-time/api/weather?api=lightning&date=YYYY-MM-DD
(paginated; key DATA_GOV_API_KEY from .env, if set). Each strike: time, lat, lon, type
(C = cloud to cloud, G = cloud to ground). History is finite (about 12-30 months, see
tasks/data_audit.md), so it is archival but not forever.

Output: data/raw/lightning/<YYYY-MM-DD>.csv  columns time_utc, lat, lon, type (deduplicated).
Finished days are skipped.

Usage:  python scripts/download_lightning.py 2026-11-24 2026-11-29 ...
        python scripts/download_lightning.py --range 2026-05-21 2026-12-15
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
URL = "https://api-open.data.gov.sg/v2/real-time/api/weather"
OUT = ROOT / "data" / "raw" / "lightning"
HEADERS = {"User-Agent": "sg-weather-research/1.0"}
if os.getenv("DATA_GOV_API_KEY"):
    HEADERS["x-api-key"] = os.environ["DATA_GOV_API_KEY"]


def get(params: dict) -> dict:
    for k in range(6):
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 429:
                time.sleep(5 * (k + 1))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"gave up on {params}")


def day(date: str) -> pd.DataFrame:
    rows, token, pages = [], None, 0
    while True:
        q = {"api": "lightning", "date": date}
        if token:
            q["paginationToken"] = token
        d = get(q).get("data", {})
        for rec in d.get("records", []):
            for s in rec.get("item", {}).get("readings", []) or []:
                rows.append({"time_utc": pd.Timestamp(s["datetime"]).tz_convert("UTC").tz_localize(None),
                             "lat": float(s["location"]["latitude"]),
                             "lon": float(s["location"]["longitude"]), "type": s.get("type")})
        pages += 1
        token = d.get("paginationToken")
        if not token:
            break
        time.sleep(0.3)
    df = pd.DataFrame(rows, columns=["time_utc", "lat", "lon", "type"]).drop_duplicates()
    print(f"{date}: {pages} pages, {len(df)} strikes", flush=True)
    return df.sort_values("time_utc")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "--range":                     # --range START END (inclusive)
        args = [d.strftime("%Y-%m-%d") for d in pd.date_range(args[1], args[2])]
    today_sgt = (pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(hours=8)).strftime("%Y-%m-%d")
    for date in args:
        p = OUT / f"{date}.csv"
        if p.exists():
            continue
        if date >= today_sgt:                                        # an unfinished day would be cached short
            print(f"{date}: skipped, the day is not over in SGT", flush=True)
            continue
        df = day(date)
        tmp = p.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(p)


if __name__ == "__main__":
    main()
