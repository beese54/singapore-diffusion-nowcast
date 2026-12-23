#!/usr/bin/env python3
"""
fetch_osm_coastline.py -- Singapore coastline from OpenStreetMap, for map overlays.

Why: the dashboard drew Natural Earth's 10 m land outline, which predates the
Tuas port, Jurong Island and Changi East reclamations and has about 15 points
for the whole island. OSM's natural=coastline ways are kept current.

Fetches every natural=coastline way in the radar domain (plus a small margin)
from the Overpass API, merges the ways into lines, clips them to the domain and
writes them as GeoJSON LineStrings (lon, lat), simplified to about 11 m. The file is versioned so every
figure can be rebuilt with the same coastline; re-run this script to refresh it.

Output: data/static/sg_coastline_osm.geojson (radar domain, used by the dashboard)
        data/static/sg_coastline_osm_wide.geojson with --wide: the 103.5-104.1 E,
        1.0-1.6 N frame of the matplotlib figure scripts. Way direction is kept
        (OSM: land on the left), so scripts/sg_coast.py can rebuild land polygons.
Licence: (c) OpenStreetMap contributors, ODbL -- credit it wherever it is drawn.

Usage:  python scripts/fetch_osm_coastline.py [--wide]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from shapely.geometry import LineString, MultiLineString, box, mapping
from shapely.ops import linemerge

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "static" / "sg_coastline_osm.geojson"

SIMPLIFY_DEG = 0.0001   # ~11 m; a radar pixel is 290 m, so no figure can show the difference

# 70 km radar domain (radar.zarr lat/lon extent), with a margin so lines run off the edge
LAT0, LAT1, LON0, LON1 = 1.1463, 1.4559, 103.5663, 104.1287
MARGIN = 0.03
DIRECTED = False   # the dashboard file was made undirected; keep it reproducible
if "--wide" in sys.argv:   # frame of animate_radar.py / visualise_radar.py, plus margin
    LAT0, LAT1, LON0, LON1 = 1.0, 1.6, 103.5, 104.1
    MARGIN = 0.05
    DIRECTED = True
    OUT = OUT.with_name("sg_coastline_osm_wide.geojson")

OVERPASS_URLS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",  # public mirror first
                 "https://overpass-api.de/api/interpreter"]
OSM_UA = {"User-Agent": "sg-weather-research/1.0"}


def fetch() -> dict:
    q = (f'[out:json][timeout:90];way["natural"="coastline"]'
         f'({LAT0 - MARGIN},{LON0 - MARGIN},{LAT1 + MARGIN},{LON1 + MARGIN});out geom;')
    for attempt in range(4):
        try:
            r = requests.post(OVERPASS_URLS[attempt % 2], data={"data": q}, headers=OSM_UA, timeout=120)
            if r.ok:
                return r.json()
            print(f"Overpass answered {r.status_code}; retrying")
        except requests.RequestException as e:
            print(f"Overpass error: {e}; retrying")
        time.sleep(10 * (attempt + 1))
    raise SystemExit("Overpass did not answer after 4 attempts; the existing file is unchanged.")


def main() -> None:
    d = fetch()
    lines = [LineString([(p["lon"], p["lat"]) for p in e["geometry"]])
             for e in d["elements"] if len(e.get("geometry", [])) > 1]
    if not lines:
        raise SystemExit("No coastline ways returned; the existing file is unchanged.")
    clip = box(LON0 - MARGIN, LAT0 - MARGIN, LON1 + MARGIN, LAT1 + MARGIN)
    g = linemerge(MultiLineString(lines), directed=DIRECTED).intersection(clip)
    parts = [p for p in getattr(g, "geoms", [g]) if isinstance(p, LineString) and p.length > 0]

    def rounded(ls: LineString) -> dict:
        m = mapping(ls.simplify(SIMPLIFY_DEG))
        m["coordinates"] = [[round(x, 6), round(y, 6)] for x, y in m["coordinates"]]
        return m

    fc = {"type": "FeatureCollection",
          "properties": {"source": "OpenStreetMap natural=coastline via Overpass API",
                         "licence": "(c) OpenStreetMap contributors, ODbL 1.0",
                         "osm_base_timestamp": d.get("osm3s", {}).get("timestamp_osm_base"),
                         "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                         "ways": len(lines), "simplified_deg": SIMPLIFY_DEG, "directed": DIRECTED,
                         "bbox_lon_lat": [LON0 - MARGIN, LAT0 - MARGIN, LON1 + MARGIN, LAT1 + MARGIN]},
          "features": [{"type": "Feature", "properties": {}, "geometry": rounded(p)} for p in parts]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")
    print(f"{len(lines)} OSM ways -> {len(parts)} lines; OSM data as of "
          f"{fc['properties']['osm_base_timestamp']} -> {OUT.relative_to(ROOT)} "
          f"({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
