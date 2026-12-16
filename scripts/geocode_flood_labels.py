#!/usr/bin/env python3
"""
Geocode PUB flood-label location strings to lat/lon and map them to radar
grid cells, for spatial Stage 5 evaluation.

Only FLOOD_RISK / FLASH_FLOOD labels carry locations; RAIN_WARNINGs are
location-less and skipped. Each raw location string is resolved once and
cached to an editable JSON (data/processed/geocode_cache.json) so the
pipeline is reproducible and works offline after the first run. To fix a
bad match, edit the cache entry by hand and re-run consumers.

Resolution order per string:
  1. cache         (unless --refresh)
  2. curated gazetteer  (offline, hand-verified SG flood locations)
  3. junctions and two-road strings: OpenStreetMap road lines (Overpass), the point
     where the two roads meet (tasks/plan_junctions.md); skipped with --offline
  4. OneMap search API  (online; skipped with --offline)

Every entry also carries kind (road | junction | two_roads), roads (each road in full)
and label (a readable name, e.g. "Clementi Road x West Coast Road (junction)").
Positions already in the cache are never moved by this.

OneMap search needs a login since Dec 2026 (it answers 401 without one). Put
the free OneMap API account's sign-in in .env (never committed):
    ONEMAP_EMAIL=you@example.com
    ONEMAP_PASSWORD=...
A token (valid 3 days) is fetched once per run and kept in memory only. With no
login, or a refused one, strings are left unresolved with a note saying so, and
are retried on the next run.

Usage:
    python scripts/geocode_flood_labels.py            # resolve new strings
    python scripts/geocode_flood_labels.py --offline  # gazetteer + cache only
    python scripts/geocode_flood_labels.py --refresh  # re-resolve everything
    python scripts/geocode_flood_labels.py --status   # report, no network
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import os

import requests
import xarray as xr
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
LABELS_PATH = ROOT / "data" / "processed" / "flood_labels.parquet"
ZARR_PATH = ROOT / "data" / "processed" / "radar.zarr"
CACHE_PATH = ROOT / "data" / "processed" / "geocode_cache.json"

FLOOD_EVENT_TYPES = {"FLASH_FLOOD", "FLOOD_RISK"}

# Sanity bounds for Singapore (tighter than the radar domain).
SG_BBOX = {"lat_min": 1.15, "lat_max": 1.48, "lon_min": 103.60, "lon_max": 104.05}

ONEMAP_URL = "https://www.onemap.gov.sg/api/common/elastic/search"
ONEMAP_TOKEN_URL = "https://www.onemap.gov.sg/api/auth/post/getToken"
ONEMAP_DELAY = 0.4  # be polite to the public endpoint


class OneMapAuthError(RuntimeError):
    """OneMap refused the search: no login in .env, or the login was rejected."""


_TOKEN: dict = {}  # {"token": str, "expiry": unix seconds}; memory only


def onemap_token() -> str:
    """Return a valid OneMap token, fetching one at most once per run (3-day life)."""
    if _TOKEN and _TOKEN["expiry"] - time.time() > 600:
        return _TOKEN["token"]
    email = os.getenv("ONEMAP_EMAIL", "").strip()
    password = os.getenv("ONEMAP_PASSWORD", "").strip()
    if not (email and password):
        raise OneMapAuthError("ONEMAP_EMAIL / ONEMAP_PASSWORD not set in .env")
    try:
        r = requests.post(ONEMAP_TOKEN_URL, json={"email": email, "password": password},
                          timeout=15)
        body = r.json()
    except (requests.RequestException, ValueError) as e:
        raise OneMapAuthError(f"token request failed: {type(e).__name__}") from e
    token = body.get("access_token")
    if r.status_code != 200 or not token:
        # Never echo the request; the error text from OneMap holds no secret.
        raise OneMapAuthError(f"OneMap refused the login (HTTP {r.status_code}): "
                              f"{body.get('error', '')}".strip())
    _TOKEN.update(token=token, expiry=float(body.get("expiry_timestamp", time.time() + 3 * 86400)))
    return token

# Curated gazetteer (lifted from predict_flash_flood/geocode_events.py): known
# SG planning areas + recurring Telegram flood locations. Keys are simplified,
# lowercased road/area names. Offline, hand-verified.
GAZETTEER: dict[str, tuple[float, float]] = {
    "orchard road": (1.3048, 103.8318),
    "bukit timah": (1.3294, 103.8021),
    "bukit timah canal": (1.3400, 103.8050),
    "bukit timah road": (1.3440, 103.7789),
    "maxwell road": (1.2795, 103.8453),
    "ang mo kio": (1.3691, 103.8454),
    "yio chu kang road": (1.3838, 103.8448),
    "toa payoh": (1.3343, 103.8563),
    "hougang": (1.3712, 103.8930),
    "tampines": (1.3496, 103.9568),
    "jurong west": (1.3404, 103.7090),
    "jurong east": (1.3329, 103.7436),
    "woodlands": (1.4367, 103.7864),
    "sengkang": (1.3914, 103.8950),
    "punggol": (1.4043, 103.9021),
    "changi": (1.3644, 103.9915),
    "bedok": (1.3236, 103.9273),
    "yishun": (1.4285, 103.8380),
    "yishun avenue 7": (1.4285, 103.8379),
    "jurong town hall road": (1.3330, 103.7403),
    "pandan road": (1.3183, 103.7456),
    "sims avenue east": (1.3137, 103.9047),
    "upper east coast road": (1.3249, 103.9354),
    "boon lay avenue": (1.3452, 103.7070),
    "enterprise road": (1.3342, 103.7073),
    "upper jurong road": (1.3370, 103.7133),
    "tanjong pagar road": (1.2787, 103.8442),
    "teck whye lane": (1.3607, 103.7597),
    "clementi": (1.3162, 103.7649),
    "pasir ris": (1.3730, 103.9490),
    "choa chu kang": (1.3855, 103.7450),
    "bukit batok": (1.3590, 103.7637),
}

_ABBREV = {
    r"\brd\b": "road", r"\bave\b": "avenue", r"\bav\b": "avenue",
    r"\bst\b": "street", r"\bdr\b": "drive", r"\bjln\b": "jalan",
    r"\bbt\b": "bukit", r"\bupp\b": "upper", r"\blor\b": "lorong",
}


def simplify(loc: str) -> str:
    """Reduce a messy PUB location string to a geocodable road/area name."""
    s = loc
    # 1. Drop time tags "[09:49 hours]" and parentheticals "(near ...)".
    s = re.sub(r"\s*\[[^\]]*\]", "", s)
    s = re.sub(r"\s*\([^)]*\)", "", s)
    # 2. "A off B" -> anchor on B (the named main road, not the slip/service road).
    m = re.search(r"\boff\b\s+(.+)", s, re.IGNORECASE)
    if m:
        s = m.group(1)
    # 3. Strip range / directional qualifiers, keeping the leading road name.
    s = re.sub(r"\s+from\s+.+?\s+to\s+.+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(near|towards|before|between|via)\s+.+", "", s, flags=re.IGNORECASE)
    s = re.sub(r",\s*Singapore$", "", s, flags=re.IGNORECASE)
    # 4. Normalise.
    s = s.strip().lower()
    for pat, full in _ABBREV.items():
        s = re.sub(pat, full, s)
    return re.sub(r"\s+", " ", s).strip()


_JUNC = re.compile(r"\b(?:traffic\s+)?junc(?:tion)?\.?\s+of\s+(.+?)\s+and\s+(.+?)\s*(?:[().\[;]|\s-\s*\d|$)",
                   re.IGNORECASE)
_ROAD_ALIAS = {r"^kg\b": "kampong", r"^steven road$": "stevens road",
               r"^mtbatten\b": "mountbatten", r"^tg\b": "tanjong"}
OVERPASS_URLS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",  # a public mirror first
                 "https://overpass-api.de/api/interpreter"]       # (the main server was at capacity, 16 Dec)
OSM_UA = {"User-Agent": "sg-weather-research/1.0"}
CROSSING_SPLIT_M, NEAREST_MAX_M = 150.0, 100.0


def _road(name: str) -> str:
    r = simplify(name).strip(" .;")
    for pat, full in _ROAD_ALIAS.items():
        r = re.sub(pat, full, r)
    return r


def describe(loc: str) -> dict:
    """kind, roads and a readable label for a raw PUB location string."""
    raw = re.sub(r"\s*\[[^\]]*\]", "", loc)
    m = _JUNC.search(raw)
    if m:
        roads = [_road(m.group(1)), _road(m.group(2))]
        kind = "junction"
    else:
        simp = simplify(loc)
        parts = [x.strip(" .") for x in simp.split(";") if x.strip(" .")]
        roads, kind = ([_road(x) for x in parts], "two_roads") if len(parts) == 2 else ([simp.strip(" .;")], "road")
    title = [r.title().replace("'S", "'s") for r in roads]
    near = re.search(r"\((near [^)]*)\)", raw, re.IGNORECASE)
    if kind == "junction":
        label = f"{title[0]} \u00d7 {title[1]} (junction{', ' + near.group(1) if near else ''})"
    elif kind == "two_roads":
        label = " & ".join(title)
    else:                                            # PUB's own words, without the time tag
        label = re.sub(r"\s+", " ", raw).strip(" ;")
    return {"kind": kind, "roads": roads, "label": label}


def _m(lat0, lon0, lat, lon):
    return np.hypot((lat - lat0) * 111_200.0, (lon - lon0) * 111_200.0 * np.cos(np.radians(lat0)))


_OSM: dict = {}


def osm_road(name: str) -> list[dict]:
    """Ways in Singapore with a highway tag and this name (case ignored): node ids + coords."""
    if name in _OSM:
        return _OSM[name]
    rx = "".join(".?" if c == "'" else c for c in name if c.isalnum() or c in " '")
    b = SG_BBOX
    q = (f'[out:json][timeout:60];way({b["lat_min"]},{b["lon_min"]},{b["lat_max"]},{b["lon_max"]})'
         f'["highway"]["name"~"^{rx}$",i];out body geom;')
    for attempt in range(6):
        try:
            r = requests.post(OVERPASS_URLS[attempt % 2], data={"data": q}, headers=OSM_UA, timeout=75)
            j = r.json() if r.status_code == 200 else {}
            if r.status_code == 200 and "error" not in str(j.get("remark", "")).lower():
                ways = [{"nodes": e["nodes"], "geom": [(g["lat"], g["lon"]) for g in e["geometry"]]}
                        for e in j.get("elements", []) if e.get("type") == "way"]
                _OSM[name] = ways
                time.sleep(1.0)
                return ways
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass did not answer for {name!r}")


def osm_junction(roads: list[str]) -> dict:
    """Point where two named roads meet. Returns a hit, or a dict with 'flag' saying why not."""
    a, b = osm_road(roads[0]), osm_road(roads[1])
    if not a or not b:
        missing = [r for r, w in zip(roads, (a, b)) if not w]
        return {"flag": f"road not found in OpenStreetMap: {', '.join(missing)}"}
    pa = {n: g for w in a for n, g in zip(w["nodes"], w["geom"])}
    pb = {n: g for w in b for n, g in zip(w["nodes"], w["geom"])}
    shared = np.array([pa[n] for n in set(pa) & set(pb)])
    if len(shared):
        clusters = []                                        # greedy, 150 m
        for pt in shared:
            for c in clusters:
                if _m(c[0][0], c[0][1], pt[0], pt[1]) <= CROSSING_SPLIT_M:
                    c.append(pt)
                    break
            else:
                clusters.append([pt])
        merged = True                                        # greedy seeds can split one crossing:
        while merged and len(clusters) > 1:                  # merge clusters whose centres are < 150 m apart
            merged = False
            for x in range(len(clusters)):
                for y in range(x + 1, len(clusters)):
                    cx, cy = np.mean(clusters[x], axis=0), np.mean(clusters[y], axis=0)
                    if _m(cx[0], cx[1], cy[0], cy[1]) <= CROSSING_SPLIT_M:
                        clusters[x] += clusters.pop(y)
                        merged = True
                        break
                if merged:
                    break
        if len(clusters) > 1:
            cands = [[round(float(x), 6) for x in np.mean(c, axis=0)] for c in clusters]
            return {"flag": f"ambiguous: the roads meet at {len(clusters)} places", "candidates": cands}
        lat, lon = np.mean(shared, axis=0)
        return {"lat": float(lat), "lon": float(lon), "method": "osm-junction", "gap_m": 0.0,
                "crossings": 1}
    A, B = np.array(list(pa.values())), np.array(list(pb.values()))
    best = (np.inf, None, None)
    for k in range(0, len(A), 500):
        d = _m(A[k:k + 500, None, 0], A[k:k + 500, None, 1], B[None, :, 0], B[None, :, 1])
        i = np.unravel_index(np.argmin(d), d.shape)
        if d[i] < best[0]:
            best = (float(d[i]), A[k + i[0]], B[i[1]])
    if best[0] <= NEAREST_MAX_M:
        lat, lon = (best[1] + best[2]) / 2
        return {"lat": float(lat), "lon": float(lon), "method": "osm-nearest", "gap_m": round(best[0], 1),
                "crossings": 0}
    return {"flag": f"the roads do not meet (closest {best[0]:.0f} m apart)"}


def in_sg(lat: float, lon: float) -> bool:
    return (SG_BBOX["lat_min"] <= lat <= SG_BBOX["lat_max"] and
            SG_BBOX["lon_min"] <= lon <= SG_BBOX["lon_max"])


def onemap_geocode(query: str) -> dict | None:
    """Query OneMap; return best in-SG result closest to the query name."""
    # OneMap rate-limits bursts with HTTP 429. That used to be treated like "no
    # match", so a busy moment silently left real locations unresolved (found
    # 2026-09-26: 11 of 36 PUB flood-prone areas, all ordinary road names,
    # failed on 429s). Back off and retry instead.
    results = None
    for attempt in range(5):
        try:
            r = requests.get(
                ONEMAP_URL,
                params={"searchVal": query, "returnGeom": "Y",
                        "getAddrDetails": "Y", "pageNum": 1},
                headers={"Authorization": onemap_token()},
                timeout=15,
            )
        except requests.RequestException:
            return None
        if r.status_code in (401, 403):
            _TOKEN.clear()
            raise OneMapAuthError(f"OneMap search refused (HTTP {r.status_code})")
        if r.status_code == 429:
            time.sleep(2 ** attempt)          # 1, 2, 4, 8, 16 s
            continue
        if r.status_code != 200:
            return None
        try:
            results = r.json().get("results", [])
        except ValueError:
            return None
        break
    if results is None:                       # still rate-limited after retries
        return None

    q = query.lower()
    best, best_score = None, -1.0
    for res in results:
        try:
            lat, lon = float(res["LATITUDE"]), float(res["LONGITUDE"])
        except (KeyError, ValueError, TypeError):
            continue
        if not in_sg(lat, lon):
            continue
        name = (res.get("SEARCHVAL") or "").lower()
        road = (res.get("ROAD_NAME") or "").lower()
        # Prefer results whose name/road contains the query (or vice versa).
        score = 0.0
        if q == name or q == road:
            score = 3.0
        elif q in name or q in road:
            score = 2.0
        elif name in q or road in q:
            score = 1.0
        if score > best_score:
            best, best_score = (lat, lon, res.get("SEARCHVAL")), score
    if best is None:
        return None
    lat, lon, matched = best
    return {"lat": lat, "lon": lon, "matched_name": matched}


def build_grid_mapper():
    """Return fn (lat, lon) -> (lat_idx, lon_idx) for the radar grid."""
    ds = xr.open_zarr(ZARR_PATH, consolidated=True)
    lats = ds.lat.values.astype(float)
    lons = ds.lon.values.astype(float)
    ds.close()

    def to_idx(lat: float, lon: float) -> tuple[int, int]:
        return int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())

    return to_idx


def collect_location_strings() -> list[str]:
    df = pd.read_parquet(LABELS_PATH)
    flood = df[df["message_type"].isin(FLOOD_EVENT_TYPES)]
    strings: set[str] = set()
    for raw in flood["locations"]:
        for loc in json.loads(raw) if isinstance(raw, str) else (raw or []):
            if loc and loc.strip():
                strings.add(loc.strip())
    return sorted(strings)


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve(loc: str, offline: bool, to_idx, auth_error: str | None = None) -> dict:
    simp = simplify(loc)
    desc = describe(loc)
    # 1. gazetteer
    if simp in GAZETTEER:
        lat, lon = GAZETTEER[simp]
        method, matched = "gazetteer", simp
    elif desc["kind"] != "road" and not offline:
        try:
            hit = osm_junction(desc["roads"])
        except RuntimeError:
            hit = {"flag": "OpenStreetMap (Overpass) did not answer; retried next run"}
        if "flag" in hit:
            return {"lat": None, "lon": None, "method": "unresolved", "simplified": simp,
                    "matched_name": None, **desc, "note": f"junction: {hit['flag']}; check by hand",
                    **({"candidates": hit["candidates"]} if "candidates" in hit else {})}
        lat_idx, lon_idx = to_idx(hit["lat"], hit["lon"])
        return {"lat": round(hit["lat"], 6), "lon": round(hit["lon"], 6),
                "lat_idx": lat_idx, "lon_idx": lon_idx, "method": hit["method"],
                "simplified": simp, "matched_name": desc["label"], **desc,
                "gap_m": hit["gap_m"], "auto": True}
    elif auth_error:
        return {"lat": None, "lon": None, "method": "unresolved",
                "simplified": simp, "matched_name": None,
                "note": f"not tried: {auth_error}; retried next run"}
    elif offline:
        return {"lat": None, "lon": None, "method": "unresolved",
                "simplified": simp, "matched_name": None,
                "note": "offline: not in gazetteer; add manually or run online"}
    else:
        # 2. OneMap
        hit = onemap_geocode(simp)
        time.sleep(ONEMAP_DELAY)
        if hit is None:
            return {"lat": None, "lon": None, "method": "unresolved",
                    "simplified": simp, "matched_name": None,
                    "note": "OneMap returned no in-SG match; edit this entry by hand"}
        lat, lon, method, matched = hit["lat"], hit["lon"], "onemap", hit["matched_name"]

    lat_idx, lon_idx = to_idx(lat, lon)
    return {"lat": round(lat, 6), "lon": round(lon, 6),
            "lat_idx": lat_idx, "lon_idx": lon_idx,
            "method": method, "simplified": simp, "matched_name": matched, **desc}


def print_summary(cache: dict) -> None:
    total = len(cache)
    resolved = sum(1 for v in cache.values() if v.get("lat") is not None)
    by_method: dict[str, int] = {}
    for v in cache.values():
        by_method[v.get("method", "?")] = by_method.get(v.get("method", "?"), 0) + 1
    print(f"Cache entries : {total}  ({resolved} resolved, {total - resolved} unresolved)")
    for m, n in sorted(by_method.items()):
        print(f"  {m:<11} {n}")
    print(f"Cache file    : {CACHE_PATH.relative_to(ROOT)}")
    for loc, v in cache.items():
        if v.get("lat") is None:
            print(f"  [UNRESOLVED] {loc}  -> simplified '{v.get('simplified')}' "
                  f"({v.get('note','')})")
        else:
            print(f"  [{v['method']:>9}] {loc}  -> ({v['lat']}, {v['lon']}) "
                  f"cell({v['lat_idx']},{v['lon_idx']})  ~ {v.get('matched_name')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Geocode PUB flood-label locations")
    ap.add_argument("--offline", action="store_true", help="Gazetteer + cache only; no OneMap")
    ap.add_argument("--refresh", action="store_true", help="Re-resolve even cached strings")
    ap.add_argument("--status", action="store_true", help="Report cache; no network")
    ap.add_argument("--reindex", action="store_true",
                    help="Recompute lat_idx/lon_idx from cached lat/lon against the current "
                         "radar grid. Use after a grid change; preserves hand-edited "
                         "coordinates (unlike --refresh, which re-resolves them).")
    args = ap.parse_args()

    if args.reindex:
        if not ZARR_PATH.exists():
            print(f"ERROR: {ZARR_PATH.relative_to(ROOT)} not found.")
            sys.exit(1)
        to_idx = build_grid_mapper()
        cache = load_cache()
        moved = 0
        for loc, v in cache.items():
            if v.get("lat") is None:
                continue
            lat_idx, lon_idx = to_idx(v["lat"], v["lon"])
            if (lat_idx, lon_idx) != (v.get("lat_idx"), v.get("lon_idx")):
                v["lat_idx"], v["lon_idx"] = lat_idx, lon_idx
                moved += 1
        save_cache(cache)
        print(f"Re-indexed {moved} entries against the current radar grid "
              f"(coordinates and methods untouched).\n")
        print_summary(cache)
        return

    if args.status:
        cache = load_cache()
        if not cache:
            print("Cache empty. Run without --status to geocode.")
            return
        print_summary(cache)
        return

    for p in (LABELS_PATH, ZARR_PATH):
        if not p.exists():
            print(f"ERROR: {p.relative_to(ROOT)} not found.")
            sys.exit(1)

    to_idx = build_grid_mapper()
    cache = load_cache()
    strings = collect_location_strings()

    new, updated = 0, 0
    auth_error: str | None = None
    for loc in strings:
        if loc in cache and not args.refresh and cache[loc].get("lat") is not None:
            continue
        was_present = loc in cache
        try:
            cache[loc] = resolve(loc, args.offline, to_idx, auth_error)
        except OneMapAuthError as e:
            auth_error = str(e)
            print(f"WARNING: {auth_error}. OneMap lookups skipped for the rest of this run; "
                  f"see the module docstring for the .env lines.")
            cache[loc] = resolve(loc, args.offline, to_idx, auth_error)
        save_cache(cache)                            # a stop loses at most one lookup
        updated += was_present
        new += not was_present

    for loc, v in cache.items():                     # readable fields on every entry;
        for k, x in describe(loc).items():           # positions are not touched
            v.setdefault(k, x)
    save_cache(cache)
    print(f"Geocoded {len(strings)} flood-label location(s): "
          f"{new} new, {updated} re-resolved.\n")
    print_summary(cache)


if __name__ == "__main__":
    main()
