"""
scrape_radar.py — Incremental archiver for NEA Singapore radar imagery.

Behaviour
---------
- Downloads radar rain-area PNG images from NEA's public weather portal
- Stores each image as data/raw/radar/YYYYMMDD_HHMM.png (70 km product, the
  nowcaster's input) or data/raw/radar_240km/YYYYMMDD_HHMM.png (--product 240km)
- Already-downloaded images are skipped
- Respectful rate limiting (1 request/s by default)
- Safe to run repeatedly; each session extends the archive
- Every download attempt is appended to a fetch log,
  data/raw/fetch_log/radar_<product>_YYYYMM.jsonl (one JSON line each):
  slot, fetched_at (UTC), HTTP status, bytes, sha256, NEA's Last-Modified.
  Slots NEA never published show up as repeated non-200 lines. Use
  --manifest once to hash the files that predate the log (their fetch
  time is lost; only the file's modified time is recorded).

Usage
-----
    python scripts/scrape_radar.py                      # archive past 24h
    python scripts/scrape_radar.py --hours 720          # archive past 30 days (first run)
    python scripts/scrape_radar.py --status             # report archive coverage
    python scripts/scrape_radar.py --product 240km --hours 720   # 240 km product
    python scripts/scrape_radar.py --manifest           # hash existing files once

Products (both 5-min, file names in UTC):
    70km   the 35 x 63 km, 0.29 km-pixel product the nowcaster is trained on.
           NEA serves ~7 days back.
    240km  480 x 480 wide-range product, collected from 2026-09-27 for the
           heavy-rain stage: it sees storms 100+ km out, before they reach the
           70 km domain (the missing information behind the heavy-rain
           limitation). NEA serves ~30 days back (measured 2026-09-27:
           -30 d served, -32 d 404), so a backfill reaches one month.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

ROOT = Path(__file__).resolve().parent.parent
RADAR_DIR = ROOT / "data" / "raw" / "radar"
CHECKPOINT_DIR = ROOT / "checkpoints"
FETCH_LOG_DIR = ROOT / "data" / "raw" / "fetch_log"
PRODUCT = "70km"   # set in main(); names the fetch log

console = Console()

# Direct radar image URL — no API key required.
# Format: YYYYMMDDHHmm (12 digits, SGT) + 0000
# Images are served at 5-minute intervals from weather.gov.sg
PRODUCTS = {
    "70km": {
        "url": "https://www.weather.gov.sg/files/rainarea/50km/v2/dpsri_70km_{ts}0000dBR.dpsri.png",
        "referer": "https://www.weather.gov.sg/weather-rain-area-50km/",
        "dir": RADAR_DIR,
    },
    "240km": {
        "url": "https://www.weather.gov.sg/files/rainarea/240km/dpsri_240km_{ts}0000dBR.dpsri.png",
        "referer": "https://www.weather.gov.sg/weather-rain-area-240km/",
        "dir": ROOT / "data" / "raw" / "radar_240km",
    },
}
# Selected in main(); defaults keep every existing caller on the 70 km product.
RADAR_URL_TEMPLATE = PRODUCTS["70km"]["url"]
RADAR_REFERER = PRODUCTS["70km"]["referer"]

REQUEST_INTERVAL_S = 1.2   # ~50 req/min, well under typical server limits
RADAR_INTERVAL_MIN = 5     # NEA updates every 5 minutes


def round_to_5min(dt: datetime) -> datetime:
    minutes = (dt.minute // 5) * 5
    return dt.replace(minute=minutes, second=0, microsecond=0)


def image_path(dt: datetime) -> Path:
    return RADAR_DIR / dt.strftime("%Y%m%d_%H%M.png")


def log_fetch(record: dict) -> None:
    """Append one line to this month's fetch log. Never raises: a logging
    problem must not stop the collector."""
    try:
        FETCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
        month = record["fetched_at"][:7].replace("-", "")
        path = FETCH_LOG_DIR / f"radar_{PRODUCT}_{month}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    except Exception as e:  # pragma: no cover - disk full, permissions
        console.print(f"[yellow]fetch log not written: {e}[/yellow]")


def fetch_rain_area(dt: datetime, session: requests.Session, debug: bool = False) -> bytes | None:
    """Fetch the rain area PNG directly from weather.gov.sg (no API key required).

    Timestamps use Singapore time (UTC+8). Images update every 5 minutes.
    URL format: dpsri_70km_YYYYMMDDHHmm0000dBR.dpsri.png
    """
    # NEA serves images in SGT (UTC+8)
    sgt_dt = dt + timedelta(hours=8)
    ts = sgt_dt.strftime("%Y%m%d%H%M")
    url = RADAR_URL_TEMPLATE.format(ts=ts)

    rec = {"slot": dt.strftime("%Y%m%d_%H%M"), "product": PRODUCT,
           "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        resp = session.get(url, timeout=15)
        if debug:
            console.print(f"[dim]Radar URL: {url} -> {resp.status_code} {len(resp.content)}b[/dim]")
        rec.update(status=resp.status_code, bytes=len(resp.content),
                   last_modified=resp.headers.get("Last-Modified"))
        # Validate by PNG signature, not size: no-rain basemap frames can be
        # as small as ~275 bytes, while error pages are HTML of any length.
        if resp.status_code == 200 and resp.content[:8] == b"\x89PNG\r\n\x1a\n":
            rec.update(png=True, sha256=hashlib.sha256(resp.content).hexdigest())
            log_fetch(rec)
            return resp.content
        rec["png"] = False
    except requests.RequestException as e:
        rec.update(status=None, error=type(e).__name__)
    log_fetch(rec)
    return None


def archive_range(start_dt: datetime, end_dt: datetime) -> tuple[int, int, int]:
    """Download all 5-minute intervals in [start_dt, end_dt]. Returns (saved, skipped, errors)."""
    saved = skipped = errors = 0

    # Build list of timestamps
    current = round_to_5min(start_dt)
    timestamps = []
    while current <= end_dt:
        timestamps.append(current)
        current += timedelta(minutes=RADAR_INTERVAL_MIN)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": RADAR_REFERER,
    })

    first_request = True
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Archiving radar", total=len(timestamps))

        for dt in timestamps:
            dest = image_path(dt)
            if dest.exists():
                skipped += 1
                progress.advance(task)
                continue

            progress.update(task, description=f"[cyan]{dt.strftime('%Y-%m-%d %H:%M')}[/cyan]")

            try:
                img_bytes = fetch_rain_area(dt, session, debug=first_request)
                first_request = False
                if img_bytes:
                    dest.write_bytes(img_bytes)
                    saved += 1
                else:
                    errors += 1
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Re-run to continue.[/yellow]")
                break
            except Exception as e:
                errors += 1

            time.sleep(REQUEST_INTERVAL_S)
            progress.advance(task)

    return saved, skipped, errors


def write_manifest() -> Path:
    """Hash every file already in the archive (one-off, for files that
    predate the fetch log). Their fetch time is lost; mtime is kept."""
    FETCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = FETCH_LOG_DIR / f"radar_{PRODUCT}_manifest_{stamp}.jsonl"
    files = sorted(RADAR_DIR.glob("*.png"))
    with out.open("w", encoding="utf-8") as f:
        for p in files:
            b = p.read_bytes()
            mtime = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc)
            f.write(json.dumps({"slot": p.stem, "product": PRODUCT, "bytes": len(b),
                                "sha256": hashlib.sha256(b).hexdigest(),
                                "file_mtime": mtime.strftime("%Y-%m-%dT%H:%M:%SZ")},
                               separators=(",", ":")) + "\n")
    console.print(f"Manifest: {len(files)} files -> {out}")
    return out


def print_status() -> None:
    files = sorted(RADAR_DIR.glob("*.png"))
    if not files:
        console.print("[red]No radar images found in archive.[/red]")
        return

    dates = set()
    for f in files:
        try:
            dates.add(datetime.strptime(f.stem[:8], "%Y%m%d").date())
        except ValueError:
            pass

    console.print(f"[green]Archive: {len(files)} images across {len(dates)} days[/green]")
    if dates:
        console.print(f"  First: {min(dates)}")
        console.print(f"  Last:  {max(dates)}")

    # Check expected images per day (288 = 24h × 12 per hour)
    from collections import Counter
    counts = Counter()
    for f in files:
        try:
            counts[f.stem[:8]] += 1
        except Exception:
            pass

    sparse_days = [(d, c) for d, c in counts.items() if c < 240]
    if sparse_days:
        console.print(f"[yellow]{len(sparse_days)} days with <240 images (possible gaps):[/yellow]")
        for d, c in sorted(sparse_days)[:10]:
            console.print(f"  {d}: {c} images")


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive NEA Singapore radar imagery")
    parser.add_argument("--hours", type=int, default=24, help="Hours of history to archive (default: 24)")
    parser.add_argument("--status", action="store_true", help="Show archive status and exit")
    parser.add_argument("--manifest", action="store_true",
                        help="Hash every existing file into a manifest and exit")
    parser.add_argument("--product", choices=sorted(PRODUCTS), default="70km",
                        help="Radar product (default 70km, the nowcaster input)")
    args = parser.parse_args()

    global RADAR_DIR, RADAR_URL_TEMPLATE, RADAR_REFERER, PRODUCT
    prod = PRODUCTS[args.product]
    PRODUCT = args.product
    RADAR_DIR, RADAR_URL_TEMPLATE, RADAR_REFERER = prod["dir"], prod["url"], prod["referer"]
    RADAR_DIR.mkdir(parents=True, exist_ok=True)

    if args.status:
        print_status()
        return
    if args.manifest:
        write_manifest()
        return

    end_dt = round_to_5min(datetime.now(timezone.utc).replace(tzinfo=None))
    start_dt = end_dt - timedelta(hours=args.hours)

    console.print(f"Archiving {args.product} radar: [cyan]{start_dt}[/cyan] -> [cyan]{end_dt}[/cyan] -> {RADAR_DIR}")
    saved, skipped, errors = archive_range(start_dt, end_dt)
    console.print(f"[bold]Done:[/bold] {saved} saved, {skipped} skipped, {errors} errors")

    if saved + skipped > 0:
        console.print(f"[dim]Run scrape_radar.py again each session to extend the archive.[/dim]")


if __name__ == "__main__":
    main()
