#!/usr/bin/env python3
"""
live_nowcast_log.py -- Phase 5: a private, live record of the 30-min nowcaster's warnings,
so they can be scored later against drain alerts it has never seen (tasks/todo.md, Phase 5).

Nothing is published. Every tick (every 5 minutes, by the scheduled task "SG-Weather Live
Nowcast"):
  1. fetch the last hour of 70 km radar images (scrape_radar.py; existing ones are skipped);
  2. read NEA's rain gauges from data.gov.sg (free, no key);
  3. go on only when it is raining: any gauge wet in its last 5-minute reading, OR heavy rain
     (>= 10 mm/hr) on >= 5 pixels of the newest radar image (rain often arrives from the sea,
     before any gauge is wet: a gauge-only trigger would miss the early forecasts that give
     the warning time);
  4. forecast once per new radar image: 8 futures, valid 35 min after the image (exactly as
     drain_alert_benchmark.py), plus sliding the map (optical-flow extrapolation) to the
     same time.
The radar is read from the PNGs on disk (process_png), never from radar.zarr, so the live
run never writes to the archive the daily job updates.

Stored per forecast (data/processed/live_nowcast/, gitignored):
  masks/YYYYMMDD/HHMM.npz  heavy-rain masks (>= 10 mm/hr), bit-packed: one per future
                           (8 x 120 x 217) and one for sliding the map. Enough to score any
                           site with the benchmark's 7 x 7 px box, including sites that first
                           alert later.
  runs.jsonl               one line per tick: what was decided and why, and for a forecast
                           the sites warned under each rule fixed here, before any scoring:
                             M2  >= 2 of 8 futures heavy in the site box
                             M3  >= 3 of 8 futures heavy (the AI in the dashboard's fair race)
                             E   sliding the map heavy in the site box
                           (sites = every place that has ever raised a geocoded FLOOD_RISK
                           alert, junction points included, as in the fair race).
Scored weekly by scripts/live_nowcast_report.py.

Usage:  python scripts/live_nowcast_log.py              # one tick (what the task runs)
        python scripts/live_nowcast_log.py --force      # forecast even if dry (a test)
        python scripts/live_nowcast_log.py --no-fetch   # use only images already on disk
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RADAR_DIR = ROOT / "data" / "raw" / "radar"
OUT = ROOT / "data" / "processed" / "live_nowcast"
RUNS = OUT / "runs.jsonl"
LOCK = OUT / "tick.lock"
CKPT = ROOT / "checkpoints" / "nowcaster" / "ckpt_step_300000.pt"
GAUGES = "https://api-open.data.gov.sg/v2/real-time/api/rainfall"
UA = {"User-Agent": "sg-weather-research/1.0"}
HEAVY, MEMBERS, BOX_R = 10.0, 8, 3          # as drain_alert_benchmark.py
TRIGGER_PX = 5                              # heavy pixels in the newest image that start a run
RULES = {"M2": 2, "M3": 3}                  # members needed; E is sliding the map
STEP = timedelta(minutes=5)


def log(rec):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"tick_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **rec}
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:400])


def take_lock():
    """One tick at a time: a tick still forecasting when the next starts makes the next quit.
    A lock older than 20 minutes is from a tick that died, and is taken over."""
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
        return True
    except FileExistsError:
        if time.time() - LOCK.stat().st_mtime > 20 * 60:
            LOCK.unlink(missing_ok=True)
            return take_lock()
        return False


def gauges():
    """(wet gauges, gauges read, reading time) or None when the feed cannot be read."""
    try:
        r = requests.get(GAUGES, headers=UA, timeout=15)
        r.raise_for_status()
        d = r.json()["data"]
        rd = d["readings"][0]
        vals = [x["value"] for x in rd["data"] if isinstance(x.get("value"), (int, float))]
        return sum(v > 0 for v in vals), len(vals), rd["timestamp"]
    except Exception:                                        # noqa: BLE001 -- logged as None, never fatal
        return None


def frames_on_disk(end, n):
    """The n images ending at `end` (UTC, naive), oldest first, as mm/hr, or None if any is
    missing or unreadable (a gap: the model needs n contiguous 5-minute images)."""
    from preprocess_radar import process_png
    out = []
    for k in range(n - 1, -1, -1):
        p = RADAR_DIR / (end - k * STEP).strftime("%Y%m%d_%H%M.png")
        a = process_png(p) if p.exists() else None
        if a is None and p.exists():                          # may be mid-write: one retry
            time.sleep(2)
            a = process_png(p)
        if a is None:
            return None
        out.append(a.astype(np.float32))
    return np.stack(out)


def newest_image():
    names = sorted(RADAR_DIR.glob("2*.png"))
    return datetime.strptime(names[-1].stem, "%Y%m%d_%H%M") if names else None


def last_forecast_issue():
    if not RUNS.exists():
        return None
    with open(RUNS, encoding="utf-8") as f:
        tail = f.readlines()[-300:]
    for line in reversed(tail):
        r = json.loads(line)
        if r.get("action") == "forecast":
            return r["issue_utc"]
    return None


def box_any(mask, i, j):
    return mask[..., max(i - BOX_R, 0):i + BOX_R + 1, max(j - BOX_R, 0):j + BOX_R + 1].any(axis=(-2, -1))


def sensor_sites():
    """Every place that ever raised a geocoded FLOOD_RISK alert (junctions included)."""
    from drain_alert_benchmark import load_alerts
    k = load_alerts(all_time=True, junctions=True)
    k = k[k.message_type == "FLOOD_RISK"].drop_duplicates("site")
    return [(int(i), int(j), n) for (i, j), n in zip(k.site, k["name"])]


def forecast(issue, frames):
    import torch
    from evaluate import load_model
    from src.data.motion import motion_forecast
    from src.data.radar_dataset import build_context, denormalise_rain, load_stats
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CKPT, dev)
    if model.target_offset != 6:
        sys.exit("expected the 30-min model")
    cf = model.data_cfg["context_frames"]
    frames = frames[-cf:]
    log_max = max(load_stats()["log_max"], 1e-6)
    ctx = build_context(frames, np.datetime64(issue, "m"), log_max, model.data_cfg["time_channels"],
                        model.data_cfg.get("motion_minutes", 0))
    seed = int(issue.strftime("%Y%m%d%H%M")) % 2**31        # the same image gives the same futures
    torch.manual_seed(seed)
    with torch.no_grad():
        e = model.ensemble_sample(torch.from_numpy(ctx).unsqueeze(0).to(dev), n_members=MEMBERS, eta=1.0)
    ens = denormalise_rain(e.cpu().float()[0, :, 0], log_max).numpy()          # (8, H, W)
    valid_min = (model.target_offset + 1) * 5                                    # 35
    ex = motion_forecast(frames, valid_min)
    return ens >= HEAVY, ex >= HEAVY, valid_min, seed, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="forecast even when dry (a test)")
    ap.add_argument("--no-fetch", action="store_true", help="do not download radar images")
    args = ap.parse_args()
    if not take_lock():
        print("another tick is still running; this one stops")
        return
    try:
        tick(args)
    except Exception as e:                                   # noqa: BLE001 -- the task has no console:
        log({"action": "error", "why": f"{type(e).__name__}: {e}"[:300]})   # keep the reason
        raise
    finally:
        LOCK.unlink(missing_ok=True)


def tick(args):
    if not args.no_fetch:
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "scrape_radar.py"), "--hours", "1"],
                       cwd=ROOT, capture_output=True, timeout=240)
    g = gauges()
    issue = newest_image()
    if issue is None:
        return log({"action": "skip", "why": "no radar images on disk"})
    age = (datetime.now(timezone.utc).replace(tzinfo=None) - issue).total_seconds() / 60
    if age > 30:
        return log({"action": "skip", "why": f"newest radar image is {age:.0f} min old", "issue_utc": issue.isoformat()})
    from preprocess_radar import process_png
    newest = process_png(RADAR_DIR / issue.strftime("%Y%m%d_%H%M.png"))
    heavy_px = int((newest >= HEAVY).sum()) if newest is not None else 0
    wet = g[0] if g else None
    raining = (wet or 0) > 0 or heavy_px >= TRIGGER_PX
    base = {"issue_utc": issue.isoformat(), "gauges_wet": wet, "gauges_read": g[1] if g else None,
            "gauge_time": g[2] if g else None, "radar_heavy_px": heavy_px}
    if not raining and not args.force:
        return log({"action": "dry", **base})
    if last_forecast_issue() == issue.isoformat() and not args.force:
        return log({"action": "same-image", **base})
    frames = frames_on_disk(issue, 6)
    if frames is None:
        return log({"action": "skip", "why": "a gap in the last 30 min of radar images", **base})
    t0 = time.time()
    members, extrap, valid_min, seed, dev = forecast(issue, frames)
    secs = round(time.time() - t0, 1)
    day = OUT / "masks" / issue.strftime("%Y%m%d")
    day.mkdir(parents=True, exist_ok=True)
    tmp = day / (issue.strftime("%H%M") + ".tmp.npz")
    np.savez_compressed(tmp, members=np.packbits(members, axis=-1), extrap=np.packbits(extrap, axis=-1),
                        shape=np.array(members.shape), issue=np.datetime64(issue, "m"), valid_min=valid_min)
    tmp.replace(day / (issue.strftime("%H%M") + ".npz"))
    warned = {r: [] for r in (*RULES, "E")}
    for i, j, name in sensor_sites():
        n = int(box_any(members, i, j).sum())
        for r, need in RULES.items():
            if n >= need:
                warned[r].append(name)
        if bool(box_any(extrap, i, j)):
            warned["E"].append(name)
    log({"action": "forecast", **base, "valid_utc": (issue + timedelta(minutes=valid_min)).isoformat(),
         "seed": seed, "device": dev, "seconds": secs, "heavy_px_by_future": [int(m.sum()) for m in members],
         "extrap_heavy_px": int(extrap.sum()), "warned": warned, "forced": bool(args.force)})


if __name__ == "__main__":
    main()
