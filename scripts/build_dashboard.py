#!/usr/bin/env python3
"""
build_dashboard.py -- Export the static dashboard's data (dashboard/data/).

The dashboard (dashboard/index.html) is a static site: no server, no GPU.
Everything it shows is exported here from the caches and results this repo
already has, so every number and image on it traces back to a file.

Rain fields are packed as GREYSCALE PNG sprite sheets (one grid cell per frame,
native 217 x 120 px) and coloured in the browser with a lookup table. One byte
per pixel:
    rain       byte = round(255 * log1p(mm/hr) / log1p(100))   (0 = dry)
    probability byte = round(255 * p)
The radar is ~97% dry, so these compress to a few KB per frame.

Inputs:  data/processed/radar.zarr, data/processed/eval_cache/case_<name>_lead*.npz, results/warning_skill.json,
         results/warning_calibration.json, results/hybrid_warning.json,
         data/processed/flood_eval_dataset.parquet, data/processed/flood_prone_areas.geojson,
         results/*.json, checkpoints/nowcaster/ckpt_step_300000.pt (denoising demo, GPU optional)
Output:  dashboard/data/*.png, dashboard/data/data.json, dashboard/data/radar240/*.png,
         dashboard/data/story.json + story_*.png (the guided story; checked by scripts/check_dashboard_numbers.py)

Usage:   python scripts/build_dashboard.py
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_model  # noqa: E402
from src.data.radar_dataset import build_context, denormalise_rain, load_stats  # noqa: E402

OUT = ROOT / "dashboard" / "data"
SGT = np.timedelta64(8, "h")
LOGMAX = math.log1p(100.0)
BOX_R = 3                       # 7 x 7 px (~2 x 2 km) box around a flood site

# Cases: observed window (UTC) wide enough to show persistence for the 90-min
# lead, forecast targets from case_study_forecasts.py, and the flood site.
CASES = {
    "22sep": dict(title="22 Sep 2026 — King's Road / Coronation Road",
                  obs=("2026-09-22T05:00", "2026-09-22T11:00"),
                  site=(52, 93), site_name="King's Road",
                  denoise_target="2026-09-22T08:50"),
    "27sep": dict(title="27 Sep 2026 — Neo Pee Teck Lane / Pasir Panjang Road",
                  obs=("2026-09-27T00:30", "2026-09-27T05:30"),
                  site=(63, 78), site_name="Neo Pee Teck Lane / Pasir Panjang Rd"),
    "30sep": dict(title="30 Sep 2026 — Riverside Road and Neo Tiew Road",
                  obs=("2026-09-30T03:20", "2026-09-30T07:45"),
                  site=(5, 82), site_name="Riverside Road",
                  note="A late warning. The storm grew within about 6 km of both flood sites and went from "
                       "dry to 100 mm/hr there in 15 minutes (14:35-14:50). The first storm warning was made at "
                       "14:25, 15 min before heavy rain reached Riverside Road and 48 min before the flood "
                       "report, while the naive forecast was still dry. The 2-of-8 flag made at 12:35 was a "
                       "false alarm. Forecasts made 13:55-14:15 could not be run because NEA never published "
                       "the 13:50 radar map. Riverside Road is 1.5 km from the northern edge of the radar map, "
                       "so rain coming from Johor is seen late. At 60 and 90 min: no warning."),
}


def rain_bytes(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(np.asarray(a, np.float32), nan=0.0).clip(0, 100)
    return np.round(255 * np.log1p(a) / LOGMAX).astype(np.uint8)


def prob_bytes(p: np.ndarray) -> np.ndarray:
    return np.round(255 * np.asarray(p, np.float32).clip(0, 1)).astype(np.uint8)


def save_sprite(frames: np.ndarray, name: str, cols: int = 10) -> dict:
    """(N, H, W) uint8 -> greyscale PNG grid; returns its layout for the page."""
    n, h, w = frames.shape
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * h, cols * w), np.uint8)
    for k in range(n):
        r, c = divmod(k, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = frames[k]
    Image.fromarray(sheet, mode="L").save(OUT / name, optimize=True)
    return {"file": f"data/{name}", "n": n, "cols": cols, "w": w, "h": h}


def box_max(a: np.ndarray, site) -> np.ndarray:
    i, j = site
    return a[..., i - BOX_R:i + BOX_R + 1, j - BOX_R:j + BOX_R + 1].max(axis=(-2, -1))


def hhmm(t) -> str:
    return str((np.datetime64(t, "m") + SGT))[11:16]


COASTLINE = ROOT / "data" / "static" / "sg_coastline_osm.geojson"   # scripts/fetch_osm_coastline.py


def coastline(lat, lon) -> list[str]:
    """Coastline as open SVG path strings in pixel coordinates.

    From OpenStreetMap (data/static/sg_coastline_osm.geojson), not Natural Earth:
    Natural Earth's outline predates the Tuas, Jurong Island and Changi East
    reclamations. The lines are drawn as strokes only, so they need not close.
    Each line is simplified to 0.15 px (invisible at the panel's size)."""
    from shapely.geometry import LineString, box
    x0, x1, y0, y1 = lon.min(), lon.max(), lat.min(), lat.max()
    W, H = len(lon), len(lat)
    clip = box(x0, y0, x1, y1)
    paths = []
    for f in json.loads(COASTLINE.read_text(encoding="utf-8"))["features"]:
        g = LineString(f["geometry"]["coordinates"]).intersection(clip)
        for part in getattr(g, "geoms", [g]):
            if part.is_empty or part.geom_type != "LineString":
                continue
            px = LineString([((x - x0) / (x1 - x0) * (W - 1), (y1 - y) / (y1 - y0) * (H - 1))
                             for x, y in part.coords]).simplify(0.15)
            paths.append("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in px.coords))
    return paths


def to_px(lat_v, lon_v, lat, lon):
    x0, x1, y0, y1 = lon.min(), lon.max(), lat.min(), lat.max()
    return (round((lon_v - x0) / (x1 - x0) * (len(lon) - 1), 1),
            round((y1 - lat_v) / (y1 - y0) * (len(lat) - 1), 1))


def export_case(name: str, cfg: dict, da: xr.DataArray, ev: pd.DataFrame, lat, lon) -> dict:
    obs = da.sel(time=slice(*cfg["obs"])).load()
    otimes = obs.time.values
    out = {"title": cfg["title"], "note": cfg.get("note", ""), "site": {"name": cfg["site_name"],
                                           "i": cfg["site"][0], "j": cfg["site"][1], "r": BOX_R},
           "obs_times": [hhmm(t) for t in otimes],
           "obs": save_sprite(rain_bytes(obs.values), f"{name}_obs.png"),
           "obs_site": [round(float(v), 1) for v in box_max(obs.values, cfg["site"])],
           "leads": {}}
    for lead in (30, 60, 90):
        p = ROOT / "data" / "processed" / "eval_cache" / f"case_{name}_lead{lead}.npz"
        if not p.exists():
            print(f"  {name}: no lead-{lead} cache, skipped")
            continue
        z = np.load(p)
        ens = z["ens"].astype(np.float32)                      # (N, M, H, W)
        off = int(z["lead_steps"])
        tt = z["target_times"].astype("datetime64[ns]")
        m = box_max(ens, cfg["site"])                          # (N, M)
        out["leads"][str(lead)] = {
            "offset_steps": off,
            "minutes_after_last_frame": (off + 1) * 5,
            "targets": [hhmm(t) for t in tt],
            "issued": [hhmm(t - np.timedelta64((off + 1) * 5, "m")) for t in tt],
            # index into obs_times of each target and of its persistence frame
            "target_obs_index": [int(np.searchsorted(otimes, t)) for t in tt],
            "persistence_obs_index": [int(np.searchsorted(otimes, t - np.timedelta64((off + 1) * 5, "m")))
                                      for t in tt],
            "mean": save_sprite(rain_bytes(ens.mean(1)), f"{name}_lead{lead}_mean.png"),
            "p10": save_sprite(prob_bytes((ens >= 10).mean(1)), f"{name}_lead{lead}_p10.png"),
            "member": save_sprite(rain_bytes(ens[:, 0]), f"{name}_lead{lead}_member.png"),
            "site_median": [round(float(v), 1) for v in np.median(m, 1)],
            "site_min": [round(float(v), 1) for v in m.min(1)],
            "site_max": [round(float(v), 1) for v in m.max(1)],
            "site_p10": [round(float(v), 3) for v in (m >= 10).mean(1)],
            "site_p30": [round(float(v), 3) for v in (m >= 30).mean(1)],
        }
    day = cfg["obs"][0][:10]
    e = ev[ev.event_datetime.astype(str).str.startswith(day)
           & ev.message_type.isin(["FLASH_FLOOD", "FLOOD_RISK"]) & ev.geocoded]
    out["reports"] = []
    for _, r in e.sort_values("event_datetime").iterrows():
        x, y = to_px(r.location_lat, r.location_lon, lat, lon)
        ts = pd.Timestamp(r.event_datetime)
        ts = ts.tz_convert(None) if ts.tzinfo else ts          # stored as UTC
        out["reports"].append({"time": hhmm(np.datetime64(ts)),
                               "type": r.message_type,
                               "name": " ".join(str(r.location_str).split("[")[0].split()),
                               "x": x, "y": y})
    return out


def export_denoise(da: xr.DataArray, target: str) -> dict:
    """One member's 50 DDIM steps for a 22 Sep forecast: x_t and the running
    clean-sample estimate, the heart of 'noise -> rain map'."""
    ckpt = ROOT / "checkpoints" / "nowcaster" / "ckpt_step_300000.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ckpt, dev)
    off, cf = model.target_offset, model.data_cfg["context_frames"]
    t_target = np.datetime64(target, "ns")
    issue = t_target - np.timedelta64((off + 1) * 5, "m")
    frames = da.sel(time=slice(issue - np.timedelta64((cf - 1) * 5, "m"), issue)).values.astype(np.float32)
    assert frames.shape[0] == cf, frames.shape
    log_max = max(load_stats()["log_max"], 1e-6)
    ctx = torch.from_numpy(build_context(frames, issue, log_max, model.data_cfg["time_channels"],
                                         model.data_cfg.get("motion_minutes", 0)))
    xs, x0s = [], []

    def cb(i, x, x0):
        xs.append(denormalise_rain(x.clamp(-1, 1).cpu().float()[0, 0], log_max).numpy())
        x0s.append(denormalise_rain(x0.cpu().float()[0, 0], log_max).numpy())

    torch.manual_seed(2026)
    with torch.no_grad():
        model.ddim_sample(ctx.unsqueeze(0).to(dev), (1, 1, *frames.shape[1:]), eta=1.0, callback=cb)
    return {"target": hhmm(t_target), "issued": hhmm(issue),
            "steps": len(xs),
            "context": save_sprite(rain_bytes(frames), "denoise_context.png", cols=6),
            "x_t": save_sprite(rain_bytes(np.stack(xs)), "denoise_xt.png"),
            "x0": save_sprite(rain_bytes(np.stack(x0s)), "denoise_x0.png"),
            "observed": save_sprite(rain_bytes(da.sel(time=t_target).values[None]), "denoise_obs.png", cols=1)}


def export_results() -> dict:
    E = json.loads((ROOT / "results" / "evaluation_report.json").read_text())["by_lead"]
    res = {"headline": {}, "fss_by_scale": {}, "flood_events": {}, "period": None}
    for L, r in E.items():
        f = r["fss_pooled_ensemble_probability"]
        res["headline"][L] = {
            "crps_skill": r["crps_skill"], "crps_ci": r["crps_skill_95ci"],
            "fss2": [f["2.0 mm/hr"]["11.9 km"]["model"], f["2.0 mm/hr"]["11.9 km"]["persistence"]],
            "fss2_ci": f["2.0 mm/hr"]["11.9 km"]["diff_95ci"],
            "fss10": [f["10.0 mm/hr"]["11.9 km"]["model"], f["10.0 mm/hr"]["11.9 km"]["persistence"]],
            "fss10_ci": f["10.0 mm/hr"]["11.9 km"]["diff_95ci"]}
    for L in (30, 60, 90):
        d = json.loads((ROOT / "results" / f"probabilistic_eval_lead{L}.json").read_text())
        res["period"] = d["test_period"]
        res["fss_by_scale"][str(L)] = {thr: {"model": d["A_fss"][thr]["model: ensemble probability"],
                                             "persistence": d["A_fss"][thr]["persistence"]}
                                       for thr in ("0.5", "2.0", "10.0")}
        D = d["D_flood_events"]
        res["flood_events"][str(L)] = {g: {k: v for k, v in D[g][">=2.0 mm/hr within 1.4 km"].items()}
                                       | {"n": D[g]["n_events"]} for g in ("test", "after_test")}
        res["flood_events"][str(L)]["excluded_in_sample"] = D["excluded_in_sample"]
    # plain-language warning skill (scripts/warning_skill.py)
    res["warning"] = json.loads((ROOT / "results" / "warning_skill.json").read_text())["by_lead"]
    # recalibrated 60-min rule and the hybrid comparison (scripts/warning_calibration.py, hybrid_warning.py)
    cal = json.loads((ROOT / "results" / "warning_calibration.json").read_text())["by_lead"]["60"]
    hyb = json.loads((ROOT / "results" / "hybrid_warning.json").read_text())
    res["warning60"] = {"rule": cal["chosen"], "verdict": cal["verdict"],
                        "cal": cal["test"]["calibrated"], "uncal": cal["test"]["uncalibrated"],
                        "extrap": hyb["scores"]["extrap"], "hybrid": hyb["scores"]["H"],
                        "hybrid_verdict": hyb["verdict"]}
    res["fair_race"] = export_fair_race()
    res["test2"] = export_test2()
    return res


TEST2_SCORES = ["fss2_model", "fss2_pers", "fss2_diff", "fss10_model", "fss10_pers", "fss10_diff",
                "uncal_precision", "naive_precision", "extrap_precision", "base_rate", "uncal_times_chance"]


def export_test2() -> dict:
    """The replication on later weeks (Test 2, results/test2/replication.json): the larger,
    newer test the evidence section leads with. The first test is kept for comparison."""
    R = json.loads((ROOT / "results" / "test2" / "replication.json").read_text())["periods"]
    out = {"source": "results/test2/replication.json"}
    for per in ("test", "test2"):
        out[per] = {}
        for L, v in R[per]["by_lead"].items():
            out[per][L] = {"forecasts": v["forecasts"], "days": v["days"], "period_utc": v["period_utc"],
                           **{k: {"value": v["scores"][k]["value"], "ci": v["scores"][k]["ci"]} for k in TEST2_SCORES}}
    return out


def export_fair_race() -> dict:
    """The head-to-head the page leads with: the AI against extrapolation before PUB drain
    alerts, compared at the same false-alarm rate (lesson L039). Read from the W1 rule
    comparison (RESULTS 7d) and the per-alert benchmark, both seeds, junction alerts included."""
    T = ROOT / "results" / "test2"
    W = json.loads((T / "warning_rules_dev_junctions.json").read_text())
    seeds = sorted(W["seeds"])
    rules = {}
    for r in ("E", "M3", "M2", "M2&E"):
        rules[r] = {k: [W["seeds"][s]["rules"][r][src] for s in seeds]
                    for k, src in (("coverage_20", "coverage_20"), ("false_rate", "false_rate"),
                                   ("median_lead_min", "median_lead_min"))}
    # the race is only fair if the careful AI rule raises about as many false alarms as extrapolation
    for i, s in enumerate(seeds):
        gap = abs(rules["M3"]["false_rate"][i] - rules["E"]["false_rate"][i])
        if gap > 0.015:
            raise SystemExit(f"fair race not matched on seed {s}: false-rate gap {gap:.3f}")
    counts = W["seeds"][seeds[0]]["counts"]
    h2h = {"ai_first": [], "map_first": [], "level": [], "median_gap_min": []}
    for s in seeds:
        B = json.loads((T / f"drain_alert_benchmark_junctions_seed{s}.json").read_text())
        A = [a for a in B["alerts"] if a["type"] == "FLOOD_RISK" and a["day"] >= "2026-09-30"]
        if len(A) != counts["alerts"]:
            raise SystemExit(f"benchmark seed {s} has {len(A)} alerts, W1 has {counts['alerts']}")
        gap = [(a["model_lead_min"] or 0) - (a["extrap_lead_min"] or 0) for a in A]   # None = never warned
        h2h["ai_first"].append(sum(g >= 5 for g in gap))
        h2h["map_first"].append(sum(g <= -5 for g in gap))
        h2h["level"].append(sum(abs(g) < 5 for g in gap))
        h2h["median_gap_min"].append(float(np.median(gap)))
    return {"alerts": counts["alerts"], "storm_days": counts["storm_days"],
            "period": ["2026-09-30", "2026-12-14"], "seeds": [int(s) for s in seeds],
            "rules": rules, "head_to_head": h2h,
            "source": "results/test2/warning_rules_dev_junctions.json (RESULTS 7d, W1); "
                      "results/test2/drain_alert_benchmark_junctions_seed{7000,8000}.json"}


# ── "Follow one storm" (tasks/phase2_story_brief.md) ──────────────────────────
# story.json holds the beats of the guided story. Every number a caption states is a
# "fact" with its value, the text the caption writes and its source; the beat lists the
# facts it uses. scripts/check_dashboard_numbers.py recomputes every fact from the source
# files on its own and fails if a caption states a number that is not one of its facts.
T2 = ROOT / "results" / "test2"
BENCH = {s: T2 / f"drain_alert_benchmark_junctions_seed{s}.json" for s in (7000, 8000)}
STORY2 = dict(day="2026-11-04", site="Service Rd off Upper Paya Lebar Road (near Lim Teck Boo Road)",
              obs=("2026-11-04T11:00", "2026-11-04T11:50"),      # UTC: 19:00-19:50 SGT
              futures_issue="2026-11-04T11:10", seed=7000)         # UTC: 19:10 SGT, valid 19:45
HEAVY = 10.0                    # mm/hr, heavy rain (drain_alert_benchmark.py HEAVY)
RING_KM = 10                    # "no heavy rain within 10 km"


def _alert(seed: int, day: str, typ: str, site_has: str) -> dict:
    B = json.loads(BENCH[seed].read_text())
    hits = [a for a in B["alerts"] if a["day"] == day and a["type"] == typ and site_has in a["site"]]
    assert len(hits) == 1, (seed, day, typ, site_has, len(hits))
    return hits[0]


def _minus(hhmm_s: str, minutes: int) -> str:
    h, m = map(int, hhmm_s.split(":"))
    t = (h * 60 + m - minutes) % 1440
    return f"{t // 60:02d}:{t % 60:02d}"


def _gap(a: str, b: str) -> int:
    """minutes from SGT time a to SGT time b, same day"""
    (ha, ma), (hb, mb) = (map(int, a.split(":")), map(int, b.split(":")))
    return (hb * 60 + mb) - (ha * 60 + ma)


def box_share(ens: np.ndarray) -> np.ndarray:
    """(M, H, W) rain -> (H, W) share of members with >= HEAVY anywhere in each pixel's 7 x 7 box:
    the quantity the warning rule uses at a site, drawn for every spot on the map."""
    from numpy.lib.stride_tricks import sliding_window_view
    hv = np.pad(ens >= HEAVY, ((0, 0), (BOX_R, BOX_R), (BOX_R, BOX_R)))
    return sliding_window_view(hv, (2 * BOX_R + 1, 2 * BOX_R + 1), axis=(1, 2)).any(axis=(-2, -1)).mean(0)


def _num(v: float, dp: int = 0) -> str:
    return f"{v:.{dp}f}" if dp else str(int(round(v)))


def export_story(data: dict, da: xr.DataArray) -> dict:
    F = {}                                                    # fact id -> {value, text, source}

    def fact(fid, value, text, source):
        F[fid] = {"value": value, "text": text, "source": source}
        return text

    DJ = "dashboard/data/data.json"
    BJ = {s: f"results/test2/{BENCH[s].name}" for s in BENCH}
    # ---- global words and numbers ----
    fact("members", 8, "8", "data/processed/eval_cache/case_27sep_lead30.npz: ens.shape[1] (futures per forecast)")
    fact("heavy", HEAVY, "10", f"{BJ[7000]}: definitions ('>= 10 mm/hr')")
    fact("warn_rule", 2, "2", f"{BJ[7000]}: definitions ('>= 2 of 8 ensemble members')")
    fact("drain_full", 90, "90%", "docs/RESULTS.md section 3b ('fires when a drain reaches 90% of its depth')")
    fact("step", 5, "5", f"{DJ}: cases.27sep.obs_times (one radar map every 5 min)")
    fact("ahead", 30, "30", f"{BJ[7000]}: definitions ('warned >= 30 min ahead')")
    fact("box_km", round((2 * BOX_R + 1) * data["grid"]["km_per_px"]), "2",
         f"{BJ[7000]}: definitions ('7 x 7 px box (~2 x 2 km)'); 7 px x {DJ} grid.km_per_px")
    FR = data["results"]["fair_race"]
    fact("race_alerts", FR["alerts"], str(FR["alerts"]),
         f"{DJ}: results.fair_race.alerts (results/test2/warning_rules_dev_junctions.json counts.alerts)")
    words = {
        "no-change guess": "the latest radar map, kept as it is (persistence)",
        "sliding the map": "moving the latest radar map forward along its motion (extrapolation)",
        "futures": "the AI's 8 possible rain maps for the same moment (ensemble members)",
        "heavy rain": "10 mm an hour or more; a downpour",
        "drain alert": "PUB's alert when a drain's water-level sensor reads 90% full",
        "in time": "a warning at least 30 minutes before the drain alert (the bar used in this story)",
    }
    words_facts = ["members", "heavy", "drain_full", "ahead"]

    # ---- storm 1: 27 Sep, Neo Pee Teck Lane / Pasir Panjang Road ----
    C = data["cases"]["27sep"]
    L = C["leads"]["30"]
    ot, osite = C["obs_times"], C["obs_site"]
    si, sj, sr = C["site"]["i"], C["site"]["j"], C["site"]["r"]
    k = L["issued"].index("10:35")                            # the forecast made at 10:35
    issue, target = L["issued"][k], L["targets"][k]
    z = np.load(ROOT / "data" / "processed" / "eval_cache" / "case_27sep_lead30.npz")
    ens = z["ens"][k].astype(np.float32)                      # (8, H, W), valid 11:10
    assert hhmm(z["target_times"][k]) == target
    fut_site = box_max(ens, (si, sj))
    heavy_m = [int(m) for m in np.flatnonzero(fut_site >= HEAVY)]
    spr_fut1 = save_sprite(rain_bytes(ens), "story_27sep_futures.png", cols=4)
    arrows_fut = []
    for m in heavy_m:                                         # arrow at the heavy pixel nearest the site
        b = ens[m, si - sr:si + sr + 1, sj - sr:sj + sr + 1]
        hi = [(math.hypot(bi - sr, bj - sr), -float(b[bi, bj]), int(bi), int(bj)) for bi, bj in np.argwhere(b >= HEAVY)]
        _, _, bi, bj = min(hi)
        arrows_fut.append({"panel": "futures", "frame": m, "x": int(sj - sr + bj), "y": int(si - sr + bi),
                           "label": "heavy rain"})
    # the warning map: share of futures with heavy rain in each spot's 2 x 2 km box (what the rule counts)
    spr_warn = save_sprite(prob_bytes(box_share(ens)[None]), "story_27sep_warnbox.png", cols=1)
    ix = {t: n for n, t in enumerate(ot)}
    rep = C["reports"]
    first_alert = next(r for r in rep if r["type"] == "FLOOD_RISK")
    site_alert = next(r for r in rep if r["type"] == "FLOOD_RISK" and "Neo Pee Teck" in r["name"])
    flood = next(r for r in rep if r["type"] == "FLASH_FLOOD" and "Neo Pee Teck" in r["name"])
    a7 = _alert(7000, "2026-09-27", "FLOOD_RISK", "Neo Pee Teck")
    a8 = _alert(8000, "2026-09-27", "FLOOD_RISK", "Neo Pee Teck")
    assert a7["alert_sgt"] == a8["alert_sgt"] == site_alert["time"]
    assert a7["extrap_lead_min"] == a8["extrap_lead_min"]                 # extrapolation has no seed
    ex_t = _minus(a7["alert_sgt"], a7["extrap_lead_min"])
    ctx = [ot[ix[issue] - 5 + n] for n in range(6)]                       # the 6 maps the AI reads
    assert "Tanjong Pagar" in first_alert["name"] and _gap(issue, site_alert["time"]) == a8["model_lead_min"]
    S1 = "s1."
    fact(S1 + "date", "2026-09-27", "27 Sep", f"{DJ}: cases.27sep.title")
    fact(S1 + "t_dry", "10:00", "10:00", f"{DJ}: cases.27sep.obs_times")
    fact(S1 + "rain_dry", osite[ix["10:00"]], _num(osite[ix["10:00"]]), f"{DJ}: cases.27sep.obs_site at 10:00")
    fact(S1 + "ctx_n", data["denoise"]["context"]["n"], "6",
         f"{DJ}: denoise.context.n (the model reads its last 6 radar maps)")
    fact(S1 + "ctx_min", data["denoise"]["context"]["n"] * 5, "30",
         f"{DJ}: denoise.context.n x 5 min (the last 30 minutes of radar)")
    fact(S1 + "ctx_first", ctx[0], ctx[0], f"{DJ}: cases.27sep.obs_times (6 maps up to 10:35)")
    fact(S1 + "issue", issue, issue, f"{DJ}: cases.27sep.leads.30.issued[{k}]")
    fact(S1 + "lead", L["minutes_after_last_frame"], str(L["minutes_after_last_frame"]),
         f"{DJ}: cases.27sep.leads.30.minutes_after_last_frame")
    fact(S1 + "target", target, target, f"{DJ}: cases.27sep.leads.30.targets[{k}]")
    fact(S1 + "heavy_futures", len(heavy_m), str(len(heavy_m)),
         f"data/processed/eval_cache/case_27sep_lead30.npz: ens[{k}], futures with >= 10 mm/hr in the site box "
         f"(= {DJ}: cases.27sep.leads.30.site_p10[{k}] x 8)")
    fact(S1 + "naive_rain", osite[L["persistence_obs_index"][k]], _num(osite[L["persistence_obs_index"][k]]),
         f"{DJ}: cases.27sep.obs_site at 10:35 (the no-change guess for 11:10)")
    fact(S1 + "extrap_warn", ex_t, ex_t,
         f"{BJ[7000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].alert_sgt - extrap_lead_min")
    fact(S1 + "ai_warn_run2", a7["model_first_warning_sgt"], a7["model_first_warning_sgt"],
         f"{BJ[7000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].model_first_warning_sgt")
    fact(S1 + "rain_target", osite[ix[target]], _num(osite[ix[target]], 1), f"{DJ}: cases.27sep.obs_site at 11:10")
    fact(S1 + "t_peak", "11:30", "11:30", f"{DJ}: cases.27sep.obs_times (first 100 mm/hr)")
    fact(S1 + "rain_peak", osite[ix["11:30"]], _num(osite[ix["11:30"]]), f"{DJ}: cases.27sep.obs_site at 11:30")
    fact(S1 + "first_alert", first_alert["time"], first_alert["time"],
         f"{DJ}: cases.27sep.reports (first FLOOD_RISK that day: {first_alert['name']})")
    fact(S1 + "site_alert", site_alert["time"], site_alert["time"],
         f"{DJ}: cases.27sep.reports (FLOOD_RISK, {site_alert['name']}); = {BJ[7000]} alert_sgt")
    fact(S1 + "flood", flood["time"], flood["time"], f"{DJ}: cases.27sep.reports (FLASH_FLOOD, {flood['name']})")
    fact(S1 + "ai_lead", a8["model_lead_min"], str(a8["model_lead_min"]),
         f"{BJ[8000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].model_lead_min "
         f"(first warning {a8['model_first_warning_sgt']}; a scored run with its own random futures, separate from "
         f"the futures shown, which come from data/processed/eval_cache/case_27sep_lead30.npz and also first "
         f"warn at {issue})")
    fact(S1 + "radar_lead", a7["radar_lead_min"], str(a7["radar_lead_min"]),
         f"{BJ[7000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].radar_lead_min (the 'just watch the "
         f"radar' baseline = the no-change guess; not random, same in seed 8000)")
    fr = FR["rules"]
    fact("race_false_x", round(sum(fr["M2"]["false_rate"]) / sum(fr["E"]["false_rate"]), 1), "twice",
         f"{DJ}: results.fair_race.rules: M2 (2 of 8 futures) false_rate / E false_rate, mean of the seeds")
    fact(S1 + "ai_lead_run2", a7["model_lead_min"], str(a7["model_lead_min"]),
         f"{BJ[7000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].model_lead_min")
    fact(S1 + "extrap_lead", a7["extrap_lead_min"], str(a7["extrap_lead_min"]),
         f"{BJ[7000]}: alerts[2026-09-27, FLOOD_RISK, Neo Pee Teck Lane].extrap_lead_min")
    fact(S1 + "chain_min", _gap(issue, flood["time"]), str(_gap(issue, flood["time"])),
         "minutes from the 10:35 forecast to the 11:57 flash-flood report")
    assert a8["model_first_warning_sgt"] == issue and L["site_p10"][k] * 8 == len(heavy_m)
    assert a7["radar_lead_min"] == a8["radar_lead_min"] and not a7["radar_ahead_30"]
    assert 1.75 <= F["race_false_x"]["value"] <= 2.25                    # "about twice"
    assert L["site_p10"][k - 1] < 0.25 <= L["site_p10"][k]                 # 10:35 is the first flag
    site1 = {"name": C["site"]["name"], "i": si, "j": sj, "r": sr, "x": sj, "y": si}
    ring1 = {"panel": "*", "x": sj, "y": si, "label": "flood site"}
    obs1 = dict(C["obs"], times=ot)
    beats1 = [
        dict(id="s1-dry", time="10:00", title="Scattered showers; the site is dry",
             caption="Sunday 27 Sep, 10:00. The radar shows a few scattered showers. The ring marks the junction of "
                     "Neo Pee Teck Lane and Pasir Panjang Road, where a flash flood will be reported at 11:57. "
                     "Right now it is dry: 0 mm an hour.",
             facts=[S1 + "date", S1 + "t_dry", S1 + "flood", S1 + "rain_dry"],
             panels=[{"id": "radar", "sprite": "obs", "frame": ix["10:00"], "label": "Radar, 10:00"}],
             arrows=[ring1]),
        dict(id="s1-reads", time=issue, title="The AI reads the last 30 minutes",
             caption=f"At {issue} the AI is given the last 6 radar maps, {ctx[0]} to {issue}, one every 5 minutes. "
                     f"From how the showers moved and grew, it draws the rain {L['minutes_after_last_frame']} minutes "
                     f"ahead, for {target}.",
             facts=[S1 + "ctx_min", S1 + "issue", S1 + "ctx_n", S1 + "ctx_first", "step", S1 + "lead", S1 + "target"],
             panels=[{"id": "context", "sprite": "obs", "frames": [ix[t] for t in ctx], "times": ctx,
                      "label": "The 6 maps the AI reads"}],
             arrows=[{"panel": "context", "frame": ix[issue], "x": sj, "y": si, "label": "latest map"}]),
        dict(id="s1-futures", time=issue, title=f"8 possible futures for {target}",
             caption=f"It does not draw one answer but 8 different futures, each a possible rain map for {target}. "
                     f"In {len(heavy_m)} of the 8, heavy rain (10 mm an hour or more) falls on the ring. "
                     f"The arrows mark those {len(heavy_m)}.",
             facts=["members", S1 + "target", S1 + "heavy_futures", "heavy", S1 + "issue"],
             panels=[{"id": "futures", "sprite": "futures", "frames": list(range(8)),
                      "label": f"The AI's 8 futures for {target}, made at {issue}"}],
             arrows=arrows_fut, heavy_frames=heavy_m),
        dict(id="s1-warning", time=issue, title="A warning, and two simple methods",
             caption=f"At {issue}, {len(heavy_m)} of 8 futures put heavy rain at the site; 2 are enough for a warning. "
                     f"The no-change guess (the {issue} map kept as it is) shows only "
                     f"{F[S1 + 'naive_rain']['text']} mm an hour there. Sliding the map along the rain's path "
                     f"warns from {ex_t}.",
             note=f"Sliding the map is the simple method the AI is raced against below. The AI's exact minute "
                  f"depends on its random futures: another run first warned at {a7['model_first_warning_sgt']}.",
             facts=[S1 + "heavy_futures", "members", "warn_rule", S1 + "issue", S1 + "naive_rain",
                    S1 + "extrap_warn", S1 + "ai_warn_run2", S1 + "target", "box_km"],
             panels=[{"id": "warning", "sprite": "warnbox", "frame": 0, "lut": "prob",
                      "label": f"Share of futures with heavy rain in each spot's 2 × 2 km box, for {target}"},
                     {"id": "naive", "sprite": "obs", "frame": L["persistence_obs_index"][k],
                      "label": f"No-change guess: the {issue} map"}],
             arrows=[dict(ring1, panel="warning", label=f"{len(heavy_m)} of 8"),
                     dict(ring1, panel="naive", label="no heavy rain")]),
        dict(id="s1-downpour", time=f"{target}-11:30", title="The downpour arrives",
             caption=f"At {target} heavy rain reaches the site: {F[S1 + 'rain_target']['text']} mm an hour. By 11:30 "
                     f"it is {F[S1 + 'rain_peak']['text']} mm an hour, ten times the heavy-rain line and the top of the "
                     f"radar's scale. The chart shows the rain at the site every 5 minutes.",
             facts=[S1 + "target", S1 + "rain_target", S1 + "t_peak", S1 + "rain_peak", "step", "heavy"],
             panels=[{"id": "radar", "sprite": "obs", "frame": ix[target], "label": f"Radar, {target}"},
                     {"id": "radar2", "sprite": "obs", "frame": ix["11:30"], "label": "Radar, 11:30"},
                     {"id": "chart", "series": "site"}],
             arrows=[dict(ring1, panel="radar"), dict(ring1, panel="radar2"),
                     {"panel": "chart", "time": target, "value": osite[ix[target]], "label": "heavy rain arrives"},
                     {"panel": "chart", "time": "11:30", "value": osite[ix["11:30"]], "label": "top of the scale"}]),
        dict(id="s1-flood", time=f"{site_alert['time']}-{flood['time']}", title="The drain fills, then floods",
             caption=f"PUB sends a drain alert when a drain's sensor reads 90% full. The first that morning came at "
                     f"{first_alert['time']}, at Tanjong Pagar. The drain at this junction alerted at "
                     f"{site_alert['time']}, and a flash flood was reported here at {flood['time']}.",
             facts=["drain_full", S1 + "first_alert", S1 + "site_alert", S1 + "flood"],
             panels=[{"id": "radar", "sprite": "obs", "frame": ix["11:35"], "label": "Radar, 11:35"},
                     {"id": "chart", "series": "site"}],
             arrows=[{"panel": "radar", "x": first_alert["x"], "y": first_alert["y"],
                      "label": f"Tanjong Pagar: first drain alert {first_alert['time']}"},
                     {"panel": "radar", "x": site_alert["x"], "y": site_alert["y"],
                      "label": f"flood site: drain alert {site_alert['time']}, flood {flood['time']}"},
                     {"panel": "chart", "time": "11:35", "value": osite[ix["11:35"]],
                      "label": f"drain alert {site_alert['time']}"},
                     {"panel": "chart", "time": "11:55", "value": osite[ix["11:55"]],
                      "label": f"flash flood {flood['time']}"}]),
        dict(id="s1-chain", time=f"{ctx[0]}-{flood['time']}", title="The whole chain",
             caption=f"The AI warned {a8['model_lead_min']} minutes before this drain alert in one run, "
                     f"{a7['model_lead_min']} in another; sliding the map, {a7['extrap_lead_min']}; the no-change "
                     f"guess, {a7['radar_lead_min']}. This storm flatters the AI: over {FR['alerts']} later drain "
                     f"alerts, at equal false alarms, sliding the map warned of more, and earlier.",
             note="At its usual setting (2 of 8 futures) the AI does warn first more often, but it raises about "
                  "twice as many false alarms.",
             facts=[S1 + "ai_lead", S1 + "ai_lead_run2", S1 + "extrap_lead", S1 + "radar_lead", "race_alerts",
                    "warn_rule", "members", "race_false_x"],
             chain=[{"time": f"{ctx[0]}-{issue}", "what": "Radar in: the last 6 maps", "facts": [S1 + "ctx_first", S1 + "issue", S1 + "ctx_n"]},
                    {"time": issue, "what": f"8 futures for {target}; {len(heavy_m)} with heavy rain at the site",
                     "facts": [S1 + "issue", "members", S1 + "target", S1 + "heavy_futures"]},
                    {"time": issue, "what": f"AI warns for the site (sliding the map warns at {ex_t})",
                     "facts": [S1 + "issue", S1 + "extrap_warn"]},
                    {"time": target, "what": "Heavy rain reaches the site", "facts": [S1 + "target"]},
                    {"time": site_alert["time"], "what": "Drain alert: sensor 90% full",
                     "facts": [S1 + "site_alert", "drain_full"]},
                    {"time": flood["time"], "what": "Flash flood reported", "facts": [S1 + "flood"]}],
             link={"href": "#race", "text": "See the fair race over all later drain alerts"},
             panels=[{"id": "chain"}], arrows=[]),
    ]

    # ---- storm 2: 4 Nov, a small storm that grew minutes before the alert ----
    b7 = _alert(7000, STORY2["day"], "FLOOD_RISK", STORY2["site"])
    b8 = _alert(8000, STORY2["day"], "FLOOD_RISK", STORY2["site"])
    i2, j2 = b7["i"], b7["j"]
    obs2 = da.sel(time=slice(*STORY2["obs"])).load()
    t2 = [hhmm(t) for t in obs2.time.values]
    v2 = np.nan_to_num(obs2.values.astype(np.float32))
    spr_obs2 = save_sprite(rain_bytes(v2), "story_4nov_obs.png")
    site2 = [round(float(v), 1) for v in box_max(v2, (i2, j2))]
    yy, xx = np.mgrid[0:v2.shape[1], 0:v2.shape[2]]
    dkm = np.hypot(yy - i2, xx - j2) * data["grid"]["km_per_px"]
    near = [round(float(dkm[f >= HEAVY].min()), 1) if (f >= HEAVY).any() else None for f in v2]
    within = [n is not None and n <= RING_KM for n in near]
    k_cell = within.index(True)                               # first frame with heavy rain within 10 km
    t_cell = t2[k_cell]
    f_cell = np.where(dkm <= RING_KM, v2[k_cell], 0)
    ci, cj = np.unravel_index(int(f_cell.argmax()), f_cell.shape)
    t_heavy = _minus(b7["alert_sgt"], b7["radar_lead_min"])
    zb = {s: np.load(ROOT / "data" / "processed" / "eval_cache" / f"drain_bench_{STORY2['day']}_s{s}.npz")
          for s in (7000, 8000)}
    fi = {s: int(np.flatnonzero(zb[s]["issue"] == np.datetime64(STORY2["futures_issue"]))[0]) for s in zb}
    fut2 = zb[STORY2["seed"]]["ens"][fi[STORY2["seed"]]].astype(np.float32)
    spr_fut2 = save_sprite(rain_bytes(fut2), "story_4nov_futures.png", cols=4)
    heavy2 = {s: int((box_max(zb[s]["ens"][fi[s]].astype(np.float32), (i2, j2)) >= HEAVY).sum()) for s in zb}
    ai_share = {str(s): [round(float(v), 3) for v in
                         (box_max(zb[s]["ens"].astype(np.float32), (i2, j2)) >= HEAVY).mean(1)] for s in zb}
    t_quiet = hhmm(np.datetime64(STORY2["futures_issue"]))
    t_valid2 = _minus(t_quiet, -L["minutes_after_last_frame"])           # forecasts are valid 35 min after issue
    t_before = t2[k_cell - 2]
    S2 = "s2."
    fact(S2 + "date", STORY2["day"], "4 Nov", f"{BJ[7000]}: alerts[2026-11-04].day")
    fact(S2 + "t_quiet", t_quiet, t_quiet, "half an hour before the alert: the forecast issue time shown")
    fact(S2 + "rain_quiet", site2[t2.index(t_quiet)], _num(site2[t2.index(t_quiet)], 1),
         f"data/processed/radar.zarr: max rain in the 2 x 2 km box at {t_quiet} SGT")
    fact(S2 + "ring_km", RING_KM, str(RING_KM), "radius used for 'no heavy rain within 10 km'")
    fact(S2 + "target", t_valid2, t_valid2,
         f"scripts/drain_alert_benchmark.py definitions ('valid 35 min after the issue time'): {t_quiet} + "
         f"{DJ} cases.27sep.leads.30.minutes_after_last_frame")
    fact(S2 + "futures_heavy", heavy2[7000], str(heavy2[7000]),
         f"data/processed/eval_cache/drain_bench_2026-11-04_s7000.npz (and _s8000): futures issued {t_quiet} "
         f"with >= 10 mm/hr in the box: {heavy2[7000]} and {heavy2[8000]}")
    fact(S2 + "t_before", t_before, t_before, f"data/processed/radar.zarr: no heavy rain within 10 km at {t_before}")
    fact(S2 + "t_cell", t_cell, t_cell, "data/processed/radar.zarr: first frame with heavy rain within 10 km")
    fact(S2 + "cell_km", near[k_cell], _num(near[k_cell], 1),
         f"data/processed/radar.zarr: nearest heavy-rain pixel at {t_cell}, km from the drain")
    fact(S2 + "t_heavy", t_heavy, t_heavy, f"{BJ[7000]}: alert_sgt - radar_lead_min (heavy rain over the drain)")
    fact(S2 + "rain_heavy", site2[t2.index(t_heavy)], _num(site2[t2.index(t_heavy)], 1),
         f"data/processed/radar.zarr: max rain in the box at {t_heavy}")
    fact(S2 + "alert", b7["alert_sgt"], b7["alert_sgt"], f"{BJ[7000]}: alerts[2026-11-04, FLOOD_RISK].alert_sgt")
    fact(S2 + "radar_lead", b7["radar_lead_min"], str(b7["radar_lead_min"]),
         f"{BJ[7000]}: alerts[2026-11-04, FLOOD_RISK].radar_lead_min")
    fact(S2 + "ai_first", b7["model_first_warning_sgt"], b7["model_first_warning_sgt"],
         f"{BJ[7000]} and {BJ[8000]}: model_first_warning_sgt (both runs)")
    fact(S2 + "extrap", b7["extrap_lead_min"], "never",
         f"{BJ[7000]}: alerts[2026-11-04, FLOOD_RISK].extrap_lead_min is null (never warned in the 120 min)")
    assert b7["model_first_warning_sgt"] == b8["model_first_warning_sgt"]
    assert not (b7["model_ahead_30"] or b8["model_ahead_30"] or b7["extrap_ahead_30"] or b7["radar_ahead_30"])
    assert 5 <= b7["radar_lead_min"] <= 19 and heavy2[7000] == heavy2[8000] == 0
    assert not any(within[:k_cell])
    ring2 = {"panel": "*", "x": j2, "y": i2, "label": "drain"}
    beats2 = [
        dict(id="s2-quiet", time=t_quiet, title="Half an hour before: nearly dry",
             caption=f"Wednesday 4 Nov, {t_quiet}, half an hour before a drain alert in Paya Lebar. Around the drain "
                     f"(ring): specks of light rain, no heavy rain within 10 km. None of the AI's 8 futures "
                     f"puts heavy rain here; nor does sliding the map.",
             facts=[S2 + "date", S2 + "t_quiet", S2 + "ring_km", "members", S2 + "futures_heavy", S2 + "target"],
             panels=[{"id": "radar", "sprite": "obs", "frame": t2.index(t_quiet), "label": f"Radar, {t_quiet}"},
                     {"id": "futures", "sprite": "futures", "frames": list(range(8)),
                      "label": f"The AI's 8 futures for {t_valid2}, made at {t_quiet}"}],
             arrows=[ring2, dict(ring2, panel="futures", frame=0, label="no heavy rain here in any of the 8")]),
        dict(id="s2-cell", time=t_cell, title="A storm cell pops up",
             caption=f"At {t_before} there is still no heavy rain within 10 km. By {t_cell} a small storm cell has "
                     f"grown in place, {F[S2 + 'cell_km']['text']} km from the drain.",
             facts=[S2 + "t_before", S2 + "ring_km", S2 + "t_cell", S2 + "cell_km"],
             panels=[{"id": "radar", "sprite": "obs", "frame": k_cell - 2, "label": f"Radar, {t_before}"},
                     {"id": "radar2", "sprite": "obs", "frame": k_cell, "label": f"Radar, {t_cell}"}],
             arrows=[dict(ring2, panel="radar"), dict(ring2, panel="radar2"),
                     {"panel": "radar2", "x": int(cj), "y": int(ci), "label": "new storm cell"}]),
        dict(id="s2-alert", time=f"{t_heavy}-{b7['alert_sgt']}", title="Downpour, then the drain alert",
             caption=f"By {t_heavy} heavy rain covers the drain: {F[S2 + 'rain_heavy']['text']} mm an hour. At "
                     f"{b7['alert_sgt']} its sensor reads 90% full and PUB sends a drain alert, only "
                     f"{b7['radar_lead_min']} minutes after the heavy rain first showed over it.",
             facts=[S2 + "t_heavy", S2 + "rain_heavy", S2 + "alert", "drain_full", S2 + "radar_lead"],
             panels=[{"id": "radar", "sprite": "obs", "frame": t2.index(t_heavy), "label": f"Radar, {t_heavy}"},
                     {"id": "radar2", "sprite": "obs", "frame": t2.index(b7["alert_sgt"]),
                      "label": f"Radar, {b7['alert_sgt']}"},
                     {"id": "chart", "series": "site"}],
             arrows=[dict(ring2, panel="radar"), dict(ring2, panel="radar2"),
                     {"panel": "chart", "time": b7["alert_sgt"], "value": site2[t2.index(b7["alert_sgt"])],
                      "label": f"drain alert {b7['alert_sgt']}"}]),
        dict(id="s2-none", time=b7["alert_sgt"], title="No method could see it 30 minutes ahead",
             caption=f"No method warned in time, 30 minutes ahead. The AI's first warning came at {b7['alert_sgt']}, "
                     f"the minute of the alert; sliding the map never warned. A storm that grows in place minutes before "
                     f"it rains is out of reach for any warning from radar alone.",
             facts=["ahead", S2 + "ai_first", S2 + "extrap"],
             panels=[{"id": "chart", "series": "site"}],
             arrows=[{"panel": "chart", "time": b7["alert_sgt"], "value": site2[t2.index(b7["alert_sgt"])],
                      "label": "AI's first warning = the alert"}]),
    ]
    story = {
        "about": "Guided story 'Follow one storm' (tasks/phase2_story_brief.md). Written by "
                 "scripts/build_dashboard.py export_story(); checked by scripts/check_dashboard_numbers.py. "
                 "Grid coordinates: x = column (j), y = row (i) on the 217 x 120 radar grid, pixel centres.",
        "grid": {"w": data["grid"]["w"], "h": data["grid"]["h"], "km_per_px": data["grid"]["km_per_px"]},
        "words": words, "words_facts": words_facts,
        "facts": F,
        "storms": [
            {"id": "27sep", "date": "2026-09-27", "title": C["title"], "site": site1,
             "sprites": {"obs": obs1, "futures": dict(spr_fut1, issued=issue, target=target,
                                                       site_max=[round(float(v), 1) for v in fut_site]),
                         "warnbox": dict(spr_warn, issued=issue, target=target,
                                         what="share of the 8 futures with >= 10 mm/hr in each pixel's 7 x 7 px box",
                                         source=f"data/processed/eval_cache/case_27sep_lead30.npz: ens[{k}]")},
             "series": {"site": {"times": ot, "mm_hr": osite, "unit": "mm/hr",
                                 "what": "most rain in the 2 x 2 km box around the site",
                                 "source": f"{DJ}: cases.27sep.obs_site"},
                        "ai_heavy_share": {"issued": L["issued"], "targets": L["targets"], "share": L["site_p10"],
                                           "source": f"{DJ}: cases.27sep.leads.30.site_p10"}},
             "beats": beats1},
            {"id": "4nov", "date": STORY2["day"], "title": "4 Nov 2026 — Service Road off Upper Paya Lebar Road",
             "site": {"name": STORY2["site"], "i": i2, "j": j2, "r": BOX_R, "x": j2, "y": i2},
             "why_chosen": "A Test 2 drain alert (small storm day: 1 alert) where heavy rain first showed over the "
                           "drain 5 min before the alert, no method warned 30 min ahead on either seed, and the "
                           "radar within 10 km had no heavy rain until the cell grew in place (19:30).",
             "sprites": {"obs": dict(spr_obs2, times=t2),
                         "futures": dict(spr_fut2, issued=t_quiet, target=_minus(t_quiet, -35), seed=STORY2["seed"])},
             "series": {"site": {"times": t2, "mm_hr": site2, "unit": "mm/hr",
                                 "what": "most rain in the 2 x 2 km box around the drain",
                                 "source": "data/processed/radar.zarr"},
                        "nearest_heavy_km": {"times": t2, "km": near, "source": "data/processed/radar.zarr"},
                        "ai_heavy_share": {"issued": [hhmm(t) for t in zb[7000]["issue"]], "by_seed": ai_share,
                                           "source": "data/processed/eval_cache/drain_bench_2026-11-04_s{7000,8000}.npz"}},
             "beats": beats2},
        ],
    }
    for s in story["storms"]:                                 # every beat gets its sources list
        for b in s["beats"]:
            ids = b["facts"] + [f for c in b.get("chain", []) for f in c["facts"]]
            b["sources"] = sorted({F[f]["source"] for f in ids})
            assert len(b["caption"].split()) <= 45, (b["id"], len(b["caption"].split()))
    (OUT / "story.json").write_text(json.dumps(story, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"story: {sum(len(s['beats']) for s in story['storms'])} beats, {len(F)} facts")
    return story


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    da = xr.open_zarr(ROOT / "data" / "processed" / "radar.zarr", consolidated=True)["rain_rate"]
    lat, lon = da.lat.values, da.lon.values
    ev = pd.read_parquet(ROOT / "data" / "processed" / "flood_eval_dataset.parquet")

    data = {"grid": {"w": len(lon), "h": len(lat), "km_per_px": 0.290,
                     "lat": [float(lat.min()), float(lat.max())],
                     "lon": [float(lon.min()), float(lon.max())]},
            "coast": coastline(lat, lon),
            "cases": {}, "results": export_results()}
    for name, cfg in CASES.items():
        print(f"case {name}")
        data["cases"][name] = export_case(name, cfg, da, ev, lat, lon)
    print("denoising demo")
    data["denoise"] = export_denoise(da, CASES["22sep"]["denoise_target"])
    print("story")
    export_story(data, da)                    # story.json + story_*.png; data.json itself is unchanged

    gj = json.loads((ROOT / "data" / "processed" / "flood_prone_areas.geojson").read_text(encoding="utf-8"))
    data["flood_prone"] = []
    for f in gj["features"]:
        if f["geometry"] and f["properties"].get("in_radar_domain"):
            x, y = to_px(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0], lat, lon)
            data["flood_prone"].append({"sn": f["properties"]["sn"], "name": f["properties"]["location"],
                                        "x": x, "y": y})

    # 240 km context loop for 22 Sep (raw NEA images, shown with attribution)
    src = ROOT / "data" / "raw" / "radar_240km"
    (OUT / "radar240").mkdir()
    r240 = []
    for t in np.arange(np.datetime64("2026-09-22T06:30"), np.datetime64("2026-09-22T09:31"),
                       np.timedelta64(10, "m")):
        f = src / (str(t).replace("-", "").replace("T", "_").replace(":", "")[:13] + ".png")
        if f.exists():
            shutil.copy(f, OUT / "radar240" / f.name)
            r240.append({"file": f"data/radar240/{f.name}", "time": hhmm(t)})
    data["radar240"] = r240
    print(f"240 km frames: {len(r240)}")

    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"dashboard/data: {sum(1 for _ in OUT.rglob('*.png'))} PNGs, {total / 1e6:.2f} MB total")


if __name__ == "__main__":
    main()
