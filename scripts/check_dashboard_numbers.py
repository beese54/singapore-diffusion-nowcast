#!/usr/bin/env python3
"""
check_dashboard_numbers.py -- Check every number the dashboard states against its source.

The page's numbers come from three places, and each is checked on its own, by code that
re-reads the source files (it does not trust what build_dashboard.py wrote):

  One alert set for the whole page: the 62 drain alerts with junction locations (the fair race's set),
  i.e. results/test2/lead_curve_junctions.json and drain_alert_benchmark_junctions_seed*.json.

  1. Intro stats ("In three numbers") typed into dashboard/index.html:
       "~25 min ... about 3 in 4 PUB drain alerts; about 15 in small storms"
                                            <- results/test2/lead_curve_junctions.json (model sweet spots)
       "66% vs 52%" (#stat-race)            <- results/test2/warning_rules_dev_junctions.json,
                                               rounded as app.js rounds it (mean of the seeds)
       "1 in 5 ... (1 in 3 in the first test)" <- results/test2/replication.json (30-min precision)
     and every "N storm days" / "N drain alerts" in index.html <- the fair-race counts.
     The opening lede ("last 30 minutes", "35-95 minutes") <- data.json; every number in #why
     <- lead_curve_junctions.json, replication.json, data.json and story.json.
  2. The fair race (#race; drawn by app.js from data.json results.fair_race): data.json is
     recomputed from results/test2/warning_rules_dev_junctions.json and the per-alert
     benchmarks; the flash-flood sentence app.js types ("7 with a known place, on 5 days ...
     at least 30 minutes ahead") <- results/test2/drain_alert_benchmark_junctions_seed{7000,8000}.json.
     Any digit in the static #race text must be one of the race numbers as displayed.
  3. The story (dashboard/data/story.json, written by build_dashboard.py export_story()):
     - every fact is recomputed from data.json, results/test2/*.json, the evaluation caches
       and the radar archive, and must match its stored value and its caption text;
     - every number in a beat's title, caption, note, chain steps and labels must be the text
       of a fact the beat lists (a time on a radar panel's label must be that frame's time);
     - captions <= 45 words; arrows on the grid; the futures arrows point at heavy-rain pixels inside
       the drawn ring of futures that really have heavy rain in the site box;
     - pictures agree with the arrows on them: an "N of 8" label = the warning map's value there (the
       map itself recomputed from the cache); report arrows sit on the report's place; the storm-cell
       arrow on heavy rain; "no heavy rain" labels where the box has none; 27 Sep's site rain series
       recomputed from radar.zarr and its first drain alert from flood_labels.parquet;
     - claims: required qualifier phrases are present and known-false phrasings are absent;
     - digits in any static text of <section id="story"> in index.html must be story facts.

Usage:  python scripts/check_dashboard_numbers.py [--index PATH] [--story PATH] [--data PATH] [--app PATH]
Exit 0 if every check passes, 1 on any mismatch (each one is printed).
"""

import argparse
import html
import json
import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
T2 = ROOT / "results" / "test2"
CACHE = ROOT / "data" / "processed" / "eval_cache"
HEAVY, BOX_R, KM_PX = 10.0, 3, 0.290
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
DATE_RE = re.compile(rf"\b(\d{{1,2}}) ({MONTHS})\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")

FAIL: list[str] = []
PASSED = 0


def check(ok: bool, what: str) -> None:
    global PASSED
    if ok:
        PASSED += 1
    else:
        FAIL.append(what)
        print(f"  FAIL  {what}")


def jround(x: float) -> int:                         # JavaScript Math.round (half up)
    return math.floor(x + 0.5)


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def tokens(text: str) -> list[str]:
    """Number-like tokens in text: dates ("27 Sep"), times ("11:34"), numbers ("11.6", "90%")."""
    out = [f"{d} {m}" for d, m in DATE_RE.findall(text)]
    text = DATE_RE.sub(" ", text)
    out += TIME_RE.findall(text)
    text = TIME_RE.sub(" ", text)
    return out + NUM_RE.findall(text)


def hm(s: str) -> int:
    h, m = map(int, s.split(":"))
    return h * 60 + m


def fmt(minutes: int) -> str:
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


class SectionText(HTMLParser):
    """Text of elements by id (whole subtree), with <script>/<style> skipped."""

    def __init__(self, ids):
        super().__init__()
        self.ids, self.stack, self.text = set(ids), [], {i: [] for i in ids}
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.stack.append((tag, a.get("id")))
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        while self.stack:
            t, _ = self.stack.pop()
            if t in ("script", "style"):
                self.skip -= 1
            if t == tag:
                break

    def handle_data(self, data):
        if self.skip:
            return
        for _, i in self.stack:
            if i in self.ids:
                self.text[i].append(data)


def section_texts(index_html: str, ids) -> dict:
    p = SectionText(ids)
    p.feed(index_html)
    return {i: re.sub(r"\s+", " ", html.unescape("".join(t))).strip() for i, t in p.text.items()}


# ── 1 + 2: the intro stats and the fair race ───────────────────────────────
def race_numbers() -> dict:
    W = load(T2 / "warning_rules_dev_junctions.json")
    seeds = sorted(W["seeds"])
    rules = {r: {k: [W["seeds"][s]["rules"][r][k] for s in seeds] for k in ("coverage_20", "false_rate", "median_lead_min")}
             for r in ("E", "M3", "M2", "M2&E")}
    counts = W["seeds"][seeds[0]]["counts"]
    h2h = {"ai_first": [], "map_first": [], "level": [], "median_gap_min": []}
    for s in seeds:
        B = load(T2 / f"drain_alert_benchmark_junctions_seed{s}.json")
        A = [a for a in B["alerts"] if a["type"] == "FLOOD_RISK" and a["day"] >= "2026-09-30"]
        gap = [(a["model_lead_min"] or 0) - (a["extrap_lead_min"] or 0) for a in A]
        h2h["ai_first"].append(sum(g >= 5 for g in gap))
        h2h["map_first"].append(sum(g <= -5 for g in gap))
        h2h["level"].append(sum(abs(g) < 5 for g in gap))
        h2h["median_gap_min"].append(float(np.median(gap)))
        check(len(A) == counts["alerts"], f"race: benchmark seed {s} has {len(A)} alerts, W1 counts {counts['alerts']}")
    return {"seeds": [int(s) for s in seeds], "alerts": counts["alerts"], "storm_days": counts["storm_days"],
            "rules": rules, "head_to_head": h2h}


def check_intro_and_race(index_html: str, data: dict, app_js: str) -> None:
    print("intro stats and fair race")
    R = race_numbers()
    mean = lambda a: sum(a) / len(a)
    map_cov, ai_cov = jround(mean(R["rules"]["E"]["coverage_20"]) * 100), jround(mean(R["rules"]["M3"]["coverage_20"]) * 100)

    # data.json fair_race (what app.js draws) == recomputed
    F = data["results"]["fair_race"]
    check(F["alerts"] == R["alerts"] and F["storm_days"] == R["storm_days"],
          f"race: data.json alerts/storm_days {F['alerts']}/{F['storm_days']} != results {R['alerts']}/{R['storm_days']}")
    check(F["seeds"] == R["seeds"], f"race: data.json seeds {F['seeds']} != {R['seeds']}")
    for r, d in R["rules"].items():
        for k, v in d.items():
            check(np.allclose(F["rules"][r][k], v), f"race: data.json rules.{r}.{k} {F['rules'][r][k]} != results {v}")
    for k, v in R["head_to_head"].items():
        check(np.allclose(F["head_to_head"][k], v), f"race: data.json head_to_head.{k} {F['head_to_head'][k]} != results {v}")

    T = section_texts(index_html, ["intro", "race", "stat-race"])
    intro = T["intro"]
    # stat 1: ~20 min before about 3 in 4 drain alerts; about 15 in small storms
    L = load(T2 / "lead_curve_junctions.json")["groups"]
    m = re.search(r"≈\s*(\d+)\s*min\s*notice before about (\d+) in (\d+) PUB drain alerts; about (\d+) in small storms", intro)
    check(m is not None, "intro: lead-time stat not found in #intro")
    if m:
        lead, num, den, small = map(int, m.groups())
        M = L["all"]["methods"]["model"]
        check(lead == M["sweet_spot_min"], f"intro: '≈ {lead} min' but lead_curve all/model sweet_spot_min = {M['sweet_spot_min']}")
        for s in (7000, 8000):
            sh = M[f"curve_seed{s}"][str(M["sweet_spot_min"])]["share"]
            check(abs(sh - num / den) <= 0.05, f"intro: 'about {num} in {den}' but seed {s} share at {M['sweet_spot_min']} min = {sh:.3f}")
        ss = L["small"]["methods"]["model"]["sweet_spot_min"]
        check(small == ss, f"intro: 'about {small} in small storms' but lead_curve small/model sweet_spot_min = {ss}")
    # stat 2: the race, as app.js writes it into #stat-race (static text must match the JS)
    m = re.fullmatch(r"(\d+)% vs (\d+)%", T["stat-race"])
    check(m is not None, f"intro: #stat-race text '{T['stat-race']}' not 'N% vs N%'")
    if m:
        check(int(m.group(1)) == map_cov, f"intro: #stat-race says {m.group(1)}% for sliding the map; results give {map_cov}% "
                                          f"(mean of seeds, as app.js shows it)")
        check(int(m.group(2)) == ai_cov, f"intro: #stat-race says {m.group(2)}% for the AI; results give {ai_cov}% "
                                         f"(mean of seeds {R['rules']['M3']['coverage_20']}, as app.js shows it)")
    # stat 3: 1 in 5 warnings came true in later weeks (1 in 3 in the first test)
    m = re.search(r"1 in (\d+)\s*heavy-rain warnings that came true in later weeks \(1 in (\d+) in the first test\)", intro)
    check(m is not None, "intro: '1 in N heavy-rain warnings' stat not found")
    if m:
        P = load(T2 / "replication.json")["periods"]
        p2 = P["test2"]["by_lead"]["30"]["scores"]["uncal_precision"]["value"]
        p1 = P["test"]["by_lead"]["30"]["scores"]["uncal_precision"]["value"]
        check(int(m.group(1)) == round(1 / p2), f"intro: '1 in {m.group(1)}' but Test 2 precision {p2:.3f} = 1 in {1 / p2:.1f}")
        check(int(m.group(2)) == round(1 / p1), f"intro: '1 in {m.group(2)}' (first test) but precision {p1:.3f} = 1 in {1 / p1:.1f}")
    # every "N storm days" / "N drain alerts" in the page text = the race counts
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)[\s\S]*?</\1>", " ", index_html))))
    for n in re.findall(r"(\d+) (?:later )?storm days", text):
        check(int(n) == R["storm_days"], f"page: '{n} storm days' but the race has {R['storm_days']}")
    for n in re.findall(r"\((\d+) drain alerts\)|(\d+) drain alerts", text):
        n = next(x for x in n if x)
        check(int(n) == R["alerts"], f"page: '{n} drain alerts' but the race has {R['alerts']}")
    # static #race text: any digit must be a race number as displayed
    pct = lambda v: jround(v * 100)
    import datetime
    period = [datetime.date.fromisoformat(d) for d in data["results"]["fair_race"]["period"]]
    shown = {str(R["alerts"]), str(R["storm_days"]), str(map_cov), str(ai_cov), "20"}       # 20 = the ">= 20 min" bar
    shown |= {f"{d.day} {d.strftime('%b')}" for d in period}
    for r in R["rules"].values():
        shown |= {str(pct(v)) for v in r["coverage_20"] + r["false_rate"]} | {str(jround(v)) for v in r["median_lead_min"]}
    for k in R["head_to_head"].values():
        shown |= {str(jround(v)) for v in k}
    for t in tokens(T["race"]):
        check(t.rstrip("%") in shown, f"race: static text states '{t}', which is not a fair-race number")
    # the flash-flood sentence typed into app.js
    m = re.search(r"(\d+) with a known place, on (\d+) days\. Every method warned for all of them at least (\d+) minutes ahead", app_js)
    check(m is not None, "race: app.js flash-flood sentence not found")
    if m:
        n, days, ahead = map(int, m.groups())
        for sd in R["seeds"]:                                     # the race's alert set (junctions)
            B = load(T2 / f"drain_alert_benchmark_junctions_seed{sd}.json")
            A = [a for a in B["alerts"] if a["type"] == "FLASH_FLOOD"]
            check(n == len(A), f"race: app.js says {n} flash-flood reports with a place; benchmark seed {sd} has {len(A)}")
            check(days == len({a["day"] for a in A}),
                  f"race: app.js says {days} days; benchmark seed {sd} has {len({a['day'] for a in A})}")
            check(ahead == 30 and all(a["model_ahead_30"] and a["extrap_ahead_30"] and a["radar_ahead_30"] for a in A),
                  f"race: app.js says every method warned all flash floods >= 30 min ahead; seed {sd} disagrees")


def check_cine_and_why(index_html: str, data: dict, story: dict) -> None:
    print("opening lede and #why")
    T = section_texts(index_html, ["cine", "why"])
    leads = sorted({c["leads"][k]["minutes_after_last_frame"] for c in data["cases"].values() for k in c["leads"]})
    ctx_min = data["denoise"]["context"]["n"] * 5
    m = re.search(r"last (\d+) minutes of rain radar and imagines (\w+) possible futures for the next (\d+)–(\d+) minutes",
                  T["cine"])
    check(m is not None, "cine: lede sentence not found")
    if m:
        check(int(m.group(1)) == ctx_min, f"cine: 'last {m.group(1)} minutes' but the model reads {ctx_min}")
        check(m.group(2) == "eight" and story["facts"]["members"]["value"] == 8, "cine: 'eight futures' != members")
        check((int(m.group(3)), int(m.group(4))) == (leads[0], leads[-1]),
              f"cine: '{m.group(3)}–{m.group(4)} minutes' but the leads are {leads}")
    why = T["why"]
    F = story["facts"]
    ok = set()
    c = data["cases"]["27sep"]
    ot, osite = c["obs_times"], c["obs_site"]
    kpk = next(n for n, v in enumerate(osite) if v >= 100)
    kdry = max(n for n in range(kpk) if osite[n] < 2)                   # last near-dry map before the peak
    m = re.search(r"On (\d+ \w+) the flood site went from dry to (\d+) mm/hr — the top of the radar's scale — in about "
                  r"(\d+) minutes", why)
    check(m is not None, "why: '27 Sep ... dry to 100 mm/hr ... in about N minutes' not found")
    if m:
        check(m.group(1) == F["s1.date"]["text"], f"why: date {m.group(1)}")
        check(int(m.group(2)) == round(osite[kpk]) == 100, f"why: '{m.group(2)} mm/hr' but the peak is {osite[kpk]}")
        gap = hm(ot[kpk]) - hm(ot[kdry])
        check(abs(int(m.group(3)) - gap) <= 5, f"why: 'about {m.group(3)} minutes' but dry ({ot[kdry]}) to 100 ({ot[kpk]}) is {gap}")
        ok |= set(m.groups())
    m = re.search(r"reads (\d+)% full", why)
    check(m is not None and int(m.group(1)) == F["drain_full"]["value"], "why: drain alert % full")
    ok.add(f"{F['drain_full']['value']}%")
    m = re.search(r"On (\d+ \w+) this model flagged the spot (\d+)–(\d+) minutes before that alert", why)
    check(m is not None, "why: 'flagged the spot N–M minutes before that alert' not found")
    if m:
        runs = sorted([F["s1.ai_lead"]["value"], F["s1.ai_lead_run2"]["value"]])
        check([int(m.group(2)), int(m.group(3))] == runs, f"why: '{m.group(2)}–{m.group(3)} minutes' but the runs give {runs}")
        ok |= set(m.groups())
    L = load(T2 / "lead_curve_junctions.json")["groups"]
    m = re.search(r"at least (\d+) minutes' notice for about (\d+) alerts in (\d+) — about (\d+) minutes in big storms "
                  r"but only (\d+) in small ones", why)
    check(m is not None, "why: lead-time sentence not found")
    if m:
        a, num, den, big, small = map(int, m.groups())
        M = L["all"]["methods"]["model"]
        check(a == M["sweet_spot_min"], f"why: 'at least {a} minutes' but lead_curve_junctions all = {M['sweet_spot_min']}")
        for sd in (7000, 8000):
            sh = M[f"curve_seed{sd}"][str(a)]["share"]
            check(abs(sh - num / den) <= 0.05, f"why: 'about {num} in {den}' but seed {sd} share = {sh:.3f}")
        check(big == L["large"]["methods"]["model"]["sweet_spot_min"], f"why: big storms {big}")
        check(small == L["small"]["methods"]["model"]["sweet_spot_min"], f"why: small storms {small}")
        ok |= set(m.groups())
    m = re.search(r"right about 1 time in (\d+) when it warns in the test period \(1 in (\d+) in later", why)
    check(m is not None, "why: precision sentence not found")
    if m:
        P = load(T2 / "replication.json")["periods"]
        p1 = P["test"]["by_lead"]["30"]["scores"]["uncal_precision"]["value"]
        p2 = P["test2"]["by_lead"]["30"]["scores"]["uncal_precision"]["value"]
        check(int(m.group(1)) == round(1 / p1) and int(m.group(2)) == round(1 / p2), "why: precision '1 in N'")
        ok |= set(m.groups()) | {"1"}
    W = load(T2 / "warning_rules_dev_junctions.json")
    cnt = W["seeds"][sorted(W["seeds"])[0]]["counts"]
    ok |= {str(cnt["storm_days"]), str(cnt["alerts"])}
    for t in tokens(why):
        check(t in ok, f"why: states '{t}', which no check covers")
    for ph in FORBIDDEN:
        check(ph not in why.lower(), f"why: says '{ph}', a phrasing known to be false")
    check("same number of false alarms" in why, "why: the comparison with extrapolation lacks 'same number of false alarms'")


# ── 3: the story ───────────────────────────────────────────────────────────
def box_max(a, i, j):
    return a[..., i - BOX_R:i + BOX_R + 1, j - BOX_R:j + BOX_R + 1].max(axis=(-2, -1))


def bench_alert(seed, day, typ, has):
    B = load(T2 / f"drain_alert_benchmark_junctions_seed{seed}.json")
    hits = [a for a in B["alerts"] if a["day"] == day and a["type"] == typ and has in a["site"]]
    assert len(hits) == 1, (seed, day, typ, has, len(hits))
    return hits[0], B


def expected_facts(data: dict, story: dict) -> dict:
    """Every story fact, recomputed here from the source files."""
    E = {}
    c = data["cases"]["27sep"]
    ot, osite, L = c["obs_times"], c["obs_site"], c["leads"]["30"]
    at = lambda t: osite[ot.index(t)]
    z = np.load(CACHE / "case_27sep_lead30.npz")
    _, B7 = bench_alert(7000, "2026-09-27", "FLOOD_RISK", "Neo Pee Teck")
    defs = B7["definitions"]
    E["members"] = int(z["ens"].shape[1])
    E["heavy"] = 10.0 if ">= 10 mm/hr" in defs else None
    E["warn_rule"] = 2 if ">= 2 of 8 ensemble members" in defs else None
    E["drain_full"] = 90 if "90% of its depth" in (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8") else None
    E["step"] = 5 if all(hm(b) - hm(a) == 5 for a, b in zip(ot, ot[1:])) else None
    E["ahead"] = 30 if "warned >= 30 min ahead" in defs else None
    E["box_km"] = round((2 * BOX_R + 1) * KM_PX) if "7 x 7 px box (~2 x 2 km)" in defs else None
    fr = data["results"]["fair_race"]["rules"]
    E["race_false_x"] = sum(fr["M2"]["false_rate"]) / sum(fr["E"]["false_rate"])
    W = load(T2 / "warning_rules_dev_junctions.json")
    E["race_alerts"] = W["seeds"][sorted(W["seeds"])[0]]["counts"]["alerts"]
    # storm 1
    E["s1.date"] = "2026-09-27" if c["title"].startswith("27 Sep 2026") else None
    E["s1.t_dry"] = "10:00" if "10:00" in ot else None
    E["s1.rain_dry"] = at("10:00")
    E["s1.ctx_n"] = data["denoise"]["context"]["n"]
    E["s1.ctx_min"] = data["denoise"]["context"]["n"] * 5
    ens = z["ens"].astype(np.float32)
    n_heavy = (box_max(ens, 63, 78) >= HEAVY).sum(1)                   # per forecast, from the cache itself
    k = int(np.flatnonzero(n_heavy >= 2)[0])                           # the first warning (>= 2 of 8)
    tt = [str(t + np.timedelta64(8, "h"))[11:16] for t in z["target_times"]]
    E["s1.target"] = tt[k]
    E["s1.issue"] = fmt(hm(tt[k]) - L["minutes_after_last_frame"])
    E["s1.lead"] = L["minutes_after_last_frame"]
    E["s1.ctx_first"] = fmt(hm(E["s1.issue"]) - 25)
    E["s1.heavy_futures"] = int(n_heavy[k])
    E["s1.naive_rain"] = at(E["s1.issue"])
    a7, _ = bench_alert(7000, "2026-09-27", "FLOOD_RISK", "Neo Pee Teck")
    a8, _ = bench_alert(8000, "2026-09-27", "FLOOD_RISK", "Neo Pee Teck")
    f7, _ = bench_alert(7000, "2026-09-27", "FLASH_FLOOD", "Neo Pee Teck")
    E["s1.extrap_warn"] = fmt(hm(a7["alert_sgt"]) - a7["extrap_lead_min"]) if a7["extrap_lead_min"] == a8["extrap_lead_min"] else None
    E["s1.ai_warn_run2"] = a7["model_first_warning_sgt"]
    E["s1.rain_target"] = at(E["s1.target"])
    E["s1.t_peak"] = next(t for t, v in zip(ot, osite) if v >= 100)
    E["s1.rain_peak"] = at(E["s1.t_peak"])
    E["s1.first_alert"] = min(r["time"] for r in c["reports"] if r["type"] == "FLOOD_RISK")
    E["s1.site_alert"] = a7["alert_sgt"]
    E["s1.flood"] = f7["alert_sgt"]
    E["s1.ai_lead"] = a8["model_lead_min"] if a8["model_first_warning_sgt"] == E["s1.issue"] else None
    E["s1.ai_lead_run2"] = a7["model_lead_min"]
    E["s1.extrap_lead"] = a7["extrap_lead_min"]
    E["s1.radar_lead"] = a7["radar_lead_min"] if a7["radar_lead_min"] == a8["radar_lead_min"] else None
    E["s1.chain_min"] = hm(E["s1.flood"]) - hm(E["s1.issue"])
    # storm 2: 4 Nov, Service Rd off Upper Paya Lebar Road
    import xarray as xr
    b7, _ = bench_alert(7000, "2026-11-04", "FLOOD_RISK", "Upper Paya Lebar")
    b8, _ = bench_alert(8000, "2026-11-04", "FLOOD_RISK", "Upper Paya Lebar")
    i, j = b7["i"], b7["j"]
    ta = hm(b7["alert_sgt"])
    t0 = np.datetime64(f"{b7['day']}T{fmt(ta - 40)}") - np.timedelta64(8, "h")
    da = xr.open_zarr(ROOT / "data" / "processed" / "radar.zarr", consolidated=True)["rain_rate"]
    obs = da.sel(time=slice(t0, t0 + np.timedelta64(50, "m"))).load()
    times = [str(t + np.timedelta64(8, "h"))[11:16] for t in obs.time.values]
    v = np.nan_to_num(obs.values.astype(np.float32))
    yy, xx = np.mgrid[0:v.shape[1], 0:v.shape[2]]
    dkm = np.hypot(yy - i, xx - j) * KM_PX
    near = [float(dkm[f >= HEAVY].min()) if (f >= HEAVY).any() else math.inf for f in v]
    kc = next(n for n, d in enumerate(near) if d <= 10)
    box = box_max(v, i, j)
    E["s2.date"] = b7["day"]
    E["s2.t_quiet"] = fmt(ta - 30)
    E["s2.rain_quiet"] = float(box[times.index(E["s2.t_quiet"])])
    E["s2.ring_km"] = 10
    E["s2.target"] = fmt(hm(E["s2.t_quiet"]) + L["minutes_after_last_frame"])
    heavy2 = []
    for s in (7000, 8000):
        zb = np.load(CACHE / f"drain_bench_{b7['day']}_s{s}.npz")
        iss = [str(t + np.timedelta64(8, "h"))[11:16] for t in zb["issue"]]
        heavy2.append(int((box_max(zb["ens"][iss.index(E["s2.t_quiet"])].astype(np.float32), i, j) >= HEAVY).sum()))
    E["s2.futures_heavy"] = heavy2[0] if heavy2[0] == heavy2[1] else None
    E["s2.t_cell"] = times[kc]
    E["s2.t_before"] = times[kc - 2] if all(d > 10 for d in near[:kc]) else None
    E["s2.cell_km"] = near[kc]
    E["s2.t_heavy"] = fmt(ta - b7["radar_lead_min"])
    kh = times.index(E["s2.t_heavy"])
    E["s2.rain_heavy"] = float(box[kh]) if box[kh] >= HEAVY > box[kh - 1] else None
    E["s2.alert"] = b7["alert_sgt"]
    E["s2.radar_lead"] = b7["radar_lead_min"]
    E["s2.ai_first"] = b7["model_first_warning_sgt"] if b7["model_first_warning_sgt"] == b8["model_first_warning_sgt"] else None
    E["s2.extrap"] = b7["extrap_lead_min"]
    E["_s2_times"] = times
    E["_s2_v"], E["_s2_dkm"] = v, dkm
    E["_s1_ens"] = ens[k]
    # 27 Sep: the site's rain series straight from the radar archive (data.json is a build output)
    t1 = np.datetime64("2026-09-27T" + ot[0]) - np.timedelta64(8, "h")
    o1 = da.sel(time=slice(t1, t1 + np.timedelta64(5 * (len(ot) - 1), "m"))).load()
    E["_s1_obs_site"] = [round(float(x), 1) for x in box_max(np.nan_to_num(o1.values.astype(np.float32)), 63, 78)]
    E["_s1_obs_times"] = [str(t + np.timedelta64(8, "h"))[11:16] for t in o1.time.values]
    # 27 Sep: the first drain alert straight from the PUB message log
    import pandas as pd
    fl = pd.read_parquet(ROOT / "data" / "processed" / "flood_labels.parquet")
    sgt = pd.to_datetime(fl["event_datetime"]).dt.tz_convert("Asia/Singapore")
    day = fl[(sgt.dt.strftime("%Y-%m-%d") == "2026-09-27") & (fl["message_type"] == "FLOOD_RISK")]
    first = day.loc[sgt[day.index].idxmin()]
    E["_s1_first_alert_log"] = (sgt[first.name].strftime("%H:%M"), "Tanjong Pagar" in first["raw_text"])
    E["_s1_heavy_members"] = [int(m) for m in np.flatnonzero(box_max(ens[k], 63, 78) >= HEAVY)]
    E["_s1_k"] = k
    return E


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 0.05
    return a == b


WORD_NUM = {"twice": (1.75, 2.25)}                   # "about twice": a ratio within these bounds

# Claims with no digit in them. Phrases that must be present in a beat (the honest qualifier), and
# phrasings found false before (tasks/lessons.md L039; review of 2026-12-22) that must not come back.
REQUIRED = {"s1-chain": ["flatters the AI", "at equal false alarms", "sliding the map warned of more"]}
FORBIDDEN = ["every method warns", "every method warned in time", "as well or better", "beat the simple",
             "beats sliding", "warns sooner than sliding"]


def text_ok(fid: str, f: dict) -> bool:
    """The caption text of a fact must say its value."""
    v, t = f["value"], f["text"]
    if v is None:
        return t in ("never", "none")
    if isinstance(v, str):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            import datetime
            d = datetime.date.fromisoformat(v)
            return t == f"{d.day} {d.strftime('%b')}"
        return t == v
    if t in WORD_NUM:
        lo, hi = WORD_NUM[t]
        return lo <= float(v) <= hi
    t = t.rstrip("%")
    dp = len(t.split(".")[1]) if "." in t else 0
    return abs(float(t) - round(float(v), dp)) < 1e-9


def sprite_byte(story_path: Path, spec: dict, frame: int, x: int, y: int) -> int:
    from PIL import Image
    a = np.array(Image.open(story_path.parent.parent / spec["file"]))
    r, c = divmod(frame, spec["cols"])
    return int(a[r * spec["h"] + int(round(y)), c * spec["w"] + int(round(x))])


def check_pictures(s: dict, b: dict, E: dict, data: dict, site: dict) -> None:
    """Each map arrow's label agrees with the picture it points at."""
    panels = {p["id"]: p for p in b["panels"]}
    for a in b["arrows"]:
        if a["panel"] == "chart":
            continue
        p = panels.get(a["panel"]) or (b["panels"][0] if a["panel"] == "*" else None)
        check(p is not None, f"story: beat {b['id']} arrow names panel '{a['panel']}', not in the beat")
        if p is None:
            continue
        lab = a.get("label", "")
        on_site = math.hypot(a["x"] - site["j"], a["y"] - site["i"]) < 0.75
        m = re.fullmatch(r"(\d+) of (\d+)", lab)
        if m:                                              # a share of futures: the picture must show it
            check(p.get("lut") == "prob", f"story: beat {b['id']} '{lab}' points at a panel that is not a share map")
            spec = s["sprites"][p["sprite"]]
            byte = sprite_byte(STORY_PATH, spec, p.get("frame", 0), a["x"], a["y"])
            got = byte / 255 * int(m.group(2))
            check(abs(got - int(m.group(1))) < 0.1,
                  f"story: beat {b['id']} label '{lab}' but the map there shows {got:.2f} of {m.group(2)}")
        if "no heavy rain" in lab:
            check(on_site, f"story: beat {b['id']} '{lab}' is not on the site")
            if p.get("sprite") == "obs" and "frame" in p:
                ser = s["series"]["site"]
                tt = s["sprites"]["obs"]["times"][p["frame"]]
                check(ser["mm_hr"][ser["times"].index(tt)] < HEAVY, f"story: beat {b['id']} '{lab}' but the box has heavy rain at {tt}")
            if p.get("sprite") == "futures":
                check(E["s2.futures_heavy"] == 0 if s["id"] == "4nov" else False,
                      f"story: beat {b['id']} '{lab}' on futures that have heavy rain")
        if "storm cell" in lab:
            k = p["frame"]
            check(s["id"] == "4nov" and E["_s2_v"][k, a["y"], a["x"]] >= HEAVY and E["_s2_dkm"][a["y"], a["x"]] <= 10,
                  f"story: beat {b['id']} storm-cell arrow ({a['x']}, {a['y']}) is not on heavy rain within 10 km")
        times = TIME_RE.findall(lab)
        if times and s["id"] == "27sep":                  # a report's time on a map: the arrow is on its place
            for t in times:
                hit = [r for r in data["cases"]["27sep"]["reports"]
                       if r["time"] == t and math.hypot(r["x"] - a["x"], r["y"] - a["y"]) <= 1.0]
                check(bool(hit), f"story: beat {b['id']} arrow '{lab}' at ({a['x']}, {a['y']}): no {t} report within 1 px")
    if "warnbox" in s["sprites"]:                       # the warning map itself, recomputed from the cache
        from PIL import Image
        spec = s["sprites"]["warnbox"]
        hv = E["_s1_ens"] >= HEAVY
        acc = np.zeros(hv.shape, bool)
        H, W = hv.shape[1:]
        P = np.pad(hv, ((0, 0), (BOX_R, BOX_R), (BOX_R, BOX_R)))
        for di in range(2 * BOX_R + 1):
            for dj in range(2 * BOX_R + 1):
                acc |= P[:, di:di + H, dj:dj + W]
        want = np.round(255 * acc.mean(0)).astype(np.uint8)
        got = np.array(Image.open(STORY_PATH.parent.parent / spec["file"]))
        check(got.shape == want.shape and np.array_equal(got, want), "story: warning map differs from the cache")


STORY_PATH = ROOT / "dashboard" / "data" / "story.json"


def check_story(story: dict, data: dict, index_html: str) -> None:
    print("story")
    F = story["facts"]
    E = expected_facts(data, story)
    for fid, f in F.items():
        check(fid in E, f"story: fact '{fid}' has no recomputation in this checker")
        if fid in E:
            check(same(f["value"], E[fid]), f"story: fact {fid} = {f['value']!r} but the sources give {E[fid]!r}")
        check(text_ok(fid, f), f"story: fact {fid} text '{f['text']}' does not say its value {f['value']!r}")
        check(bool(f.get("source")), f"story: fact {fid} has no source")
    texts = lambda ids: {F[i]["text"] for i in ids if i in F}
    # glossary
    allowed = texts(story.get("words_facts", []))
    for w, d in story["words"].items():
        for t in tokens(d):
            check(t in allowed, f"story: glossary '{w}' states '{t}', not one of its facts")
    # 27 Sep site rain series and first alert, from the archive and the message log
    c27 = data["cases"]["27sep"]
    check(E["_s1_obs_times"] == c27["obs_times"], "story: 27 Sep radar times differ from radar.zarr")
    check(np.allclose(E["_s1_obs_site"], c27["obs_site"], atol=0.051),
          "story: 27 Sep rain at the site (data.json obs_site) differs from radar.zarr")
    for sst in story["storms"]:
        if sst["id"] == "27sep":
            check(np.allclose(sst["series"]["site"]["mm_hr"], E["_s1_obs_site"], atol=0.051),
                  "story: 27 Sep chart series differs from radar.zarr")
    t_log, tp = E["_s1_first_alert_log"]
    check(t_log == F["s1.first_alert"]["value"] and tp,
          f"story: first drain alert on 27 Sep in flood_labels.parquet is {t_log} (Tanjong Pagar: {tp})")
    W, H = story["grid"]["w"], story["grid"]["h"]
    for s in story["storms"]:
        site = s["site"]
        obs = s["sprites"]["obs"]
        if s["id"] == "27sep":
            check(obs["times"] == data["cases"]["27sep"]["obs_times"], "story: 27sep obs times differ from data.json")
            check(obs["file"] == data["cases"]["27sep"]["obs"]["file"], "story: 27sep obs sprite is not data.json's")
        else:
            check(obs["times"] == E["_s2_times"], f"story: {s['id']} obs times {obs['times'][:2]}... differ from the radar archive")
        for b in s["beats"]:
            ids = list(b["facts"]) + [f for c in b.get("chain", []) for f in c["facts"]]
            for fid in ids:
                check(fid in F, f"story: beat {b['id']} lists unknown fact '{fid}'")
            ok = texts(ids)
            check(len(b["caption"].split()) <= 45, f"story: beat {b['id']} caption has {len(b['caption'].split())} words (> 45)")
            check(bool(b.get("sources")), f"story: beat {b['id']} has no sources")
            fields = [("title", b["title"]), ("caption", b["caption"]), ("note", b.get("note", "")), ("time", b["time"])]
            fields += [(f"chain[{n}]", c["time"] + " " + c["what"]) for n, c in enumerate(b.get("chain", []))]
            fields += [(f"arrow label '{a.get('label', '')}'", a.get("label", "")) for a in b["arrows"]]
            for name, txt in fields:
                for t in tokens(txt):
                    check(t in ok, f"story: beat {b['id']} {name} states '{t}', which is not one of its facts")
            for p in b["panels"]:
                lab = p.get("label", "")
                if p.get("sprite") == "obs" and "frame" in p:            # a radar frame: its label time = frame time
                    ft = obs["times"][p["frame"]]
                    for t in TIME_RE.findall(lab):
                        check(t == ft, f"story: beat {b['id']} panel '{lab}' shows frame {p['frame']} = {ft}")
                    lab = TIME_RE.sub(" ", lab)
                for t in tokens(lab):
                    check(t in ok, f"story: beat {b['id']} panel label '{p.get('label')}' states '{t}', not one of its facts")
            for a in b["arrows"]:
                if a["panel"] == "chart":
                    ser = s["series"]["site"]
                    check(a["time"] in ser["times"], f"story: beat {b['id']} chart arrow at {a['time']} is off the chart")
                    if a["time"] in ser["times"]:
                        check(same(a["value"], ser["mm_hr"][ser["times"].index(a["time"])]),
                              f"story: beat {b['id']} chart arrow value {a['value']} != series at {a['time']}")
                    continue
                check(0 <= a["x"] < W and 0 <= a["y"] < H, f"story: beat {b['id']} arrow ({a['x']}, {a['y']}) off the grid")
                if a["panel"] == "*" or a.get("label") in ("flood site", "drain"):
                    check((a["x"], a["y"]) == (site["j"], site["i"]), f"story: beat {b['id']} ring arrow not on the site")
            if s["id"] == "27sep" and b["id"] == "s1-futures":
                fr = sorted(a["frame"] for a in b["arrows"])
                check(fr == E["_s1_heavy_members"], f"story: futures arrows on {fr}, heavy futures are {E['_s1_heavy_members']}")
                for a in b["arrows"]:
                    check(math.hypot(a["x"] - site["j"], a["y"] - site["i"]) <= site["r"] + 0.5,
                          f"story: futures arrow ({a['x']}, {a['y']}) outside the drawn ring (r = {site['r'] + 0.5} px)")
                    val = float(E["_s1_ens"][a["frame"], a["y"], a["x"]])
                    check(val >= HEAVY, f"story: futures arrow on member {a['frame']} ({a['x']}, {a['y']}) is {val:.1f} mm/hr, not heavy")
            check_pictures(s, b, E, data, site)
            txt = " ".join([b["title"], b["caption"], b.get("note", "")] + [c["what"] for c in b.get("chain", [])])
            for ph in REQUIRED.get(b["id"], []):
                check(ph in txt, f"story: beat {b['id']} lacks the required qualifier '{ph}'")
            for ph in FORBIDDEN:
                check(ph not in txt.lower(), f"story: beat {b['id']} says '{ph}', a phrasing known to be false")
            for sent in re.split(r"(?<=[.;:])\s+", txt):          # "who warns first" only beside its false-alarm cost
                if "first more often" in sent or "warns first" in sent:
                    check("false alarm" in sent, f"story: beat {b['id']} says who warns first without the false-alarm "
                                                 f"cost in the same sentence (L039): '{sent}'")
    # static text in <section id="story"> (if the page has any)
    st = section_texts(index_html, ["story"])["story"]
    allt = {f["text"] for f in F.values()} | {t for s in story["storms"] for t in s["sprites"]["obs"]["times"]}
    for t in tokens(st):
        check(t in allt, f"page: #story static text states '{t}', which is not in story.json")


# ── 4: the evidence statements (Phase 3) ────────────────────────────────────
# Their numbers are read from data.json by app.js, but some words are fixed text. Each such
# word must still hold in the results, so a rebuilt results file cannot leave a claim behind.
def check_evidence(data: dict, app_js: str) -> None:
    print("evidence statements")
    T = data["results"].get("test2")
    check(T is not None, "evidence: data.json has no results.test2 (build_dashboard.export_test2)")
    if not T:
        return
    rep = load(T2 / "replication.json")["periods"]
    for per in ("test", "test2"):
        for L in ("30", "60", "90"):
            for k in ("fss2_model", "fss10_model", "uncal_precision"):
                check(abs(T[per][L][k]["value"] - rep[per]["by_lead"][L]["scores"][k]["value"]) < 1e-9,
                      f"evidence: data.json test2.{per}.{L}.{k} differs from replication.json")
    t1, t2 = T["test"], T["test2"]
    v = lambda d, L, k: d[L][k]["value"]
    ci = lambda d, L, k: d[L][k]["ci"]
    claims = [
        ("places rain a little better than the no-change guess", ci(t2, "30", "fss2_diff")[0] > 0,
         "later-weeks 30-min light-rain difference must be clearly above 0"),
        ("Further ahead it does not", all(v(t2, L, "fss2_model") <= v(t2, L, "fss2_pers") for L in ("60", "90")),
         "at 60 and 90 min the AI must not score higher on light rain"),
        ("too close to call", ci(t2, "30", "fss10_diff")[0] < 0 < ci(t2, "30", "fss10_diff")[1],
         "later-weeks 30-min heavy-rain difference range must include 0"),
        ("level or behind further ahead", all(v(t2, L, "fss10_diff") <= 0.005 for L in ("60", "90")),
         "at 60 and 90 min the AI must not be ahead on heavy rain"),
        ("guess scored higher at every lead", all(v(t1, L, "fss10_diff") < 0 for L in ("30", "60", "90")),
         "first test: the no-change guess must be ahead on heavy rain at every lead"),
        ("no better than the simple methods", v(t2, "30", "uncal_precision") - max(v(t2, "30", "extrap_precision"),
                                                                                    v(t2, "30", "naive_precision")) < 0.05,
         "later-weeks warning precision must be within 5 points of the simple methods"),
        ("Heavy rain covers under 1% of the", v(t2, "30", "base_rate") < 0.01, "later-weeks base rate must be under 1%"),
    ]
    for phrase, holds, why in claims:
        check(phrase in app_js, f"evidence: phrase '{phrase}' not found in app.js")
        check(holds, f"evidence: '{phrase}' no longer holds: {why}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--index", type=Path, default=ROOT / "dashboard" / "index.html")
    ap.add_argument("--story", type=Path, default=ROOT / "dashboard" / "data" / "story.json")
    ap.add_argument("--data", type=Path, default=ROOT / "dashboard" / "data" / "data.json")
    ap.add_argument("--app", type=Path, default=ROOT / "dashboard" / "app.js")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Windows consoles default to cp1252
    print(f"index {a.index}\nstory {a.story}\ndata  {a.data}\napp   {a.app}")
    index_html = a.index.read_text(encoding="utf-8")
    data = load(a.data)
    check_intro_and_race(index_html, data, a.app.read_text(encoding="utf-8"))
    global STORY_PATH
    STORY_PATH = a.story
    story = load(a.story)
    check_cine_and_why(index_html, data, story)
    check_story(story, data, index_html)
    check_evidence(data, a.app.read_text(encoding="utf-8"))
    print(f"{PASSED} checks passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
