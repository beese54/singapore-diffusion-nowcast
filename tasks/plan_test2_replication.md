# Plan: second test period (26 Sep – 4 Nov) + rain gauges — for approval

*2026-11-05. Collection mode. Nothing here retrains a model: the models of record are scored, frozen, on radar they
have never seen. The goal is to find out whether the Phase 1/2 verdicts hold beyond one 12-day test period
(LIMITATIONS 6, 7).*

## Why now

- **New radar no model has seen.** The 70 km archive now runs to 5 Nov. Every frame after `SPLIT_TEST_END`
  (25 Sep 23:55 UTC) is already outside all splits (`src/data/radar_dataset.py:68`). That gives about **40 days**, more
  than three times the current test period, and in a different season (inter-monsoon, not Southwest Monsoon).
- **More drain alerts.** §3b scored 23 alerts from 3 storms (18, 22, 27 Sep). Since then there have been 22 more
  FLOOD_RISK alerts on 7 new storm days: 30 Sep, 1, 15, 24, 25 and 28 Oct, and 2 and 4 Nov. **2 Nov is the largest
  storm since 27 Sep:** 11 alerts between 14:18 and 14:59 SGT (Bukit Timah, Novena, Tanjong Pagar).
- **Rain gauges are available and need no collection** (D2, checked today, below).

## What the gauge check found (D2)

- **Source.** data.gov.sg v2 `real-time/api/rainfall?date=YYYY-MM-DD`. It gives a 5-minute total in mm from each of
  89 stations, and its history goes back to at least Jan 2017.
- **Download cost.** A full day is 288 readings, served 25 per page (about 12 pages). Without an API key it returns
  HTTP 429 after about 5 rapid requests and asks for a 10-second wait. At 2.5 s between pages, one day takes about
  45 s, so **22 May – 4 Nov (167 days) takes about 2 h.**
- **No scheduled task needed.** Like Himawari, the gauge data can be downloaded when we need it. Unlike the NEA
  radar, nothing is lost by waiting.
- **First sign that the radar under-reads heavy rain.** On 27 Sep at 11:40 SGT, gauge S201 recorded 14.6 mm in 5 min,
  equal to **175 mm/hr**. The radar product stops at 100 mm/hr (LIMITATIONS 12).
- **Licence.** data.gov.sg publishes under the Singapore Open Data Licence. Its terms must be confirmed before any
  gauge-derived figure is published.

## Pre-registered rules (fixed now, before any scoring)

**The period.** "Test 2" = 2026-09-26 00:00 → 2026-11-04 23:55 UTC, pinned by date as a new `"test2"` split. Its start
is the frame after `SPLIT_TEST_END`. **It is used once, for scoring only.** It is not used to choose thresholds,
checkpoints, rules or members. Every warning rule is the one already in `results/*.json`. After this study, Test 2
counts as seen, so the April 2027 comparisons need their own fresh holdout (e.g. Feb–Mar 2027).

**Models.** These are the models of record: 30 min `ckpt_step_300000`, 60 min `lead60_warm`, 90 min `lead90_warm`.
Baselines are persistence and optical-flow extrapolation (DIS), exactly as already implemented.

**Sampling.** 400 forecast times spread evenly across Test 2, with 8 members each. Test 2 is about 3.3× longer than
Test 1, which used 200. **CIs are a bootstrap over days**, not over forecast times, because one storm spans many
samples (LIMITATIONS 6). Test 1 numbers are re-bootstrapped by day as well, so the two periods compare like for like.

**Verdicts, each written as "holds" / "does not hold":**

| # | Claim from Phase 1/2 | Holds on Test 2 if |
|---|---|---|
| H1 | 30-min ensemble beats persistence | CRPS skill CI > 0 |
| H2 | 30-min places light rain at least as well as persistence | FSS ≥2 mm/hr @ 11.9 km: model − persistence CI includes or exceeds 0 |
| H3 | Heavy rain is not beaten at any lead | FSS ≥10 mm/hr: model − persistence CI does not exceed 0 at any lead (a pass here would be good news, not a failure) |
| H4 | 60-min recalibrated rule (≥2 of 8 ≥ 3 mm/hr) is better than the old rule | CSI difference CI > 0 |
| H5 | Extrapolation is the 60-min heavy-rain warning | Model (H4 rule) − extrapolation CSI CI does not exceed 0 |
| H6 | 30-min heavy-rain warning: right about 1 in 3 | Precision CI covers 0.33 (catch, precision and chance multiple are reported beside it) |
| H7 | Probabilities are under-confident | Observed frequency in the 25–50% bin > 50% |

The outcome is reported whichever way it falls. **A "does not hold" changes the docs, not the model.**

**Context reported beside the verdicts.** This is needed to read Test 2 at all.
- Base rates in Test 2 and Test 1: share of frames raining, share of 2 × 2 km boxes ≥ 10 mm/hr, time of day of heavy
  rain, and storm motion direction.
- Warning counts beside every rate.
- Radar gaps that made issue times impossible. These are skipped and listed, as in the 30 Sep case.

### Amendments (2026-11-05, after approval, before any Test 2 forecast was scored)

1. **Scoring code.** `--split` goes only into `evaluate_probabilistic.py`, which produces the forecasts. Its
   generation also becomes resumable: a checkpoint every 25 forecasts. One new CPU script,
   `scripts/score_test2.py`, computes H1–H7 for **both** periods with the same day bootstrap. It imports the
   existing metric code (CRPS and FSS from `evaluate.py`, box counts from `warning_calibration.py`, DIS from
   `motion.py`) instead of adding `--split` to five scripts. As a check, the scorer must reproduce the recorded
   Test 1 point values first.
2. **H7 unit.** H7 is scored on 2 × 2 km boxes at the 30-min lead. The probability is the share of the 8 futures
   with ≥ 10 mm/hr in the box, and "wet" means observed ≥ 10 mm/hr in the box. H7 holds only if the **CI lower
   bound** is above 0.5. The original claim came from PUB flood-prone points on one storm day (notebook 03), so this
   is a stricter, period-wide test.
3. **Drain sites.** The site rule stays the one §3b used: only alerts the standard geocoder resolves are scored.
   "Junction of X and Y" alerts usually stay unresolved, including 4 of the 11 on 2 Nov. The count is reported.
   Geocoding junctions would also change the 27 Sep site list, so it is a separate, optional sensitivity check.

4. **The drain-alert question and an extrapolation baseline (2026-12-15, proposed; no drain-alert result on the
   new storms has been looked at).** The user's goal is stated as: *can the 30-min model warn at least 30 minutes
   before a PUB drain sensor alerts?* §3b only compared the model with watching the radar. Added to
   `drain_alert_benchmark.py`, all with the existing site box, window, alert list and quiet sites:
   - **Extrapolation warns** = DIS extrapolation (`src/data/motion.motion_forecast`, frames at issue −15 min and
     issue time, the inputs `hybrid_warning.py` uses) moved 35 min ahead has ≥ 10 mm/hr in the 7 × 7 px site box.
     Its lead, "held" and quiet-site counts are computed exactly as the model's.
   - **Warned ≥ 30 min ahead** = the method warned at some usable issue time from alert −120 min to alert −30 min.
   - **Storms scored:** primary = storm days 30 Sep – 4 Nov (not yet looked at). 18, 22 and 27 Sep are reported
     beside them as already seen. Storm days are the unit: CIs bootstrap over days (2,000 resamples), both seeds
     reported, verdicts read on seed 7000 and must point the same way on seed 8000.

   | # | Question | Holds if (primary storms) |
   |---|---|---|
   | D1 | The model warns ≥ 30 min before most drain alerts | Share of alerts warned ≥ 30 min ahead ≥ 0.67 and its CI lower bound ≥ 0.5 |
   | D2 | It warns earlier than watching the radar | Share ≥ 30 min ahead: model − radar, CI > 0 |
   | D3 | It beats plain extrapolation | Share ≥ 30 min ahead: model − extrapolation, CI > 0, **and** the model's quiet-site warnings without heavy rain observed are not more frequent than extrapolation's |
   | D4 | Its warnings are specific enough to act on | Reported, not a verdict: per storm, quiet sensor sites warned without heavy rain observed, model and extrapolation side by side |

   If D3 does not hold, extrapolation is reported as the simpler warning that does the same job, as at 60 min.

5. **Optional extension, needs the user's go: Test 2b drain alerts, 5 Nov – 14 Dec.** Eleven more storm days with
   drain alerts (6 Nov – 11 Dec). About 24 of those alerts (29 Nov – 11 Dec) are not geocoded yet; each needs the
   hand check of S2 before scoring. Same definitions as amendment 4; scored as its own block, not pooled until both
   blocks are read. GPU cost about 1 h more.

6. **Lead-time curve (2026-12-16, exploratory, rule fixed before computing).** The user asked how far below 30 min
   the warning has to drop before most drain alerts are covered. From the per-alert leads already in
   `results/test2/drain_alert_benchmark_seed{7000,8000}.json` (no new forecasts), for X = 60, 55, … 5, 0 min: the share
   of alerts each method warned at least X min ahead. Storms 30 Sep – 14 Dec (both blocks, now both read), CIs over
   storm days. **Sweet spot** = the longest X at which a method meets the D1 bar (share ≥ 0.67, CI lower bound
   ≥ 0.5) on both seeds. Split by storm size = alerts that day (1–2 vs ≥ 3): defined after seeing §7a, so labelled
   exploratory. Not a verdict; nothing is tuned on it.

## Steps

**S0 — Gauges (CPU, ~2 h download, resumable per day).**
- New `scripts/download_gauges.py`. It writes one parquet per day to `data/raw/gauges/`, skips days already on disk,
  and retries on 429 with a backoff. A shutdown loses at most one day.
- New `scripts/gauge_radar_check.py` → `results/gauge_radar_check.json`. It pairs each gauge's 5-min total (× 12 =
  mm/hr) with the radar at that gauge's pixel (3 × 3 mean and max), for gauges inside the 70 km domain.
- It reports bias and hit rate by intensity bin, how often a gauge reads ≥ 100 mm/hr (above the radar's cap), and
  results for the 5 flash-flood times.
- **This answers one question:** is "the model's heavy rain is 5–10× too weak" also partly "the radar's heavy rain is
  too weak"? That affects how flood-relevant the radar target is, and whether a gauge-calibrated target is worth it
  in April.

**S1 — Test 2 split and scoring (GPU, ~1.5–2 h detached).**
- Code changes:
  - Add `SPLIT_TEST2_START/END` and a `"test2"` split to `RadarDataset`.
  - Add `--split {test,test2}` to `evaluate.py`, `evaluate_probabilistic.py`, `warning_skill.py`,
    `warning_calibration.py` (scoring only, no re-fitting) and `hybrid_warning.py`.
  - Cache names carry the split, so a Test 1 cache can never be read for Test 2 (L028).
- Smoke-run each script with `--n-samples 4` first.
- Then one detached `.bat` scores all three leads. It is resumable per lead because each lead writes its own cache.
- Outputs: `results/test2/*.json` (the same schemas as Test 1).
- **Gauge context (not a verdict).** Score the 30-min heavy-rain warning against gauges ≥ 5 mm in 30 min at each
  gauge's box. This is ground truth that does not come from the radar.

**S2 — Drain alerts, 3 storms → 10 (GPU, ~1–2 h detached).**
- Prerequisites:
  - Geocode new labels, check each by hand as on 27 Sep, then commit `geocode_cache.json`.
  - Preprocess radar, then rerun `build_flood_eval_dataset.py`, which the backfill does not do.
- Run `drain_alert_benchmark.py` unchanged in definitions, on both seeds (7000, 8000). Add a per-storm table for all
  10 storm days, and a checkpoint after each alert.
- **New, fixed now: storm-day false alarms.** "Sensor sites" = every location that has ever raised a FLOOD_RISK
  alert (94 alerts so far). On each storm day, for sites that did **not** alert that day, report the share of issue
  times at which the model warned. That gives the precision of the warning on the days it matters, which §3b says it
  cannot show yet.
- 2 Nov caveat: NEA never published 12:50–13:45 SGT, so the first possible 30-min issue time is about 14:15. Leads
  there are capped. They are reported, not dropped.

**S3 — Write-up.**
- RESULTS: a new §7 "Second test period" with the H1–H7 table and the 10-storm drain table. Update §3b.
- LIMITATIONS 6, 7 and 12 updated with what changed.
- README results line, plus `docs/DATA.md` (gauges).
- Dashboard: only if a headline number changes.
- Then lessons and the todo review.

## Effort and order

| Step | Code | Compute | Needs |
|---|---|---|---|
| S0 | 2 small scripts | ~2 h network, CPU | nothing |
| S1 | split + `--split` flag in 5 scripts | ~2 h GPU | nothing |
| S2 | per-storm table, false-alarm metric | ~2 h GPU | geocoding checked by hand |
| S3 | docs | — | S0–S2 |

S0 and S1 can run at the same time. Everything long-running is detached and resumable (the laptop may be shut down).
Each step is one commit. Total is about 1–2 working sessions plus overnight compute.

## Not in scope

- Retraining, the satellite or 240 km re-runs, and any tuning on Test 2: all wait for April.
- Forward gauge collection: not needed, see D2.
