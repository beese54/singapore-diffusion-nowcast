# Spike W2: is there an earlier sign of small storms? (2026-12-16)

Plan: `tasks/plan_warning_next.md` (W2). Script: `scripts/small_storm_signals.py` (definitions committed in
c9f2623 before any result). Output: `results/test2/small_storm_signals.json`.
Data: data.gov.sg lightning (`scripts/download_lightning.py`, 16 SGT days) and Himawari-9 band 13 for each
day's window only (`data/processed/sat/B13_windows/`).

**Scope.** 15 small-storm days (1–2 drain alerts each), 30 Sep – 14 Dec 2026: 22 alerts and 319 quiet site-days.

## Result: NO for both sources

| | Lightning | Satellite (band 13) |
|---|---|---|
| Sign ≥ 10 min before the radar's heavy rain | **16 of 22 (73%)** [52–90%] | **19 of 22 (86%)** [68–100%] |
| Median lead before the alert | 65 min | 92 min |
| Radar's median lead, same alerts | 21.5 min | 21.5 min |
| Quiet sites where it fired the same day | **98%** [93–100%] | **99.7%** [99–100%] |
| Same, excluding sites where heavy rain fell | 94% | 99% |
| Verdict (≥ 50% earlier AND ≤ 25% of quiet sites) | NO | NO |

## What it means

- Both sources pass the first test easily: there is almost always lightning or cold cloud within 10 km of the
  site an hour or more before the drain alert.
- Both fail the second test completely: on a storm day the same sign appears near almost every sensor site in
  Singapore. A 10 km disc over a window of 2+ hours covers much of an island 50 km wide. The signs say "today
  there are storms around", not "this site floods next".
- So they are day-level signals, not site-level ones. They cannot be turned into a site warning with a simple
  threshold.
- Tighter settings (a smaller radius, a strike-density or cooling-rate threshold, a parallax shift) were not
  fixed in advance. Trying them on these same 15 days would be tuning on the test, so they are left for the
  April work, where they can be chosen on training storms and scored on held-out ones.

## For April

- Put lightning density and band-13 cooling in as model inputs (gridded, every 5–10 min), and let the model
  learn where a storm grows. A fixed rule cannot.
- Lightning is cheap: about 30 pages per day from data.gov.sg, finite history (check the depth at the
  mid-January check-in, todo H7). Download it for the whole radar era before it ages out.
- Satellite fetching runs at about 5–30 s per scan on this laptop depending on free memory. Fetch only the scans
  needed, and cache one file per scan so that a stop loses at most one.
