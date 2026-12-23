# Task Checklist

## Phase 2 — publish, dashboard, CorrDiff, heavy-rain data (started 2026-09-27)

> Plan: `tasks/plan_phase2.md` (approved 2026-09-27). **Resume here after a shutdown:**
> the first unchecked item is the next step. Background jobs are listed under "Running".

### Running / scheduled
- 240 km backfill (one-off, ~3 h from 11:52 SGT 27 Sep): `scripts/backfill_240km.bat` -> `logs/backfill_240km.log`. Safe to re-run after a shutdown (skips existing); only the oldest day is lost per day missed.
- 240 km ongoing: added to `SG-Weather Radar Continuous` (every 30 min, --hours 2) and `SG-Weather Radar Scraper` (daily 08:00, --hours 120). Task XML backups: `logs/task_backup_20260927/`.

### New event — 27 Sep 2026 flash flood (out of sample: after the pinned test period)
- [x] Collected: Neo Pee Teck Lane / Pasir Panjang Rd junction, FLASH_FLOOD 11:57 SGT (subsided 12:08), amid 29 flood-risk warnings from 11:05. Site is PUB flood-prone #26. Geocode hand-fixed to the layer's point, cell (63,78)
- [x] Observed (7x7 box): dry to 11:05, 61 mm/hr 11:20, 100 mm/hr 11:30-11:40
- [x] Forecasts `data/processed/eval_cache/case_27sep_lead{30,60,90}.npz`. **30 min: first flag issued 10:35 SGT (P>=10 0.38, persistence dry) = 35 min before rain reached the site, 30 min before PUB's first warning anywhere (11:05), 82 min before the flood report.** Median intensity ~10x low (8-10 vs 61-100). 60 min: one flag (P 0.50) issued 10:35 for 11:40. 90 min: none
- [x] Added as case study (2026-09-30): notebook 02 §7, docs/RESULTS §4 (dashboard explorer already had it). No retraining: one event does not change the training data materially; retrain when months more radar exist (e.g. NE monsoon)

### New event — 30 Sep 2026 flash floods (Riverside Rd 15:13, Neo Tiew Rd 15:38 SGT)
- [x] Labels synced by hand (the 09:00 task ran before the storm), geocoded (cells (5,82), (11,59)), radar preprocessed, flood_eval_dataset rebuilt
- [x] Forecasts `case_30sep_lead{30,60,90}.npz`: **late warning** — first storm flag issued 14:25 (P 0.38), 10-15 min before heavy rain, 48/73 min before the reports; 12:35 flag a false alarm; 13:55-14:15 issues impossible (NEA never published 13:50; case script now skips only affected targets, bff5276). 60/90: none
- [x] Notebook 02 §7, RESULTS §4, dashboard explorer (third case, with a note)
- [ ] Add the 30 Sep events to the §3 / §3b scored tables at the next scripted re-run (Apr 2027)

### New event — 10 Nov 2026 flash flood (West Coast Rd / West Coast Way, 14:35 SGT)
- [x] Labels synced by hand 2026-11-10 (after the 09:00 task), radar preprocessed, flood_eval_dataset rebuilt: flood events 108/108 matched. Geocode hand-fixed to the landmark PUB named (Japanese Kindergarten, 251 West Coast Rd), cell (55,72). Not a PUB flood-prone site
- [x] Observed (7x7 box): dry to 13:45 SGT (box max <= 4 mm/hr), 13.7 at 13:50, then **cell 44-61 mm/hr 13:55-14:20** (box max 85), over by 14:30. Flood reported 14:35, ~15 min after the rain eased. Same afternoon: flood-risk alerts at West Coast Way 14:25, Mackenzie Rd 14:52, Bencoolen St 15:00
- [ ] Optional: `case_study_forecasts.py --start 2026-11-10T05:00 --end 2026-11-10T06:40 --name 10nov` x3 leads (very sudden onset, like 30 Sep: expect a late or missed flag), then notebook 02 §7 / RESULTS §4 / dashboard `CASES`

### New event — 1 Dec 2026 flash flood (junction of Pesawat Drive and Jurong Port Road, 16:03 SGT)
- [x] 2026-12-16 Written up as RESULTS §4 (1 Dec paragraph): junction placed by OSM, 116 m from sensor Jurong Port Rd SD2; gauges S33/S180/S132 47-73 mm, peak 103-108 mm/hr, >= 10 mm/hr from ~15:05; model first warning 14:35/14:15 (59/79 min before the 15:34 drain alert), radar 29, extrapolation 24. Optional case-study charts not made

### H. Data-collection audit (2026-12-11) — `tasks/data_audit.md`
> Read-only audit, findings and numbers in `tasks/data_audit.md` / `results/data_audit.json`
> (`python scripts/audit_collection.py`). **The changes below are proposals: none is approved yet.**
> Healthy: 70 km 95.8% of slots, 240 km 99.9%, zarr in step, the 10 Dec laptop-off gap refilled itself.
> Found: radar ~1/3 of gauge rain (partial data); no frame is ever dry (isolated wet pixels, 4 hotspots);
> 7 flash-flood reports on 5 days; no fetch log; one laptop.
- [ ] H1 Second independent radar collector + offline copy of the raw PNGs. **Deferred by the user 2026-12-23 ("no need backup for now").** Checked that day: the OneDrive app was not running and the files had no sync markers, so the archive is on this laptop only; the OneDrive folder holds ~231 GB, above the free 5 GB plan.
- [x] H2 Fetch log in `scrape_radar.py` (2026-12-23): every attempt appended to `data/raw/fetch_log/radar_<product>_YYYYMM.jsonl` (slot, fetched_at, status, bytes, sha256, NEA Last-Modified; misses logged as non-200). One-off manifests of the existing files: `radar_{70km,240km}_manifest_20261223.jsonl` (fetch time of older files is lost; mtime kept).
- [x] Dashboard redesign Phases 3–4 (2026-12-23): evidence as five statements (`a5fca06`); "Right now in Singapore" live gauge map and the 27 Sep drain diagram (`c323922`).
- [x] Phase 5 live forecast log (2026-12-23, approved by the user: "Yes, set it up"). `scripts/live_nowcast_log.py` every 5 min (task *SG-Weather Live Nowcast*, pythonw, no window): fetches the last hour of radar, reads the gauges, forecasts only when a gauge is wet or the newest image has >= 5 heavy pixels (rain from the sea reaches the radar before any gauge), once per new image; stores bit-packed heavy masks (8 futures + sliding the map) and a JSONL line per tick in `data/processed/live_nowcast/` (gitignored, private). Rules M2/M3/E fixed before scoring. `scripts/live_nowcast_report.py` weekly (task *SG-Weather Live Report*, Mon 09:30): geocode + rebuild the eval table, then lead per alert and false warnings at quiet sites; report to `live_nowcast/reports/`. Checked: PNG-read frames identical to radar.zarr on 3 storm days; a replay of 27 Sep gives sliding-the-map leads equal to the junction benchmark for all 25 alerts; a forced forecast 19.7 s on the GPU in the task's env; a scheduler-started tick exited 0. Like the collectors, both tasks skip while on battery. Judge it only once >= 20 alerts came while it was forecasting.
- [x] H3 = F3: does PUB publish live drain water levels? **No** (owner, 2026-12-20): sensors are built to alert at 90% only, the cost-effective design, so there is no continuous level to collect. Closed; the 90% alert stays the label.
- [ ] H4 After §G S0: calibrate the 33 radar colours against gauges, per radar colour (Pattern L)
- [ ] H5 Noise mask as a derived layer, after checking isolated pixels and the 4 hotspots against gauges
- [ ] H6 Sensor alerts as the main label: PUB sensor-location layer (data.gov.sg collection 1541), alert end times, quiet sensor sites as negatives
- [ ] H7 (re-run 2026-12-20: all three tasks result 0, no missed runs; 70 km 96.0%, 240 km 99.9%; Dec 19/19 full days >= 280 frames; one new gap < 30 min; labels 266, flash-flood days still 5) Mid-Jan check-in: re-run `scripts/audit_collection.py`; re-probe lightning history depth

### D. Heavy-rain data
- [x] D1a Probe NEA 240 km product: 5-min, 480x480 RGBA PNG ~45 KB, **served ~30 days back** (70 km: ~7 d). ~13 MB/day.
- [x] D1b `scrape_radar.py --product 240km` -> `data/raw/radar_240km/` (70 km default unchanged)
- [x] D1c Scheduled collection + verified a task run under the conda env (result 0, 12 files for its 2 h window)
- [x] D1d Backfill complete (27 Sep 15:08: 8,735 saved; 169 slots never published upstream)
- [x] D1e (2026-09-28) 240 km gap alert in `check_radar_gaps.py` (own 29-d retention, upstream probe, flags gaps older than the 120 h catch-up); colour legend = same 33 colours; georeferenced by `scripts/georef_240km.py`: 480x480 km, 1 km px, lon 101.818-106.130, lat -0.835-3.506 (corr 0.95, basemap cross-check) -> constants in preprocess_radar.py
- [x] D2 Rain-gauge API history depth (2026-11-05): data.gov.sg v2 `real-time/api/rainfall?date=` serves 5-min totals, 89 stations, back to >=2017; 25 readings/page, 429 after ~5 fast calls without a key (~45 s/day paced). **No collection needed** — download on demand. 27 Sep S201: 14.6 mm/5 min = 175 mm/hr (radar caps at 100)

### G. Second test period + gauges (plan `tasks/plan_test2_replication.md`, approved 2026-11-05)
> **OVERNIGHT RUN 2026-12-15 23:45 SGT** (user approved amendments 4 + 5 and an unattended run, then slept).
> Runner `scripts/run_overnight_test2.py` (pid 28504, detached): lead60 (resumed 200/400) -> lead90 -> drain
> benchmark seeds 7000/8000 to 14 Dec -> `score_drain_d.py` (D1-D4) -> `score_test2.py` (H1-H7). Waits for
> 5.5 GB free commit, stops a step below 0.5 GB and resumes it. Check: `python scripts/run_overnight_test2.py --status`
> (log `logs/overnight/runner.log`, per-step `logs/overnight/<step>.out`). Re-launch after a stop is safe (skips
> `.done` steps). Estimate ~3-4 h GPU. Already done today: gauges S0 complete (radar 30-min totals 0.37 of gauge,
> 53% of gauge heavy rain seen by radar; `results/gauge_radar_check.json`); OneMap geocoding now 401 Unauthorized
> (12 alerts filled by same-road copy / OSM hand check, commit de3d5e0) -- the daily geocoder needs a fix or token.
> **DONE 2026-12-16 02:44** (no stops; helper watchers were reaped for low memory, the runner was not). Written up in
> RESULTS §7. D1 no (0.50 primary / 0.64 extension, warned >= 30 min ahead), D2 fragile/no, D3 no (extrapolation as
> good, 2-3x fewer quiet-site false warnings). H1-H5 hold on Test 2, H6 fails (precision 0.19), H7 fails.
> **Still open (S3):** LIMITATIONS 6/7/12, README results line, dashboard (§3b headline changed), DATA (gauges);
> fix the daily geocoder (OneMap 401).
> **RESUME HERE (paused 2026-11-05 12:15).** Both jobs were stopped by Claude Code because the laptop ran out of
> memory (commit ~38.7/42.8 GB: VS Code ~5 GB, Chrome ~3 GB, WSL ~2 GB, the CUDA job ~5 GB). Nothing failed and
> nothing was lost beyond the checkpoints:
> - Test 2 forecasts: 30 min **done** (`eval_cache/ens_nowcaster_..._n400_m8_test2.npz`); 60 min **200/400**
>   (`..._test2.ens.partial.npz`, resumes there); 90 min, drain benchmark x2 seeds, scorer **not started**. ~1.5 h GPU.
> - Gauges: 131/167 days (22 May – 30 Sep) in `data/raw/gauges/`; ~35 days (~20 min) left.
> - Uncommitted partial outputs, regenerated by the runs: `results/test2/replication.json` (Test 1 only, from the
>   scorer validation run), `results/gauge_radar_check.json` (27 days only).
>
> **To resume:** free memory first (close VS Code/Chrome windows; `wsl --shutdown` if WSL is not in use), then
> re-launch both (each resumes):
> `start "" /B scripts\run_test2.bat` (-> `logs/test2.log`) and
> `python -W ignore -u scripts/download_gauges.py --start 2026-05-22 --end 2026-11-04 >> logs/gauges_download.log`.
> After both finish: `python scripts/gauge_radar_check.py`, then read `results/test2/replication.json` (H1–H7) and
> `results/test2/drain_alert_benchmark_seed{7000,8000}.json`, then S3 write-up.
>
> **Verified so far:** the scorer reproduces every recorded Test 1 number exactly (CRPS 0.384/0.422/0.413, FSS diffs,
> 60-min CSI cal 0.112 / extrap 0.100, 30-min precision 0.323); the extended drain benchmark reproduces §3b exactly
> on the 3 original storms. Early (not final): H7 (under-confidence) already **fails on Test 1** at box level (25–50%
> bin wet 28% of the time); radar reads ~1/3 of the gauge rain at every intensity (27 days, timing aligned at lag 0);
> on 22 and 27 Sep every warned sensor site without a drain alert did get heavy rain.
- [ ] S0 gauge download (22 May – 4 Nov) + `scripts/gauge_radar_check.py` (written; partial-data run: timing aligned at lag 0, radar ~1/3 of gauge at all intensities — wait for full data)
- [ ] S1 `test2` split (26 Sep – 4 Nov UTC) + resumable `--split` in evaluate_probabilistic.py (smoke + resume tested); `scripts/score_test2.py` reproduces every recorded Test 1 number exactly -> H1–H7
- [ ] S2 drain benchmark: gap-tolerant issue times + quiet-site false alarms (geocoder as in §3b; junctions unresolved, see plan amendment 3)
- [x] S3 RESULTS §7, §3b, LIMITATIONS (1, 4, 6, 7, 11, 12), README (status + results bullet + roadmap), DATA (gauges, lightning, PUB sensors, OSM), dashboard text (2026-12-16). Dashboard screenshots in docs/img/dashboard/ still show the old text; the live site updates only after a push
- [x] D3 Stage 7 Step 1 spike (2026-09-28): **NO-GO** — wide-view extrapolation catches no more incoming heavy rain than the 70 km footprint (results/spike_240km.json). Side finding: DIS extrapolation beats the 60-min model on heavy rain -> next candidate: motion-aware input (needs a plan). Satellite next for initiation.
- [x] Motion input for the 60-min model (2026-09-29): **DO NOT KEEP** — light rain better, heavy rain worse vs control; plain extrapolation beats every model on 60-min heavy-rain warnings (results/motion_input.json). Next candidates: hybrid warning (extrapolation + model) or heavy-rain probability calibration; satellite.
- [x] Heavy-rain warning calibration + hybrid 60-min warning (2026-09-29): 60-min calibrated rule (>=2 of 8 >= 3 mm/hr) **ADOPTED** vs the old rule (CSI 0.023 -> 0.112; fragile on a second seed set); 30/90 not adopted. Hybrid does **not** beat extrapolation on CSI -> **extrapolation alone is the 60-min heavy-rain warning**. Verdicts in `tasks/plan_hybrid_calibration.md`. Docs updated (RESULTS §2b + tried-list, README roadmap/scorecard, dashboard note).
- [x] Satellite Step 1 spike (2026-09-29): **GO (weak)**. Himawari cold-cloud rule + extrapolation at 60 min: incoming catch +28 pts [+7, +45], CSI -0.013 [-0.031, +0.018], but 5x warnings and precision 18% -> 9%; initiation barely caught (L036). Parallax ~16 km W, 6 km S. results/satellite_spike.json.
- [x] Satellite Step 2A (2026-09-30): **DO NOT KEEP**. At matched warning volume, the radar+satellite classifier's CSI is 0.021 vs extrapolation's 0.093 (L_RS-E CSI -0.072 [-0.112,-0.005]). Hour-of-day features made both classifiers warn in the morning while the test storms came in the afternoon (L037). Post-hoc, without the hour features: satellite adds +0.000 [-0.023,+0.024] over radar, and neither beats extrapolation. Extrapolation stays the 60-min warning. Step 2B/3 not run. Satellite paused until a longer record (NE Monsoon). Verdict in `tasks/plan_satellite_step2.md`; results/satellite_warning{,_posthoc}.json.

> **RESUME HERE — COLLECTION MODE (since 2026-09-30).** Wrap-up done and pushed: 30 Sep case study, satellite
> results + "negative results are data-limited" in README/RESULTS/LIMITATIONS/LESSONS, dashboard rebuilt and checked.
> Nothing is running; the scheduled tasks collect by themselves.
> **While collecting (Oct 2026 – Mar 2027):**
> - Laptop on (and online) at least every ~6 days: NEA keeps only ~7 days of the 70 km radar (240 km: ~30 days).
> - Monthly: `python scripts/check_radar_gaps.py --status`; `python scripts/collect_flood_labels.py --status`.
> - After a notable flash flood (optional): sync labels, geocode, preprocess, rebuild eval dataset, then
>   `case_study_forecasts.py --name <ddmon>` x3 leads + notebook 02 §7 / RESULTS §4 / dashboard `CASES`.
> - Himawari needs no collection (NOAA public archive; download when needed).
> **Mid-Jan 2027 (optional check-in):** data health, flood-label count, any case studies.
> **~Apr 2027 (resume):** retrain on both seasons (new split pinned by date), re-run the scripted comparisons
> (motion input, calibration/hybrid, 240 km, satellite without clock features — L037), add the 30 Sep and later events
> to RESULTS §3/§3b, start F2 (per-location drain-alert model) if enough alerts. Still pending for the user: the
> LinkedIn post (content/linkedin_post_phase1.md).

### A. Repo hygiene & docs
- [x] A1 cleanup: portable launchers, results/ablations/ (+README), docs/history/, spec wording, per-lead eval output (5c1a431). ERA5 tmp files KEPT: they are download_era5.py's cache (17 MB, gitignored)
- [x] C0 LaunchPad brief rewritten with verified facts; June package -> docs/history/launchpad_2026-06/. **User action: apply for the PhysicsNeMo lab**
- [x] A2 README.md (results table, mermaid diagram, repo map, NEA notice, roadmap)
- [x] A3 docs/ METHODS, RESULTS, LIMITATIONS, LESSONS, REPRODUCE, DATA + docs/img. Every command in REPRODUCE was run; all numbers read from results/*.json; links checked
- [x] A4 LICENSE (MIT, holder "beese54" — user may change to real name) + CC BY 4.0 docs note + CITATION.cff

### B. Dashboard (static, GitHub Pages)
- [x] B0 `scripts/build_dashboard.py` data export (greyscale sprites, 4.7 MB; results read from results/*.json)
- [x] B1-B7 hero loop, denoising player, explorer (27 & 22 Sep, 30/60/90, flood-prone overlay, site chart), evidence, live timeline, limits; verified in Chrome (dark/light, 390 px, controls, no console errors) — see dashboard/README.md
- [x] B8 240 km loop added (19 frames, 22 Sep 14:30-17:30 SGT; caption states it is not yet georeferenced); failed sprite loads now retry
- [x] Pages workflow `.github/workflows/pages.yml` (activates at publish)

### E. LinkedIn
- [x] E1 screenshots via the Chrome extension -> docs/img/linkedin/ (hero 22 Sep peak, explorer 27 Sep first warning, noise-to-rain); GIF `27sep_nowcast.gif` built in Python (`scripts/make_social_gif.py`) — a browser GIF export would need a download
- [x] E1b screenshots re-taken after the plain-language rewrite -> docs/img/dashboard/1..6 (README gallery + post); outdated docs/img/linkedin/*.jpg removed; post rewritten as prose
- [x] E2 post draft `content/linkedin_post_phase1.md` (gitignored): V1 short, V2 full, first comment, alt text, claim-by-claim truth check. **User posts it**; URLs filled in after publishing

### Publish
- [x] A5 published 2026-09-27: https://github.com/beese54/singapore-diffusion-nowcast (public), dashboard https://beese54.github.io/singapore-diffusion-nowcast/ via GitHub Actions Pages.
  Gate: 0/7 secret values and 0 key-format hits in 79 commits; history rewritten (user choice) to the GitHub no-reply email with the Windows username scrubbed (backup: checkpoints/pre-rewrite-2026-09-27.bundle); re-scanned the published clone: clean. Live site rendered headless: 14 canvases, correct verdict. Needed `gh auth refresh -s workflow` (done by user).
- [ ] USER: post on LinkedIn (content/linkedin_post_phase1.md, links filled; images docs/img/linkedin/)
- [x] ~~USER: apply for NVIDIA LaunchPad~~ dropped 2026-09-27: console needs an enterprise sign-in; hosted CorrDiff NIM deprecated. Spike runs locally.

### F. Flood-response layer (from the user, 2026-09-27)
- [x] F1 "minutes ahead of PUB's drain sensor" benchmark (2026-09-28): `scripts/drain_alert_benchmark.py` -> 23/23 out-of-sample drain alerts warned, median lead 63-68 min, median head start over the radar positive in 3/3 storms (10-43 min, 2 seeds); first-warning minute varies ~10 min by seed. docs/RESULTS.md §3b
- [ ] F2 per-location P(drain alert | forecast rain) once enough alerts accumulate (months)
- [x] F3 check whether PUB's public water-level page can be used for continuous levels: no, see H3 (2026-12-20)

### C. CorrDiff
- [ ] C1 ERA5 2026-05..09 download RUNNING (started 2026-09-27 ~20:30 SGT): `scripts/download_era5_corrdiff.bat` -> `logs/era5_corrdiff.log`, store `data/raw/era5/era5_corrdiff_2026.zarr`; resumable (re-run the .bat after a shutdown)
- [x] C2 CorrDiff regression spike DONE 2026-09-27: **NO-GO** (RMSE tie with ERA5 and with always-zero; never reaches 1 mm/hr). Real signal: island-rain timing correlation 0.64 vs ERA5 0.22 (diff CI [+0.02, +0.66]). No cloud spend. See tasks/spike_corrdiff.md
- [x] C3 ERA5 conditioning DONE 2026-09-28: **DO NOT KEEP** (env vs control: FSS≥10 −0.076, catch −0.029, CIs below 0). Control itself worse than base (fine-tune LR restart, L032). Model of record unchanged; option kept default-off. See plan_era5_conditioning.md, L032/L033.
- [x] Recovered 141 missing slots for 22 Sep (laptop off 06:15–17:55 SGT); coverage now 241/241
- [x] Measured NEA retention: ~6.5–7 d (-156h served, -168h 404) — this is the real safe laptop-off window
- [x] Verified no colorbar/legend leak in the decode (4 independent checks; `UNKNOWN_COLOURS` empty over 937k px + 400 random frames). The sustained 84.7–100 mm/hr was real: 22 Sep exceeded 99.98% of archive frames by area ≥60 mm/hr
- [x] Rebuilt `flood_eval_dataset.parquet` after the backfill — matched flood events 46/48 → **48/48** (lesson L014)

### Gap alerting — `scripts/check_radar_gaps.py`
- [x] Severity keyed to **verified** recoverability, not gap existence: CRITICAL (recoverable+aging, or overlaps a flood label) / WARN (recent; zarr behind PNGs) / INFO (past retention, or never published upstream — suppressed forever)
- [x] `probe_upstream()` confirms NEA actually serves a gap before paging — added after the first live run printed CRITICAL for 4 frames that all 404'd (lesson L015)
- [x] Mirrors `check_flash_flood.py`: durable flag (`checkpoints/RADAR_GAP_ALERT.flag`) + best-effort toast + JSON dedup state; CRITICAL re-pages at most every 24h
- [x] `tasks/repro/gap_alert_tiers_repro.py` — **7/7 tiers verified**
- [x] Live end-to-end: real WARN (zarr 9 frames behind) fired with flag+toast → printed runbook cleared it → next run silent
- [x] Registered as 5th action on `\SG-Weather\SG-Weather Telegram Labels` (daily 09:00 SGT, conda `sg-weather`; deps confirmed present). Task backed up before edit; verified Ready, 1 trigger, 5 actions
- [ ] Consider collapsing the 332 known-unrecoverable gaps into a single suppressed record (state file is currently one id per gap)

### Stage 4 unblocked + launched
- [x] Found the blocker stale: "until 90-day archive (~late Aug 2026)" had been satisfied ~1 month (archive 123 d / 33,102 frames) — lesson L013
- [x] Fixed `num_workers` default 2 → 0: `RadarDataset` is 3.45 GB in RAM and Windows spawn cannot pickle it (crashed `OSError 22`/truncated pickle; worked in June at 1.21 GB). `num_workers>0` now raises with the real reason
- [x] Measured throughput: **132 ms/step (7.56 steps/s)** → 300k steps ≈ 11 h on RTX 4060
- [x] Confirmed today's floods sit at index 33,058 → **TEST** split (clean holdout), 139 usable 22-Sep samples; contiguity passes only because of the backfill
- [x] Launched real run: `python train.py --max-steps 300000 --batch-size 4 --num-workers 0` → `logs/nowcaster_train.log`
- [ ] Score the run against the 139 usable 22-Sep test samples (needs Stage 5 tasks 5.1/5.2/5.3 — `evaluate.py` does radar-vs-radar FSS/CRPS only and never reads flood labels)
- [ ] Proper fix: lazy/memmap reads in `RadarDataset` so workers become usable again as the archive grows


## Georeference + colour-mapping correction, full re-ingest (2026-08-11) — tasks 3.7 / 3.8

> Approved scope: tasks 3.7 and 3.8. Diagnosis found 3.7 understated, 3.8's premise wrong,
> and a third defect. Ran under Pattern L (Data Migration): expand → migrate → contract, with
> validation queries declared before execution. Full ledger in `docs/history/migration_plan.md`.

**What was actually wrong** (all four verified by reproduction, not inspection):
1. Crop constants written for a 480×480 composite; images are 217×120, so the guard clamped
   to the **bottom-right corner** and bilinear-upsampled it. lat/lon coords were fiction.
2. Bilinear resampling of a **banded** field manufactured rain (9 → 7,302 distinct values;
   nonzero 68.5% → 95.8%). **This, not alpha, was the "phantom drizzle ≤4 mm/hr floor."**
3. Nearest-RGB matching against 11 anchors vs NEA's **33 real colours** → 8/33 non-monotonic.
4. Alpha drop: harmless in practice (binary alpha, transparent RGB = black = 0 mm/hr).
   **Task 3.8's stated cause was wrong** — these PNGs contain no basemap at all.

- [x] Colour ramp ordering derived from the archive by three independent, agreeing methods
      (distance-transform depth, spatial-adjacency graph walk, RGB continuity); values
      log-uniform 0.5–100 mm/hr = 0.719 dBR/band, justified by the product being dBR
- [x] `preprocess_radar.py`: exact-match 33-colour LUT (unknown colours counted, never
      snapped), explicit alpha mask, crop + resize deleted, native 120×217 grid from verified
      bounds, `--rebuild PATH`; `ensure_sorted_archive()` parameterised by store
- [x] `geocode_flood_labels.py --reindex`: recomputes cell indices from cached lat/lon
      **without** re-resolving (protects the 4 hand-curated entries, incl. KPE from 2c4957d)
- [x] Dry run: `radar_v2.zarr` built from 21,005 PNGs in 13 s; **9/9 validation checks passed**
- [x] Cutover gated on explicit approval; writers paused for the rename, old store retained
- [x] Derived artifacts rebuilt: `radar_stats.json` (n=21,005 vs stale n=2,357 from Jun 5),
      geocode cache re-indexed (18 entries), `flood_eval_dataset.parquet`
- [x] Verified: 0 NaN · strictly increasing · PNG/zarr in exact sync · preprocess idempotent
      (21,005 skipped, 0 errors) · scheduled chain appended 5 frames, LastTaskResult 0 ·
      100-step training smoke test passed on 120×217 (loss 0.4313, stage flag withheld)
- [x] DoD Stage 3 colour + georeference criteria now checkable and checked; tracker synced;
      lessons L011 (silent clamp) and L012 (banded fields) written

### Review
- **The decisive result is check 9.** Rain within ~1.5 km of a geocoded flood cell at event
  time went from **19% of events (median peak 0.00 mm/hr) to 100% (median peak 51.6 mm/hr)**.
  That is the physical proof the new georeferencing is right, and it is the acceptance gate
  L009 demands — no bounds claim was trusted on documentation alone.
- **This closes L008.** "Flood cells show 0 mm/hr" was never warning semantics. L009 fixed the
  timezone half in July; this crop bug was the other half. L008's caveat can now be resolved:
  Stage 5 has real spatial signal, which unblocks the design of task 5.5.
- **Two approved tasks, and one of them was aimed at the wrong thing.** 3.8 had a plausible,
  documented, month-old diagnosis that turned out to be false — the fix it asked for would
  have changed nothing. Reproducing the symptom before implementing the approved fix is what
  caught it. Same failure mode as L008→L009: a plausible story that explains the evidence is
  not the same as the cause.
- Stage 3 day count is unaffected (81/90, ETA 2026-08-20) — PNGs are the source of truth and
  were never touched. Stage 4 will now train on correctly georeferenced, lossless data.
- **Open:** `radar.zarr.old` (74 MB) is retained pending a soak-period contract gate — delete
  it only after Stage 4 has trained successfully on the new archive.
- **Note:** the "▶ RESUME HERE (saved 2026-06-17)" block below is stale (references 26/90 days
  and the Preprocess task deleted in July). Left as-is, superseded by newer sections.

---

## Blank-frame root cause + 24h-off collection guarantee (2026-07-18, session 2)

> Approved scope: the two Stage 3 follow-ups + ensure collection survives laptop-off up to 1 day.
> DIAGNOSIS OVERTURNED THE JUL-18-MORNING THEORY: blanks are NOT NEA outages and NOT tiny PNGs.
> Evidence: (E1) 66 NaN frames have full-size rainy PNGs, all 862 have PNGs on disk; (E2) 10,900
> tiny PNGs are normal no-rain basemap frames, 9,975 of them valid in zarr; (E3) NaN runs align
> with zarr chunk boundaries and shutdown/travel windows. Mechanism: interrupted/racing appends
> commit timestamps to the time axis without writing their rain_rate rows -> zarr serves
> fill_value=NaN; skip-logic then treats them as done forever. (E4) wake race confirmed: PNG
> downloaded 08:50:55, preprocess globbed at 08:50:12. NEA retention probed: >=120h (all 200s).

- [x] `heal_blank_frames()` in preprocess_radar.py: in-place row recovery from PNGs, grouped
      region writes; auto-runs every preprocess; `--heal` flag. Verified in conda env too
      (zarr 3.1.6 open r+ ok)
- [x] Heal run: all 862 recovered, 0 no-PNG, 0 failed. 4.8 repro re-run: 0 all-NaN frames
      archive-wide, 0 NaN samples in any split; train 8677 -> 9344 samples (+667 recovered)
- [x] Scheduled tasks rewired: Scraper --hours 120 + preprocess chained as action 2, PT2H;
      standalone Preprocess task deleted. scrape_radar.py: PNG-magic validation replaces
      '>280 bytes' (275b no-rain frames were silently rejected)
- [x] Bonus: retention edge probed (~Jul 11-12 = 6-7 days; Jul 8 404) -> one-time
      `--hours 168` backfill launched to recover Jul 12-13 frames lost to the old 25h window
- [x] One-time 168h backfill: 274 frames recovered, 1740 skipped, 3 errors (retention edge,
      early Jul 11). Jul 12/13 now 288/288 on disk
- [x] E2E verified: triggered rewired Scraper task -> chain ran scrape+preprocess, LastResult 0;
      zarr 13,556 -> 14,009 frames, current through 2026-07-18 02:05 UTC, strictly increasing,
      0 NaN; zarr day counts Jul 11/12/13/17 = 286/288/288/287
- [x] Tracker + memory sync (laptop-off constraint now "up to 1 day" — memory updated); commits
- [x] REPORTED to user + tracked as tasks 3.7/3.8 (Pending, awaiting approval): (a) NEA images
      are 217x120 px (uniform since May 22) but crop constants assume 480x480 -> grid
      georeferencing + geocoded cells need calibration; (b) conversion drops RGBA alpha ->
      basemap colours map to phantom drizzle (<=~4 mm/hr floor archive-wide); fix = alpha
      masking + full re-ingest (lossless, all PNGs on disk)

### Review
- Diagnosis discipline paid off: the morning's "NEA outage" theory (already written into the
  tracker) was falsified by forensics before any code was built on it. Blank frames were
  write-path corruption; the data was never lost, only unread.
- Recovery totals: 862 zarr frames healed in place + 274 PNGs re-fetched from NEA; archive
  14,009 frames, 0 NaN, all low travel-days (Jun 21/28/30, Jul 7/9/12/13) partially or fully
  restored where retention allowed.
- Collection now survives laptop-off up to ~5 days (user needs 1): 120h daily backfill window
  vs ~6-7 day NEA retention, StartWhenAvailable wake catch-up, sequential scrape->preprocess
  chain (no wake race), self-healing ingest, PNG-magic response validation.
- Follow-ups live in tracker tasks 3.7 (georeference calibration) and 3.8 (alpha-aware
  conversion) — both awaiting user approval since they change data semantics project-wide.

---

## Task 4.8 — NaN-aware sample filtering in RadarDataset (2026-07-18)

> Approved scope: update tracker for the blank-frame audit, add task 4.8, implement the filter.
> Defect: radar.zarr holds all-NaN frames at *valid* timestamps (174 in the last 7 days alone;
> multi-hour runs Jul 11/13/17). The 4.7 gap filter only checks time-step contiguity, so windows
> containing blank frames pass into training and would poison the loss. `compute_stats` would
> also return NaN today (plain mean/std; current stats file predates the blank frames).

- [x] Phase 0 — repro `tasks/repro/nan_samples_repro.py`: archive is perfectly bimodal —
      862 all-NaN frames, 0 partial-NaN → validity rule = any-NaN. Pre-fix poisoned samples:
      train 659/9344, val 130/1020, test 107/1045 (896 total passing the 4.7 gap filter)
- [x] Phase 3 — fix in `src/data/radar_dataset.py`: `frame_bad` mask + `bad_cumsum` window
      check over full span [t-ctx, t+offset] (symmetric with `_contiguous`); `compute_stats`
      → nanmean/nanstd/nanmax. radar_stats.json (Jun 5, pre-blanks) deliberately untouched
- [x] Phase 4 — repro post-fix: 0 NaN samples in all splits; drops train 667 / val 130 /
      test 109 (extras vs Phase 0 = conservative full-span rule catching unread mid-window blanks)
- [x] Phase 5 — regression sweep passed: default train init (oversample=3, len 11641),
      __getitem__ finite (6,190,220)/(1,190,220), denormalise round-trip ok, compute_stats
      finite to scratch path; diff touches only Phase-3-justified lines
- [x] Tracker: task 4.8 Complete, Stage 3 QC escalation noted (862 blanks, coverage
      overstatement, open root-cause item), Stage 5 collector verified, last_updated 2026-07-18
- [x] Commits: (1) fix(data) NaN-aware filter, (2) chore tracker sync

### Review
- Mechanism: blank scrapes → all-NaN frames at valid timestamps → pass 4.7 contiguity check
  → log1p(NaN) flows into loss. Fix removes poisoned windows from the index list (O(1)/sample
  via prefix sums); proven by exhaustive post-fix scan of every surviving sample, not masking.
- Open follow-ups (tracked in Stage 3 notes): diagnose multi-hour blank-scrape runs
  (NEA outage vs scraper saving placeholder); consider ingest-side skip + --repair so blanks
  become time gaps at the source. No formal tests/ suite yet — repro script is the durable check.

---

## ▶ RESUME HERE  (saved 2026-06-17)

**Project state:** Stages 0–2 done. Stage 3 (radar archive) is the gate — **26/90 days**, target ~Aug 20 2026. Stages 4 (training) & 6 (LaunchPad) blocked on it. Stage 5 (eval) plumbing largely built.

**Everything runs itself — nothing to babysit.** 4 Windows scheduled tasks under `\SG-Weather\` are all Ready/healthy:
- Radar Continuous (scrape PNGs, 30 min) · Radar Scraper (daily backfill) · **Radar Preprocess (daily 08:00, PNG→zarr)** · Telegram Labels (daily 09:00)
- As of save: 5,722 PNGs, `radar.zarr` current to 2026-06-17 07:06, 12 flood labels (3 FLOOD_RISK / 9 RAIN_WARNING).

**When you come back, pick any of these (all unblocked):**
1. Quick health check: `python scripts/status.py` (or per-task: `--status` on collect_flood_labels / build_flood_eval_dataset / geocode_flood_labels).
2. Geocode the flood-label *location strings* if new flood events arrived: `python scripts/geocode_flood_labels.py` then `python scripts/build_flood_eval_dataset.py`.
3. Optional de-risking before Aug training: re-run the Stage 4 smoke test (`python train.py --smoke training.max_steps=100 training.batch_size=2 training.num_workers=0`).

**Open decisions (deferred, not forgotten):**
- Task 5.5 — wire `flood_eval_dataset.parquet` into `evaluate.py`. HELD until Stage 5: spatial signal is weak today (only FLOOD_RISK warnings, 0 FLASH_FLOOD; rain not at flood cells — see L008). Needs real flood events + lead-time-aware design.

**Nothing is in a broken/half-done state.** See `lessons.md` L004–L008 for gotchas (smoke-test guard, lstrip prefix bug, dual python env, radar=UTC, FLOOD_RISK≠rain).

---

## Stage 0 — Environment Setup ✅
- [x] Run `init.sh` to create conda environment `sg-weather`
- [x] Copy `.env.example` → `.env` and fill in `NGC_API_KEY`, `NVIDIA_API_KEY`
- [x] Configure `~/.cdsapirc` with CDS credentials
- [x] Verify: `python -c "import torch; print(torch.cuda.is_available())"` → True
- [x] Verify: `python -c "import earth2studio; import physicsnemo"` → no error
- [x] `checkpoints/stage0_complete.flag` exists

## Stage 1 — ERA5 Data Download ✅
- [x] `python scripts/download_era5.py`  → singapore_2022.zarr + singapore_2023.zarr complete
- [x] `python scripts/validate_era5.py`  → 0 missing timestamps
- [x] `checkpoints/stage1_complete.flag` exists

## Stage 2 — PrecipitationAFNO Baseline Inference ✅
> Note: CorrDiff NIM was blocked (self-hosted only, Taiwan domain). Replaced with PrecipitationAFNO
> via WB2ERA5 (global ERA5 from WeatherBench2 / Google Cloud). Output is 0.25° — a coarse baseline,
> not the primary deliverable.
- [x] `python scripts/run_precipitation_afno.py --dry-run`  → prints config, no fetch
- [x] `python scripts/run_precipitation_afno.py`  → 10 hindcast timestamps over 3 rain events
- [x] NetCDF outputs in `data/stage2/` (max tp 0.11–0.24 mm / 6h per SG grid cell)
- [x] `checkpoints/stage2_complete.flag` exists
- [x] Run `notebooks/01_corrdiff_evaluation.ipynb` (updated to use stage2 NetCDFs — PrecipitationAFNO, 10 timestamps)

## Stage 3 — Radar Archive (Auto-collecting)
- [x] Windows Task Scheduler running `scrape_radar.py` every 5 min
- [x] Archive started 2026-05-22; 2,546 PNGs as of 2026-06-05 (15/90 days)
- [x] `python scripts/preprocess_radar.py` — run 2026-06-05; 2,546 timestamps in radar.zarr (first: 2026-05-22 01:55, last: 2026-06-05 07:15); bug fixed (encoding= on append mode)
- [x] `python scripts/preprocess_radar.py` — run 2026-06-10; 4,009 timestamps in radar.zarr (first: 2026-05-22 01:55, last: 2026-06-10 12:00, 20/90 days); fixed safe_chunks=False on append path
- [x] `python scripts/preprocess_radar.py` — run 2026-06-16; +844 frames → 5,605 timestamps (last: 2026-06-16 12:25, 26/90 days); run periodically to append new PNGs (idempotent)
- [x] AUTOMATED 2026-06-17: scheduled task `\SG-Weather\SG-Weather Radar Preprocess` runs preprocess_radar.py daily 08:00 SGT (conda sg-weather python; battery-allowed + StartWhenAvailable for travel). Test-triggered → result 0, zarr updated. radar.zarr now stays current without manual runs.
- [x] `python scripts/validate_dataset.py` — run 2026-06-16; 23.5% overall gap rate, but ~1,500/1,722 missing slots are the May 22–28 scheduler ramp-up + in-progress current day. Steady state (May 29–Jun 14) has ≥240 frames/day → healthy. Fixed cp1252 UnicodeEncodeError (≥ → >=).
- [x] Archive ≥ 90 days — reached ~2026-08-20; **123 days** as of 2026-09-22
- [x] `checkpoints/stage3_complete.flag` — written 2026-09-22

## Stage 4 — Nowcaster Training
> UNBLOCKED 2026-09-22 (gate had been clear ~1 month — see lesson L013). Full run in progress.
> Smoke-test command is now: `python train.py --smoke training.max_steps=100 training.batch_size=2 training.num_workers=0`
- [x] Smoke-test — run 2026-06-16. PASSED: no OOM on RTX 4060 (7GB), 25.8M params, loss 1.12→0.52 over 100 steps. Fixes made during testing:
      - `pip install tensorboard` (in requirements.txt but missing from system Python3.12 env)
      - train.py: added `--smoke` flag → isolates ckpts to `nowcaster/smoke/` + skips `stage4_complete.flag` (was falsely self-certifying on `step==max_steps`)
      - train.py: fixed `lstrip("training.")` prefix bug that silently dropped `num_workers`/`target_offset`/`inference_steps` overrides (caused Windows DataLoader spawn OSError)
      - benign fp16 `nan` at step ~20 (GradScaler recovers) — expected, not blocking
- [~] Full run launched 2026-09-22 ~20:50 SGT: `python train.py --max-steps 300000 --batch-size 4 --num-workers 0` (~11 h; resumes with `--resume auto`)
- [ ] Confirm loss plateau; `checkpoints/stage4_complete.flag`

## Stage 5 — Evaluation
- [ ] `python scripts/evaluate.py`
- [ ] Run `notebooks/02_nowcast_evaluation.ipynb`
- [ ] Run `notebooks/03_flood_risk_overlay.ipynb`
- [ ] FSS > persistence baseline → confirm in `results/evaluation_report.json`
- [ ] `checkpoints/stage5_complete.flag`

## Stage 5 Ground Truth Integration
> Telegram flood alerts collected incrementally from 2026-05-22 (radar archive start)
- [x] `scripts/collect_flood_labels.py` — self-contained incremental Telegram collector + rule-based parser
      - **First run (interactive auth):** `python scripts/collect_flood_labels.py`
      - **Status check:** `python scripts/collect_flood_labels.py --status`
      - **Outputs:** `data/raw/flood_labels/messages.json` + `data/processed/flood_labels.parquet`
      - **Task Scheduler:** `\SG-Weather\SG-Weather Telegram Labels` — daily 09:00 (register manually, see below)
- [x] Add Telegram creds to `.env` (`TELEGRAM_API_ID` + `TELEGRAM_API_HASH` present)
- [x] Run once interactively to authenticate Telegram session (`checkpoints/telegram.session` exists; headless runs confirmed 2026-06-16 — "No new messages", 12 rows)
- [x] Register Task Scheduler task — `\SG-Weather\SG-Weather Telegram Labels` exists, Ready, daily 09:00 SGT, LastTaskResult=0, next 2026-06-17 09:00. NOTE: scheduled tasks run the **conda `sg-weather`** python; interactive/manual runs in this repo use **system Python 3.12** (two separate envs — keep deps in sync across both).
- [x] Write integration script: `scripts/build_flood_eval_dataset.py` — temporal cross-reference of flood_labels.parquet against radar.zarr → `data/processed/flood_eval_dataset.parquet`. Run 2026-06-16: 12 labels, all 3 flood events matched to radar within ±1 min (8.6/1.8/8.5 mm/hr); 4 unmatched are May 22–28 archive-gap RAIN_WARNINGs. Has `--status` and `--tolerance-min`. **Clocks: both UTC — radar.zarr names PNGs by UTC instant; the +8h in scrape_radar.py only builds NEA's SGT URL. Join is direct, NO offset.**
- [x] Geocode flood-label locations: `scripts/geocode_flood_labels.py` — simplifies PUB strings, resolves via curated gazetteer -> OneMap API -> editable cache (`data/processed/geocode_cache.json`), maps to radar cells. Run 2026-06-16: 3/3 flood locations resolved (Jalan Boon Lay, Upper Paya Lebar Rd, Thomson Rd). `--offline/--refresh/--status`. Fixed "A off B" simplifier bug (anchor on B). `build_flood_eval_dataset.py` now joins the cache -> adds location lat/lon/idx + radar_rain_at_cell + radar_rain_near_cell (neighbourhood max, `--cell-radius`, default 5).
      - FINDING: all 3 geocoded flood cells show ~0 mm/hr even at r=5/r=10 neighbourhoods, while grid-max is 8.5–18 elsewhere (north SG). Not an artifact (checked: no persistent hotspot). Cause: all 3 are FLOOD_RISK *warnings* (rain approaching / flood lags rain), so point-in-time+space matching is weak. Reinforces deferring evaluate.py wiring until real FLASH_FLOOD events exist + a lead-time-aware design.
- [ ] Wire into `scripts/evaluate.py` for Stage 5 (NOT done — additive change to Stage 5 semantics, awaiting approval. evaluate.py currently does radar-vs-radar FSS/CRPS only and never reads flood labels. Spatial signal currently weak — see finding above; revisit at Stage 5 with more events.)

## LaunchPad (Parallel track — CorrDiff fine-tuning for SG)
- [ ] Apply at https://developer.nvidia.com/launchpad
- [ ] On approval: submit `scripts/launchpad/submit_job.sh`

- [ ] LIGHTNING ARCHIVE (started 2026-12-16 ~13:00, pid 25372, detached): `python scripts/download_lightning.py --range 2026-05-21 2026-12-15`
      -> data/raw/lightning/<day>.csv, ~1 min/day, ~3 h, ~750 MB. Log logs/download_lightning.log. Re-run the same command to resume.
      After that, top up monthly (history is finite; April retraining input, tasks/spike_small_storm_signals.md).
- [x] OneMap login in .env (2026-12-16): sign-in and search verified. The 40 still unresolved are all road junctions or two-road strings, left unresolved by the §3b rule.
- [ ] JUNCTION RE-SCORE (tasks/plan_junctions.md §2), started 2026-12-16 13:57, runner pid 44888, detached:
      `python scripts/run_overnight_test2.py --plan junctions` (status: add --status). Steps: eval_dataset, drain7000j,
      drain8000j (GPU, only the 14 storm days that gained junction alerts), drain_verdicts_j, lead_curve_j,
      warning_rules_j, junctions_summary -> results/test2/junctions_sensitivity.json. Re-launch the same command to resume.
      Then: write RESULTS §7d beside §7a–c (do not replace them).

- [x] 2026-12-16 Junction re-score finished 15:57 (runner, plan `junctions`, no stops). Written up as RESULTS §7d; results/test2/*_junctions*.json committed.
- [x] 2026-12-16 Lightning archive complete: 209 SGT days, 21 May – 15 Dec 2026, in data/raw/lightning/ (27 Jun and 14 Jul have 0 strikes; readings present but empty).
