# Data-collection audit — 11 Dec 2026

Read-only audit of what is being collected, against the aim of the project: probabilistic warning of
the heavy rain that causes flash floods in Singapore, 30–90 min ahead. Nothing in the collectors,
schedules or stored data was changed. **The changes in §6 are proposals; none is approved yet.**

- Numbers: `results/data_audit.json`, written by `python scripts/audit_collection.py` (about 1 min,
  CPU). Definitions (slot, heavy frame, storm day, speckle, hotspot) are in the script's docstring.
- Gauge numbers: `results/gauge_radar_check.json`, a **partial** run (gauges 22 May – 27 Sep,
  463,572 gauge–radar pairs), not committed. They are not final until todo §G S0 finishes.
- Method: Pattern BF (Data Collection Auditor) of the protocol library.

## 1. Verdict

The amount of data is fine and collection repairs itself. The quality risks are elsewhere:

1. the radar values read about a third of the gauge rain, and carry a noise floor that was not known;
2. flash-flood labels are too few to train or to score on, and will stay so;
3. the only stream that cannot be downloaded again depends on one laptop.

## 2. Streams: which ones can be lost

| Stream | Source keeps | Class | Collected by |
|---|---|---|---|
| Radar 70 km, 5 min | ~7 days (measured Sep) | **perishable** | scheduled tasks, every 30 min + daily 120 h catch-up |
| Radar 240 km, 5 min | ~30 days (measured Sep) | **perishable** | same tasks |
| PUB alerts (Telegram) | channel history | archival | daily 09:00 task |
| Rain gauges, 5 min | back to 2017 (probed 5 Nov) | archival | on demand; 132 days on disk (22 May – 30 Sep) |
| Lightning (data.gov.sg) | 10 Dec 2025 answered, 1 Jun 2024 did not (probed 11 Dec) | archival, finite depth | not collected |
| Station wind (data.gov.sg) | 22 May 2026 answered (probed 11 Dec) | archival, depth not measured | not collected |
| Himawari-9, ERA5 | public archives | archival | on demand |
| PUB sensor locations (data.gov.sg collection 1541) | static layer, updated 13 Apr 2026 | archival | not collected |
| PUB live drain water levels | not published: sensors alert at 90% only (owner, 20 Dec) | none | — |

Only the two radar products are perishable. Collecting gauges, lightning, wind or satellite daily
would protect nothing.

## 3. What is healthy

- **70 km radar:** 56,020 of 58,488 slots since 22 May (95.8%). Every day from August to November has
  at least 276 of 288 frames. All 18 gaps of 3 h or more are from May – 7 July, before the collection
  fixes.
- **240 km radar:** 30,344 of 30,384 slots since 27 Aug (99.9%); no gap of 3 h or more.
- **Self-repair works.** The laptop was off for about 10 h on 10 Dec. At the start of the audit the
  70 km archive had a 10.1 h gap; the daily catch-up task refilled it during the audit (9 and 10 Dec
  are 288/288) and the 240 km archive after it.
- **Processed store:** `radar.zarr` has 56,020 frames, in step with the PNGs, strictly increasing, no
  empty (all-NaN) frame.
- **The Northeast Monsoon is being captured.** Storm days per month: Jun 17, Jul 27, Aug 13, Sep 16,
  Oct 18, **Nov 28**, and 10 in the first 11 days of December.

## 4. Findings

**F1. The radar reads about a third of the gauge rain (partial data).** Over 30-min blocks where a
gauge had at least 5 mm, the radar total has a median of 0.34 of the gauge total. Where a gauge shows
10 mm/hr or more, the radar's 3 × 3 px maximum shows it 50% of the time. Gauges reached 175 mm/hr and
123 readings are at or above 100 mm/hr, the top of the radar product. Timing is aligned (correlation
peaks at lag 0). *Caveat:* these ratios are taken where the gauge is wet, which biases them low. The
other direction (mean gauge rain for each radar colour, zeros included) has not been computed.

**F2. No frame is ever dry.** All 56,020 frames have at least one wet pixel; 1% of frames have 22 or
fewer, 10% have 44 or fewer, of 26,040. In 1,500 random frames, wet pixels in groups of three or
fewer number 71 per frame (median), are 10% of all wet pixels and 55% of a typical frame's wet pixels.
They are mostly light (median 0.82 mm/hr, 99th percentile 7.1), but 34% of frames have at least one
at 10 mm/hr or more. Four pixels are wet 3 to 5 times as often as the median pixel (17%, 15%, 13%,
12% of frames against 3.5%). *This looks like non-rain echo, but it has not been checked against the
gauges.* It touches anything that takes a maximum over pixels, including the "box max" in the case
studies and the 3 × 3 maximum in the gauge check.

**F3. Flash-flood labels are too few.** 259 messages: 7 flash-flood reports on **5 separate days**
(22, 27, 30 Sep, 10 Nov, 1 Dec), 135 drain-sensor (flood-risk) alerts, 110 rain warnings. A year of
collection will give perhaps 10–15 flood days. Sensor alerts are the label that grows: 49 in
September, 41 in November.

**F4. A sensor alert has no matching "no".** Alerts come only from places with a sensor, and the
sensor list is not in the project, so a quiet site cannot be told apart from a site with no sensor.
Alert end times are not recorded.

**F5. Nothing records how a frame was fetched.** The scraper saves the PNG only: no fetch time, size,
hash or source timestamp. A frame re-issued by NEA, or one damaged on disk, could not be detected.
The label collector does not record whether a message was edited.

**F6. One laptop.** The archive cannot be rebuilt from the code (NEA serves 7 days). Whether the
OneDrive folder holding `data/raw` is fully synced was **not verified**.

## 5. What not to do

Do not start daily collection of gauges, lightning, station wind, Himawari or ERA5: all were served
for past dates when probed. Lightning has a finite history (between about 12 and 30 months), so
re-probe its depth at the mid-January check-in.

## 6. Proposed changes, in order (none approved)

Start now — data is being lost, or cannot be recovered later:

1. **Second independent radar collector and an offline copy of the raw PNGs.** The archive is small
   (70 km 187 MB, 240 km 445 MB). Cost: a small always-on machine or cloud server. Does not fix past
   gaps.
2. **Fetch log.** Per frame: fetch time, size, SHA-256, plus the slots NEA never published. Cost: a
   few lines in `scrape_radar.py`; existing files can be hashed once, but their fetch time is gone.
3. **Find out whether PUB publishes live drain water levels** (todo F3). If it does, it is the one
   new stream worth collecting: continuous levels instead of threshold crossings.

Can wait — a re-derivation from files already on disk:

4. **Finish the gauge download and calibrate the 33 radar colours against the gauges**, computed per
   radar colour. The PNGs are kept, so the mm/hr values can be re-derived at any time (a store
   re-derivation: Pattern L, validation queries declared first).
5. **Noise mask as a derived layer**, after checking the isolated pixels and the four hotspots against
   gauges. Raw PNGs and the current `rain_rate` stay as they are.
6. **Make sensor alerts the main label:** add the PUB sensor-location layer, record alert end times,
   and count a sensor site with no alert as a true negative.

## 7. Not verified

- ~~**PUB live water levels**~~ settled 20 Dec by the owner: PUB does not publish them; drain sensors
  are built to alert at 90% of depth only, as the cost-effective design. Proposal 3 in §6 is closed.
- **Backup:** no file was looked up in the OneDrive cloud copy.
- **Lightning and wind history depth:** only the dates in §2 were probed.
- **F1 on full data and in the other conditioning direction; F2 against gauges.**
- **Retention windows** (7 and 30 days) were measured in September and not re-measured.
