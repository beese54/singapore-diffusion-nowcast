# Limitations

Read these before using any result from this repository.

## What the model cannot do yet

1. **Heavy rain is not predicted better than persistence at any lead.** Pooled FSS at ≥10 mm/hr,
   11.9 km: 0.34 vs 0.45 (30 min), 0.06 vs 0.24 (60), 0.09 vs 0.16 (90). The ensemble under-forecasts
   heavy-rain area by about half and its intensity by 5–10× in the case studies. Heavy rain is what
   drives flash floods, so **this is not an operational flood-warning system.** Before PUB's drain-sensor
   alerts, the model warns no earlier than plain extrapolation and raises 2–3× as many false warnings at
   sensor sites that stayed quiet ([RESULTS.md §7a, §7d](RESULTS.md)).
2. **It cannot see storms that are not on the radar yet.** Input is 30 min of a 35 × 63 km radar
   domain. Cells that form in place, or arrive from outside the domain, are invisible until they
   appear. On 22 Sep the first minutes of a rapidly growing cell were missed; on 30 Sep a storm that
   grew within a few km of two flood sites was flagged only 10–15 min before the rain. Radar-only fixes,
   the 240 km wide-range radar and Himawari satellite were all tried and did not help as tried (see
   [RESULTS.md §6](RESULTS.md)).
3. **Longer leads are weak.** The 60/90-min models only tie or slightly beat persistence for light
   rain, and give no useful heavy-rain signal.
4. **Probabilities are not calibrated, and the error changes direction.** In the 22 Sep case, points given
   25–50% were wet 88% of the time (under-confident). Over the second test period (30 Sep – 4 Nov), points
   given 25–50% of heavy rain saw it only 18% of the time (over-confident; [RESULTS.md §7b](RESULTS.md), H7).
   Read the probabilities as a ranking, not as odds.

## What the evidence can and cannot support

5. **Short archive.** Models were trained on 103 days (22 May – 2 Sep 2026): the Southwest Monsoon and
   inter-monsoon only. The Northeast Monsoon (Dec–Mar), with its long-lived monsoon surges, has never been
   seen. **Every negative result at 60–90 min rests on this one season** and is data-limited; collection
   continues and the comparisons will be re-run after the Northeast Monsoon.
6. **Two test periods, one season each.** The Phase 1 headline (§1–§2b) rests on one 12-day test period, with CIs
   bootstrapped over 200 autocorrelated forecast times, so those intervals are likely too narrow. The second
   test period (30 Sep – 14 Dec, §7) bootstraps over storm days instead, which is more honest but leaves wide
   intervals: 20 storm days.
7. **Few independent flood events.** The out-of-sample evidence is now 62 drain-sensor alerts on 20 storm days
   (30 Sep – 14 Dec), plus 23 on three September storms, but only about 7 flash-flood reports. The result depends
   on the storm mix: big organised storms are warned easily by every method, small storms by none (§7a, §7d).
   An earlier version of the event scores included in-sample events and has been withdrawn (lesson L029/L031,
   `definition_of_done.md`).
8. **CRPS against persistence can mislead.** It rewards smooth weak rain because persistence is
   penalised twice when storms move. It is always reported with a placement score (FSS) here.
9. **Resolution vs skill.** The grid is 0.29 km, but skill is only demonstrated at 6–24 km
   neighbourhoods. Do not read individual pixels as forecasts.

## Ground truth and data caveats

10. **Flood labels are threshold crossings and reports, not continuous measurements.** A PUB flood-risk alert
    means a drain sensor reached 90% of its depth — we never see levels below that. Flash-flood reports
    depend on someone observing and reporting. Absence of a report is not absence of flooding, and only
    places with sensors can raise an alert.
11. **Locations are points.** Road names are geocoded to one point, and junctions to where the two roads meet
    (OpenStreetMap). Each was checked against PUB's list of 328 drain sensors: junction points are within 385 m
    of a sensor, most within 100 m (`tasks/junction_check.md`); Gul Avenue × Gul Circle crosses twice and is placed
    between the crossings. The site is still the geocoded name, not the sensor itself. PUB's flood-prone list is
    names, not areas.
12. **Radar is a proxy for rain at the ground.** It is NEA's colour-coded product at 33 intensity
    levels, capped at 100 mm/hr; there is no gauge calibration yet. Against 91 rain gauges (22 May – 4 Nov,
    3.7 million paired 5-min readings), 30-min radar totals are a median **0.37** of the gauge total, and the
    radar shows heavy rain at only **53%** of the times a gauge records ≥ 10 mm/hr. Timing matches; gauges
    reached 236 mm/hr (`results/gauge_radar_check.json`). Thresholds in radar mm/hr therefore sit lower in
    real rain than the number suggests. No frame in the archive is free of wet pixels: a typical frame carries about 70
    isolated ones, which look like non-rain echo and have not yet been checked against gauges
    (`results/data_audit.json`).
13. **Data cannot be redistributed.** The radar archive is built from NEA images that NEA keeps for
    about 7 days (70 km) or 30 days (240 km) and does not license for redistribution, so it is not
    published. The scripts rebuild it only for dates within NEA's retention window — **past data
    cannot be recovered from the code alone.**

## Engineering caveats

14. **Single machine, Windows.** Collection runs as Windows Scheduled Tasks on one laptop; days when
    it was off longer than NEA's retention are permanent gaps (see `scripts/check_radar_gaps.py`).
15. **Not reproducible bit-for-bit across hardware.** Sampling is seeded and reproduces exactly on the
    same GPU/driver; other hardware may differ in the last digits.
