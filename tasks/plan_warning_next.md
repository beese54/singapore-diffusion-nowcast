# Plan: fewer false warnings, and earlier warning for small storms

**Approved by the user 2026-12-16, with geocoder option (a): a OneMap account the user registers.** The rules
below were fixed before any W1 or W2 number was computed.

*2026-12-16. Follows RESULTS §7a–7c: about 20 min of warning for about 3 in 4 drain alerts. Big storms get about
25 min and small storms about 15. The model raises 2–3× more false warnings than extrapolation at quiet sensor
sites. Two workstreams, both small enough to run beside data collection. Nothing here retrains the nowcaster.*

## W1 — A combined warning with fewer false alarms

**Question.** Is there a warning rule built from what we already have (the 30-min model plus extrapolation) that keeps
about 20 min of warning for most drain alerts, with no more false warnings than extrapolation?

**Candidate rules, fixed now.** Each rule is checked in the 2 × 2 km site box, at each issue time.

| Rule | Warns when |
|---|---|
| M2 | ≥ 2 of 8 model futures ≥ 10 mm/hr (the current rule) |
| M3, M4 | ≥ 3 (or 4) of 8 model futures ≥ 10 mm/hr |
| E | extrapolation ≥ 10 mm/hr |
| M2∧E, M3∧E | the model rule **and** extrapolation, at the same issue time |
| M2∨E | either one: more coverage and more false warnings, for context |

**Choosing a rule: development set, already seen.**
- The development set is storms 30 Sep – 14 Dec (20 days, 44 alerts). It uses the existing forecast caches, so it
  needs no GPU.
- **Choice rule:** among the rules whose quiet-site false-warning rate is no higher than E's, pick the one with the
  highest share of alerts warned ≥ 20 min ahead.
  - Ties go to the simpler rule.
  - If no rule beats E on coverage, the choice is E.

**Confirming it: fresh storms, never looked at.**
- The fresh set is storms from 15 Dec until 10 storm days with geocoded drain alerts have built up. The cap is
  28 Feb 2027.
- The chosen rule and E are scored once, with the same definitions as §7a, on two seeds, with CIs over storm days.
- **The chosen rule holds if** both of these are true:
  - its share warned ≥ 20 min ahead is at least E's (the point estimate);
  - its quiet-site false-warning rate is no higher than E's.
- Both numbers and their CIs are reported whichever way the result falls.
- About 10 storm days give wide CIs. The result is read as "confirms" or "does not confirm", not as proof.

**Cost.**
- About 1 hour of CPU work now, on the development set.
- About 1 hour of GPU time when the fresh storms are in, run with `run_overnight_test2.py`-style memory sharing.

**Prerequisite: the geocoder.** OneMap search now returns 401 without a token, so new drain alerts get no
location and the fresh set cannot be built. One of these must be fixed first:
- **(a)** A free OneMap account. The user registers it, and its token goes in `.env`. All earlier locations came
  from OneMap, so this keeps them consistent.
- **(b)** A fallback to OpenStreetMap (Nominatim, 1 request per second) for strings OneMap cannot resolve. Each new
  location is checked by hand, as on 16 Dec. This works without the user.

## W2 — Spike: is there an earlier sign of small storms? (no training)

**Question.** On the 15 small-storm days (22 alerts, 1–2 alerts per day), do lightning or satellite show a storm near
the site earlier than the radar shows heavy rain there? It has to be early enough to add at least 10 min of warning.

**Data.** All of it is archival, so nothing needs to be collected daily:
- **Lightning:** data.gov.sg's lightning record. Step 0 finds out what it holds: the strike times and positions,
  and how far back it goes.
- **Satellite:** Himawari-9 band 13 (cloud-top temperature) from the NOAA open archive. The tools already exist in
  `src/data/satellite.py`. Only scans already published at each time count, which is about 20 min after the scan
  starts.

**Measured for each alert.**
- The time of the first sign within 10 km of the site, in the 2 hours before the alert. For lightning, a sign is the
  first strike. For satellite, it is cloud tops cooling by ≥ 4 K in 10 min, or colder than 235 K.
- That time is compared with the radar's first heavy rain in the site box.
- The same sign is counted at quiet sensor sites that day, to see how often it fires without an alert.

**Answers.**
- **YES:** a source gives a sign ≥ 10 min before the radar's heavy rain for at least half the small-storm alerts,
  and fires at no more than about 1 in 4 quiet sites.
- **NO:** otherwise. The learnings go in `tasks/spike_small_storm_signals.md` either way.

**What to expect.**
- Lightning usually starts as the heavy rain does, not before it.
- The satellite's publication delay eats most of its head start. The September satellite spike caught almost no
  storms forming in place (lesson L036).
- A NO is a real possibility. It would still be useful: it says which data the April retraining should include.

**Timebox.** One working session. The download is about 0.4 GB a day, streamed for 15 days. Only crops are kept.

## Order

1. Geocoder fix (a or b): minutes, once chosen.
2. W1 development choice and the W2 spike, now. Both are CPU only and can run in one session.
3. W1 confirmation when 10 fresh storm days are in, likely late January. The mid-January check-in (todo H7) shows
   how many there are.

## Not in scope

- Retraining the nowcaster, or adding lightning or satellite as model inputs. That waits for April and both seasons.
- Tuning anything on the fresh W1 storms.

## W1 development result (2026-12-16, `scripts/warning_rules.py`, `results/test2/warning_rules_dev.json`)

M2 and E reproduce the overnight run exactly on both seeds. Storms 30 Sep – 14 Dec: 20 days, 44 drain alerts,
836 quiet site-days. Seed 7000 (seed 8000 in brackets where it differs):

| Rule | Warned ≥ 20 min ahead | False rate at quiet sites |
|---|---|---|
| E | 0.64 | 0.089 |
| M2 | 0.77 (0.80) | 0.195 (0.189) |
| M3 | 0.55 (0.45) | 0.100 (0.108) |
| M4 | 0.30 (0.23) | 0.054 (0.063) |
| M2∧E | 0.45 | 0.043 (0.039) |
| M3∧E | 0.23 | 0.023 (0.029) |
| M2∨E | 0.84 | 0.214 (0.206) |

**Choice: E, on both seeds.** Every rule that has no more false warnings than E (M4, M2∧E, M3∧E) covers fewer alerts.
No rule improves both numbers; the rules form a trade-off from M3∧E (fewest false warnings) to M2∨E (most coverage).
Because the choice is E itself, the fresh-storm confirmation step has nothing to confirm and is dropped. The fresh
storms will instead be used to report the same table once, as an out-of-sample check of the trade-off.

## W2 result (2026-12-16): NO for both lightning and satellite

Both show a sign 10+ min before the radar for most small-storm alerts (lightning 73%, satellite 86%), but they
also fire at 98–100% of quiet sensor sites the same day. They are day-level signals, not site-level ones.
Details and the April implications: `tasks/spike_small_storm_signals.md`.
