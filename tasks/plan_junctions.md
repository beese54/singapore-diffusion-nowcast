# Plan: place junction alerts where the roads meet, and re-score with them

*Approved by the user 2026-12-16, including the overnight re-score. Written before any junction was placed or
scored.*

## Why

41 of 144 flood alerts (40 drain alerts, 1 flash flood) name a junction ("Junction of X and Y") or two roads
("X; Y"). They were left unplaced, so every score so far ignores them. Floods often happen where roads meet, and
"X × Y (junction)" is clearer to a reader than one road name.

## 1. Placing them

- **Kinds.** Every location gets `kind`: `road`, `junction` ("junction of X and Y", "junc of", "traffic junction
  of") or `two_roads` ("X; Y"). It also gets `roads` (each road in full) and `label`, a readable name such as
  "Clementi Road × West Coast Road (junction)".
- **Point: OpenStreetMap road lines** (Overpass API, 1 query per junction, generic user agent).
  - The roads are the ways in Singapore with a `highway` tag and that name. Case is ignored, and these spellings
    are mapped: Kg = Kampong, Steven Road = Stevens Road.
  - The point is the mean of the nodes the two roads share, if they share any.
  - If the shared nodes form more than one crossing (more than 150 m apart), the entry is flagged
    `ambiguous`. It is placed only after a hand check.
  - If they share no node, the point is the midpoint of the closest pair of points on the two roads, if that pair is
    ≤ 100 m apart (`osm-nearest`). Otherwise the entry stays unresolved and is flagged.
- **Positions already in the cache do not move**, including the hand-placed Neo Pee Teck Lane junction. So every
  result already published stays reproducible.
- **New alerts:** the daily task places future junction strings the same way, marked `auto`.
- **Hand check, once.** A list of every new junction point, with its crossing count and the gap between the roads.
  Anything flagged is checked on the map.

## 2. Overnight re-score (sensitivity check)

- **Same scripts, same rules, same storms.** 18 Sep – 14 Dec (end 2026-12-14T15:55 UTC), seeds 7000 and 8000.
  - `drain_alert_benchmark.py --junctions`
  - `score_drain_d.py --junctions` (D1–D4 per block)
  - `lead_curve.py --junctions`
  - `warning_rules.py --junctions` (the W1 table)
- **Alerts:** everything scored before plus the newly placed junction alerts. A day whose forecast times do not
  change reuses its cached forecasts; only changed days use the GPU.
- **Reported beside the original §7 results, not replacing them.** The pre-registered verdicts stay as they were.
  This is a sensitivity check.
- **Also reported:** the original alerts alone and the junction alerts alone, both from this same run.
- **Flagged as a change of conclusion if** any D1–D3 verdict flips, or a sweet spot in §7c moves by 5 min or
  more, or the W1 choice changes.
- **Cost:** GPU only for the storm days that gain alerts or a wider window. The memory-sharing runner
  (`run_overnight_test2.py --plan junctions`) does it one step at a time.

## Not in scope

- PUB's published drain-sensor locations (data.gov.sg collection 1541) could place every drain alert at its actual
  sensor. That is a larger change of the site list and is noted for later.
