# Evaluation: gemini / gemini-3.5-flash-lite

Run on 2026-11-13. 34 model calls in total, of which 0 failed (the model could not be reached or gave no usable reply).

## Against the targets

| Measure | Result | Target | |
|---|---|---|---|
| Parser group accuracy | n/a | ≥ 90% | **n/a** |
| Parser quality recall | n/a | ≥ 80% | **n/a** |
| First-attempt reports without failure | 87% | ≥ 90% | **FAIL** |
| Unavailable model calls | 0% | ≤ 10% | **PASS** |

## Scouting reports

30 reports (each case's top 3 players).

- **First attempt:** 24 verified, 2 with warnings only, 4 failed the fact check. 87% of model drafts had no failure.
- **Final:** 28 verified, 2 warnings.
- **Needed a regeneration:** 4. **Fell back to the offline template:** 1.
- **Model calls:** 34 for 30 reports.
- **Latency** (pauses excluded): median 2.3 s, 90th percentile 3.9 s.
- **Warnings in final reports:** Limitations mentions "fact sheet"; write to the scout without internals. (2)

## Report fact-check failures (first attempt)

- **R02 rank 2** (Lea Schüller): In playing_style, "She also completes passes at 70.7% of passes completed (better than 20 of 22 other stri..." gives 70.7%, 20 for successful dribbles, but those belong to another metric. In playing_style, "She also completes passes at 70.7% of passes completed (better than 20 of 22 other stri..." gives successful dribbles a rank phrase that belongs to another metric.
- **R02 rank 3** (Eileen Michelle Campbell): In playing_style, "Her numbers suggest she records 5.84 per 90 for ball recoveries and 1.24 per 90 for com..." gives 1.24 for ball recoveries, but that belongs to another metric.
- **R08 rank 3** (Lisanne Gräwe): In playing_style, "Her figures also reflect involvement in applying pressures at 19.14 per 90 (better than..." gives 45.65, 38 for pressures, but those belong to another metric. In playing_style, "Her figures also reflect involvement in applying pressures at 19.14 per 90 (better than..." gives pressures a rank phrase that belongs to another metric.
- **R09 rank 3** (Linda Dallmann): In playing_style, "Furthermore, her numbers suggest clean distribution, with 30.16 per 90 for completed pa..." gives 80.0% for completed passes, but that belongs to another metric.

Reports written by the offline template:

- **R08 rank 3** (Lisanne Gräwe): Used the offline report template. Reason: The model's report failed the fact check twice; for example: In playing_style, "Her figures also reflect applying pressures at 19.14 per 90 (better than 21 of 40 other..." gives 45.65, 38 for pressures, but those belong to another metric.
