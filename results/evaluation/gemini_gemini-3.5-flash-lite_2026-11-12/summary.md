# Evaluation: gemini / gemini-3.5-flash-lite

Run on 2026-11-12. 31 model calls in total, of which 2 failed (the model could not be reached or gave no usable reply).

## Against the targets

| Measure | Result | Target | |
|---|---|---|---|
| Parser group accuracy | n/a | ≥ 90% | **n/a** |
| Parser quality recall | n/a | ≥ 80% | **n/a** |
| First-attempt reports without failure | 96% | ≥ 90% | **PASS** |
| Unavailable model calls | 6% | ≤ 10% | **PASS** |

## Scouting reports

30 reports (each case's top 3 players).

- **First attempt:** 23 verified, 4 with warnings only, 1 failed the fact check, 2 with no model draft. 96% of model drafts had no failure.
- **Final:** 1 failed, 25 verified, 4 warnings.
- **Needed a regeneration:** 0. **Fell back to the offline template:** 3.
- **Model calls:** 31 for 30 reports.
- **Latency** (pauses excluded): median 5.7 s, 90th percentile 9.0 s.
- **Warnings in final reports:** ball recoveries has low reliability and is mentioned, but the caveats section does not name it. (2); caveats mentions "fact sheet"; write to the scout without internals. (1); non-penalty expected goals (npxG) has low reliability and is mentioned, but the caveats section does not name it. (1)

## Report fact-check failures (first attempt)

- **R09 rank 3** (Linda Dallmann): In weaknesses, "Aerial duels won stands at 0.67 per 90, which is better than 16 of 35 other attacking m..." says aerial duels won is below the group, but it is around the middle of the group. In weaknesses, "Pressures stands at 18.08 per 90, which is better than 17 of 35 other attacking midfiel..." says pressures is below the group, but it is around the middle of the group. In weaknesses, "Passes into the final third stands at 1.56 per 90, which is better than 21 of 35 other ..." says passes into the final third is below the group, but it is around the middle of the group.

Reports written by the offline template:

- **R02 rank 2** (Lea Schüller): Used the offline report template. Reason: The model gemini-3.5-flash-lite is temporarily unavailable (status 503). Try again later, or set GEMINI_MODEL to another model.
- **R05 rank 1** (Nina Lührßen): Used the offline report template. Reason: The model gemini-3.5-flash-lite is temporarily unavailable (status 503). Try again later, or set GEMINI_MODEL to another model.
- **R09 rank 3** (Linda Dallmann): Used the offline report template. Reason: The model's report failed the fact check twice; for example: In weaknesses, "Aerial duels won stands at 0.67 per 90, which is better than 16 of 35 other attacking m..." says aerial duels won is below the group, but it is around the middle of the group.
