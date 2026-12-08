# RQ1 from the rule-based matcher alone

Written on 2026-11-14. Every number below was read or computed in this session from the files named beside it. All scores use one deterministic matcher, rule v2.3, with inputs that were fixed before these tables were made.

Files. Arm tables: `results/v4/matcher_only/rq1_arms.json` and `.csv`, written by `scripts/rq1_matcher_tables.py` from `<run>/gt_match_v2_3/`, `<run>/findings.jsonl`, `<run>/stage_a_report.json`, and `<run>/stage_b_report.json`. Per-service coverage: `rq1_per_service_coverage.csv`. Repeat runs: `rq1_repeats.json`. Paired differences: `rq1_paired.json`. Matcher checks: `rq1_null.csv`. Model against model: `cross_model.json`, `cross_model.csv`, and `cross_model_pairs.csv.gz`, written by `scripts/matcher_v2_cross.py`. The run list is `configs/v4/runs_v4.json`. Tests are in `tests/test_rq1_matcher_tables.py`.

## 1. Method

The matcher compares each finding with each point of the same service, and it never compares across services. It first locates both quotes in the service's documents, exactly after folding case, whitespace, and typographic quotes, and otherwise by a fuzzy alignment with a score of at least 85. A pair is a tier 1 match when the two located quotes share at least 20 characters that make up at least half of the shorter quote. A pair without such a shared passage is a match only when three conditions hold together. The cosine similarity of the two claim texts is at or above 0.6865, a public entailment model labels the point's statement as entailed by the finding's title or quote, and the two are each other's most similar partner within the service. Such a match is tier 2 when both quotes sit in the same document, and tier 3 when they sit in different documents or a quote was not located. The claim text of a finding is its title and explanation, and the claim text of a point is the volunteer's statement and the title of its ToS;DR case. The similarity cutoff is the 99th percentile of claim similarity over pairs that are unrelated by construction, which are a finding of one service and a point of another service whose case does not occur in the finding's service. It was computed once from 200,000 sampled pairs of each of the fourteen first zero-shot and RAG runs, and every later run, including the fine-tuned and repeat runs, was scored with the same number. The encoder is `bge-large-en-v1.5`, and the entailment model is `cross-encoder/nli-deberta-v3-base`. Grades are never used to match. A point counts as matched when at least one finding matches it, and a finding counts as matched when it matches at least one point. Sources: `scripts/matcher_v2_lib.py`, `configs/v4/matcher_v2_calibration.json`, `configs/v4/matcher_v2_3_rule.json`, and `docs/v4/MATCHER_V2_DESIGN.md`.

Quantities. Coverage is the share of the 697 points still present in the documents (of 735 points on 25 services) that at least one finding matches, which is recall against the volunteer-curated record. Matched share is the share of an arm's findings that match at least one point. Findings without a match are counted and are not evaluated, because the volunteer-curated record is not complete. Present points without a match are counted as missed. Grade quantities are computed on the matched pairs of present points. Same grade uses the four grades good, neutral, bad, and blocker. Adverse versus not treats bad and blocker as adverse. Cohen's kappa is given for the four grades and for adverse versus not. The model is harsher when its grade is more severe than the volunteer's in the order good, neutral, bad, blocker, and softer in the reverse case. Two matched pairs of one arm (Gemma-4 2B zero-shot) have a finding without a parsed grade and are left out of the grade quantities.

Intervals. Each interval is a 95% percentile interval from resampling the 25 services with replacement (2,000 draws, seed 20261114). Paired differences use the same draws for both arms.

## 2. Tables, one row per arm

Rows are grouped as zero-shot, RAG, FT-ToS;DR, FT-aug, and FT-aux for the five local models, and then the four hosted zero-shot arms.

### Table 1. Coverage and matched share

| Model | Approach | Findings | Points matched of 697 | Coverage [95%] | Coverage, tier 1 only | Points missed | Findings matched | Matched share [95%] | Findings not evaluated |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B | zero-shot | 823 | 241 | 34.6% [29.5, 40.2] | 30.4% | 456 | 238 | 28.9% [23.9, 35.0] | 585 |
| Gemma-4 4B | zero-shot | 1417 | 308 | 44.2% [39.6, 49.6] | 37.7% | 389 | 355 | 25.1% [19.4, 32.9] | 1062 |
| Gemma-4 26B-MoE | zero-shot | 487 | 225 | 32.3% [28.4, 36.8] | 28.7% | 472 | 193 | 39.6% [33.4, 46.7] | 294 |
| Gemma-3 27B | zero-shot | 960 | 270 | 38.7% [32.0, 45.6] | 34.7% | 427 | 262 | 27.3% [22.0, 34.0] | 698 |
| Gemma-4 31B | zero-shot | 690 | 254 | 36.4% [32.6, 41.1] | 30.6% | 443 | 236 | 34.2% [28.3, 41.0] | 454 |
| Gemma-4 2B | RAG | 783 | 225 | 32.3% [28.6, 36.5] | 27.5% | 472 | 213 | 27.2% [22.7, 32.8] | 570 |
| Gemma-4 4B | RAG | 1265 | 287 | 41.2% [36.2, 46.6] | 35.3% | 410 | 343 | 27.1% [21.6, 34.5] | 922 |
| Gemma-4 26B-MoE | RAG | 450 | 210 | 30.1% [26.0, 34.8] | 27.8% | 487 | 183 | 40.7% [34.4, 47.5] | 267 |
| Gemma-3 27B | RAG | 869 | 248 | 35.6% [30.5, 41.8] | 31.1% | 449 | 234 | 26.9% [22.1, 33.2] | 635 |
| Gemma-4 31B | RAG | 745 | 271 | 38.9% [34.0, 43.6] | 33.6% | 426 | 250 | 33.6% [27.9, 40.1] | 495 |
| Gemma-4 2B | FT-ToS;DR | 484 | 193 | 27.7% [21.8, 34.6] | 22.2% | 504 | 162 | 33.5% [26.4, 41.4] | 322 |
| Gemma-4 4B | FT-ToS;DR | 569 | 274 | 39.3% [32.5, 46.8] | 33.3% | 423 | 241 | 42.4% [34.5, 51.5] | 328 |
| Gemma-4 26B-MoE | FT-ToS;DR | 402 | 230 | 33.0% [26.6, 41.0] | 27.4% | 467 | 186 | 46.3% [39.2, 53.3] | 216 |
| Gemma-3 27B | FT-ToS;DR | 929 | 302 | 43.3% [36.7, 51.2] | 35.3% | 395 | 296 | 31.9% [26.0, 38.7] | 633 |
| Gemma-4 31B | FT-ToS;DR | 646 | 383 | 54.9% [47.8, 61.7] | 49.4% | 314 | 288 | 44.6% [36.0, 54.0] | 358 |
| Gemma-4 2B | FT-aug | 423 | 201 | 28.8% [23.8, 35.2] | 21.2% | 496 | 173 | 40.9% [34.5, 48.2] | 250 |
| Gemma-4 4B | FT-aug | 580 | 277 | 39.7% [34.6, 45.5] | 33.6% | 420 | 241 | 41.6% [34.9, 48.7] | 339 |
| Gemma-4 26B-MoE | FT-aug | 360 | 233 | 33.4% [27.9, 40.3] | 28.3% | 464 | 181 | 50.3% [43.2, 58.8] | 179 |
| Gemma-3 27B | FT-aug | 624 | 230 | 33.0% [25.2, 40.7] | 26.7% | 467 | 229 | 36.7% [28.6, 44.6] | 395 |
| Gemma-4 31B | FT-aug | 549 | 307 | 44.0% [38.3, 49.5] | 38.9% | 390 | 244 | 44.4% [36.5, 52.8] | 305 |
| Gemma-4 2B | FT-aux | 504 | 158 | 22.7% [15.8, 29.8] | 20.8% | 539 | 146 | 29.0% [23.9, 37.5] | 358 |
| Gemma-4 4B | FT-aux | 888 | 307 | 44.0% [38.5, 49.6] | 40.5% | 390 | 280 | 31.5% [24.2, 42.3] | 608 |
| Gemma-4 26B-MoE | FT-aux | 386 | 168 | 24.1% [16.4, 32.4] | 23.0% | 529 | 125 | 32.4% [24.5, 42.4] | 261 |
| Gemma-3 27B | FT-aux | 1087 | 285 | 40.9% [33.4, 47.9] | 38.2% | 412 | 239 | 22.0% [16.1, 33.2] | 848 |
| Gemma-4 31B | FT-aux | 502 | 251 | 36.0% [27.7, 43.6] | 34.3% | 446 | 171 | 34.1% [26.8, 43.0] | 331 |
| GPT 5.4 | zero-shot | 2016 | 448 | 64.3% [59.9, 68.8] | 59.3% | 249 | 440 | 21.8% [17.1, 28.8] | 1576 |
| Claude Sonnet 5 | zero-shot | 1246 | 334 | 47.9% [43.1, 53.0] | 40.6% | 363 | 316 | 25.4% [20.2, 33.0] | 930 |
| Gemini 3.8 Flash | zero-shot | 586 | 231 | 33.1% [29.2, 37.7] | 29.4% | 466 | 201 | 34.3% [28.3, 41.2] | 385 |
| Grok 4.3 | zero-shot | 384 | 175 | 25.1% [19.9, 31.8] | 22.4% | 522 | 154 | 40.1% [33.2, 47.3] | 230 |

### Table 2. Grades on matched pairs

| Model | Approach | Pairs | Same grade [95%] | Adverse vs not [95%] | Kappa, four grades [95%] | Kappa, adverse vs not | Model harsher | Model softer | Volunteer-neutral graded adverse | Volunteer-good graded adverse | Same grade, tier 1 (pairs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B | zero-shot | 268 | 47.4% [40.4, 55.3] | 62.3% [55.7, 69.6] | 0.24 [0.13, 0.35] | 0.22 | 35.1% | 17.5% | 58.4% [47.0, 69.4] of 101 | 12.9% [5.6, 21.6] of 85 | 48.9% (233) |
| Gemma-4 4B | zero-shot | 392 | 46.4% [40.9, 52.9] | 57.7% [52.1, 63.4] | 0.24 [0.16, 0.33] | 0.17 | 38.3% | 15.3% | 65.1% [53.6, 77.5] of 169 | 16.0% [8.3, 25.3] of 100 | 46.5% (333) |
| Gemma-4 26B-MoE | zero-shot | 231 | 39.4% [34.4, 45.0] | 52.8% [45.9, 60.5] | 0.07 [-0.04, 0.18] | 0.06 | 36.4% | 24.2% | 58.1% [46.3, 68.4] of 86 | 32.0% [14.8, 51.5] of 50 | 38.7% (204) |
| Gemma-3 27B | zero-shot | 307 | 43.0% [38.5, 48.0] | 59.0% [52.0, 66.0] | 0.16 [0.09, 0.24] | 0.18 | 36.8% | 20.2% | 53.1% [39.8, 66.5] of 147 | 23.2% [14.0, 34.1] of 69 | 44.0% (273) |
| Gemma-4 31B | zero-shot | 265 | 50.2% [44.0, 57.6] | 62.6% [56.5, 70.2] | 0.25 [0.15, 0.37] | 0.25 | 28.3% | 21.5% | 48.0% [37.0, 59.0] of 98 | 21.7% [10.4, 34.0] of 60 | 50.2% (219) |
| Gemma-4 2B | RAG | 251 | 48.2% [43.0, 54.4] | 61.0% [54.8, 67.6] | 0.26 [0.17, 0.34] | 0.26 | 38.6% | 13.1% | 67.3% [55.7, 78.6] of 101 | 18.8% [9.6, 28.0] of 69 | 48.8% (209) |
| Gemma-4 4B | RAG | 372 | 45.4% [37.5, 54.1] | 56.2% [48.7, 63.7] | 0.25 [0.15, 0.35] | 0.16 | 41.4% | 13.2% | 67.7% [56.2, 80.3] of 167 | 20.2% [10.7, 31.2] of 114 | 44.4% (313) |
| Gemma-4 26B-MoE | RAG | 221 | 38.0% [32.2, 44.2] | 52.5% [45.8, 60.1] | 0.06 [-0.04, 0.17] | 0.02 | 33.9% | 28.1% | 55.1% [46.8, 62.6] of 78 | 24.1% [13.3, 37.8] of 54 | 36.7% (199) |
| Gemma-3 27B | RAG | 265 | 47.9% [41.6, 54.2] | 61.1% [54.2, 67.9] | 0.22 [0.11, 0.32] | 0.23 | 35.8% | 16.2% | 55.7% [49.3, 63.0] of 106 | 23.4% [12.7, 36.0] of 64 | 49.6% (224) |
| Gemma-4 31B | RAG | 284 | 48.6% [43.7, 54.6] | 59.5% [53.1, 66.8] | 0.22 [0.13, 0.32] | 0.18 | 26.8% | 24.6% | 48.5% [37.9, 59.6] of 99 | 21.2% [10.4, 32.4] of 66 | 48.1% (241) |
| Gemma-4 2B | FT-ToS;DR | 219 | 62.1% [56.2, 69.4] | 69.9% [64.0, 77.0] | 0.45 [0.37, 0.55] | 0.39 | 24.7% | 13.2% | 41.0% [32.0, 50.7] of 83 | 24.2% [14.9, 34.6] of 66 | 56.0% (175) |
| Gemma-4 4B | FT-ToS;DR | 313 | 68.1% [62.2, 73.8] | 81.8% [75.8, 87.0] | 0.52 [0.43, 0.60] | 0.55 | 13.7% | 18.2% | 14.4% [8.3, 22.4] of 132 | 7.7% [2.5, 14.2] of 91 | 68.0% (259) |
| Gemma-4 26B-MoE | FT-ToS;DR | 250 | 67.6% [59.9, 76.1] | 80.0% [73.6, 86.5] | 0.52 [0.41, 0.64] | 0.51 | 15.6% | 16.8% | 19.0% [12.3, 26.3] of 105 | 13.8% [5.6, 23.9] of 80 | 64.7% (204) |
| Gemma-3 27B | FT-ToS;DR | 365 | 69.0% [62.3, 75.1] | 83.8% [77.6, 89.6] | 0.54 [0.44, 0.63] | 0.59 | 17.0% | 14.0% | 20.0% [10.7, 31.0] of 140 | 5.3% [2.2, 9.4] of 132 | 62.8% (282) |
| Gemma-4 31B | FT-ToS;DR | 410 | 68.0% [62.9, 74.0] | 76.6% [71.8, 81.7] | 0.53 [0.45, 0.62] | 0.50 | 18.0% | 13.9% | 19.4% [12.9, 26.4] of 155 | 28.0% [17.9, 36.1] of 118 | 65.1% (364) |
| Gemma-4 2B | FT-aug | 220 | 69.1% [61.8, 76.3] | 78.2% [71.4, 84.8] | 0.54 [0.43, 0.65] | 0.51 | 16.4% | 14.5% | 22.0% [13.7, 31.4] of 82 | 15.5% [3.9, 24.6] of 71 | 62.3% (159) |
| Gemma-4 4B | FT-aug | 310 | 64.8% [59.9, 69.7] | 79.7% [74.8, 84.0] | 0.47 [0.40, 0.54] | 0.49 | 15.2% | 20.0% | 10.9% [5.5, 15.4] of 129 | 17.2% [11.4, 23.3] of 93 | 61.9% (252) |
| Gemma-4 26B-MoE | FT-aug | 250 | 66.0% [60.8, 71.7] | 78.0% [73.8, 83.3] | 0.50 [0.42, 0.58] | 0.51 | 18.4% | 15.6% | 18.3% [9.8, 27.7] of 93 | 24.7% [15.4, 34.4] of 81 | 61.1% (211) |
| Gemma-3 27B | FT-aug | 282 | 68.1% [61.9, 74.6] | 77.3% [70.7, 84.1] | 0.53 [0.43, 0.62] | 0.47 | 17.7% | 14.2% | 22.4% [15.1, 29.2] of 116 | 15.9% [7.0, 27.2] of 88 | 63.0% (216) |
| Gemma-4 31B | FT-aug | 326 | 72.1% [66.3, 79.0] | 81.9% [78.1, 86.7] | 0.59 [0.51, 0.69] | 0.61 | 18.1% | 9.8% | 21.5% [13.0, 29.6] of 121 | 14.9% [7.5, 22.4] of 101 | 68.2% (283) |
| Gemma-4 2B | FT-aux | 181 | 41.4% [34.5, 46.6] | 53.6% [41.4, 61.7] | 0.17 [0.08, 0.23] | 0.20 | 51.4% | 7.2% | 55.9% [41.0, 79.5] of 59 | 68.2% [50.0, 86.9] of 66 | 41.9% (160) |
| Gemma-4 4B | FT-aux | 384 | 53.1% [45.5, 61.9] | 63.3% [55.8, 71.0] | 0.29 [0.20, 0.40] | 0.26 | 34.4% | 12.5% | 32.2% [20.6, 45.7] of 171 | 52.5% [35.9, 66.7] of 99 | 52.7% (349) |
| Gemma-4 26B-MoE | FT-aux | 178 | 56.7% [48.5, 65.1] | 63.5% [57.4, 69.7] | 0.31 [0.20, 0.41] | 0.24 | 32.6% | 10.7% | 36.8% [23.0, 53.0] of 87 | 36.8% [24.0, 54.8] of 38 | 57.6% (165) |
| Gemma-3 27B | FT-aux | 326 | 44.2% [38.0, 51.2] | 61.3% [54.0, 70.0] | 0.18 [0.08, 0.28] | 0.24 | 43.3% | 12.6% | 52.9% [41.1, 64.5] of 119 | 33.3% [17.2, 53.6] of 102 | 43.7% (302) |
| Gemma-4 31B | FT-aux | 266 | 54.1% [45.2, 63.1] | 68.8% [62.9, 76.1] | 0.29 [0.16, 0.42] | 0.37 | 33.1% | 12.8% | 38.9% [27.6, 52.7] of 113 | 28.3% [13.0, 47.7] of 60 | 53.8% (247) |
| GPT 5.4 | zero-shot | 503 | 52.7% [47.5, 58.4] | 65.0% [60.4, 69.8] | 0.31 [0.24, 0.39] | 0.31 | 33.6% | 13.7% | 50.7% [45.5, 56.1] of 201 | 24.2% [13.5, 35.6] of 128 | 53.7% (451) |
| Claude Sonnet 5 | zero-shot | 359 | 47.9% [41.8, 54.6] | 59.6% [53.9, 66.3] | 0.23 [0.14, 0.33] | 0.19 | 34.0% | 18.1% | 53.3% [44.6, 61.4] of 137 | 26.7% [15.2, 37.9] of 90 | 46.5% (303) |
| Gemini 3.8 Flash | zero-shot | 235 | 48.1% [43.1, 53.6] | 60.4% [55.5, 65.6] | 0.24 [0.16, 0.32] | 0.21 | 31.1% | 20.9% | 57.5% [48.7, 67.1] of 87 | 19.4% [10.2, 29.1] of 62 | 45.6% (206) |
| Grok 4.3 | zero-shot | 180 | 47.2% [40.8, 54.1] | 55.6% [49.6, 61.8] | 0.22 [0.11, 0.33] | 0.19 | 42.2% | 10.6% | 77.5% [67.2, 87.7] of 71 | 32.6% [17.4, 50.0] of 43 | 47.5% (158) |

### Table 3. Grades of all findings, matcher tiers, and run health

| Model | Approach | Findings adverse | neutral | good | Pairs tier 1 | tier 2 | tier 3 | Documents not parsed of 73 | Responses cut at the output cap of 73 | Flag (more than 2% not parsed) |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B | zero-shot | 44.2% | 36.7% | 19.0% | 87.0% | 8.1% | 4.8% | 0 | 0 |  |
| Gemma-4 4B | zero-shot | 53.7% | 27.4% | 18.9% | 84.9% | 8.4% | 6.6% | 0 | 0 |  |
| Gemma-4 26B-MoE | zero-shot | 43.5% | 47.4% | 9.0% | 88.3% | 8.2% | 3.5% | 0 | 0 |  |
| Gemma-3 27B | zero-shot | 45.8% | 37.2% | 17.0% | 88.9% | 6.5% | 4.6% | 0 | 0 |  |
| Gemma-4 31B | zero-shot | 40.9% | 43.0% | 16.1% | 82.6% | 10.9% | 6.4% | 0 | 0 |  |
| Gemma-4 2B | RAG | 46.2% | 33.1% | 20.7% | 83.3% | 8.0% | 8.8% | 0 | 0 |  |
| Gemma-4 4B | RAG | 51.2% | 25.3% | 23.5% | 84.1% | 10.2% | 5.6% | 0 | 0 |  |
| Gemma-4 26B-MoE | RAG | 39.3% | 49.6% | 11.1% | 90.0% | 5.4% | 4.5% | 0 | 0 |  |
| Gemma-3 27B | RAG | 45.7% | 39.2% | 15.1% | 84.5% | 7.5% | 7.9% | 0 | 0 |  |
| Gemma-4 31B | RAG | 40.0% | 44.2% | 15.8% | 84.9% | 10.6% | 4.6% | 0 | 0 |  |
| Gemma-4 2B | FT-ToS;DR | 33.9% | 31.4% | 34.7% | 79.9% | 12.8% | 7.3% | 2 | 13 | FLAG |
| Gemma-4 4B | FT-ToS;DR | 24.3% | 40.8% | 35.0% | 82.7% | 8.3% | 8.9% | 0 | 10 |  |
| Gemma-4 26B-MoE | FT-ToS;DR | 29.9% | 35.3% | 34.8% | 81.6% | 10.8% | 7.6% | 2 | 7 | FLAG |
| Gemma-3 27B | FT-ToS;DR | 27.4% | 34.4% | 38.1% | 77.3% | 17.0% | 5.8% | 0 | 5 |  |
| Gemma-4 31B | FT-ToS;DR | 34.4% | 36.8% | 28.8% | 88.8% | 9.3% | 2.0% | 0 | 5 |  |
| Gemma-4 2B | FT-aug | 30.0% | 36.4% | 33.6% | 72.3% | 13.2% | 14.5% | 0 | 1 |  |
| Gemma-4 4B | FT-aug | 25.3% | 38.3% | 36.4% | 81.3% | 12.9% | 5.8% | 0 | 1 |  |
| Gemma-4 26B-MoE | FT-aug | 36.1% | 32.2% | 31.7% | 84.4% | 9.2% | 6.4% | 0 | 7 |  |
| Gemma-3 27B | FT-aug | 28.8% | 39.4% | 31.7% | 76.6% | 14.2% | 9.2% | 2 | 0 | FLAG |
| Gemma-4 31B | FT-aug | 35.2% | 34.1% | 30.8% | 86.8% | 8.6% | 4.6% | 0 | 5 |  |
| Gemma-4 2B | FT-aux | 56.0% | 40.5% | 3.6% | 88.4% | 6.6% | 5.0% | 3 | 8 | FLAG |
| Gemma-4 4B | FT-aux | 39.1% | 56.8% | 4.2% | 90.9% | 4.9% | 4.2% | 0 | 10 |  |
| Gemma-4 26B-MoE | FT-aux | 31.9% | 61.9% | 6.2% | 92.7% | 2.8% | 4.5% | 1 | 25 |  |
| Gemma-3 27B | FT-aux | 35.4% | 54.5% | 10.1% | 92.6% | 4.6% | 2.8% | 1 | 14 |  |
| Gemma-4 31B | FT-aux | 38.6% | 51.4% | 10.0% | 92.9% | 4.5% | 2.6% | 3 | 15 | FLAG |
| GPT 5.4 | zero-shot | 43.4% | 38.8% | 17.8% | 89.7% | 6.0% | 4.4% | 1 | 0 |  |
| Claude Sonnet 5 | zero-shot | 42.8% | 42.7% | 14.5% | 84.4% | 10.3% | 5.3% | 0 | 0 |  |
| Gemini 3.8 Flash | zero-shot | 47.8% | 29.4% | 22.9% | 87.7% | 7.7% | 4.7% | 1 | 0 |  |
| Grok 4.3 | zero-shot | 58.3% | 26.6% | 15.1% | 87.8% | 8.3% | 3.9% | 0 | 0 |  |

### Table 4. Grade tables (rows volunteer grade, columns model grade, order good, neutral, bad, blocker)

| Model | Approach | good row | neutral row | bad row | blocker row |
|---|---|---|---|---|---|
| Gemma-4 2B | zero-shot | 52 22 11 0 | 8 34 55 4 | 2 29 41 2 | 0 0 8 0 |
| Gemma-4 4B | zero-shot | 66 18 15 1 | 10 49 87 23 | 5 33 67 6 | 0 2 10 0 |
| Gemma-4 26B-MoE | zero-shot | 17 17 16 0 | 4 32 46 4 | 1 40 42 1 | 0 2 9 0 |
| Gemma-3 27B | zero-shot | 35 18 16 0 | 21 48 74 4 | 3 28 49 1 | 0 1 9 0 |
| Gemma-4 31B | zero-shot | 34 13 13 0 | 6 45 47 0 | 7 30 54 2 | 0 2 12 0 |
| Gemma-4 2B | RAG | 41 15 13 0 | 6 27 67 1 | 2 14 53 1 | 0 1 10 0 |
| Gemma-4 4B | RAG | 76 15 22 1 | 13 41 88 25 | 5 20 52 3 | 0 2 9 0 |
| Gemma-4 26B-MoE | RAG | 22 19 13 0 | 5 30 42 1 | 6 41 32 0 | 0 2 8 0 |
| Gemma-3 27B | RAG | 29 20 15 0 | 5 42 57 2 | 1 27 56 1 | 0 1 9 0 |
| Gemma-4 31B | RAG | 38 14 14 0 | 7 44 48 0 | 5 44 56 0 | 0 4 10 0 |
| Gemma-4 2B | FT-ToS;DR | 46 4 16 0 | 4 45 34 0 | 8 6 45 0 | 1 1 9 0 |
| Gemma-4 4B | FT-ToS;DR | 67 17 7 0 | 14 99 19 0 | 8 21 47 0 | 0 2 12 0 |
| Gemma-4 26B-MoE | FT-ToS;DR | 61 8 11 0 | 15 70 20 0 | 8 10 38 0 | 0 1 8 0 |
| Gemma-3 27B | FT-ToS;DR | 101 24 5 2 | 22 90 23 5 | 11 12 56 3 | 0 1 5 5 |
| Gemma-4 31B | FT-ToS;DR | 75 10 33 0 | 17 108 30 0 | 10 15 94 1 | 1 7 7 2 |
| Gemma-4 2B | FT-aug | 53 7 10 1 | 11 53 17 1 | 5 13 45 0 | 0 1 2 1 |
| Gemma-4 4B | FT-aug | 61 16 16 0 | 20 95 14 0 | 16 15 45 1 | 0 2 9 0 |
| Gemma-4 26B-MoE | FT-aug | 52 9 20 0 | 18 58 17 0 | 8 8 55 0 | 0 2 3 0 |
| Gemma-3 27B | FT-aug | 66 8 14 0 | 15 75 25 1 | 5 18 47 2 | 0 1 1 4 |
| Gemma-4 31B | FT-aug | 72 14 13 2 | 9 86 24 2 | 5 11 73 4 | 0 2 5 4 |
| Gemma-4 2B | FT-aux | 6 15 45 0 | 2 24 33 0 | 0 6 45 0 | 0 0 5 0 |
| Gemma-4 4B | FT-aux | 22 25 52 0 | 2 114 55 0 | 0 29 68 0 | 0 5 12 0 |
| Gemma-4 26B-MoE | FT-aux | 12 12 14 0 | 0 55 32 0 | 1 15 34 0 | 0 3 0 0 |
| Gemma-3 27B | FT-aux | 24 44 34 0 | 3 53 63 0 | 0 29 67 0 | 0 0 9 0 |
| Gemma-4 31B | FT-aux | 16 27 17 0 | 4 65 44 0 | 2 19 63 0 | 0 1 8 0 |
| GPT 5.4 | zero-shot | 72 25 29 2 | 13 86 90 12 | 4 35 104 11 | 1 3 13 3 |
| Claude Sonnet 5 | zero-shot | 44 22 24 0 | 7 57 65 8 | 3 39 71 3 | 0 6 10 0 |
| Gemini 3.8 Flash | zero-shot | 40 10 12 0 | 9 28 50 0 | 4 24 45 1 | 0 3 9 0 |
| Grok 4.3 | zero-shot | 23 6 14 0 | 3 13 53 2 | 1 9 49 1 | 0 1 5 0 |

### Table 5. Run-to-run variation, three runs of four zero-shot arms

| Model | Quantity | Run 1 | Run 2 | Run 3 | Min | Max | Range |
|---|---|---|---|---|---|---|---|
| Gemma-4 2B | Coverage | 34.6% | 35.0% | 30.0% | 30.0% | 35.0% | 5.0 points |
| Gemma-4 2B | Matched share | 28.9% | 30.0% | 29.0% | 28.9% | 30.0% | 1.1 points |
| Gemma-4 2B | Same grade | 47.4% | 44.8% | 47.4% | 44.8% | 47.4% | 2.6 points |
| Gemma-4 2B | Adverse vs not | 62.3% | 60.4% | 61.8% | 60.4% | 62.3% | 1.9 points |
| Gemma-4 2B | Findings | 823 | 753 | 700 | 700 | 823 | 123 |
| Gemma-4 4B | Coverage | 44.2% | 45.3% | 44.9% | 44.2% | 45.3% | 1.1 points |
| Gemma-4 4B | Matched share | 25.1% | 26.2% | 24.8% | 24.8% | 26.2% | 1.5 points |
| Gemma-4 4B | Same grade | 46.4% | 44.2% | 45.0% | 44.2% | 46.4% | 2.2 points |
| Gemma-4 4B | Adverse vs not | 57.7% | 56.6% | 56.7% | 56.6% | 57.7% | 1.1 points |
| Gemma-4 4B | Findings | 1417 | 1365 | 1490 | 1365 | 1490 | 125 |
| Gemma-4 26B-MoE | Coverage | 32.3% | 30.7% | 29.6% | 29.6% | 32.3% | 2.7 points |
| Gemma-4 26B-MoE | Matched share | 39.6% | 38.0% | 37.1% | 37.1% | 39.6% | 2.5 points |
| Gemma-4 26B-MoE | Same grade | 39.4% | 41.6% | 43.1% | 39.4% | 43.1% | 3.7 points |
| Gemma-4 26B-MoE | Adverse vs not | 52.8% | 55.3% | 54.0% | 52.8% | 55.3% | 2.4 points |
| Gemma-4 26B-MoE | Findings | 487 | 484 | 482 | 482 | 487 | 5 |
| Gemma-3 27B | Coverage | 38.7% | 38.6% | 38.0% | 38.0% | 38.7% | 0.7 points |
| Gemma-3 27B | Matched share | 27.3% | 28.4% | 27.8% | 27.3% | 28.4% | 1.1 points |
| Gemma-3 27B | Same grade | 43.0% | 44.3% | 45.0% | 43.0% | 45.0% | 2.0 points |
| Gemma-3 27B | Adverse vs not | 59.0% | 59.9% | 61.1% | 59.0% | 61.1% | 2.1 points |
| Gemma-3 27B | Findings | 960 | 947 | 944 | 944 | 960 | 16 |

### Table 6. Paired differences against zero-shot, same model (points; * interval excludes zero)

| Model | Approach | Coverage | Matched share | Same grade | Adverse vs not | Kappa, four grades |
|---|---|---|---|---|---|---|
| Gemma-4 2B | RAG | -2.3 [-5.5, +0.7] | -1.7 [-6.0, +2.5] | +0.8 [-5.5, +7.4] | -1.4 [-7.3, +4.6] | +0.02 [-0.07, +0.12] |
| Gemma-4 4B | RAG | -3.0 [-8.2, +2.2] | +2.1 [-1.1, +4.7] | -1.0 [-8.0, +6.2] | -1.5 [-7.4, +4.9] | +0.01 [-0.09, +0.11] |
| Gemma-4 26B-MoE | RAG | -2.2 [-3.9, -0.5] * | +1.0 [-2.2, +3.7] | -1.4 [-8.3, +5.8] | -0.3 [-7.8, +6.7] | -0.01 [-0.12, +0.11] |
| Gemma-3 27B | RAG | -3.2 [-8.4, +2.0] | -0.4 [-3.3, +3.0] | +4.9 [-1.4, +11.2] | +2.2 [-8.8, +11.8] | +0.06 [-0.03, +0.14] |
| Gemma-4 31B | RAG | +2.4 [-0.7, +5.3] | -0.6 [-3.4, +2.1] | -1.6 [-6.6, +2.4] | -3.1 [-8.0, +1.2] | -0.03 [-0.11, +0.03] |
| Gemma-4 2B | FT-ToS;DR | -6.9 [-13.4, +0.0] | +4.6 [-2.5, +11.7] | +14.7 [+8.2, +21.9] * | +7.5 [+1.5, +14.7] * | +0.22 [+0.12, +0.32] * |
| Gemma-4 4B | FT-ToS;DR | -4.9 [-11.6, +2.2] | +17.3 [+11.3, +23.1] * | +21.6 [+14.0, +29.1] * | +24.1 [+16.6, +31.9] * | +0.28 [+0.17, +0.38] * |
| Gemma-4 26B-MoE | FT-ToS;DR | +0.7 [-4.4, +6.3] | +6.6 [+1.6, +11.8] * | +28.2 [+18.9, +37.8] * | +27.2 [+18.8, +35.2] * | +0.45 [+0.29, +0.60] * |
| Gemma-3 27B | FT-ToS;DR | +4.6 [-0.7, +10.0] | +4.6 [+0.4, +8.6] * | +26.0 [+20.6, +31.4] * | +24.9 [+17.2, +32.8] * | +0.38 [+0.29, +0.47] * |
| Gemma-4 31B | FT-ToS;DR | +18.5 [+9.9, +26.5] * | +10.4 [+4.0, +16.6] * | +17.9 [+10.0, +25.1] * | +13.9 [+6.8, +20.4] * | +0.28 [+0.15, +0.39] * |
| Gemma-4 2B | FT-aug | -5.7 [-11.6, +0.0] | +12.0 [+5.4, +17.9] * | +21.7 [+9.9, +33.4] * | +15.9 [+6.0, +26.1] * | +0.31 [+0.13, +0.48] * |
| Gemma-4 4B | FT-aug | -4.4 [-9.0, -0.1] * | +16.5 [+11.5, +20.8] * | +18.4 [+9.8, +25.8] * | +22.0 [+14.2, +28.7] * | +0.23 [+0.11, +0.35] * |
| Gemma-4 26B-MoE | FT-aug | +1.1 [-3.8, +6.6] | +10.6 [+4.0, +18.0] * | +26.6 [+19.2, +34.2] * | +25.2 [+18.2, +32.6] * | +0.42 [+0.29, +0.56] * |
| Gemma-3 27B | FT-aug | -5.7 [-12.2, +0.6] | +9.4 [+3.1, +15.2] * | +25.1 [+18.2, +31.5] * | +18.3 [+10.9, +26.3] * | +0.37 [+0.25, +0.47] * |
| Gemma-4 31B | FT-aug | +7.6 [+1.5, +13.1] * | +10.2 [+6.3, +14.3] * | +21.9 [+15.9, +27.8] * | +19.3 [+13.0, +25.2] * | +0.34 [+0.25, +0.43] * |
| Gemma-4 2B | FT-aux | -11.9 [-22.7, -1.2] * | +0.0 [-5.0, +7.0] | -6.0 [-16.2, +2.6] | -8.7 [-22.7, +2.4] | -0.07 [-0.21, +0.06] |
| Gemma-4 4B | FT-aux | -0.1 [-6.8, +5.3] | +6.5 [+2.6, +12.2] * | +6.7 [-1.7, +16.2] | +5.6 [-5.2, +16.9] | +0.05 [-0.04, +0.17] |
| Gemma-4 26B-MoE | FT-aux | -8.2 [-15.2, -1.2] * | -7.2 [-14.7, +0.8] | +17.3 [+7.5, +26.4] * | +10.7 [+1.5, +19.1] * | +0.23 [+0.07, +0.38] * |
| Gemma-3 27B | FT-aux | +2.2 [-7.2, +11.3] | -5.3 [-9.6, +3.0] | +1.2 [-5.0, +8.1] | +2.4 [-8.6, +13.7] | +0.01 [-0.08, +0.12] |
| Gemma-4 31B | FT-aux | -0.4 [-9.7, +8.3] | -0.1 [-5.6, +5.1] | +3.9 [-3.2, +11.2] | +6.2 [+1.0, +10.8] * | +0.04 [-0.08, +0.15] |

### Table 7. Best local arm against each hosted arm (local minus hosted, points; * interval excludes zero)

The best local arm is picked per quantity from Tables 1 and 2, after seeing them, which favors the local side. The second line of each cell pair uses the best local zero-shot arm.

| Hosted arm | Quantity | Best local arm | Local minus hosted | Best local zero-shot arm | Local minus hosted |
|---|---|---|---|---|---|
| GPT 5.4 | Coverage | Gemma-4 31B FT-ToS;DR | -9.3 [-16.5, -2.4] * | Gemma-4 4B zero-shot | -20.1 [-25.0, -15.2] * |
| GPT 5.4 | Matched share | Gemma-4 26B-MoE FT-aug | +28.5 [+22.4, +34.0] * | Gemma-4 26B-MoE zero-shot | +17.8 [+13.9, +21.9] * |
| GPT 5.4 | Same grade | Gemma-4 31B FT-aug | +19.4 [+13.2, +25.9] * | Gemma-4 31B zero-shot | -2.5 [-8.1, +3.7] |
| Claude Sonnet 5 | Coverage | Gemma-4 31B FT-ToS;DR | +7.0 [-0.9, +14.8] | Gemma-4 4B zero-shot | -3.7 [-8.6, +0.7] |
| Claude Sonnet 5 | Matched share | Gemma-4 26B-MoE FT-aug | +24.9 [+19.8, +29.4] * | Gemma-4 26B-MoE zero-shot | +14.3 [+9.9, +18.2] * |
| Claude Sonnet 5 | Same grade | Gemma-4 31B FT-aug | +24.2 [+16.9, +31.3] * | Gemma-4 31B zero-shot | +2.3 [-3.4, +7.4] |
| Gemini 3.8 Flash | Coverage | Gemma-4 31B FT-ToS;DR | +21.8 [+14.7, +28.5] * | Gemma-4 4B zero-shot | +11.0 [+6.4, +15.5] * |
| Gemini 3.8 Flash | Matched share | Gemma-4 26B-MoE FT-aug | +16.0 [+10.5, +21.3] * | Gemma-4 26B-MoE zero-shot | +5.3 [+1.5, +9.1] * |
| Gemini 3.8 Flash | Same grade | Gemma-4 31B FT-aug | +24.0 [+17.9, +30.9] * | Gemma-4 31B zero-shot | +2.1 [-3.8, +8.6] |
| Grok 4.3 | Coverage | Gemma-4 31B FT-ToS;DR | +29.8 [+21.3, +37.5] * | Gemma-4 4B zero-shot | +19.1 [+14.6, +23.1] * |
| Grok 4.3 | Matched share | Gemma-4 26B-MoE FT-aug | +10.2 [+2.6, +17.1] * | Gemma-4 26B-MoE zero-shot | -0.5 [-6.2, +5.2] |
| Grok 4.3 | Same grade | Gemma-4 31B FT-aug | +24.9 [+18.6, +31.5] * | Gemma-4 31B zero-shot | +3.0 [-3.4, +9.5] |

### Table 8. Checks of the matcher that need no labels

Swap: the findings of each service are scored against the points of the next service. Unrelated pairs: a finding and a point of another service whose ToS;DR case does not occur in the finding's service. Own service, claim route: points with a finding that passes the claim route in the real run, whatever the passage criterion says.

| Model | Approach | Swap: points matched of 735 | Swap share | Unrelated pairs passing similarity and entailment | Own service, claim route: points of 735 | Points matched by tier 1 | Points matched by tiers 2 and 3 only |
|---|---|---|---|---|---|---|---|
| Gemma-4 2B | zero-shot | 52 | 7.1% | 0.39% of 4115 | 86 (11.7%) | 212 | 35 |
| Gemma-4 4B | zero-shot | 74 | 10.1% | 0.30% of 7085 | 126 (17.1%) | 263 | 53 |
| Gemma-4 26B-MoE | zero-shot | 45 | 6.1% | 0.25% of 2435 | 73 (9.9%) | 200 | 28 |
| Gemma-3 27B | zero-shot | 43 | 5.9% | 0.15% of 4800 | 82 (11.2%) | 242 | 31 |
| Gemma-4 31B | zero-shot | 52 | 7.1% | 0.20% of 3450 | 99 (13.5%) | 213 | 46 |
| Gemma-4 2B | RAG | 60 | 8.2% | 0.31% of 3915 | 91 (12.4%) | 192 | 37 |
| Gemma-4 4B | RAG | 70 | 9.5% | 0.44% of 6325 | 119 (16.2%) | 246 | 48 |
| Gemma-4 26B-MoE | RAG | 33 | 4.5% | 0.27% of 2250 | 69 (9.4%) | 194 | 19 |
| Gemma-3 27B | RAG | 45 | 6.1% | 0.14% of 4345 | 85 (11.6%) | 217 | 36 |
| Gemma-4 31B | RAG | 58 | 7.9% | 0.32% of 3725 | 111 (15.1%) | 234 | 42 |
| Gemma-4 2B | FT-ToS;DR | 73 | 9.9% | 0.91% of 2420 | 90 (12.2%) | 155 | 42 |
| Gemma-4 4B | FT-ToS;DR | 69 | 9.4% | 1.02% of 2845 | 110 (15.0%) | 232 | 45 |
| Gemma-4 26B-MoE | FT-ToS;DR | 45 | 6.1% | 0.40% of 2010 | 88 (12.0%) | 191 | 41 |
| Gemma-3 27B | FT-ToS;DR | 91 | 12.4% | 0.39% of 4645 | 143 (19.5%) | 246 | 60 |
| Gemma-4 31B | FT-ToS;DR | 81 | 11.0% | 0.31% of 3230 | 141 (19.2%) | 344 | 43 |
| Gemma-4 2B | FT-aug | 71 | 9.7% | 0.71% of 2115 | 105 (14.3%) | 148 | 56 |
| Gemma-4 4B | FT-aug | 65 | 8.8% | 0.66% of 2900 | 118 (16.1%) | 234 | 48 |
| Gemma-4 26B-MoE | FT-aug | 66 | 9.0% | 0.78% of 1800 | 91 (12.4%) | 197 | 39 |
| Gemma-3 27B | FT-aug | 69 | 9.4% | 0.29% of 3120 | 113 (15.4%) | 186 | 50 |
| Gemma-4 31B | FT-aug | 71 | 9.7% | 0.40% of 2745 | 122 (16.6%) | 271 | 42 |
| Gemma-4 2B | FT-aux | 30 | 4.1% | 0.08% of 2520 | 51 (6.9%) | 145 | 16 |
| Gemma-4 4B | FT-aux | 52 | 7.1% | 0.18% of 4440 | 93 (12.7%) | 282 | 31 |
| Gemma-4 26B-MoE | FT-aux | 32 | 4.7% | 0.41% of 1930 | 48 (6.5%) | 160 | 9 |
| Gemma-3 27B | FT-aux | 37 | 5.0% | 0.07% of 5435 | 73 (9.9%) | 266 | 21 |
| Gemma-4 31B | FT-aux | 36 | 4.9% | 0.08% of 2510 | 65 (8.8%) | 239 | 14 |
| GPT 5.4 | zero-shot | 75 | 10.2% | 0.17% of 10080 | 153 (20.8%) | 413 | 42 |
| Claude Sonnet 5 | zero-shot | 75 | 10.2% | 0.19% of 6230 | 131 (17.8%) | 283 | 57 |
| Gemini 3.8 Flash | zero-shot | 36 | 4.9% | 0.14% of 2930 | 76 (10.3%) | 205 | 29 |
| Grok 4.3 | zero-shot | 35 | 4.8% | 0.10% of 1920 | 63 (8.6%) | 156 | 23 |

## 3. Model against model with the same rule

The same rule was applied to the findings of two runs on the same services, with a finding of run B in the place of the point. Source: `results/v4/matcher_only/cross_model.json`. One CPU job (Slurm 3736363, 32 cores) took 2 h 08 min 36 s for 68 pairs of runs. Of 7708 s in the script, 6505 s went to the entailment model, 1164 s to the encoder, and 32 s to locating quotes.

Adaptations, each forced by the missing point:

1. The entailment hypothesis was the point's statement. Here it is the other finding's title.
2. The point's claim text was its statement and case title. Here both sides use the finding's title and explanation.
3. The point's quote was located in every document of the service. Here both sides are located as findings are, in the finding's own document first.
4. Entailment ran from the finding to the point. Two findings have no fixed direction, so entailment holds if it holds in either direction. The one-way flags are stored.
5. Rule v2.3 reads entailment only on the claim route, so entailment was computed only for closest partners that pass similarity. The match decision and the tier are unchanged by this. Two reason codes lose detail, as the script header states.
6. The similarity cutoff is the fixed 0.6865 and was not recalibrated. It was set on finding-against-point pairs, and finding-against-finding texts are longer on both sides.
7. Unrelated pairs are pairs of different services. Findings carry no ToS;DR case, so the case condition is dropped.
8. Every finding of both runs counts, because there is no staleness filter for findings.
9. A finding can match several findings of the other run. The shares count a finding once. Grade agreement is on all matched pairs, and the one-to-one subset is stored.
10. The swap check scores A's findings of each service against B's findings of the next service.
11. An addition that the task did not ask for. The three runs of the four repeated zero-shot arms were scored against each other, as the reference for two runs of one model.

The fixed cutoff is looser between findings than between a finding and a point. Similarity passes 0.5% to 2.9% of different-service finding pairs in the zero-shot set, against a design value of 1%. The swap check matches 1.1% to 12.4% of a run's findings in the zero-shot set and 4.1% to 15.3% in the approach set. The tier 1 share in parentheses does not depend on the cutoff and is the safer figure.

### Table 9. Reference, repeat runs of one model

| A | B | A's findings | B's findings | A matched in B (tier 1 only) | B matched in A (tier 1 only) | Graded pairs | Same grade | Adverse vs not | Kappa, four grades | Swap, A and B |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B zero-shot run 1 | Gemma-4 2B zero-shot run 2 | 823 | 753 | 62.6% (57.1%) | 67.2% (61.4%) | 548 | 88.0% | 92.5% | 0.82 | 9.2%, 10.1% |
| Gemma-4 2B zero-shot run 1 | Gemma-4 2B zero-shot run 3 | 823 | 700 | 57.4% (53.8%) | 66.0% (61.4%) | 496 | 87.9% | 92.1% | 0.82 | 8.5%, 10.0% |
| Gemma-4 2B zero-shot run 2 | Gemma-4 2B zero-shot run 3 | 753 | 700 | 60.3% (55.9%) | 63.6% (58.3%) | 479 | 88.9% | 92.7% | 0.83 | 7.7%, 8.3% |
| Gemma-4 4B zero-shot run 1 | Gemma-4 4B zero-shot run 2 | 1417 | 1365 | 81.9% (81.2%) | 82.9% (82.2%) | 1510 | 99.1% | 99.7% | 0.99 | 7.1%, 7.4% |
| Gemma-4 4B zero-shot run 1 | Gemma-4 4B zero-shot run 3 | 1417 | 1490 | 83.3% (82.9%) | 81.1% (80.6%) | 1590 | 98.4% | 98.8% | 0.98 | 8.3%, 7.9% |
| Gemma-4 4B zero-shot run 2 | Gemma-4 4B zero-shot run 3 | 1365 | 1490 | 86.1% (85.3%) | 82.8% (82.1%) | 1616 | 99.0% | 99.6% | 0.99 | 8.0%, 7.3% |
| Gemma-4 26B-MoE zero-shot run 1 | Gemma-4 26B-MoE zero-shot run 2 | 487 | 484 | 88.7% (86.2%) | 89.5% (86.8%) | 440 | 92.7% | 94.3% | 0.88 | 7.4%, 7.4% |
| Gemma-4 26B-MoE zero-shot run 1 | Gemma-4 26B-MoE zero-shot run 3 | 487 | 482 | 85.4% (81.7%) | 86.9% (83.4%) | 424 | 93.2% | 94.6% | 0.89 | 8.0%, 8.1% |
| Gemma-4 26B-MoE zero-shot run 2 | Gemma-4 26B-MoE zero-shot run 3 | 484 | 482 | 85.7% (82.9%) | 85.9% (83.2%) | 422 | 92.9% | 93.6% | 0.88 | 8.5%, 8.5% |
| Gemma-3 27B zero-shot run 1 | Gemma-3 27B zero-shot run 2 | 960 | 947 | 90.8% (90.3%) | 92.3% (91.8%) | 937 | 96.4% | 99.8% | 0.94 | 6.9%, 7.0% |
| Gemma-3 27B zero-shot run 1 | Gemma-3 27B zero-shot run 3 | 960 | 944 | 76.1% (72.8%) | 77.6% (74.6%) | 752 | 90.0% | 92.8% | 0.84 | 6.8%, 6.9% |
| Gemma-3 27B zero-shot run 2 | Gemma-3 27B zero-shot run 3 | 947 | 944 | 75.7% (72.9%) | 75.3% (73.1%) | 735 | 89.9% | 92.9% | 0.84 | 6.9%, 6.9% |

### Table 10. Zero-shot against the other approaches of the same local model

| A | B | A's findings | B's findings | A matched in B (tier 1 only) | B matched in A (tier 1 only) | Graded pairs | Same grade | Adverse vs not | Kappa, four grades | Swap, A and B |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B zero-shot | Gemma-4 2B RAG | 823 | 783 | 49.2% (40.8%) | 52.1% (43.3%) | 449 | 79.5% | 88.0% | 0.69 | 9.7%, 10.2% |
| Gemma-4 2B zero-shot | Gemma-4 2B FT-ToS;DR | 823 | 484 | 31.2% (24.3%) | 46.3% (36.8%) | 285 | 40.4% | 53.7% | 0.13 | 7.8%, 13.2% |
| Gemma-4 2B zero-shot | Gemma-4 2B FT-aug | 823 | 423 | 29.3% (23.9%) | 47.8% (38.8%) | 259 | 34.0% | 52.9% | -0.00 | 6.4%, 12.5% |
| Gemma-4 2B zero-shot | Gemma-4 2B FT-aux | 823 | 504 | 28.8% (23.6%) | 44.0% (35.7%) | 259 | 35.9% | 42.9% | -0.02 | 4.1%, 6.7% |
| Gemma-4 4B zero-shot | Gemma-4 4B RAG | 1417 | 1265 | 58.2% (53.5%) | 64.3% (59.1%) | 1034 | 84.5% | 91.1% | 0.77 | 8.2%, 9.2% |
| Gemma-4 4B zero-shot | Gemma-4 4B FT-ToS;DR | 1417 | 569 | 31.6% (27.4%) | 58.5% (49.6%) | 486 | 39.9% | 53.3% | 0.16 | 5.6%, 13.9% |
| Gemma-4 4B zero-shot | Gemma-4 4B FT-aug | 1417 | 580 | 31.8% (28.7%) | 55.5% (50.0%) | 482 | 42.5% | 56.4% | 0.16 | 6.3%, 15.3% |
| Gemma-4 4B zero-shot | Gemma-4 4B FT-aux | 1417 | 888 | 44.2% (40.5%) | 53.9% (47.7%) | 752 | 35.2% | 41.5% | -0.03 | 5.6%, 8.9% |
| Gemma-4 26B-MoE zero-shot | Gemma-4 26B-MoE RAG | 487 | 450 | 77.4% (71.7%) | 83.3% (77.3%) | 386 | 86.5% | 89.9% | 0.78 | 6.4%, 6.9% |
| Gemma-4 26B-MoE zero-shot | Gemma-4 26B-MoE FT-ToS;DR | 487 | 402 | 42.3% (36.8%) | 48.8% (42.5%) | 223 | 44.4% | 65.9% | 0.17 | 8.8%, 10.7% |
| Gemma-4 26B-MoE zero-shot | Gemma-4 26B-MoE FT-aug | 487 | 360 | 40.2% (35.5%) | 48.9% (42.5%) | 203 | 45.8% | 58.6% | 0.16 | 6.4%, 8.6% |
| Gemma-4 26B-MoE zero-shot | Gemma-4 26B-MoE FT-aux | 487 | 386 | 43.7% (38.8%) | 50.5% (44.6%) | 217 | 60.4% | 69.1% | 0.32 | 4.3%, 5.4% |
| Gemma-3 27B zero-shot | Gemma-3 27B RAG | 960 | 869 | 64.0% (59.4%) | 70.8% (65.1%) | 638 | 81.7% | 87.1% | 0.71 | 4.8%, 5.3% |
| Gemma-3 27B zero-shot | Gemma-3 27B FT-ToS;DR | 960 | 929 | 54.4% (48.3%) | 53.5% (47.9%) | 600 | 41.0% | 62.0% | 0.14 | 6.0%, 6.2% |
| Gemma-3 27B zero-shot | Gemma-3 27B FT-aug | 960 | 624 | 36.1% (31.4%) | 51.4% (44.9%) | 392 | 43.1% | 63.5% | 0.16 | 4.7%, 7.2% |
| Gemma-3 27B zero-shot | Gemma-3 27B FT-aux | 960 | 1087 | 50.7% (46.7%) | 41.2% (37.7%) | 558 | 62.7% | 72.4% | 0.40 | 4.8%, 4.2% |
| Gemma-4 31B zero-shot | Gemma-4 31B RAG | 690 | 745 | 88.7% (84.1%) | 83.0% (78.5%) | 626 | 91.4% | 93.3% | 0.86 | 7.8%, 7.2% |
| Gemma-4 31B zero-shot | Gemma-4 31B FT-ToS;DR | 690 | 646 | 58.7% (53.3%) | 56.3% (50.8%) | 432 | 53.7% | 63.9% | 0.28 | 8.6%, 9.1% |
| Gemma-4 31B zero-shot | Gemma-4 31B FT-aug | 690 | 549 | 49.9% (45.8%) | 55.7% (51.5%) | 365 | 50.4% | 62.5% | 0.24 | 7.0%, 8.7% |
| Gemma-4 31B zero-shot | Gemma-4 31B FT-aux | 690 | 502 | 48.4% (45.5%) | 59.6% (55.4%) | 354 | 62.1% | 68.9% | 0.37 | 4.5%, 6.2% |

### Table 11. All pairs among the nine zero-shot arms

| A | B | A's findings | B's findings | A matched in B (tier 1 only) | B matched in A (tier 1 only) | Graded pairs | Same grade | Adverse vs not | Kappa, four grades | Swap, A and B |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 2B zero-shot | Gemma-4 4B zero-shot | 823 | 1417 | 58.2% (50.5%) | 39.2% (34.5%) | 586 | 69.5% | 82.1% | 0.54 | 12.4%, 7.2% |
| Gemma-4 2B zero-shot | Gemma-4 26B-MoE zero-shot | 823 | 487 | 34.5% (28.2%) | 54.4% (44.4%) | 287 | 66.9% | 75.3% | 0.47 | 4.6%, 7.8% |
| Gemma-4 2B zero-shot | Gemma-3 27B zero-shot | 823 | 960 | 53.6% (46.9%) | 45.1% (39.1%) | 459 | 67.3% | 78.9% | 0.50 | 8.6%, 7.4% |
| Gemma-4 2B zero-shot | Gemma-4 31B zero-shot | 823 | 690 | 44.7% (38.9%) | 49.1% (42.8%) | 371 | 63.9% | 71.7% | 0.45 | 5.8%, 7.0% |
| Gemma-4 2B zero-shot | GPT 5.4 zero-shot | 823 | 2016 | 74.4% (69.9%) | 29.4% (26.7%) | 665 | 63.0% | 73.1% | 0.44 | 10.7%, 4.4% |
| Gemma-4 2B zero-shot | Claude Sonnet 5 zero-shot | 823 | 1246 | 53.0% (45.9%) | 32.6% (27.8%) | 451 | 58.5% | 69.4% | 0.38 | 7.9%, 5.2% |
| Gemma-4 2B zero-shot | Gemini 3.8 Flash zero-shot | 823 | 586 | 32.7% (29.4%) | 42.2% (37.7%) | 273 | 64.5% | 78.8% | 0.43 | 4.5%, 6.3% |
| Gemma-4 2B zero-shot | Grok 4.3 zero-shot | 823 | 384 | 30.0% (26.1%) | 55.7% (49.5%) | 247 | 70.9% | 79.8% | 0.52 | 4.0%, 8.6% |
| Gemma-4 4B zero-shot | Gemma-4 26B-MoE zero-shot | 1417 | 487 | 30.1% (26.7%) | 65.7% (57.3%) | 429 | 64.1% | 78.1% | 0.40 | 4.0%, 11.5% |
| Gemma-4 4B zero-shot | Gemma-3 27B zero-shot | 1417 | 960 | 46.6% (41.8%) | 56.4% (50.1%) | 679 | 70.4% | 79.8% | 0.52 | 5.4%, 8.0% |
| Gemma-4 4B zero-shot | Gemma-4 31B zero-shot | 1417 | 690 | 40.6% (36.3%) | 64.3% (57.5%) | 580 | 62.8% | 74.5% | 0.42 | 4.9%, 10.1% |
| Gemma-4 4B zero-shot | GPT 5.4 zero-shot | 1417 | 2016 | 75.4% (71.1%) | 41.2% (37.7%) | 1112 | 67.9% | 77.2% | 0.51 | 6.9%, 4.9% |
| Gemma-4 4B zero-shot | Claude Sonnet 5 zero-shot | 1417 | 1246 | 53.0% (46.9%) | 46.9% (41.2%) | 766 | 66.2% | 77.0% | 0.48 | 5.5%, 6.3% |
| Gemma-4 4B zero-shot | Gemini 3.8 Flash zero-shot | 1417 | 586 | 33.6% (30.6%) | 60.8% (54.6%) | 476 | 62.0% | 79.2% | 0.39 | 2.8%, 6.7% |
| Gemma-4 4B zero-shot | Grok 4.3 zero-shot | 1417 | 384 | 27.0% (23.7%) | 72.7% (63.8%) | 385 | 67.3% | 83.9% | 0.44 | 2.9%, 10.7% |
| Gemma-4 26B-MoE zero-shot | Gemma-3 27B zero-shot | 487 | 960 | 72.5% (65.3%) | 40.0% (35.2%) | 388 | 67.5% | 73.5% | 0.48 | 7.2%, 3.6% |
| Gemma-4 26B-MoE zero-shot | Gemma-4 31B zero-shot | 487 | 690 | 78.6% (69.8%) | 57.0% (49.9%) | 400 | 79.0% | 82.8% | 0.65 | 6.6%, 4.6% |
| Gemma-4 26B-MoE zero-shot | GPT 5.4 zero-shot | 487 | 2016 | 92.8% (86.2%) | 25.2% (22.7%) | 522 | 63.4% | 74.1% | 0.41 | 9.7%, 2.3% |
| Gemma-4 26B-MoE zero-shot | Claude Sonnet 5 zero-shot | 487 | 1246 | 84.8% (74.3%) | 34.8% (30.7%) | 449 | 77.3% | 84.4% | 0.63 | 7.6%, 3.0% |
| Gemma-4 26B-MoE zero-shot | Gemini 3.8 Flash zero-shot | 487 | 586 | 66.1% (57.9%) | 54.9% (48.1%) | 333 | 69.7% | 76.9% | 0.49 | 4.9%, 4.1% |
| Gemma-4 26B-MoE zero-shot | Grok 4.3 zero-shot | 487 | 384 | 54.4% (48.0%) | 69.5% (61.5%) | 277 | 70.4% | 76.9% | 0.50 | 4.7%, 6.0% |
| Gemma-3 27B zero-shot | Gemma-4 31B zero-shot | 960 | 690 | 47.6% (41.9%) | 61.7% (54.8%) | 468 | 67.9% | 75.2% | 0.49 | 3.6%, 5.1% |
| Gemma-3 27B zero-shot | GPT 5.4 zero-shot | 960 | 2016 | 80.1% (73.5%) | 36.7% (32.6%) | 830 | 68.8% | 79.4% | 0.51 | 5.5%, 2.6% |
| Gemma-3 27B zero-shot | Claude Sonnet 5 zero-shot | 960 | 1246 | 60.3% (52.7%) | 44.9% (38.8%) | 607 | 66.7% | 75.1% | 0.48 | 5.5%, 4.3% |
| Gemma-3 27B zero-shot | Gemini 3.8 Flash zero-shot | 960 | 586 | 37.5% (34.0%) | 54.9% (49.8%) | 366 | 69.7% | 79.0% | 0.48 | 2.4%, 3.9% |
| Gemma-3 27B zero-shot | Grok 4.3 zero-shot | 960 | 384 | 31.9% (28.4%) | 74.0% (66.9%) | 311 | 76.5% | 84.2% | 0.58 | 2.0%, 4.9% |
| Gemma-4 31B zero-shot | GPT 5.4 zero-shot | 690 | 2016 | 91.7% (87.0%) | 33.8% (30.8%) | 716 | 66.1% | 75.7% | 0.48 | 8.1%, 2.8% |
| Gemma-4 31B zero-shot | Claude Sonnet 5 zero-shot | 690 | 1246 | 83.9% (72.2%) | 48.2% (40.7%) | 625 | 76.5% | 83.4% | 0.63 | 8.7%, 4.8% |
| Gemma-4 31B zero-shot | Gemini 3.8 Flash zero-shot | 690 | 586 | 63.2% (57.8%) | 72.0% (66.2%) | 445 | 75.1% | 81.6% | 0.59 | 5.2%, 6.1% |
| Gemma-4 31B zero-shot | Grok 4.3 zero-shot | 690 | 384 | 45.1% (41.2%) | 79.9% (73.7%) | 319 | 77.4% | 80.9% | 0.62 | 4.1%, 7.3% |
| GPT 5.4 zero-shot | Claude Sonnet 5 zero-shot | 2016 | 1246 | 55.7% (51.6%) | 84.2% (79.3%) | 1220 | 71.4% | 79.7% | 0.56 | 3.2%, 5.2% |
| GPT 5.4 zero-shot | Gemini 3.8 Flash zero-shot | 2016 | 586 | 30.8% (29.4%) | 91.8% (89.1%) | 642 | 67.3% | 78.0% | 0.48 | 1.5%, 5.1% |
| GPT 5.4 zero-shot | Grok 4.3 zero-shot | 2016 | 384 | 18.4% (17.3%) | 88.5% (84.4%) | 384 | 73.7% | 85.4% | 0.56 | 1.1%, 5.7% |
| Claude Sonnet 5 zero-shot | Gemini 3.8 Flash zero-shot | 1246 | 586 | 42.6% (40.0%) | 85.8% (81.2%) | 555 | 70.6% | 80.9% | 0.53 | 2.1%, 4.4% |
| Claude Sonnet 5 zero-shot | Grok 4.3 zero-shot | 1246 | 384 | 27.1% (24.4%) | 84.6% (76.3%) | 352 | 74.7% | 84.9% | 0.59 | 1.9%, 6.2% |
| Gemini 3.8 Flash zero-shot | Grok 4.3 zero-shot | 586 | 384 | 44.0% (41.5%) | 68.2% (64.6%) | 268 | 75.0% | 78.7% | 0.56 | 3.1%, 4.7% |

What these tables show.

- Two runs of one model and prompt share 57.4% to 92.3% of their findings, and the shared findings carry the same grade in 87.9% to 99.1% of pairs (kappa 0.82 to 0.99).
- A zero-shot run and the RAG run of the same model share 49.2% to 88.7% of the zero-shot findings and agree on the grade in 79.5% to 91.4% of pairs. That is close to the repeat-run reference, so retrieval changes little of what is found or how it is graded.
- A zero-shot run and a fine-tuned run of the same model share less. The zero-shot findings matched in FT-ToS;DR are 31.2% to 58.7%, and the grades agree in only 39.9% to 53.7% of pairs (kappa 0.13 to 0.28). In those pairs the zero-shot run is harsher in 26.2% to 52.7% and the fine-tuned run in 7.4% to 22.5%. FT-aug gives 34.0% to 50.4% same grade.
- FT-aux against zero-shot gives 35.2% to 62.7% same grade, with kappa from -0.03 (Gemma-4 4B) to 0.40 (Gemma-3 27B).
- Different zero-shot models agree with each other on the grade in 58.5% to 79.0% of matched pairs (median 68.4%, kappa 0.38 to 0.65). Each zero-shot model agrees more with another zero-shot model than with the volunteer-curated record (39.4% to 52.7% in Table 2).
- GPT 5.4 contains most of what the other arms find. Of the findings of the five local zero-shot arms, 74.4% to 92.8% have a match in GPT 5.4 (69.9% to 87.0% by tier 1 alone), and 25.2% to 41.2% of GPT 5.4's findings have a match in a given local arm.

## 4. A check of the matcher that needs no labels

The check scores the findings of each service against the points of the next service in alphabetical order. No passage can be shared there, so only the claim route (tiers 2 and 3) can produce a match. Source: Table 8, from `null_check` in each `gt_match_v2_3/summary.json` and from `pairs_all.csv.gz`.

- The swapped findings match 4.1% to 12.4% of points, by arm (30 to 91 points). This is not close to zero.
- On single unrelated pairs, similarity and entailment both pass in 0.07% to 1.02% of sampled pairs, by arm. The rate per pair is low, and the rate per point is higher because each point is compared with every finding of the other service.
- In the real runs the claim route alone accepts 48 to 153 points, which is 1.2 to 2.1 times the swap count of the same arm. The points that only tiers 2 and 3 match number 9 to 60 per arm, against 30 to 91 points matched under the swap.
- Services share practices, so a swap match is not always an error. It does show that a tier 2 or tier 3 match is evidence that the arm stated the practice, and not evidence that it read the clause.
- Tier 1 holds 72.3% to 92.9% of matched pairs. Table 1 gives coverage from tier 1 alone, and Table 2 gives same-grade agreement on tier 1 pairs. The swap check cannot test tier 1, because documents of different services share no located passage by design of the check.

The paper can state a false-match rate under this null of 4.1% to 12.4% of points for the claim route, and it should report tier 1 coverage beside total coverage.

## 5. What the numbers show for the paper's claims

1. **Fine-tuning on ToS;DR raises grade agreement. Holds.** Same-grade agreement rises by 14.7 to 28.2 points from zero-shot to FT-ToS;DR in all five models, and every interval excludes zero (Table 6). The level moves from 39.4% to 50.2% (zero-shot) to 62.1% to 69.0%, and kappa on four grades from 0.07 to 0.25 to 0.45 to 0.54 (Table 2). FT-aug gives 18.4 to 26.6 points, also with every interval above zero. The result holds on tier 1 pairs alone (56.0% to 68.0% against 38.7% to 50.2%). Two of the five FT-ToS;DR arms are flagged for more than 2% of documents not parsed (Table 3).
2. **Auxiliary-only fine-tuning does not raise grade agreement. Mixed.** In four of five models the change is -6.0 to +6.7 points and the interval includes zero. Gemma-4 26B-MoE rises by 17.3 points [7.5, 26.4], in a run where 25 of 73 responses were cut at the output cap. FT-aux arms grade 28.3% to 68.2% of volunteer-good matched points as adverse, against 12.9% to 32.0% for the local zero-shot arms, and only 3.6% to 10.1% of their findings are graded good.
3. **Fine-tuning costs coverage. Mixed.** Of the 15 comparisons of a fine-tuned arm with its zero-shot arm, three show a drop whose interval excludes zero (Gemma-4 4B FT-aug -4.4, Gemma-4 2B FT-aux -11.9, Gemma-4 26B-MoE FT-aux -8.2). Two show a gain (Gemma-4 31B FT-ToS;DR +18.5 and FT-aug +7.6), and ten intervals include zero. Fine-tuned arms write fewer findings in most cases (for example 569 against 1,417 for Gemma-4 4B), and the matched share rises by 4.6 to 17.3 points (FT-ToS;DR) and 9.4 to 16.5 points (FT-aug), with nine of the ten intervals above zero.
4. **Retrieval does not help. Holds.** From zero-shot to RAG, coverage changes by -3.2 to +2.4 points, and the only interval that excludes zero is a drop (Gemma-4 26B-MoE, -2.2 [-3.9, -0.5]). Matched share changes by -1.7 to +2.1 points and same-grade agreement by -1.6 to +4.9 points, and all ten intervals include zero. These changes are of the size of the run-to-run range in Table 5. Table 10 shows that the RAG run and the zero-shot run of a model mostly produce the same findings with the same grades.
5. **Models grade volunteer-neutral clauses as adverse. Holds for zero-shot and RAG arms.** The nine zero-shot arms grade 48.0% to 77.5% of the volunteer-neutral matched points as adverse, and the RAG arms 48.5% to 67.7% (Table 2). Zero-shot arms are harsher than the volunteers in 28.3% to 42.2% of matched pairs and softer in 10.6% to 24.2%. After fine-tuning the share falls to 14.4% to 41.0% (FT-ToS;DR) and 10.9% to 22.4% (FT-aug).
6. **Local against hosted. Mixed.** GPT 5.4 has the highest coverage, 64.3% [59.9, 68.8]. The best local zero-shot arm (Gemma-4 4B, 44.2%) is 20.1 points lower [-25.0, -15.2], and the best local arm of any approach (Gemma-4 31B FT-ToS;DR, 54.9%) is 9.3 points lower [-16.5, -2.4]. Gemma-4 4B zero-shot is 3.7 points below Claude Sonnet 5 with an interval that includes zero [-8.6, +0.7], and it is 11.0 and 19.1 points above Gemini 3.8 Flash and Grok 4.3. On same-grade agreement the zero-shot arms are close (hosted 47.2% to 52.7%, local 39.4% to 50.2%), and the best local zero-shot arm differs from each hosted arm by -2.5 to +3.0 points with intervals that include zero. The fine-tuned local arms (62.1% to 72.1%) are above every hosted arm. The best local arm was picked after seeing the numbers, which favors the local side. GPT 5.4 also writes the most findings (2,016) and has the lowest matched share (21.8%).

Run-to-run variation (Table 5). Across the three runs of an arm, coverage ranges over 0.7 to 5.0 points, matched share over 1.1 to 2.5 points, and same-grade agreement over 2.0 to 3.7 points. The largest coverage range is Gemma-4 2B, whose third run has 123 fewer findings than its first.

Run health (Table 3). Five arms have more than 2% of the 73 documents not parsed, and all five are fine-tuned (Gemma-4 2B FT-ToS;DR, Gemma-4 26B-MoE FT-ToS;DR, Gemma-3 27B FT-aug, Gemma-4 2B FT-aux, and Gemma-4 31B FT-aux). Fourteen of the fifteen fine-tuned arms had responses cut at the output cap, up to 25 of 73. No zero-shot or RAG arm had a response cut in the first stage.

## 6. Limits of a matcher-only score

1. The matcher can miss true matches. A finding that states a point's practice from a different passage needs similarity, entailment, and closest partners together. The design document reports that this route accepts 23.2% of pairs that are known to share a passage (`docs/v4/MATCHER_V2_DESIGN.md`, section 12.3, not recomputed here). Coverage is therefore a lower bound of unknown slack.
2. The matcher can accept wrong pairs. A tier 1 match shows that two quotes share text. A long quote can contain a short quote about another practice, and no check here measures that. Tiers 2 and 3 match 4.1% to 12.4% of points under the swap in section 4.
3. Arms are not affected equally. An arm with longer quotes or more findings has more chances of a tier 1 overlap, and the fixed cutoff passes 0.07% to 1.02% of unrelated pairs depending on the arm. Two FT-ToS;DR arms have the highest rates (0.91% and 1.02%), which suggests that part of a fine-tuned arm's gain in matched share can come from text that resembles ToS;DR statements.
4. Grade agreement is measured on matched pairs only. If the matcher pairs a finding with the wrong point, the grade comparison for that pair has no meaning.
5. Unmatched findings are not evaluated. The matched share is not a precision, because the volunteer-curated record does not list every clause a careful reader would report.
6. Twenty-five services give wide intervals. The interval of coverage is 8.0 to 16.0 points wide, by arm.
7. The model-against-model scores reuse a cutoff that was set for a different kind of pair, as section 3 states.
8. The error rate of the matcher is not measured in this document. The author is preparing a manual check of two runs for that purpose.
