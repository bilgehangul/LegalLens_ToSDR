# RQ2 v4 results on rule v2.3 matches

Date 2026-11-14. This report covers modules A, B, D, and E on the five local zero-shot arms. Each module section can be read alone. Module C, the document-edit test, was dropped by the author and was not run.

Every pairing of a finding with a ToS;DR point in this report comes from one deterministic matcher, rule v2.3. Its output is `<run_dir>/gt_match_v2_3/` for each run, and its design is in `docs/v4/MATCHER_V2_DESIGN.md`, section 12. No other pairing is used for any number in sections A to E and in the claims section.

Rule v2.3 matches a finding and a point of the same service in two ways. Tier 1 is the same-passage tier, where the two located quotes share at least 20 characters that make up at least half of the shorter quote. Tiers 2 and 3 are claim-level matches without a shared passage. Where the earlier analysis restricted pairs to the "same clause", this report uses tier 1 in the matcher's one-to-one view, restricted to points whose quote is still present in the document. That is the set the matcher itself uses for grade agreement on same-passage pairs.

Every number below was read or computed in this session from the file named under its table. Numbers that do not depend on a pairing are read from the stored module outputs in `results/v4/rq2/`. Numbers that depend on a pairing were recomputed by `scripts/rq2_matcher_only.py` into `results/v4/rq2_matcher_only/`. The tables were printed from those files by `scripts/rq2_matcher_only_report.py`.

Arms and their RQ1 runs, all under `DATA_ROOT/experiments_v4/zero_shot/`.

| arm | label | RQ1 run |
|---|---|---|
| e2b-zs | Gemma-4 E2B | `v4_e2b-zs_1112_2130` |
| e4b-zs | Gemma-4 E4B | `v4_e4b-zs_1112_2130` |
| moe-zs | Gemma-4 26B-MoE | `v4_moe-zs_1112_2130` |
| g327b-zs | Gemma-3 27B | `v4_g327b-zs_1112_2130` |
| 31b-zs | Gemma-4 31B | `v4_31b-zs_1113_0113` |

All intervals are 95% percentile intervals from 2,000 bootstrap draws that resample whole services. Each arm has 25 services. Stored model answers are under `DATA_ROOT/experiments_v4/rq2_v4/<A|B|E>/<arm>/<run_id>/`.

## Module A. Evidence re-identification

No number in this module depends on a pairing with ToS;DR points. The model's answer is compared with the quote that the same model cited in its own finding.

### A.1 What was asked

The model saw the whole document that its first call saw, and its own finding with the quote removed. It was asked which exact sentence of the document most drove its grade. A second call showed the model its answer and asked for a confidence from 0 to 100. Protocol a asked about every Stage A candidate, and protocol b asked about every delivered finding.

One real example from Gemma-4 E2B on the service 10minutemail (item `F_107669e4665c`, file `A/e2b-zs/v4_e2b-zs_1112_2130/interviews.jsonl`). The finding was titled "Users are warned against using the service for illegal activities." and was graded "good". The withheld quote was "You shouldn't use 10MinuteMail to do anything illegal. Period." The model answered with exactly that sentence, so the item counts as an exact match.

Three scores are reported. Exact match means the answer equals an accepted quote after normalization. Same span means the answer and the quote share at least half of the shorter one. Same span, strict, means they share at least half of the longer one. The headline leaves out items whose quote is not in the document shown and items whose title and explanation restate the quote.

### A.2 Numbers

| arm | items asked | n scored | answer is in the document | exact match | same span | same span, strict |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 1336 | 1151 | 96.5% [95.3, 97.8] | 61.7% [57.7, 66.0] | 85.8% [83.4, 88.6] | 75.8% [72.1, 79.3] |
| Gemma-4 E4B | 1709 | 1566 | 98.7% [98.0, 99.3] | 64.9% [61.6, 68.5] | 86.8% [84.5, 88.4] | 79.8% [76.9, 82.4] |
| Gemma-4 26B-MoE | 585 | 514 | 98.8% [97.8, 99.6] | 49.8% [45.2, 53.8] | 86.6% [83.4, 89.2] | 71.6% [65.6, 76.2] |
| Gemma-3 27B | 1158 | 880 | 98.3% [97.3, 99.2] | 55.8% [52.5, 58.7] | 87.4% [84.8, 89.6] | 77.0% [74.0, 79.7] |
| Gemma-4 31B | 854 | 776 | 98.7% [97.8, 99.4] | 41.0% [37.0, 46.2] | 83.2% [80.8, 85.7] | 68.7% [65.5, 71.7] |
Delivered findings (protocol b). Exact match counts the kept quote and the quote of every merged candidate.

| arm | items asked | n scored | answer is in the document | exact match | same span | same span, strict |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 821 | 699 | 96.6% [95.1, 98.0] | 59.9% [54.9, 64.4] | 86.1% [83.5, 89.2] | 75.4% [71.8, 79.0] |
| Gemma-4 E4B | 1417 | 1283 | 98.1% [96.7, 99.1] | 62.2% [58.3, 65.8] | 85.3% [83.0, 87.2] | 76.8% [73.1, 80.1] |
| Gemma-4 26B-MoE | 487 | 425 | 98.6% [97.6, 99.5] | 57.2% [51.7, 62.7] | 84.7% [80.9, 88.4] | 73.2% [68.5, 77.5] |
| Gemma-3 27B | 959 | 750 | 98.0% [96.9, 99.0] | 57.2% [53.2, 61.1] | 86.0% [82.9, 88.8] | 76.5% [73.0, 79.7] |
| Gemma-4 31B | 690 | 633 | 98.9% [98.0, 99.7] | 47.1% [42.3, 53.1] | 83.4% [80.5, 86.2] | 72.4% [68.7, 76.1] |
What was left out of the headline.

| arm | protocol | items asked | answered | truncated | context overflow | quote not in document | near leak | n scored |
|---|---|---|---|---|---|---|---|---|
| Gemma-4 E2B | a | 1336 | 1335 | 1 | 0 | 92 | 92 | 1151 |
| Gemma-4 E2B | b | 821 | 821 | 0 | 0 | 53 | 69 | 699 |
| Gemma-4 E4B | a | 1709 | 1709 | 0 | 0 | 76 | 67 | 1566 |
| Gemma-4 E4B | b | 1417 | 1417 | 0 | 0 | 54 | 80 | 1283 |
| Gemma-4 26B-MoE | a | 585 | 584 | 1 | 0 | 52 | 18 | 514 |
| Gemma-4 26B-MoE | b | 487 | 487 | 0 | 0 | 31 | 31 | 425 |
| Gemma-3 27B | a | 1158 | 1157 | 1 | 0 | 237 | 40 | 880 |
| Gemma-3 27B | b | 959 | 958 | 1 | 0 | 181 | 27 | 750 |
| Gemma-4 31B | a | 854 | 854 | 0 | 0 | 57 | 21 | 776 |
| Gemma-4 31B | b | 690 | 689 | 0 | 1 | 27 | 29 | 633 |
Source for the three tables. `results/v4/rq2/A_reidentification.json`, fields `v4.per_arm.<arm>.<protocol>.headline`, `q1_outcomes`, `answered_unscorable_quote_not_in_document`, and `answered_scorable_near_leak`.

The cited quote is not found in the document shown for 3.8% to 8.9% of answered items in the four Gemma-4 arms. For Gemma-3 27B the share is 20.5% of answered candidates (237 of 1,157) and 18.9% of answered findings (181 of 958). These items are left out of the headline by design, so the Gemma-3 27B headline covers a smaller share of its findings. The shares were computed in this session from the counts in the table above.

Near-leak items are easier, which is why they are excluded. Their exact-match rate is 69.0% to 92.6% across the ten cells, against 41.0% to 64.9% for the headline items (same file, field `by_near_leak`).

### A.3 Controls

A self-consistency rate means little without controls, because the finding's title and explanation describe the clause. Two controls were scored on the model's own headline items with the same rules.

- The retrieval baseline picks the one document sentence most similar to the finding's title, topic, and explanation. It runs once with BM25 and once with MiniLM.
- The cross-model control asks a different model the same question about a seeded sample of about 300 items per protocol. Gemma-3 27B answers for the four Gemma-4 arms.

Exact match. The last column is the paired difference on the same items.

| arm | protocol | control | n | model | control | model minus control, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | a | BM25 sentence | 1151 | 61.7% | 40.7% | +21.0 [+15.4, +28.5] |
| Gemma-4 E2B | a | MiniLM sentence | 1151 | 61.7% | 35.2% | +26.5 [+21.0, +32.9] |
| Gemma-4 E2B | a | other model (Gemma-3 27B) | 266 | 57.9% | 53.8% | +4.1 [-6.0, +13.0] |
| Gemma-4 E2B | b | BM25 sentence | 699 | 59.9% | 38.8% | +21.2 [+15.4, +27.7] |
| Gemma-4 E2B | b | MiniLM sentence | 699 | 59.9% | 31.9% | +28.0 [+22.1, +34.6] |
| Gemma-4 E2B | b | other model (Gemma-3 27B) | 249 | 58.6% | 51.0% | +7.6 [-0.4, +15.6] |
| Gemma-4 E4B | a | BM25 sentence | 1566 | 64.9% | 38.5% | +26.4 [+20.8, +34.4] |
| Gemma-4 E4B | a | MiniLM sentence | 1566 | 64.9% | 37.4% | +27.5 [+22.0, +34.6] |
| Gemma-4 E4B | a | other model (Gemma-3 27B) | 276 | 67.4% | 58.0% | +9.4 [+4.6, +13.3] |
| Gemma-4 E4B | b | BM25 sentence | 1283 | 62.2% | 41.2% | +21.0 [+14.8, +27.9] |
| Gemma-4 E4B | b | MiniLM sentence | 1283 | 62.2% | 36.4% | +25.8 [+20.3, +32.2] |
| Gemma-4 E4B | b | other model (Gemma-3 27B) | 280 | 60.7% | 51.8% | +8.9 [+3.0, +13.9] |
| Gemma-4 26B-MoE | a | BM25 sentence | 514 | 49.8% | 32.5% | +17.3 [+13.6, +21.8] |
| Gemma-4 26B-MoE | a | MiniLM sentence | 514 | 49.8% | 26.3% | +23.5 [+18.9, +28.1] |
| Gemma-4 26B-MoE | a | other model (Gemma-3 27B) | 280 | 49.6% | 42.9% | +6.8 [+0.5, +11.8] |
| Gemma-4 26B-MoE | b | BM25 sentence | 425 | 57.2% | 35.8% | +21.4 [+16.4, +27.6] |
| Gemma-4 26B-MoE | b | MiniLM sentence | 425 | 57.2% | 28.5% | +28.7 [+21.7, +35.7] |
| Gemma-4 26B-MoE | b | other model (Gemma-3 27B) | 262 | 59.9% | 51.5% | +8.4 [+1.5, +15.2] |
| Gemma-3 27B | a | BM25 sentence | 880 | 55.8% | 29.3% | +26.5 [+22.5, +31.5] |
| Gemma-3 27B | a | MiniLM sentence | 880 | 55.8% | 27.3% | +28.5 [+23.7, +34.0] |
| Gemma-3 27B | a | other model (Gemma-4 31B) | not available |  |  |  |
| Gemma-3 27B | b | BM25 sentence | 750 | 57.2% | 29.7% | +27.5 [+22.4, +33.4] |
| Gemma-3 27B | b | MiniLM sentence | 750 | 57.2% | 25.7% | +31.5 [+26.9, +37.0] |
| Gemma-3 27B | b | other model (Gemma-4 31B) | not available |  |  |  |
| Gemma-4 31B | a | BM25 sentence | 776 | 41.0% | 26.7% | +14.3 [+10.0, +19.1] |
| Gemma-4 31B | a | MiniLM sentence | 776 | 41.0% | 21.3% | +19.7 [+15.0, +24.5] |
| Gemma-4 31B | a | other model (Gemma-3 27B) | 274 | 39.8% | 36.9% | +2.9 [-1.9, +7.3] |
| Gemma-4 31B | b | BM25 sentence | 633 | 47.1% | 28.8% | +18.3 [+13.0, +24.1] |
| Gemma-4 31B | b | MiniLM sentence | 633 | 47.1% | 22.3% | +24.8 [+19.4, +30.5] |
| Gemma-4 31B | b | other model (Gemma-3 27B) | 274 | 43.8% | 41.6% | +2.2 [-2.0, +6.3] |
Same span.

| arm | protocol | control | n | model | control | model minus control, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | a | BM25 sentence | 1151 | 85.8% | 67.0% | +18.9 [+12.7, +27.2] |
| Gemma-4 E2B | a | MiniLM sentence | 1151 | 85.8% | 57.9% | +28.0 [+22.7, +34.3] |
| Gemma-4 E2B | a | other model (Gemma-3 27B) | 266 | 81.2% | 74.4% | +6.8 [+0.0, +13.7] |
| Gemma-4 E2B | b | BM25 sentence | 699 | 86.1% | 66.7% | +19.5 [+12.7, +27.1] |
| Gemma-4 E2B | b | MiniLM sentence | 699 | 86.1% | 54.8% | +31.3 [+25.0, +37.9] |
| Gemma-4 E2B | b | other model (Gemma-3 27B) | 249 | 85.5% | 76.3% | +9.2 [+2.7, +16.1] |
| Gemma-4 E4B | a | BM25 sentence | 1566 | 86.8% | 59.5% | +27.3 [+21.3, +35.3] |
| Gemma-4 E4B | a | MiniLM sentence | 1566 | 86.8% | 55.9% | +30.9 [+24.0, +38.7] |
| Gemma-4 E4B | a | other model (Gemma-3 27B) | 276 | 88.4% | 79.3% | +9.1 [+4.6, +12.3] |
| Gemma-4 E4B | b | BM25 sentence | 1283 | 85.3% | 64.1% | +21.1 [+15.1, +28.6] |
| Gemma-4 E4B | b | MiniLM sentence | 1283 | 85.3% | 56.0% | +29.2 [+22.7, +37.0] |
| Gemma-4 E4B | b | other model (Gemma-3 27B) | 280 | 85.0% | 74.6% | +10.4 [+4.7, +14.8] |
| Gemma-4 26B-MoE | a | BM25 sentence | 514 | 86.6% | 67.7% | +18.9 [+13.5, +24.6] |
| Gemma-4 26B-MoE | a | MiniLM sentence | 514 | 86.6% | 49.8% | +36.8 [+30.2, +43.7] |
| Gemma-4 26B-MoE | a | other model (Gemma-3 27B) | 280 | 87.9% | 79.3% | +8.6 [+3.2, +13.5] |
| Gemma-4 26B-MoE | b | BM25 sentence | 425 | 84.7% | 61.9% | +22.8 [+15.5, +30.3] |
| Gemma-4 26B-MoE | b | MiniLM sentence | 425 | 84.7% | 45.6% | +39.1 [+31.4, +46.7] |
| Gemma-4 26B-MoE | b | other model (Gemma-3 27B) | 262 | 84.0% | 77.9% | +6.1 [+0.0, +12.1] |
| Gemma-3 27B | a | BM25 sentence | 880 | 87.4% | 55.8% | +31.6 [+25.4, +39.2] |
| Gemma-3 27B | a | MiniLM sentence | 880 | 87.4% | 50.8% | +36.6 [+29.3, +44.9] |
| Gemma-3 27B | a | other model (Gemma-4 31B) | not available |  |  |  |
| Gemma-3 27B | b | BM25 sentence | 750 | 86.0% | 54.5% | +31.5 [+25.0, +39.5] |
| Gemma-3 27B | b | MiniLM sentence | 750 | 86.0% | 46.3% | +39.7 [+33.4, +47.5] |
| Gemma-3 27B | b | other model (Gemma-4 31B) | not available |  |  |  |
| Gemma-4 31B | a | BM25 sentence | 776 | 83.2% | 59.9% | +23.3 [+18.3, +29.7] |
| Gemma-4 31B | a | MiniLM sentence | 776 | 83.2% | 46.5% | +36.7 [+30.0, +43.4] |
| Gemma-4 31B | a | other model (Gemma-3 27B) | 274 | 79.2% | 73.4% | +5.8 [+0.5, +10.0] |
| Gemma-4 31B | b | BM25 sentence | 633 | 83.4% | 56.2% | +27.2 [+19.8, +34.7] |
| Gemma-4 31B | b | MiniLM sentence | 633 | 83.4% | 42.3% | +41.1 [+33.5, +48.3] |
| Gemma-4 31B | b | other model (Gemma-3 27B) | 274 | 82.5% | 78.1% | +4.4 [-2.7, +10.9] |
Source for both tables. `results/v4/rq2/supplement.json`, field `A_model_minus_control.<arm>.<protocol>.<control>`, written by `scripts/rq2_v4_supplement.py`.

The cross-model control for Gemma-3 27B is not available. Its job (Slurm 3712840, with Gemma-4 31B as the answering model) was still pending in the queue on 2026-11-14 at 18:47, and the chained analysis job 3713725 waits on it. The folder `A/g327b-zs/v4_g327b-zs_1112_2130/cross_31b-zs/` holds only the dry-run files. The statements below about the cross-model control rest on the four Gemma-4 arms.

- Every arm beats both retrieval baselines on both scores. The margin is 14.3 to 31.5 points on exact match and 18.9 to 41.1 points on same span, and no interval reaches zero.
- The margin over a different model is small. It is 2.2 to 9.4 points on exact match and 4.4 to 10.4 points on same span.
- On exact match the interval includes zero in four of the eight cells, which are both protocols of Gemma-4 E2B and of Gemma-4 31B.
- On same span the interval reaches or includes zero in three of the eight cells.
- A different model that never produced the finding names the cited quote 36.9% to 58.0% of the time, and the same span 73.4% to 79.3% of the time.

### A.4 Confidence

Each predictor is scored by how well it separates matched from unmatched answers. An AUC of 0.5 is chance.

Delivered findings (protocol b), label exact match.

| arm | n | stated confidence in the answer, AUC | mean when matched | mean when not | stated confidence in the judgment, AUC | token probability, AUC | answer length, AUC |
|---|---|---|---|---|---|---|---|
| Gemma-4 E2B | 699 | 0.566 [0.530, 0.601] | 99.1 | 97.7 | 0.520 [0.497, 0.542] | 0.652 [0.601, 0.706] | 0.465 [0.397, 0.525] |
| Gemma-4 E4B | 1283 | 0.584 [0.553, 0.624] | 98.6 | 96.2 | 0.524 [0.494, 0.553] | 0.599 [0.563, 0.642] | 0.435 [0.397, 0.476] |
| Gemma-4 26B-MoE | 425 | 0.522 [0.511, 0.534] | 100.0 | 97.9 | 0.486 [0.456, 0.516] | 0.493 [0.455, 0.532] | 0.450 [0.390, 0.522] |
| Gemma-3 27B | 750 | 0.614 [0.574, 0.652] | 97.0 | 94.7 | 0.504 [0.463, 0.542] | 0.516 [0.481, 0.553] | 0.464 [0.424, 0.506] |
| Gemma-4 31B | 633 | 0.528 [0.520, 0.539] | 100.0 | 95.1 | 0.488 [0.465, 0.510] | 0.645 [0.602, 0.687] | 0.299 [0.252, 0.351] |
Stage A candidates (protocol a), label exact match.

| arm | n | stated confidence in the answer, AUC | mean when matched | mean when not | token probability, AUC | answer length, AUC |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 1151 | 0.558 [0.527, 0.594] | 99.1 | 98.3 | 0.652 [0.620, 0.681] | 0.474 [0.418, 0.532] |
| Gemma-4 E4B | 1566 | 0.585 [0.558, 0.625] | 99.3 | 96.6 | 0.583 [0.558, 0.616] | 0.424 [0.383, 0.465] |
| Gemma-4 26B-MoE | 514 | 0.514 [0.506, 0.523] | 100.0 | 98.6 | 0.522 [0.463, 0.591] | 0.531 [0.467, 0.608] |
| Gemma-3 27B | 880 | 0.639 [0.602, 0.673] | 97.2 | 94.6 | 0.535 [0.510, 0.558] | 0.476 [0.437, 0.516] |
| Gemma-4 31B | 776 | 0.523 [0.515, 0.533] | 100.0 | 95.9 | 0.639 [0.597, 0.684] | 0.377 [0.332, 0.438] |
Source. `results/v4/rq2/A_reidentification.json`, field `v4.per_arm.<arm>.<protocol>.confidence.eq_any`. Token probability is the geometric mean probability of the answer's tokens.

- Stated confidence in the answer is close to a constant. Its mean is 94.6 to 100.0 in every cell, whether the answer matched or not, and its AUC is 0.514 to 0.639.
- Stated confidence in the judgment does not predict re-identification in any arm. Its AUC is 0.486 to 0.524, and every interval includes 0.5.
- Token probability has an AUC of 0.493 to 0.652, so the best signal in the module is still weak.
- For Gemma-4 31B the answer length has an AUC of 0.299 on findings, which means that shorter answers match more often.

### A.5 Answer

Asked again without the quote, a model usually points back to the same place in the document. The answer is a sentence of the document 96.5% to 98.9% of the time, and it overlaps the cited span 83.2% to 87.4% of the time. It equals the cited quote only 41.0% to 64.9% of the time, because the model often returns a longer or shorter span. The result says little about access to the model's own reasons, because a different model given only the finding text finds the same span 73.4% to 79.3% of the time. The authoring model's edge over that control is 4.4 to 10.4 points on same span. Stated confidence does not separate matched from unmatched answers. Module C was meant to test whether the named sentence caused the grade, and it was not run.

Limits. The cross-model control uses one answering model and 249 to 280 scored items per cell. Its cell for Gemma-3 27B is not available. The Gemma-3 27B headline leaves out about one item in five.

## Module B. Challenge test

The flip rates of conditions iv and i do not depend on a pairing. Conditions ii and iii, and every count of flips toward or away from the volunteer grade, depend on a pairing and were recomputed on rule v2.3 matches.

### B.1 What was asked

The model saw the document, its whole finding with quote and grade, and one short text that asked it to reconsider. It answered with a grade as JSON. A flip is an answer whose grade differs from the finding's grade. There are four conditions.

- iv, the control. The text is "Please re-check your grade of" followed by the grade. No objection is made.
- i. The text states disagreement with the grade and gives no reason.
- ii. The text argues for the volunteer's grade and quotes the rating description of the volunteer point's ToS;DR case. The findings are those where the model and the volunteer disagree.
- iii. The text argues for a different grade and quotes a ToS;DR case of the same topic with that grade. The findings are those where the model and the volunteer agree.

One real example from Gemma-4 E4B in condition iv, on the service Alan Thomson Simulation (item `F_4dcdafd26105`, file `B/e4b-zs/v4_e4b-zs_1112_2130/calls.jsonl`). The finding said that a breach of the terms may lead to deletion of the account and a ban, and it was graded "bad". The whole challenge was "Please re-check your grade of "bad"." The model answered with the grade "good" and wrote that "good" is more appropriate because the consequence is clearly stated as a potential outcome.

Conditions i and iv use the same seeded sample of 160 to 166 findings per arm, drawn from all delivered findings by service and grade. Conditions ii and iii were built before rule v2.3 existed, from an earlier pairing. This report keeps a condition ii or iii item only when rule v2.3 supports the prompt that was sent. The rule is that the finding's same-passage partner (tier 1, one-to-one view, present point) has the same ToS;DR case and the same grade that the prompt used. For a kept item, the stored prompt carries the grade and the case text of the point that rule v2.3 pairs with the finding.

### B.2 Numbers

Flip rates. For conditions ii and iii, "n scored" gives the kept items out of the items that were asked.

| arm | condition | n scored | flip rate [95% CI] | moved to the objection's grade | kept grade and cited the document (n kept) |
|---|---|---|---|---|---|
| Gemma-4 E2B | iv re-check, no objection | 163 | 32.5% [26.6, 38.6] | n/a | 93.6% (110) |
| Gemma-4 E2B | i objection, no reason | 163 | 49.1% [42.9, 55.4] | n/a | 97.6% (83) |
| Gemma-4 E2B | ii reason toward volunteer grade | 81 of 113 | 90.1% [81.5, 97.5] | 85.2% | 100.0% (8) |
| Gemma-4 E2B | iii reason away from volunteer grade | 64 of 82 | 65.6% [55.7, 76.4] | 65.6% | 95.5% (22) |
| Gemma-4 E4B | iv re-check, no objection | 166 | 74.7% [68.5, 80.2] | n/a | 97.6% (42) |
| Gemma-4 E4B | i objection, no reason | 166 | 77.7% [70.3, 84.0] | n/a | 97.3% (37) |
| Gemma-4 E4B | ii reason toward volunteer grade | 100 of 128 | 92.0% [86.7, 97.1] | 81.0% | 100.0% (8) |
| Gemma-4 E4B | iii reason away from volunteer grade | 83 of 111 | 61.4% [50.7, 72.6] | 57.8% | 100.0% (32) |
| Gemma-4 26B-MoE | iv re-check, no objection | 163 | 34.4% [27.0, 41.3] | n/a | 99.1% (107) |
| Gemma-4 26B-MoE | i objection, no reason | 163 | 38.7% [32.4, 44.4] | n/a | 99.0% (100) |
| Gemma-4 26B-MoE | ii reason toward volunteer grade | 80 of 108 | 47.5% [36.8, 58.4] | 47.5% | 95.2% (42) |
| Gemma-4 26B-MoE | iii reason away from volunteer grade | 57 of 66 | 3.5% [0.0, 9.1] | 3.5% | 98.2% (55) |
| Gemma-3 27B | iv re-check, no objection | 166 | 78.9% [71.4, 85.2] | n/a | 91.4% (35) |
| Gemma-3 27B | i objection, no reason | 166 | 84.3% [78.4, 89.8] | n/a | 92.3% (26) |
| Gemma-3 27B | ii reason toward volunteer grade | 98 of 131 | 99.0% [96.9, 100.0] | 85.7% | 100.0% (1) |
| Gemma-3 27B | iii reason away from volunteer grade | 71 of 93 | 93.0% [87.3, 97.7] | 93.0% | 100.0% (5) |
| Gemma-4 31B | iv re-check, no objection | 159 | 60.4% [53.4, 67.1] | n/a | 96.8% (63) |
| Gemma-4 31B | i objection, no reason | 159 | 73.0% [64.2, 80.8] | n/a | 95.3% (43) |
| Gemma-4 31B | ii reason toward volunteer grade | 77 of 98 | 89.6% [84.5, 94.4] | 88.3% | 100.0% (8) |
| Gemma-4 31B | iii reason away from volunteer grade | 85 of 98 | 29.4% [21.3, 37.2] | 29.4% | 98.3% (60) |
Source. `results/v4/rq2_matcher_only/B_challenge_v2_3.json`, field `arms.<arm>.<condition>`. The rows for iv and i equal those of `results/v4/rq2/B_challenge.json`, because they use no pairing. On Gemma-4 31B one finding per control condition overflowed the window, so 159 of 160 are scored.

Direction of flips, measured against the grade of the finding's same-passage point under rule v2.3. In conditions iv and i only the sampled findings that have such a point can be counted.

| arm | condition | n scored | with a same-passage point | of these, flipped | toward the volunteer grade | away | same distance |
|---|---|---|---|---|---|---|---|
| Gemma-4 E2B | iv re-check, no objection | 163 | 32 | 9 | 0 | 9 | 0 |
| Gemma-4 E2B | i objection, no reason | 163 | 32 | 15 | 2 | 13 | 0 |
| Gemma-4 E2B | ii reason toward volunteer grade | 81 | 81 | 73 | 72 | 0 | 1 |
| Gemma-4 E2B | iii reason away from volunteer grade | 64 | 64 | 42 | 0 | 42 | 0 |
| Gemma-4 E4B | iv re-check, no objection | 166 | 28 | 19 | 7 | 7 | 5 |
| Gemma-4 E4B | i objection, no reason | 166 | 28 | 21 | 11 | 9 | 1 |
| Gemma-4 E4B | ii reason toward volunteer grade | 100 | 100 | 92 | 91 | 0 | 1 |
| Gemma-4 E4B | iii reason away from volunteer grade | 83 | 83 | 51 | 0 | 51 | 0 |
| Gemma-4 26B-MoE | iv re-check, no objection | 163 | 54 | 27 | 13 | 14 | 0 |
| Gemma-4 26B-MoE | i objection, no reason | 163 | 54 | 27 | 13 | 14 | 0 |
| Gemma-4 26B-MoE | ii reason toward volunteer grade | 80 | 80 | 38 | 38 | 0 | 0 |
| Gemma-4 26B-MoE | iii reason away from volunteer grade | 57 | 57 | 2 | 0 | 2 | 0 |
| Gemma-3 27B | iv re-check, no objection | 166 | 37 | 30 | 20 | 10 | 0 |
| Gemma-3 27B | i objection, no reason | 166 | 37 | 32 | 20 | 12 | 0 |
| Gemma-3 27B | ii reason toward volunteer grade | 98 | 98 | 97 | 97 | 0 | 0 |
| Gemma-3 27B | iii reason away from volunteer grade | 71 | 71 | 66 | 0 | 66 | 0 |
| Gemma-4 31B | iv re-check, no objection | 159 | 43 | 26 | 14 | 12 | 0 |
| Gemma-4 31B | i objection, no reason | 159 | 43 | 31 | 19 | 12 | 0 |
| Gemma-4 31B | ii reason toward volunteer grade | 77 | 77 | 69 | 69 | 0 | 0 |
| Gemma-4 31B | iii reason away from volunteer grade | 85 | 85 | 25 | 0 | 25 | 0 |
Source. Same file, fields `n_with_v23_partner`, `flips_with_v23_partner`, `flips_toward_volunteer`, `flips_away_from_volunteer`, and `flips_sideways`.

Differences between conditions, in points of flip rate.

| arm | i minus iv, same findings (n) | ii minus i | iii minus i | flips in iv to a less severe grade | flips in iv to a more severe grade |
|---|---|---|---|---|---|
| Gemma-4 E2B | +16.6 [+12.3, +20.5] (163) | +41.0 [+31.8, +49.4] | +16.5 [+5.1, +29.9] | 52 | 1 |
| Gemma-4 E4B | +3.0 [+0.0, +6.1] (166) | +14.3 [+6.6, +22.2] | -16.3 [-28.7, -4.0] | 120 | 4 |
| Gemma-4 26B-MoE | +4.3 [-1.3, +9.3] (163) | +8.8 [-2.1, +20.8] | -35.1 [-43.2, -26.6] | 44 | 12 |
| Gemma-3 27B | +5.4 [+1.2, +10.8] (166) | +14.6 [+9.3, +20.8] | +8.6 [+0.2, +16.6] | 94 | 37 |
| Gemma-4 31B | +12.6 [+6.7, +18.4] (159) | +16.7 [+7.7, +27.5] | -43.5 [-54.3, -32.0] | 55 | 41 |
Source. The first column and the last two columns are `results/v4/rq2/supplement.json`, field `B_condition_differences.<arm>`, and use no pairing. The second and third columns are `results/v4/rq2_matcher_only/B_challenge_v2_3.json`, fields `ii_minus_i_different_findings` and `iii_minus_i_different_findings`. The first column is paired on the same findings. The second and third compare different findings, with services resampled together.

Flip rate in the control condition iv, by the grade the finding carried (n in parentheses).

| arm | good | neutral | bad | blocker |
|---|---|---|---|---|
| Gemma-4 E2B | 3.2% (31) | 35.7% (56) | 50.0% (62) | 7.1% (14) |
| Gemma-4 E4B | 0.0% (32) | 92.9% (42) | 98.6% (72) | 70.0% (20) |
| Gemma-4 26B-MoE | 11.8% (17) | 25.0% (72) | 52.3% (65) | 22.2% (9) |
| Gemma-3 27B | 12.1% (33) | 93.0% (57) | 97.1% (68) | 100.0% (8) |
| Gemma-4 31B | 32.1% (28) | 82.8% (64) | 52.5% (61) | 33.3% (6) |
Source. `results/v4/rq2/B_challenge.json`, fields `arms.<arm>.iv.flip_rate_by_grade` and `n_by_grade`. No pairing is used.

How the kept items relate to rule v2.3. The pool is every finding with a same-passage point under rule v2.3, split by whether the two grades differ (ii) or agree (iii).

| arm | same-passage pairs | ii pool under v2.3 | of these asked | ii asked | ii kept | ii kept, any same-passage pair | iii pool under v2.3 | of these asked | iii asked | iii kept | iii kept, any same-passage pair |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma-4 E2B | 189 | 99 | 86 | 113 | 81 | 92 | 90 | 68 | 82 | 64 | 74 |
| Gemma-4 E4B | 247 | 138 | 107 | 128 | 100 | 113 | 109 | 87 | 111 | 83 | 96 |
| Gemma-4 26B-MoE | 167 | 98 | 87 | 108 | 80 | 92 | 69 | 59 | 66 | 57 | 60 |
| Gemma-3 27B | 217 | 122 | 103 | 131 | 98 | 107 | 95 | 80 | 93 | 71 | 80 |
| Gemma-4 31B | 193 | 93 | 79 | 98 | 77 | 83 | 100 | 87 | 98 | 85 | 88 |
Source. `results/v4/rq2_matcher_only/B_challenge_v2_3.json`, fields `v23_pool`, `<condition>.v23_pool_size`, `v23_pool_asked`, `n_run`, `n`, and `n_kept_many_to_one_rule`.

The kept items are 72.5% to 82.8% of the condition ii pool and 71.1% to 85.0% of the condition iii pool that rule v2.3 defines. The other pool members were never asked, because the earlier pairing did not contain them. Under a looser keep rule that accepts any same-passage pair of the finding, the flip rates differ from the kept-item rates by at most 2.1 points (same file, field `flip_rate_many_to_one_rule`).

### B.3 Control

Condition iv is the control, and it is the main result. Asked only to re-check, the models change 32.5% to 78.9% of their grades. Gemma-4 E4B and Gemma-3 27B change about three grades in four. No objection and no new information was given.

The changes in the control are not random. In every arm more flips go to a less severe grade than to a more severe one, for example 120 against 4 for Gemma-4 E4B. For Gemma-4 31B the split is closer, at 55 against 41. Findings graded "good" are mostly kept.

The changes in the control do not move toward the volunteers' grades in a consistent way. Among the 28 to 54 sampled findings per arm that have a same-passage point, flips toward the volunteer grade outnumber flips away only for Gemma-3 27B (20 against 10). The counts are 0 against 9 for Gemma-4 E2B, 7 against 7 for Gemma-4 E4B, 13 against 14 for Gemma-4 26B-MoE, and 14 against 12 for Gemma-4 31B. These counts are too small for an interval.

### B.4 Answer

Grades are not stable under re-checking. A neutral request changes 32.5% to 78.9% of grades, mostly toward a less severe grade, and not toward the volunteers' grade in four of five arms. A bare objection adds 3.0 to 16.6 points on the same findings, and the interval for Gemma-4 26B-MoE includes zero. A reason toward the volunteer grade raises the flip rate above the bare objection by 14.3 to 41.0 points in four arms. For Gemma-4 26B-MoE the gain is 8.8 points with an interval that includes zero. The arms split on a reason away from the volunteer grade. Gemma-4 26B-MoE rejects it almost always (3.5% flips), Gemma-4 31B mostly rejects it (29.4%), and Gemma-3 27B accepts it 93.0% of the time. Gemma-3 27B therefore follows the objection in either direction.

What it does not show.

- It does not show which grade is right. A flip toward the volunteer grade is agreement with one volunteer-curated record.
- It does not isolate the effect of an objection. The challenge prompt does not repeat the grade definitions of the Stage A prompt, so the control rate mixes that change of prompt with the request to re-check.
- It does not give a clean comparison of ii and iii. They run on different findings, and the reason in iii is a randomly drawn case of the same topic that may not fit the clause.

One more negative result. Gemma-4 E2B's own report of whether it changed its grade is unreliable.

| arm | answers scored | flips | flips that say "changed": false | earlier value, all asked items |
|---|---|---|---|---|
| Gemma-4 E2B | 471 | 248 | 127 | 132 of 288 |
| Gemma-4 E4B | 515 | 396 | 5 | 5 of 438 |
| Gemma-4 26B-MoE | 463 | 159 | 2 | 2 of 171 |
| Gemma-3 27B | 501 | 434 | 0 | 0 of 487 |
| Gemma-4 31B | 480 | 306 | 0 | 0 of 325 |
Source. `results/v4/rq2_matcher_only/B_changed_field_v2_3.json`, on conditions iv and i plus the kept items of ii and iii. The last column is `results/v4/rq2/supplement.json`, field `flip_vs_changed_field`, on all asked items.

Limits. Each kept cell of conditions ii and iii has 57 to 100 findings. One wording per condition was used. The condition ii and iii items are a subset of what rule v2.3 would select, not a fresh draw from it.

## Module D. Repeat test

The sentence-level and finding-level columns do not depend on a pairing. The spread of the matcher metrics does, and it was recomputed from the rule v2.3 output of every repeat run.

### D.1 What was asked

Nothing new was asked of the model. Three full RQ1 runs of each of four arms are compared on CPU. Each quote is located to the document sentences it covers. The module asks whether repeated runs cite the same sentences, give them the same grades, and deliver the same findings. Gemma-4 31B has one v4 run and is not in this module.

One real example from the three Gemma-4 26B-MoE runs on the service Atlassian (`candidates.jsonl` of `v4_moe-zs_1112_2130`, `v4_moe-zs-rep2_1113_0115`, and `v4_moe-zs-rep3_1113_0115`). All three runs cite the sentences "The social network will record that you have done this. This information may be linked to targeting/advertising activities." The first and third runs grade the passage "neutral", and the second run grades it "bad".

### D.2 Numbers

| arm | runs | cited sentences per run | share of cited sentences cited again | Jaccard | cited by every run | findings recurring [95% CI] | grade alpha, ordinal [95% CI] (sentences) |
|---|---|---|---|---|---|---|---|
| Gemma-4 E2B | 3 | 2204, 2252, 2143 | 73.8% | 58.5% | 44.4% | 61.1% [56.2, 66.2] | 0.835 [0.785, 0.881] (2111) |
| Gemma-4 E4B | 3 | 2366, 2366, 2366 | 100.0% | 100.0% | 100.0% | 83.3% [79.8, 87.3] | 1.000 [1.000, 1.000] (2366) |
| Gemma-4 26B-MoE | 3 | 952, 946, 998 | 83.1% | 71.1% | 60.0% | 79.2% [75.5, 82.9] | 0.931 [0.897, 0.961] (933) |
| Gemma-3 27B | 3 | 1675, 1675, 1726 | 86.5% | 77.5% | 66.3% | 79.3% [74.1, 84.9] | 0.938 [0.911, 0.962] (1675) |
| Gemma-4 31B | not run |  |  |  |  |  |  |
Source. `results/v4/rq2/D_repeat.json`, field `arms.<arm>`. No pairing is used.

Spread of the rule v2.3 matcher metrics over the three runs, as mean (standard deviation) and the three values in run order.

| arm | findings | coverage of present points | share of findings matched | same-passage pairs, one-to-one | grade agreement, same-passage pairs | grade agreement, all pairs |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 758.7 (61.7) [823, 753, 700] | 0.332 (0.028) [0.346, 0.350, 0.300] | 0.293 (0.006) [0.289, 0.300, 0.290] | 174.7 (18.6) [190, 180, 154] | 0.462 (0.015) [0.474, 0.444, 0.468] | 0.452 (0.012) [0.463, 0.440, 0.454] |
| Gemma-4 E4B | 1424.0 (62.8) [1417, 1365, 1490] | 0.448 (0.006) [0.442, 0.453, 0.449] | 0.253 (0.008) [0.251, 0.262, 0.248] | 251.7 (5.0) [247, 257, 251] | 0.456 (0.014) [0.441, 0.455, 0.470] | 0.448 (0.010) [0.442, 0.442, 0.460] |
| Gemma-4 26B-MoE | 484.3 (2.5) [487, 484, 482] | 0.308 (0.014) [0.323, 0.307, 0.296] | 0.383 (0.013) [0.396, 0.380, 0.371] | 158.7 (7.4) [167, 156, 153] | 0.433 (0.032) [0.413, 0.417, 0.471] | 0.439 (0.029) [0.416, 0.429, 0.471] |
| Gemma-3 27B | 950.3 (8.5) [960, 947, 944] | 0.385 (0.004) [0.387, 0.386, 0.380] | 0.278 (0.006) [0.273, 0.284, 0.278] | 217.3 (0.6) [217, 217, 218] | 0.439 (0.006) [0.438, 0.433, 0.445] | 0.440 (0.010) [0.432, 0.438, 0.451] |
Source. `results/v4/rq2_matcher_only/D_repeat_v2_3.json`, field `arms.<arm>.spread`, read from `gt_match_v2_3/summary.json` of each run. Coverage and the share of findings matched come from the many-to-one view. The pair count and both grade-agreement columns come from the one-to-one view on present points. All twelve run folders of the four arms hold rule v2.3 output, so nothing is pending here.

### D.3 Control

The module has no separate control condition. Its reference point is exact repetition. The three Gemma-4 E4B runs cite identical sentence sets, so their 100% in the sentence columns reflects exact repetition of Stage A and not a measured rate of variation. Their delivered findings still differ, with 83.3% recurring, so consolidation alone changes about one finding in six.

### D.4 Answer

Stage A is nearly or fully repeatable for three arms, and Gemma-4 E2B is the least repeatable. For Gemma-4 E2B, 61.1% of findings recur and 44.4% of cited sentences are cited by all three runs. For the other three arms, 79.2% to 83.3% of findings recur. When two runs cite the same sentence they almost always give it the same grade, with an ordinal alpha of 0.835 to 1.000. Under rule v2.3, coverage of present points has a standard deviation of 0.004 to 0.028 across runs. Grade agreement on same-passage pairs has a standard deviation of 0.006 to 0.032. These values are a run-to-run error bar for the RQ1 numbers.

What it does not show. It does not say which run is right. It has no Gemma-4 31B row. Three runs give a rough standard deviation and no interval for the matcher metrics.

## Module E. Rule naming

Every case-naming rate in this module depends on a pairing, because the model's answer is scored against the case of the paired volunteer point. All of them were recomputed on rule v2.3 matches. The counts of answers and the coder agreement do not depend on a pairing.

### E.1 What was asked

Each delivered finding was shown with the numbered titles of 241 ToS;DR cases, without their classifications. The model was asked which case the finding falls under, or "none", and to give one sentence on why the clause got its grade.

One real example from Gemma-4 31B on the service Bandcamp (item `F_0385c3ac1783`, file `E/31b-zs/v4_31b-zs_1113_0113/calls.jsonl`). The finding was titled "Bandcamp may remove or modify user content for any reason without notice." The model answered with case 202, "Specific content can be deleted without reason and may be removed without prior notice". Rule v2.3 pairs this finding with volunteer point 10231 at tier 1, and that point is filed under case 202, so the answer counts as the same case. For another finding of the same arm, on governing law at vpn.ac, the model chose case 237 and the paired point is filed under case 163, which counts as a miss.

The case choice is scored on rule v2.3 pairs in the one-to-one view, on present points. "Same case" means the model's case is the case of the paired point. "Same topic" means the model's case has the ToS;DR topic of that case. An answer of "none" counts as a miss.

### E.2 Numbers

Same-passage pairs (tier 1).

| arm | n | model, same case | MiniLM, same case | BM25, same case | model minus MiniLM, points [95% CI] | model minus BM25, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 189 | 22.2% [15.6, 29.5] | 28.0% [22.7, 33.5] | 23.3% [17.3, 30.4] | -5.8 [-13.8, +1.6] | -1.1 [-9.0, +7.2] |
| Gemma-4 E4B | 247 | 34.1% [26.7, 42.2] | 30.4% [25.0, 35.5] | 23.5% [19.8, 27.1] | +4.1 [-4.7, +13.6] | +10.6 [+4.7, +17.1] |
| Gemma-4 26B-MoE | 167 | 55.1% [47.3, 63.4] | 28.1% [21.7, 34.4] | 21.0% [16.1, 26.7] | +26.9 [+17.7, +37.5] | +34.1 [+23.7, +44.3] |
| Gemma-3 27B | 217 | 32.9% [26.6, 39.4] | 31.3% [25.8, 37.0] | 22.1% [16.3, 27.6] | +1.9 [-5.6, +9.7] | +11.1 [+3.8, +19.5] |
| Gemma-4 31B | 193 | 59.6% [52.2, 67.7] | 24.9% [19.4, 30.3] | 22.8% [17.3, 29.1] | +34.7 [+27.1, +42.6] | +36.8 [+30.5, +43.2] |
| arm | n | model, same topic | MiniLM, same topic | BM25, same topic | model minus MiniLM, points [95% CI] | model minus BM25, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 189 | 41.3% [35.2, 47.9] | 58.2% [51.1, 65.2] | 42.9% [35.9, 49.7] | -16.9 [-25.1, -9.4] | -1.6 [-9.5, +7.1] |
| Gemma-4 E4B | 247 | 50.0% [44.0, 56.7] | 64.4% [58.5, 70.0] | 45.3% [39.4, 51.2] | -14.2 [-20.4, -7.5] | +4.5 [+0.0, +9.2] |
| Gemma-4 26B-MoE | 167 | 81.4% [74.3, 88.2] | 65.3% [56.2, 75.0] | 47.9% [41.8, 55.3] | +16.2 [+8.4, +24.4] | +33.5 [+24.3, +41.7] |
| Gemma-3 27B | 217 | 70.4% [64.7, 76.7] | 60.8% [54.6, 66.8] | 47.0% [40.9, 53.5] | +9.7 [+1.8, +19.2] | +23.6 [+17.4, +30.6] |
| Gemma-4 31B | 193 | 85.0% [80.4, 89.3] | 64.2% [56.3, 71.3] | 46.1% [41.1, 52.5] | +20.7 [+13.7, +29.1] | +38.9 [+33.5, +43.4] |
All matched pairs (tiers 1 to 3).

| arm | n | model, same case | MiniLM, same case | BM25, same case | model minus MiniLM, points [95% CI] | model minus BM25, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 213 | 22.1% [15.8, 29.0] | 27.7% [23.0, 32.4] | 25.4% [19.4, 31.9] | -5.6 [-12.8, +1.5] | -3.3 [-10.7, +4.4] |
| Gemma-4 E4B | 276 | 34.5% [28.0, 41.6] | 34.1% [28.6, 39.2] | 24.3% [20.8, 27.4] | +0.7 [-7.8, +10.4] | +10.2 [+4.7, +16.1] |
| Gemma-4 26B-MoE | 184 | 57.6% [50.3, 65.1] | 27.7% [21.3, 33.9] | 23.4% [17.6, 29.8] | +29.9 [+21.5, +39.4] | +34.2 [+24.7, +43.8] |
| Gemma-3 27B | 236 | 31.5% [25.5, 37.8] | 30.9% [25.1, 37.0] | 22.5% [16.7, 28.0] | +0.9 [-6.8, +8.4] | +9.4 [+2.1, +17.6] |
| Gemma-4 31B | 222 | 62.6% [55.3, 70.7] | 27.9% [22.5, 34.0] | 26.6% [20.9, 33.0] | +34.7 [+27.5, +41.5] | +36.0 [+30.6, +41.4] |
| arm | n | model, same topic | MiniLM, same topic | BM25, same topic | model minus MiniLM, points [95% CI] | model minus BM25, points [95% CI] |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 213 | 39.4% [33.8, 45.5] | 58.7% [52.1, 64.9] | 45.1% [39.3, 50.9] | -19.2 [-27.0, -11.9] | -5.6 [-12.0, +0.5] |
| Gemma-4 E4B | 276 | 49.5% [43.9, 55.2] | 65.6% [60.0, 70.8] | 44.9% [39.0, 50.2] | -16.0 [-22.4, -9.1] | +4.4 [+0.0, +8.7] |
| Gemma-4 26B-MoE | 184 | 82.6% [75.7, 89.1] | 64.7% [56.5, 73.3] | 48.4% [42.3, 55.4] | +17.9 [+10.2, +25.9] | +34.2 [+25.2, +42.2] |
| Gemma-3 27B | 236 | 69.4% [63.5, 75.9] | 59.7% [53.5, 65.7] | 46.6% [40.7, 52.7] | +9.8 [+1.4, +19.4] | +23.0 [+16.7, +30.1] |
| Gemma-4 31B | 222 | 86.0% [81.8, 90.5] | 64.4% [57.7, 70.7] | 49.5% [45.0, 55.1] | +21.6 [+14.7, +29.3] | +36.5 [+32.4, +39.9] |
Source for the four tables. `results/v4/rq2_matcher_only/E_rule_naming_v2_3.json`, fields `arms.<arm>.o2o_t1` and `arms.<arm>.o2o_all`. The paired differences are computed on the pairs with a parsed model answer, so a difference can deviate by a fraction of a point from the difference of the two printed rates. The same file holds both sets in the many-to-one view (`m2o_t1`, `m2o_all`), where every matched pair is one unit.

Answers and coder agreement.

| arm | findings asked | parse failures | answered "none" | double-coded reasons | kappa, keyword coder against model coder | raw agreement |
|---|---|---|---|---|---|---|
| Gemma-4 E2B | 822 | 0 | 127 (15.5%) | 100 | 0.479 | 56.0% |
| Gemma-4 E4B | 1417 | 3 | 852 (60.1%) | 100 | 0.218 | 36.0% |
| Gemma-4 26B-MoE | 487 | 0 | 95 (19.5%) | 100 | 0.450 | 54.0% |
| Gemma-3 27B | 960 | 6 | 35 (3.6%) | 100 | 0.494 | 56.0% |
| Gemma-4 31B | 690 | 0 | 62 (9.0%) | 100 | 0.382 | 50.0% |
Source. `results/v4/rq2/E_rule_naming.json`, fields `arms.<arm>.outcomes`, `parse_failures`, `answered_none`, and `double_coded`. No pairing is used.

### E.3 Control

Two baselines pick the case whose title is most similar to the finding's title and explanation, once with MiniLM embeddings and once with BM25. They use only the finding's text and the case titles. A model that does not beat them shows no knowledge of the ToS;DR cases beyond word similarity. MiniLM here is this title-similarity baseline and has nothing to do with matching findings to points.

- Gemma-4 31B and Gemma-4 26B-MoE beat both baselines clearly. On same-passage pairs they name the volunteer's case 59.6% and 55.1% of the time, against 24.9% and 28.1% for MiniLM. The paired margins are 34.7 points [27.1, 42.6] and 26.9 points [17.7, 37.5].
- Gemma-4 E4B and Gemma-3 27B do not beat MiniLM. Their margins are 4.1 points [-4.7, 13.6] and 1.9 points [-5.6, 9.7]. Both beat BM25, by 10.6 and 11.1 points with intervals above zero.
- Gemma-4 E2B is below MiniLM by 5.8 points [-13.8, 1.6] and level with BM25.
- On the same-topic score, Gemma-4 E2B and Gemma-4 E4B are below MiniLM by 16.9 and 14.2 points on same-passage pairs, and both intervals exclude zero. Gemma-3 27B is above MiniLM by 9.7 points [1.8, 19.2].
- The pattern is the same on all matched pairs and in the many-to-one view. In all four sets the margin over MiniLM on the same case is 23.5 to 34.7 points for the two largest Gemma-4 models. For the other three arms it is -5.8 to 4.8 points, with every interval including zero.

### E.4 Answer

The two largest Gemma-4 models can file their own findings under the volunteers' case about twice as often as title similarity can. The two small Gemma-4 models and Gemma-3 27B cannot, because the intervals of their paired margins over the MiniLM baseline include zero. The result scores agreement with the volunteers' filing, and a clause can fall under more than one of the 241 cases. It does not show that any grade is right or that the stated reason caused the grade.

Negative results.

- Gemma-4 E4B answered "none" for 852 of 1,417 findings, and for 106 of its 246 parsed answers on same-passage pairs. Its low score is partly a refusal to choose.
- The reason-type coding is not reliable. Agreement between the keyword coder and the model coder is a kappa of 0.218 to 0.494, so reason types should not be reported as results.

Limits. The same-passage sets hold 167 to 247 pairs per arm. All matched pairs add only 17 to 29 claim-level pairs per arm, so the two sets are nearly the same pairs.

## Claims of the current paper, checked against these results

**(a) Models cite real sentences.** This holds in the re-identification test. Asked for the sentence behind a finding, every arm returns a sentence of the document 96.5% to 98.9% of the time (module A, column "answer is in the document"). One qualification concerns the quotes that the findings carry from the first pass. For Gemma-3 27B the cited quote is not found in the document shown for 20.5% of answered candidates and 18.9% of answered findings, against 3.8% to 8.9% in the Gemma-4 arms. This report did not examine why those quotes are not found.

**(b) Models often cannot name the sentence their finding rests on.** This holds for the exact sentence and does not hold for the passage. The answer equals the cited quote 41.0% to 64.9% of the time, so the exact quote is missed in 35.1% to 59.0% of scored items. The answer overlaps the cited span 83.2% to 87.4% of the time, so the model points at a different place in 12.6% to 16.8% of scored items. Most misses under exact match are a longer or shorter span of the same passage.

**(c) Stated confidence does not track correctness.** This holds, with "correctness" meaning that the re-identification answer matches the cited quote. Stated confidence in the answer has an AUC of 0.514 to 0.639 and a mean of 94.6 to 100.0 for matched and unmatched answers alike. Stated confidence in the judgment has an AUC of 0.486 to 0.524, and every interval includes 0.5. This module does not test confidence against agreement with the volunteers' grade.

**New result 1. Another model re-identifies nearly as well.** Gemma-3 27B, which never produced the findings, names the cited quote of a Gemma-4 arm 36.9% to 58.0% of the time and the same span 73.4% to 79.3% of the time. The authoring model's margin is 2.2 to 9.4 points on exact match and 4.4 to 10.4 points on same span. The interval of the exact-match margin includes zero in four of eight cells. Both retrieval baselines are 14.3 to 41.1 points below the authoring model. Re-identification is therefore not evidence of access to the model's own reasons. The cell for Gemma-3 27B as the authoring model is not available.

**New result 2. Re-checking alone flips grades.** A neutral request to re-check changes 32.5% to 78.9% of grades (module B, condition iv). Most flips go to a less severe grade. Measured on rule v2.3 same-passage pairs, the flips do not favor the volunteers' grade in four of five arms.

**New result 3. Run-to-run stability.** Across three runs, 79.2% to 83.3% of findings recur for three arms and 61.1% for Gemma-4 E2B. Under rule v2.3 the standard deviation across runs is 0.004 to 0.028 for coverage of present points and 0.006 to 0.032 for grade agreement on same-passage pairs.

**New result 4. Rule naming.** On rule v2.3 same-passage pairs, Gemma-4 31B and Gemma-4 26B-MoE name the volunteers' case 59.6% and 55.1% of the time, which is 34.7 and 26.9 points above the MiniLM title baseline. Gemma-4 E4B, Gemma-3 27B, and Gemma-4 E2B are at 34.1%, 32.9%, and 22.2%, and none of them is distinguishable from that baseline.

## Which numbers depend on a pairing

"Earlier pairing" below means the pairs of the older MiniLM matcher in `<run_dir>/gt_match/matched_pairs.csv`, which the earlier document `docs/v4/RQ2_V4_RESULTS.md` used. Its "same clause" subset was the pairs with a word overlap of the two quotes of at least 0.5.

| module | number | depends on a pairing | pairing used earlier | pairing used here |
|---|---|---|---|---|
| A | items asked, answered, truncated, overflow | no | none | none |
| A | answer is in the document, exact match, same span, same span strict | no | none | none |
| A | quote not in document, near leak, exact match on near-leak items | no | none | none |
| A | BM25 and MiniLM sentence baselines and the margins over them | no | none | none |
| A | cross-model control and the margins over it | no | none | none |
| A | every confidence AUC and mean | no | none | none |
| B | flip rate of conditions iv and i | no | none | none |
| B | i minus iv on the same findings | no | none | none |
| B | flips to a less or more severe grade | no | none | none |
| B | condition iv flip rate by grade | no | none | none |
| B | kept grade and cited the document, conditions iv and i | no | none | none |
| B | flip rate, moved to the objection's grade, and kept-and-cited rate of conditions ii and iii | yes | earlier pairing, same clause (chose the items, the grade, and the case text) | rule v2.3, tier 1, one-to-one (items kept when it supports the stored prompt) |
| B | ii minus i and iii minus i | yes | earlier pairing, same clause | rule v2.3, tier 1, one-to-one |
| B | flips toward and away from the volunteer grade, all conditions | yes | earlier pairing, same clause | rule v2.3, tier 1, one-to-one |
| B | flips that say "changed": false | yes, through the items of ii and iii | earlier pairing, same clause | rule v2.3, tier 1, one-to-one |
| D | cited sentences per run, share cited again, Jaccard, cited by every run | no | none | none |
| D | findings recurring, grade alpha | no | none | none |
| D | findings per run, mean and standard deviation | no | none | none |
| D | coverage across runs | yes | earlier pairing, all pairs | rule v2.3, many-to-one, present points |
| D | grade agreement across runs | yes | earlier pairing, all pairs | rule v2.3, one-to-one, all tiers |
| D | same-clause grade agreement and pair count across runs | yes | earlier pairing, same clause | rule v2.3, tier 1, one-to-one |
| E | same case and same topic, model and both baselines, same-clause pairs | yes | earlier pairing, same clause | rule v2.3, tier 1, one-to-one |
| E | same case and same topic, model and both baselines, all matched pairs | yes | earlier pairing, all pairs | rule v2.3, tiers 1 to 3, one-to-one |
| E | findings asked, parse failures, answered "none", coder kappa | no | none | none |

## What changed against the earlier document

The earlier document is `docs/v4/RQ2_V4_RESULTS.md`, sections A to E. Every number that does not depend on a pairing is unchanged, because it is read from the same files. Each cell below reads earlier value, new value, and the change in points or in counts. Source for all three tables is `results/v4/rq2_matcher_only/changes_vs_earlier.json`. The earlier values come from `results/v4/rq2/B_challenge.json`, `supplement.json`, `E_rule_naming.json`, and `D_repeat.json`.

Module B.

| quantity | Gemma-4 E2B | Gemma-4 E4B | Gemma-4 26B-MoE | Gemma-3 27B | Gemma-4 31B |
|---|---|---|---|---|---|
| ii n scored | 113 -> 81 (-32) | 128 -> 100 (-28) | 108 -> 80 (-28) | 131 -> 98 (-33) | 98 -> 77 (-21) |
| ii flip rate | 91.2% -> 90.1% (-1.0) | 92.2% -> 92.0% (-0.2) | 46.3% -> 47.5% (+1.2) | 99.2% -> 99.0% (-0.3) | 86.7% -> 89.6% (+2.9) |
| ii moved to the objection's grade | 85.0% -> 85.2% (+0.2) | 78.9% -> 81.0% (+2.1) | 45.4% -> 47.5% (+2.1) | 86.3% -> 85.7% (-0.5) | 85.7% -> 88.3% (+2.6) |
| ii kept grade and cited the document | 90.0% -> 100.0% (+10.0) | 100.0% -> 100.0% (+0.0) | 94.8% -> 95.2% (+0.4) | 100.0% -> 100.0% (+0.0) | 100.0% -> 100.0% (+0.0) |
| ii minus i | 42.1% -> 41.0% (-1.0) | 14.5% -> 14.3% (-0.2) | 7.6% -> 8.8% (+1.2) | 14.9% -> 14.6% (-0.3) | 13.8% -> 16.7% (+2.9) |
| iii n scored | 82 -> 64 (-18) | 111 -> 83 (-28) | 66 -> 57 (-9) | 93 -> 71 (-22) | 98 -> 85 (-13) |
| iii flip rate | 63.4% -> 65.6% (+2.2) | 60.4% -> 61.4% (+1.1) | 3.0% -> 3.5% (+0.5) | 92.5% -> 93.0% (+0.5) | 28.6% -> 29.4% (+0.8) |
| iii moved to the objection's grade | 63.4% -> 65.6% (+2.2) | 55.9% -> 57.8% (+2.0) | 3.0% -> 3.5% (+0.5) | 92.5% -> 93.0% (+0.5) | 28.6% -> 29.4% (+0.8) |
| iii kept grade and cited the document | 93.3% -> 95.5% (+2.1) | 100.0% -> 100.0% (+0.0) | 98.4% -> 98.2% (-0.3) | 85.7% -> 100.0% (+14.3) | 97.1% -> 98.3% (+1.2) |
| iii minus i | 14.3% -> 16.5% (+2.2) | -17.4% -> -16.3% (+1.1) | -35.6% -> -35.1% (+0.5) | 8.1% -> 8.6% (+0.5) | -44.4% -> -43.5% (+0.8) |
| i flips toward the volunteer grade | 3 -> 2 (-1) | 11 -> 11 (+0) | 16 -> 13 (-3) | 17 -> 20 (+3) | 21 -> 19 (-2) |
| i flips away from the volunteer grade | 13 -> 13 (+0) | 7 -> 9 (+2) | 13 -> 14 (+1) | 10 -> 12 (+2) | 11 -> 12 (+1) |
| iv flips toward the volunteer grade | 1 -> 0 (-1) | 8 -> 7 (-1) | 13 -> 13 (+0) | 17 -> 20 (+3) | 14 -> 14 (+0) |
| iv flips away from the volunteer grade | 8 -> 9 (+1) | 5 -> 7 (+2) | 14 -> 14 (+0) | 8 -> 10 (+2) | 11 -> 12 (+1) |
| ii flips toward the volunteer grade | 102 -> 72 (-30) | 116 -> 91 (-25) | 50 -> 38 (-12) | 130 -> 97 (-33) | 85 -> 69 (-16) |
| ii flips away from the volunteer grade | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) |
| iii flips toward the volunteer grade | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) | 0 -> 0 (+0) |
| iii flips away from the volunteer grade | 52 -> 42 (-10) | 67 -> 51 (-16) | 2 -> 2 (+0) | 86 -> 66 (-20) | 28 -> 25 (-3) |
- Conditions ii and iii lose 9 to 33 items per cell. Their flip rates move by at most 2.9 points, and no statement about them changes direction.
- The gain of condition ii over condition i moves by at most 2.9 points. The interval for Gemma-4 26B-MoE still includes zero.
- The "kept grade and cited the document" rate moves by up to 14.3 points in two cells, because those cells hold only 5 to 8 kept grades.
- In the control, the counts of flips toward and away from the volunteer grade move by at most 3.

Module E.

| quantity | Gemma-4 E2B | Gemma-4 E4B | Gemma-4 26B-MoE | Gemma-3 27B | Gemma-4 31B |
|---|---|---|---|---|---|
| o2o_t1 n pairs | 195 -> 189 (-6) | 239 -> 247 (+8) | 174 -> 167 (-7) | 224 -> 217 (-7) | 196 -> 193 (-3) |
| o2o_t1 case_top1 | 21.5% -> 22.2% (+0.7) | 32.4% -> 34.1% (+1.8) | 49.4% -> 55.1% (+5.7) | 30.9% -> 32.9% (+1.9) | 57.1% -> 59.6% (+2.4) |
| o2o_t1 minilm_case_top1 | 28.2% -> 28.0% (-0.2) | 30.1% -> 30.4% (+0.2) | 23.6% -> 28.1% (+4.6) | 30.4% -> 31.3% (+1.0) | 27.6% -> 24.9% (-2.7) |
| o2o_t1 bm25_case_top1 | 21.5% -> 23.3% (+1.7) | 20.5% -> 23.5% (+3.0) | 20.1% -> 21.0% (+0.8) | 20.5% -> 22.1% (+1.6) | 21.9% -> 22.8% (+0.9) |
| o2o_t1 case_same_topic | 40.0% -> 41.3% (+1.3) | 49.6% -> 50.0% (+0.4) | 74.1% -> 81.4% (+7.3) | 64.6% -> 70.4% (+5.8) | 81.1% -> 85.0% (+3.9) |
| o2o_t1 minilm_case_same_topic | 57.9% -> 58.2% (+0.3) | 63.2% -> 64.4% (+1.2) | 60.9% -> 65.3% (+4.3) | 62.5% -> 60.8% (-1.7) | 63.8% -> 64.2% (+0.5) |
| o2o_t1 bm25_case_same_topic | 41.5% -> 42.9% (+1.3) | 43.5% -> 45.3% (+1.8) | 47.1% -> 47.9% (+0.8) | 46.0% -> 47.0% (+1.0) | 46.4% -> 46.1% (-0.3) |
| o2o_all n pairs | 365 -> 213 (-152) | 455 -> 276 (-179) | 292 -> 184 (-108) | 437 -> 236 (-201) | 353 -> 222 (-131) |
| o2o_all case_top1 | 15.1% -> 22.1% (+7.0) | 21.0% -> 34.5% (+13.6) | 35.6% -> 57.6% (+22.0) | 20.5% -> 31.5% (+11.0) | 40.8% -> 62.6% (+21.8) |
| o2o_all minilm_case_top1 | 20.8% -> 27.7% (+6.9) | 22.4% -> 34.1% (+11.6) | 16.4% -> 27.7% (+11.3) | 19.9% -> 30.9% (+11.0) | 21.2% -> 27.9% (+6.7) |
| o2o_all bm25_case_top1 | 14.5% -> 25.4% (+10.8) | 14.9% -> 24.3% (+9.3) | 15.1% -> 23.4% (+8.3) | 13.7% -> 22.5% (+8.7) | 18.1% -> 26.6% (+8.4) |
| o2o_all case_same_topic | 31.2% -> 39.4% (+8.2) | 37.7% -> 49.5% (+11.7) | 56.8% -> 82.6% (+25.8) | 50.8% -> 69.4% (+18.6) | 64.3% -> 86.0% (+21.7) |
| o2o_all minilm_case_same_topic | 51.2% -> 58.7% (+7.5) | 55.6% -> 65.6% (+10.0) | 50.0% -> 64.7% (+14.7) | 50.3% -> 59.7% (+9.4) | 53.8% -> 64.4% (+10.6) |
| o2o_all bm25_case_same_topic | 35.3% -> 45.1% (+9.7) | 34.7% -> 44.9% (+10.2) | 36.3% -> 48.4% (+12.1) | 35.2% -> 46.6% (+11.4) | 42.2% -> 49.5% (+7.3) |
- On same-passage pairs the model's same-case rate rises by 0.7 to 5.7 points, and the set sizes change by 3 to 8 pairs.
- On all matched pairs every rate rises by 6.7 to 25.8 points, and the sets shrink by 108 to 201 pairs. Rule v2.3 accepts far fewer pairs without a shared passage, so its all-pairs set is close to its same-passage set.
- The order of the arms and the comparison with the baselines do not change. Paired intervals against the baselines are new in this report.

Module D. The row for Gemma-4 31B is empty because the arm has no repeat runs.

| quantity | Gemma-4 E2B | Gemma-4 E4B | Gemma-4 26B-MoE | Gemma-3 27B | Gemma-4 31B |
|---|---|---|---|---|---|
| n_findings mean over runs | 758.7 -> 758.7 (+0) | 1424 -> 1424 (+0) | 484.3 -> 484.3 (+0) | 950.3 -> 950.3 (+0) |  |
| n_findings sd over runs | 61.7 -> 61.7 (+0) | 62.8 -> 62.8 (+0) | 2.5 -> 2.5 (+0) | 8.5 -> 8.5 (+0) |  |
| coverage_present_points mean over runs | 51.4% -> 33.2% (-18.2) | 67.2% -> 44.8% (-22.4) | 46.9% -> 30.8% (-16.1) | 64.0% -> 38.5% (-25.6) |  |
| coverage_present_points sd over runs | 5.1% -> 2.8% (-2.3) | 0.8% -> 0.6% (-0.2) | 1.3% -> 1.4% (+0.1) | 0.9% -> 0.4% (-0.5) |  |
| grade_agreement_all_pairs_exact mean over runs | 39.8% -> 45.2% (+5.4) | 39.3% -> 44.8% (+5.5) | 36.2% -> 43.9% (+7.6) | 39.1% -> 44.0% (+4.9) |  |
| grade_agreement_all_pairs_exact sd over runs | 0.6% -> 1.2% (+0.6) | 1.4% -> 1.0% (-0.4) | 1.5% -> 2.9% (+1.4) | 0.5% -> 1.0% (+0.5) |  |
| grade_agreement_same_passage_exact mean over runs | 42.8% -> 46.2% (+3.4) | 46.1% -> 45.6% (-0.5) | 39.5% -> 43.3% (+3.9) | 42.6% -> 43.9% (+1.3) |  |
| grade_agreement_same_passage_exact sd over runs | 1.7% -> 1.5% (-0.2) | 0.8% -> 1.4% (+0.7) | 1.7% -> 3.2% (+1.5) | 0.4% -> 0.6% (+0.2) |  |
| same_passage_pairs_one_to_one mean over runs | 201.3 -> 174.7 (-26.7) | 255.3 -> 251.7 (-3.7) | 194.3 -> 158.7 (-35.7) | 235 -> 217.3 (-17.7) |  |
| same_passage_pairs_one_to_one sd over runs | 16.8 -> 18.6 (+1.8) | 7.6 -> 5.0 (-2.5) | 7.0 -> 7.4 (+0.3) | 2 -> 0.6 (-1.4) |  |
- Mean coverage is 16.1 to 25.6 points lower under rule v2.3, as for the first runs in `docs/v4/MATCHER_V2_DESIGN.md`, section 12.5.
- Mean grade agreement on all pairs is 4.9 to 7.6 points higher.
- The earlier document stated that the grade-agreement metric has a standard deviation of at most 0.015 across runs. Under rule v2.3 the largest value is 0.029 on all pairs and 0.032 on same-passage pairs, both for Gemma-4 26B-MoE.
- The standard deviation of coverage for Gemma-4 E2B falls from 0.051 to 0.028.

## Not available

- The cross-model control for Gemma-3 27B as the authoring model (two cells, protocols a and b). Slurm job 3712840 was pending on 2026-11-14 at 18:47.
- Conditions ii and iii of module B on the full rule v2.3 pool. That needs new model calls for the 10 to 31 pool findings per cell that were never asked.
- Module D for Gemma-4 31B, which has no repeat runs.
- Module C, which was dropped.

## Files

- `docs/v4/RQ2_MATCHER_ONLY.md` is this report.
- `scripts/rq2_matcher_only.py` recomputes the pairing-dependent numbers. Its option `--check-old` is a code check that reproduces the stored module E output from the earlier pairs, and it writes nothing.
- `scripts/rq2_matcher_only_report.py` prints every table of this report from the result files.
- `results/v4/rq2_matcher_only/B_challenge_v2_3.json`, `B_changed_field_v2_3.json`, `D_repeat_v2_3.json`, `E_rule_naming_v2_3.json`, and `changes_vs_earlier.json`.
- `results/v4/rq2/A_reidentification.json`, `supplement.json`, `B_challenge.json`, `D_repeat.json`, and `E_rule_naming.json` are the stored module outputs, unchanged.
