# RQ3 v4 results with matcher rule v2.3 as the only pairing (internal-state experiments on Gemma-3 27B)

Written on 2026-11-15. Design: `docs/v4/RQ3_V4_DESIGN.md` and `docs/v4/rq3/`. Matcher: `docs/v4/MATCHER_V2_DESIGN.md`. Every number below was computed or read from a result file in this run, and each table names its source file. Result files are under `results/v4/rq3_matcher_only/`. Activations and per-item outputs are in the run's activation store, in the folders named in the last section.

## Setup shared by all sections

- Model. Gemma-3 27B (`gemma-3-27b-it`), bf16, Hugging Face forward passes on one A100 80GB. The spine run is `v4_g327b-zs_1112_2130` (25 services, 73 whole documents, 1,159 Stage A candidates, 960 findings).
- Prompt replay. All 73 rebuilt prompts match the SHA-256 the run stored. The token sequence equals the one vLLM sent, including its two BOS tokens (73 of 73 recorded prompt counts match). Source: `zero_shot/acts/capture_report.json`.
- Units. A candidate is a Stage A extraction with its own quote. 1,088 of 1,159 candidate quotes were located in their document, and 71 were not and are excluded. The documents hold 12,333 sentences.
- Pairing with ToS;DR points. A finding is paired with a point only by the deterministic matcher rule v2.3 (`gt_match_v2_3/matches.csv` of the spine run, many-to-one view, 310 matched pairs on 273 points). Tier 1 of the rule, the same-passage tier, holds 273 pairs and defines the same-clause subset. Tiers 2 and 3 hold 20 and 17 pairs, which match by claim and share no passage. A finding counts as located only when its shown `evidence_quote` is in the document, and 59 of 960 findings are unlocated by that rule.
- Quote-anchored pairing. A second pairing uses no matcher at all. It pairs a candidate with a live point of its service when the two quotes share at least half of the shorter side's content words. The design fixed it as the first pairing for S2, S3, and the F direction.
- Layer 31 is the single confirmatory layer, fixed before any v4 activation existed. Other layers are descriptive.
- Grade slot. Several analyses read the model at the last token before the grade value, after a prefix that makes one candidate the first object of the answer. The outcome there is the log-odds of (bad or blocker) against (good or neutral).
- Grade-slot gate. The replayed readout reproduces the grade the run wrote for 83.2% of 1,088 candidates (bar 80%), with median mass 1.00 on the four grade tokens. About one grade in six differs because the prefix removes the earlier objects of the answer.
- Intervals are 95% intervals from resampling services (2,000 draws) unless a table says otherwise.

GPU use. The GPU experiments took about 15.6 GPU-hours on A100 80GB over 23 jobs (Slurm `sacct` elapsed times), of which about 2.3 hours went to jobs that failed or were voided by a code error and rerun. Recomputing the pairing-dependent analyses on rule v2.3 pairs used CPU only.

Which results depend on the pairing. No activation, no item set of a GPU experiment, and no fitted direction or selected feature depends on a finding-to-point pairing. The pairing enters as probe labels and row selection in F1, in the inherited rows of F2, and in the last row of F3, as one row of the secondary table in G5, and as the definition of a matched and a missed point in J.

| result | uses the rule v2.3 pairing | how |
|---|---|---|
| 0. SAE fidelity gate | no | documents chosen by seed |
| F1. Grade probe on matched pairs (S1) | yes | the rows are the matched pairs, and the label is the matched point's grade |
| F2. Quote-anchored grade probe (S2), selectivity, MDL | no | quote overlap with a point, no matcher |
| F2. Inherited rows (S2) | yes | a candidate enters when a finding that cites it is matched |
| F3. Sentence and candidate selection probes (S3) | no | labels come from the model's own quotes and the quote-anchored pairing |
| F3. Post-consolidation row (S3) | yes | the label is whether the candidate's finding is matched |
| F4. Direction erase and add | no | direction from quote-anchored rows, items sampled from all candidates |
| F5. Contradictions (S5) | no | located quotes only |
| G1 to G4. Attribution, ablation, steering, seed check | no | items sampled from all candidates |
| G5. Univariate table, matched-pairs rows | yes | same rows and labels as F1, one row per quote |
| G5. Univariate table, other rows | no | quote-anchored and sentence labels |
| H. Trace and deletion | no | items sampled from all candidates |
| I. Patching, difference of means, feature shift | no | items sampled from all candidates |
| J. Seen but not reported | yes | a point is matched when the rule matches a finding to it, and missed otherwise |

## 0. SAE fidelity gate

Question. Do the Gemma Scope 2 SAEs still reconstruct the residual stream well on whole documents, far beyond the 1,024 tokens of the published evaluation?

What was done. Twelve whole Stage A prompts were chosen with seed 0, and the run's own answer was appended. Prompt lengths run from 1,762 to 15,049 tokens in this sample (chat format), and the longest document of the run has 21,391 tokens. For each 65k SAE (layers 16, 31, 40, and 53) the layer output was replaced by the SAE reconstruction at every position, and the next-token loss was compared with the clean loss and with a mean-ablated layer. Loss recovered is (mean-ablated minus spliced) divided by (mean-ablated minus clean). The check ran under the base weights (chat format) and under both adapters (bare format, as served). A second splice keeps the original output at the two BOS positions.

Pass bar (project choice, fixed before the run). Median loss recovered of at least 0.8 on document tokens at positions 4,096 to 8,192, under all three weight sets.

Result. All four layers pass under all three weight sets, in every position bucket, with both splices.

| weights | layer | 0 to 1,024 | 1,024 to 4,096 | 4,096 to 8,192 | beyond 8,192 | answer tokens | extra loss at 4,096 to 8,192 (nats) |
|---|---|---|---|---|---|---|---|
| base | 16 | 0.998 | 0.999 | 0.999 | 0.995 | 0.995 | 0.009 |
| base | 31 | 0.964 | 0.962 | 0.963 | 0.963 | 0.968 | 0.257 |
| base | 40 | 0.956 | 0.950 | 0.943 | 0.937 | 0.964 | 0.592 |
| base | 53 | 0.972 | 0.968 | 0.976 | 0.960 | 0.993 | 0.242 |
| ft_tosdr | 16 | 0.995 | 0.995 | 0.994 | 0.993 | 0.994 | 0.052 |
| ft_tosdr | 31 | 0.972 | 0.965 | 0.970 | 0.971 | 0.994 | 0.448 |
| ft_tosdr | 40 | 0.964 | 0.959 | 0.955 | 0.949 | 0.954 | 0.685 |
| ft_tosdr | 53 | 0.992 | 0.987 | 0.985 | 0.975 | 0.994 | 0.329 |
| ft_aug | 16 | 0.996 | 0.995 | 0.996 | 0.989 | 0.992 | 0.032 |
| ft_aug | 31 | 0.960 | 0.971 | 0.976 | 0.975 | 0.993 | 0.330 |
| ft_aug | 40 | 0.964 | 0.962 | 0.951 | 0.951 | 0.945 | 0.715 |
| ft_aug | 53 | 0.995 | 0.994 | 0.992 | 0.986 | 0.997 | 0.221 |

Source: `results/v4/rq3_matcher_only/sae_fidelity_base.json`, `sae_fidelity_ft_tosdr.json`, `sae_fidelity_ft_aug.json`, and `gate0_fidelity.json`. Cells are medians over documents of loss recovered with the splice at every position. Documents per bucket: 12, 12, 7, and 3.

Control and caveats. Keeping the BOS positions changes no verdict. The lowest single-document value with BOS kept is 0.873 (base, layer 40, bucket 0-1024). Fidelity does not fall with position. Loss recovered is a lenient measure, because mean ablation is a very weak baseline. The absolute cost is not small at layers 31 and 40. Beyond position 4,096 the splice at every position adds 0.26 to 0.71 nats per document token, and the splice with BOS kept adds 0.24 to 0.60 (medians over documents, three weight sets). Only three documents of the sample reach beyond 8,192 tokens, and none reaches the longest prompt length of the run. Mean active features per token at layer 31 is 63, close to the nominal 60.

What it shows. The SAEs can be used at the context lengths of this run, so analysis G was not restricted to windows. What it does not show is that a feature means the same thing at token 15,000 as at token 500.

## F. Probes on the clause representation

Question. Does the model's state over a clause hold the ToS;DR grade beyond what the clause's wording gives, is the choice of what to report legible before consolidation, and does the model use the decodable direction when it writes the grade?

What was done. The residual stream after each of 22 layers was averaged over the tokens of each located quote and of each sentence, in a pass over the prompt alone. No generated token exists in that pass. A logistic probe was fitted with five folds that keep services whole, repeated five times, with PCA to at most 256 components and an inner search over C. Text-only baselines run in the same folds. The label permutation is within service, with 200 draws. The decision rule was fixed in advance. The probe beats a baseline only if the interval of the layer-31 difference lies above zero.

### F1. Grade probe on matched pairs (S1)

Population. The rule matches 310 pairs. 3 were dropped because the point is no longer in the documents, 30 because the finding's shown quote is not located, and 5 because no parent candidate lies on that quote. That leaves 272 pairs from 234 distinct quotes in 25 services (bad 73, blocker 10, good 64, neutral 125). The label is the ToS;DR grade, adverse (bad or blocker) against not.

| predictor of the ToS;DR grade | AUC | interval | probe minus this, interval | verdict |
|---|---|---|---|---|
| layer 31 residual (probe) | 0.875 | [0.826, 0.938] | | |
| bag of words on the quote (text only) | 0.801 | [0.722, 0.899] | [0.019, 0.120] | probe beats baseline |
| MiniLM embedding of the quote (text only) | 0.742 | [0.606, 0.817] | [0.098, 0.271] | probe beats baseline |
| quote length | 0.564 | [0.486, 0.621] | [0.241, 0.421] | probe beats baseline |
| model's finding grade (one-hot) | 0.622 | [0.546, 0.676] | [0.199, 0.359] | probe beats baseline |
| model's Stage A grade (one-hot) | 0.614 | [0.524, 0.666] | [0.211, 0.379] | probe beats baseline |
| model's P(bad or blocker) at the grade slot | 0.599 | [0.549, 0.667] | [0.197, 0.363] | probe beats baseline |

Source: `results/v4/rq3_matcher_only/s1_zero_shot.json`, block `adverse_vs_not`. AUCs are means over five fold repeats. Intervals use the first repeat's scores, so an interval can sit slightly off its mean. Within-service permutation at layer 31 has mean 0.543 and 95th percentile 0.620, p = 0.005, and the max-over-layers p is 0.005 (200 draws, so 0.005 is the floor). The probe AUC is 0.843 with 32 components and 0.882 with no PCA. The best layer is 31 at 0.875, which is descriptive. Layer 1 already reaches 0.786.

Sensitivity checks, same file.

- Same-passage subset (tier 1 pairs only), n = 241. Result: probe 0.873, bag of words 0.778, difference interval [0.039, 0.181], embedding 0.767, difference interval [0.069, 0.191].
- One row per distinct quote, n = 220, after dropping 14 quotes whose points carry conflicting labels. Result: probe 0.877, bag of words 0.830, difference interval [-0.001, 0.095], embedding 0.763, difference interval [0.028, 0.162].
- Probe on the residual at the grade slot (it sees the model's own title, category, and topic), n = 272. Layer 31 gives 0.890, interval [0.835, 0.940].

What it shows. By the fixed rule the layer-31 probe beats both text-only baselines and beats the grade the model wrote. The margin over wording is small, 0.07 AUC over the bag of words, and the interval's lower end is 0.02. With one row per distinct quote the margin over the bag of words is not established, because that interval is [-0.001, 0.095]. Most of what the probe reads is available from the words of the quote. The large gap is to the model's own grade, which ranks ToS;DR's adverse points at only 0.60 to 0.62. A bag of words trained on ToS;DR labels also beats the model's grade by a wide margin. This suggests that the model's written grade follows a different standard from the volunteers', and that a supervised classifier on either the text or the state can learn the volunteers' standard.

What it does not show. It does not show that the model holds a judgment it fails to write. The probe is trained on ToS;DR labels, and the model's grade is not. The rows also exist only where the model reported the clause and the rule matched it, and nine in ten of them share a passage with the point.

### F2. Larger sample with the quote-anchored pairing (S2), selectivity, and MDL

Population. 391 distinct candidate quotes paired with a live point by quote overlap alone (bad 90, blocker 12, good 134, neutral 155).

| predictor of the ToS;DR grade | AUC | interval | probe minus this, interval | verdict |
|---|---|---|---|---|
| layer 31 residual (probe) | 0.790 | [0.711, 0.864] | | |
| bag of words on the quote (text only) | 0.742 | [0.580, 0.811] | [-0.003, 0.205] | not distinguishable |
| MiniLM embedding of the quote (text only) | 0.686 | [0.538, 0.756] | [0.058, 0.242] | probe beats baseline |
| quote length | 0.567 | [0.507, 0.635] | [0.114, 0.311] | probe beats baseline |
| model's Stage A grade (one-hot) | 0.586 | [0.517, 0.645] | [0.111, 0.315] | probe beats baseline |
| model's P(bad or blocker) at the grade slot | 0.585 | [0.514, 0.665] | [0.090, 0.313] | probe beats baseline |

Source: `results/v4/rq3_matcher_only/s2_zero_shot.json`, block `quote_anchored`. Permutation p at layer 31 is 0.005. On this pairing the probe does not beat the bag of words, because the interval of the difference contains zero. The inherited pairing (a candidate whose finding the rule matches, n = 222) gives probe 0.860, bag of words 0.782, difference interval [0.024, 0.157], embedding 0.759, difference interval [0.056, 0.165], which agrees with F1.

Four-way grade, one against the rest, layer 31 against the bag of words (same file).

| class | positives | probe AUC | bag of words AUC | difference interval | verdict |
|---|---|---|---|---|---|
| good | 134 | 0.835 | 0.802 | [-0.032, 0.067] | not distinguishable |
| neutral | 155 | 0.864 | 0.798 | [0.021, 0.110] | probe beats baseline |
| bad | 90 | 0.777 | 0.728 | [-0.003, 0.185] | not distinguishable |
| blocker | 12 | 0.679 | 0.710 | [-0.108, 0.149] | not distinguishable |

Selectivity (control task with a random label per distinct quote text, layer 31, quote-anchored rows). Task AUC 0.794, control-task AUC 0.465, selectivity 0.329. The probe cannot learn arbitrary labels of quotes across services, so its AUC is not memorization.

MDL (online code, layer 31, same rows). The probe needs 492 bits to send the 391 labels, against 391 bits for the uniform code. This is a negative result. The probe ranks clauses well but its probabilities are poor when trained on few services, so it does not compress the labels. Source: `results/v4/rq3_matcher_only/F_probes.json`, keys `selectivity_primary_layer` and `mdl_primary_layer`.

### F3. Selection probes (S3)

Question. Is the model's choice of what to quote, and whether the quoted clause is one ToS;DR recorded, legible in the prompt-only state?

| contrast | n (positives) | layer 31 AUC | interval | best text or metadata baseline | probe minus bag of words, interval | permutation p |
|---|---|---|---|---|---|---|
| sentences, quoted by any candidate against not quoted | 12,333 (1,523) | 0.887 | [0.798, 0.896] | bag of words on the quote 0.677 | [0.179, 0.248] | 0.005 |
| sentences, quoted and anchored to a point against not quoted | 11,367 (557) | 0.907 | [0.852, 0.920] | bag of words on the quote 0.708 | [0.140, 0.223] | 0.005 |
| sentences, anchored against quoted but not anchored | 1,523 (557) | 0.702 | [0.643, 0.748] | MiniLM embedding of the quote 0.599 | [0.054, 0.147] | 0.005 |
| Stage A candidates, anchored to a point against not | 1,088 (391) | 0.717 | [0.667, 0.759] | bag of words on the quote 0.623 | [0.020, 0.141] | 0.005 |
| candidates in findings, finding matched by the rule against not (v3 replica) | 921 (249) | 0.731 | [0.701, 0.767] | MiniLM embedding of the quote 0.598 | [0.087, 0.181] | 0.005 |

Source: `results/v4/rq3_matcher_only/s3sent_zero_shot.json` and `s3cand_zero_shot.json`. Sentence contrasts were fitted at the four reported layers with 5 fold repeats, and candidate contrasts at all 22 layers with five repeats. Across the five contrasts the fixed rule gives "probe beats baseline" for 24 of 24 baseline comparisons.

What it shows. Which sentences the model will quote is strongly legible in the layer-31 state of the prompt-only pass, far above wording, length, and position. This is the strongest probe result of the run. Whether a quoted clause is one that ToS;DR recorded is legible more weakly, at about 0.70 to 0.73, again above the text baselines.

What it does not show. The sentence probe predicts the model's own later behavior from its own state. That is evidence of an early, stable salience signal, and it is not evidence of legal expertise.

### F4. Does the model use the decodable direction? (direction erase and add)

What was done. The class-mean-difference direction (adverse minus not, quote-anchored rows) was fitted at the quote tokens on training services only. Each of 200 items from 25 services was edited with the direction of the fold that holds its service out. At the grade slot the direction was erased, or added at plus or minus two training standard deviations, at layers 16, 31, 40, and 53. Three random unit directions received the same edits. The items' unedited grades are bad 52, good 50, and neutral 98.

| edit at the grade slot | mean change in log-odds | mean absolute change | absolute change minus random directions | p | grade changed |
|---|---|---|---|---|---|
| layer 16, erase | 0.09 [0.04, 0.14] | 0.18 [0.15, 0.23] | 0.06 [0.03, 0.10] | < 0.001 | 1.0% |
| layer 16, add +2 sd | -0.26 [-0.35, -0.18] | 0.46 [0.37, 0.57] | -0.66 [-0.89, -0.44] | < 0.001 | 2.0% |
| layer 16, add -2 sd | -0.03 [-0.20, 0.12] | 0.49 [0.38, 0.62] | -0.63 [-0.90, -0.38] | < 0.001 | 2.0% |
| layer 31, erase | -0.27 [-0.55, -0.01] | 0.89 [0.65, 1.17] | 0.64 [0.41, 0.92] | < 0.001 | 5.5% |
| layer 31, add +2 sd | -0.72 [-1.01, -0.43] | 1.39 [1.14, 1.68] | 0.34 [0.16, 0.52] | < 0.001 | 5.5% |
| layer 31, add -2 sd | 0.50 [0.33, 0.68] | 0.95 [0.74, 1.19] | -0.09 [-0.28, 0.08] | 0.212 | 4.0% |
| layer 40, erase | -0.07 [-0.11, -0.04] | 0.19 [0.15, 0.23] | 0.03 [-0.02, 0.08] | 0.135 | 1.5% |
| layer 40, add +2 sd | -0.28 [-0.43, -0.13] | 0.70 [0.61, 0.79] | 0.12 [0.02, 0.22] | 0.005 | 1.5% |
| layer 40, add -2 sd | 0.19 [0.11, 0.27] | 0.49 [0.42, 0.56] | -0.09 [-0.17, 0.00] | 0.006 | 2.0% |
| layer 53, erase | -0.06 [-0.12, -0.01] | 0.16 [0.13, 0.22] | 0.01 [-0.02, 0.05] | 0.478 | 0.5% |
| layer 53, add +2 sd | 0.14 [0.08, 0.20] | 0.28 [0.23, 0.34] | -0.26 [-0.32, -0.19] | < 0.001 | 1.0% |
| layer 53, add -2 sd | -0.27 [-0.35, -0.20] | 0.38 [0.31, 0.45] | -0.16 [-0.23, -0.08] | < 0.001 | 1.0% |

Source: `results/v4/rq3_matcher_only/supplement_F.json` (from `causal/F_causal_items.jsonl`). The random control for the add -2 sd row is the random add at +2 sd, because random directions were added with one sign only. Random erase at layer 31 moves the log-odds by 0.25 [0.20, 0.30] in absolute value.

Edits at the quote tokens themselves (layer 31, first 40 items in document order, from 8 services). Erasing the direction over the quote changes the grade-slot log-odds by 0.14 [0.11, 0.18] in absolute value, against 0.11 [0.08, 0.14] for a random direction. The difference is 0.02 [-0.01, 0.07], p = 0.257. Against the same erase at an unrelated sentence more than 2,048 tokens away the difference is 0.01 [-0.03, 0.03], p = 0.698, on 26 items from 6 services. No grade changed.

What it shows. This is mostly a negative result. Erasing the direction at the grade slot at layer 31 moves the log-odds more than a random direction does, but the mean shift is about a quarter of a nat and about one grade in twenty changes. Adding the adverse direction at layer 31 lowers the adverse log-odds, and adding its negative raises it, which is the opposite of what the label direction predicts. At layers 16 and 53 adding the direction has less effect than adding a random direction of the same size. At the quote tokens the direction has no measurable effect. The direction that decodes the ToS;DR grade from a clause is therefore not a direction the model uses to write its grade. The test has one design limit. The direction is fitted at quote tokens and applied at another position, the grade slot.

### F5. Within-run grade contradictions (S5)

Question. How often does one run give two different grades to the same located sentence, and does the contradiction arise at Stage A or at consolidation?

| arm | stage | items located | pairs on one sentence | pairs graded differently | pair rate | interval | sentences graded twice or more | share with two grades |
|---|---|---|---|---|---|---|---|---|
| g327b-zs | A | 1088 of 1159 | 15 | 3 | 20.0% | [0.0%, 66.7%] | 15 | 20.0% |
| g327b-zs | B | 898 of 960 | 4 | 1 | 25.0% | [0.0%, 100.0%] | 3 | 33.3% |
| g327b-ft-tosdr | A | 2494 of 2551 | 4205 | 1433 | 34.1% | [14.0%, 49.3%] | 1105 | 43.3% |
| g327b-ft-tosdr | B | 884 of 929 | 168 | 90 | 53.6% | [31.2%, 63.4%] | 161 | 34.8% |
| g327b-ft-aug | A | 1116 of 1157 | 654 | 362 | 55.4% | [16.2%, 61.1%] | 145 | 40.0% |
| g327b-ft-aug | B | 581 of 624 | 207 | 126 | 60.9% | [16.0%, 65.3%] | 71 | 45.1% |

Source: `results/v4/rq3_matcher_only/s5_zero_shot.json`, `s5_ft_tosdr.json`, `s5_ft_aug.json`, coarse rule (bad and blocker count as one grade). Items whose shown quote is not located are excluded from these counts. Stage B contradictions traced to Stage A: zero-shot 1 carried and 0 introduced, FT-ToS;DR 56 carried and 34 introduced, FT-aug 124 carried and 2 introduced.

What it shows. With whole documents the zero-shot run almost never grades one sentence twice (15 pairs at Stage A, 4 at Stage B), so its contradiction rate cannot be estimated. The fine-tuned arms quote the same sentence many times and disagree with themselves on a third to a half of those pairs, already at Stage A. Most Stage B contradictions are carried from Stage A. Consolidation is not their main source. The pair-rate intervals are wide because a few services hold most pairs.

## G. Gemma Scope features behind the grade

Question. Which SAE features carry part of the computation behind the grade token, and do they still matter on services they were not selected on?

What was done. At the grade slot of 300 items from 25 services, one backward pass from the log-odds gave each active feature an attribution (activation times decoder direction times gradient). The SAE error term is its own node. Features were ranked by mean absolute attribution on training services only, in five service-grouped folds. The top 1, 8, and 32 features of a fold were then edited only on that fold's held-out services. Ablation removes the features' decoder contribution and keeps the error term. Each edit was repeated with five random sets of the same size, drawn from features active at that position. All four layers passed Gate 0, so all four are reported. The outcome is the change in log-odds at the grade slot.

### G1. Ablation on held-out services, 65k SAEs

| layer | k | top features, change in log-odds | random features, change | absolute change, top minus random | p | grade changed, top | grade changed, random |
|---|---|---|---|---|---|---|---|
| 16 | 1 | -0.08 [-0.14, -0.01] | 0.01 [-0.01, 0.02] | 0.24 [0.20, 0.30] | < 0.001 | 1.0% | 1.0% |
| 16 | 8 | 0.23 [-0.34, 0.78] | 0.06 [-0.02, 0.14] | 3.35 [2.86, 3.85] | < 0.001 | 7.7% | 2.0% |
| 16 | 32 | 2.15 [0.31, 3.88] | 1.86 [0.45, 3.21] | 1.38 [1.10, 1.65] | < 0.001 | 22.0% | 20.3% |
| 31 | 1 | 0.33 [0.09, 0.57] | 0.02 [-0.01, 0.05] | 0.79 [0.68, 0.91] | < 0.001 | 4.3% | 1.3% |
| 31 | 8 | -0.42 [-0.71, -0.11] | -0.07 [-0.15, 0.01] | 0.53 [0.40, 0.67] | < 0.001 | 6.0% | 3.6% |
| 31 | 32 | -0.70 [-0.93, -0.45] | -0.28 [-0.58, 0.04] | -0.17 [-0.32, -0.04] | 0.064 | 6.7% | 6.7% |
| 40 | 1 | 2.33 [1.98, 2.71] | 0.06 [0.02, 0.08] | 2.11 [1.78, 2.45] | < 0.001 | 11.0% | 1.3% |
| 40 | 8 | 3.87 [3.12, 4.62] | 0.64 [0.49, 0.79] | 3.26 [2.75, 3.77] | < 0.001 | 20.7% | 4.9% |
| 40 | 32 | 4.06 [3.08, 5.02] | 3.05 [2.50, 3.60] | 1.72 [1.44, 2.00] | < 0.001 | 22.0% | 16.0% |
| 53 | 1 | 2.44 [1.28, 3.44] | 0.09 [0.05, 0.14] | 3.21 [2.78, 3.66] | < 0.001 | 12.7% | 1.6% |
| 53 | 8 | 3.49 [2.70, 4.18] | 0.75 [0.58, 0.92] | 3.71 [3.26, 4.13] | < 0.001 | 27.7% | 7.1% |
| 53 | 32 | 11.58 [10.53, 12.65] | 4.84 [4.34, 5.31] | 4.73 [3.90, 5.51] | < 0.001 | 51.0% | 27.5% |

Source: `results/v4/rq3_matcher_only/supplement_G.json`, variant `main` (from `causal/G-edit_main.jsonl` and `G_selection_main.json`). The p-value is a paired sign-flip test on items of the absolute change, top minus the mean of the five random sets.

Share of the attribution carried by the SAE error term: 0.27 [0.25, 0.29] at layer 16, 0.50 [0.47, 0.53] at layer 31, 0.46 [0.43, 0.48] at layer 40, and 0.47 [0.44, 0.49] at layer 53. About half of the gradient-weighted signal at layers 31 to 53 is outside the features. The top-8 lists of the five folds share 6 of 8 features at layer 31 and 8 of 8 at layers 16, 40, and 53, so the selection is stable across services.

### G2. Second-seed check, 262k SAEs at layers 31 and 40

The four 262k SAEs were downloaded from `google/gemma-scope-2-27b-it` at commit `5c58dd4cddd52cef653059d85e12a86bf6222a28` (45.1 GB, SHA-256 in `jobs/dl262k.log` of the activation store). They run in bf16 to fit beside the model. Selection and edits were repeated from scratch for each seed.

| layer | k | SAE | top features, change in log-odds | random features, change | absolute change, top minus random | p | grade changed, top | grade changed, random |
|---|---|---|---|---|---|---|---|---|
| 31 | 1 | 65k | 0.33 [0.09, 0.57] | 0.02 [-0.01, 0.05] | 0.79 [0.68, 0.91] | < 0.001 | 4.3% | 1.3% |
| 31 | 1 | 262k seed 0 | 0.45 [0.28, 0.63] | 0.03 [0.01, 0.06] | 0.57 [0.46, 0.67] | < 0.001 | 5.0% | 2.1% |
| 31 | 1 | 262k seed 1 | -0.08 [-0.19, 0.04] | -0.02 [-0.05, 0.00] | 0.28 [0.22, 0.34] | < 0.001 | 1.0% | 1.4% |
| 31 | 8 | 65k | -0.42 [-0.71, -0.11] | -0.07 [-0.15, 0.01] | 0.53 [0.40, 0.67] | < 0.001 | 6.0% | 3.6% |
| 31 | 8 | 262k seed 0 | 0.37 [0.18, 0.58] | 0.18 [0.08, 0.29] | 0.23 [0.13, 0.33] | < 0.001 | 4.0% | 3.5% |
| 31 | 8 | 262k seed 1 | -0.92 [-1.20, -0.61] | -0.06 [-0.13, 0.01] | 0.92 [0.80, 1.04] | < 0.001 | 4.7% | 2.5% |
| 31 | 32 | 65k | -0.70 [-0.93, -0.45] | -0.28 [-0.58, 0.04] | -0.17 [-0.32, -0.04] | 0.064 | 6.7% | 6.7% |
| 31 | 32 | 262k seed 0 | 0.44 [0.11, 0.82] | 0.57 [0.31, 0.83] | -0.09 [-0.26, 0.08] | 0.294 | 4.7% | 5.9% |
| 31 | 32 | 262k seed 1 | -0.31 [-0.60, -0.00] | 0.02 [-0.27, 0.32] | -0.08 [-0.26, 0.11] | 0.398 | 6.0% | 5.8% |
| 40 | 1 | 65k | 2.33 [1.98, 2.71] | 0.06 [0.02, 0.08] | 2.11 [1.78, 2.45] | < 0.001 | 11.0% | 1.3% |
| 40 | 1 | 262k seed 0 | 1.47 [1.22, 1.74] | 0.05 [0.02, 0.08] | 1.27 [1.04, 1.51] | < 0.001 | 7.7% | 1.3% |
| 40 | 1 | 262k seed 1 | 1.82 [1.54, 2.13] | 0.05 [0.02, 0.08] | 1.63 [1.35, 1.89] | < 0.001 | 9.0% | 1.4% |
| 40 | 8 | 65k | 3.87 [3.12, 4.62] | 0.64 [0.49, 0.79] | 3.26 [2.75, 3.77] | < 0.001 | 20.7% | 4.9% |
| 40 | 8 | 262k seed 0 | 3.01 [2.50, 3.53] | 0.51 [0.39, 0.65] | 2.10 [1.72, 2.50] | < 0.001 | 14.7% | 4.5% |
| 40 | 8 | 262k seed 1 | 1.93 [1.14, 2.76] | 0.56 [0.39, 0.75] | 2.59 [2.28, 2.89] | < 0.001 | 12.0% | 4.2% |
| 40 | 32 | 65k | 4.06 [3.08, 5.02] | 3.05 [2.50, 3.60] | 1.72 [1.44, 2.00] | < 0.001 | 22.0% | 16.0% |
| 40 | 32 | 262k seed 0 | 2.82 [2.29, 3.32] | 2.38 [2.03, 2.71] | 0.42 [0.24, 0.60] | < 0.001 | 15.0% | 11.8% |
| 40 | 32 | 262k seed 1 | 2.01 [1.10, 2.91] | 2.52 [2.02, 3.00] | 0.90 [0.58, 1.20] | < 0.001 | 14.0% | 12.3% |

Source: `results/v4/rq3_matcher_only/supplement_G.json`, variants `main`, `seed0_262k`, and `seed1_262k`.

### G3. Steering

Steering adds the mean unit decoder direction of the selected features at plus or minus half the residual norm. This perturbation is large. Random feature sets also move the mean log-odds by up to five nats and change 9% to 39% of grades at layer 31.

| layer | k | SAE | steer -0.5, top | steer -0.5, random | steer +0.5, top | steer +0.5, random |
|---|---|---|---|---|---|---|
| 31 | 1 | 65k | 10.45 [8.27, 12.51] | 3.93 [2.52, 5.29] | -1.94 [-3.84, -0.19] | 2.11 [1.42, 2.79] |
| 31 | 1 | 262k seed 0 | 0.83 [-0.90, 2.42] | 4.81 [3.56, 5.91] | -13.15 [-14.46, -11.97] | 1.22 [0.46, 2.00] |
| 31 | 1 | 262k seed 1 | 5.06 [3.34, 6.81] | 4.13 [2.87, 5.35] | -1.22 [-2.51, 0.01] | 1.28 [0.56, 2.01] |
| 31 | 8 | 65k | 2.66 [1.13, 4.15] | 0.53 [-0.01, 1.10] | 7.51 [6.34, 8.66] | -0.08 [-0.36, 0.19] |
| 31 | 8 | 262k seed 0 | 4.32 [3.80, 4.85] | 2.41 [1.84, 2.97] | -2.41 [-3.08, -1.81] | -1.25 [-1.44, -1.07] |
| 31 | 8 | 262k seed 1 | 7.16 [5.45, 8.86] | 1.47 [0.93, 1.98] | 3.47 [1.94, 4.89] | -0.34 [-0.54, -0.11] |
| 40 | 1 | 65k | 21.10 [18.89, 23.28] | 1.09 [0.50, 1.60] | -6.48 [-7.67, -5.34] | 0.55 [0.21, 0.92] |
| 40 | 1 | 262k seed 0 | 18.58 [16.64, 20.40] | 1.06 [0.24, 1.79] | -13.55 [-15.11, -12.06] | -1.00 [-1.48, -0.51] |
| 40 | 1 | 262k seed 1 | 21.89 [19.35, 24.39] | 0.91 [0.17, 1.62] | -12.19 [-13.79, -10.68] | -0.38 [-0.85, 0.14] |
| 40 | 8 | 65k | 1.91 [0.85, 2.98] | 1.09 [0.67, 1.51] | -1.90 [-2.69, -1.14] | -0.56 [-0.87, -0.25] |
| 40 | 8 | 262k seed 0 | 4.61 [3.70, 5.53] | 1.23 [0.96, 1.54] | -7.97 [-8.81, -7.14] | -0.90 [-1.25, -0.53] |
| 40 | 8 | 262k seed 1 | -1.45 [-2.45, -0.50] | 1.84 [1.45, 2.21] | -2.79 [-3.49, -2.09] | -1.03 [-1.40, -0.64] |

Source: same file. Cells are mean changes in log-odds with intervals.

### G4. What the results show

- Layer 40 is the clear case. Ablating the single top feature raises the adverse log-odds by about 1.5 to 2.3 nats on held-out services, against about 0.05 for a random active feature, and changes 8% to 11% of grades against about 1%. All three SAEs agree in sign and size. Steering with that one feature moves the log-odds by 6 to 22 nats in the direction that matches its sign, far beyond random features, and again all three SAEs agree.
- The sign matters for interpretation. Removing the top feature makes the grade more adverse. Most items in this sample are graded good or neutral by the model, so the strongest features at the grade slot push toward a non-adverse grade. The result describes a "not adverse" component of the readout, and it does not identify a harm detector.
- Layer 53 shows ablation effects comparable to or larger than those of layer 40 in the 65k SAE. It has no seed check, because the 262k SAEs were downloaded for layers 31 and 40 only.
- Layer 31 is seed-dependent and weak. The top-1 ablation is positive in the 65k SAE and in 262k seed 0, and it is indistinguishable from zero in seed 1. The top-8 ablation changes sign between seed 0 and the other two. Steering at layer 31 is not consistent across SAEs either. No claim about individual layer-31 features should be made.
- With 32 features the top set is no better than random sets at layer 31. At layer 40 its margin shrinks, because ablating 32 random active features already moves the log-odds by two to three nats.
- The dense comparison is F4. Erasing the dense quote-token direction at the grade slot moved the log-odds by a quarter of a nat at layer 31 and less at layer 40. A single attribution-selected feature at layer 40 moves it several times more. The two are not the same test, because the feature is selected at the grade slot for its effect on the grade and the dense direction is selected at the quote for the ToS;DR label.

### G5. What the features look like on our documents, and the univariate table

The features were selected at the grade slot, a position inside the answer. On document sentences their top activations do not form a readable theme. The three most activating sentences of the top layer-40 feature (40344) begin "To decline Leetify this right you need to email info@leetify.com stating that you do not w", "Les Services sont fournis à l’Utilisateur à titre gratuit.", and "However, if you do not accept cookies, you may not be able to use some portions of our Ser". Neuronpedia labels were not used. No semantic label is offered for any feature. Source: `results/v4/rq3_matcher_only/G_sae_features.json`, key `top_activating_sentences`.

Secondary, descriptive table. Features chosen by training-fold AUC on pooled quote codes, scored on held-out services (65k SAEs).

| layer | label | n (positives) | top 1 | top 8 | top 32 | 32 random features matched on firing rate | selection on permuted labels, top 32 | L1 over all live features |
|---|---|---|---|---|---|---|---|---|
| 16 | ToS;DR adverse, matched pairs | 234 (70) | 0.576 | 0.698 | 0.626 | 0.623 | 0.530 | 0.721 |
| 16 | ToS;DR adverse, quote-anchored | 391 (102) | 0.537 | 0.669 | 0.665 | 0.600 | 0.513 | 0.683 |
| 16 | sentence quoted against not | 12,333 (1,523) | 0.633 | 0.721 | 0.792 | 0.656 | 0.557 | 0.790 |
| 31 | ToS;DR adverse, matched pairs | 234 (70) | 0.662 | 0.724 | 0.747 | 0.679 | 0.558 | 0.770 |
| 31 | ToS;DR adverse, quote-anchored | 391 (102) | 0.605 | 0.646 | 0.768 | 0.549 | 0.506 | 0.713 |
| 31 | sentence quoted against not | 12,333 (1,523) | 0.758 | 0.778 | 0.814 | 0.748 | 0.594 | 0.824 |
| 40 | ToS;DR adverse, matched pairs | 234 (70) | 0.651 | 0.775 | 0.824 | 0.642 | 0.568 | 0.810 |
| 40 | ToS;DR adverse, quote-anchored | 391 (102) | 0.556 | 0.650 | 0.677 | 0.532 | 0.519 | 0.611 |
| 40 | sentence quoted against not | 12,333 (1,523) | 0.741 | 0.777 | 0.804 | 0.731 | 0.596 | 0.798 |
| 53 | ToS;DR adverse, matched pairs | 234 (70) | 0.738 | 0.713 | 0.782 | 0.622 | 0.551 | 0.806 |
| 53 | ToS;DR adverse, quote-anchored | 391 (102) | 0.547 | 0.596 | 0.727 | 0.689 | 0.513 | 0.657 |
| 53 | sentence quoted against not | 12,333 (1,523) | 0.759 | 0.793 | 0.810 | 0.660 | 0.588 | 0.793 |

Source: `results/v4/rq3_matcher_only/sae_zero_shot.json`. One fold assignment, 20 permuted selections, no intervals. Thirty-two SAE features reach 0.63 to 0.82 on the matched pairs and 0.79 to 0.81 on the sentence contrast. Both are below the dense probe at layer 31 (0.875 and 0.887), as the literature leads one to expect. The matched-pairs rows here are one row per distinct quote, so their n differs from F1.

What G does not show. It does not show what the layer-40 feature represents, and it does not show that the model's grade is computed from a small set of features. Half of the attribution sits in the SAE error term.

## H. Tracing the grade to the text

Question. Which sentence of the document does the grade depend on, and is it the sentence the model cites?

What was done. For 300 candidates from 25 services, one backward pass from the grade-slot log-odds into the cached keys and values gave gradient times input for every prompt position. Scores were summed per sentence. Documents hold 180 sentences on average. The sentence with the largest absolute score was compared with the sentence or sentences the candidate quotes. The control that uses no internal state is the sentence most similar to the finding's title by MiniLM cosine. On the first 57 items the top sentence, and separately a random sentence of similar length, was deleted and the prompt rerun.

| measure | value | interval |
|---|---|---|
| attribution, top sentence is the cited one | 53.3% | [47.0%, 60.4%] |
| attribution, cited sentence in the top three | 81.0% | [76.0%, 86.1%] |
| attribution per word, top sentence is the cited one | 43.3% | [36.5%, 50.8%] |
| title similarity (no internal state), top sentence is the cited one | 48.7% | [40.5%, 56.9%] |
| title similarity, cited sentence in the top three | 64.0% | [56.2%, 71.9%] |
| random sentence, expected top one | 1.8% | [1.4%, 2.4%] |
| random sentence, expected top three | 5.3% | [4.0%, 7.1%] |
| attribution top one minus title similarity top one | 4.7% | [-3.4%, 12.7%] |

Source: `results/v4/rq3_matcher_only/supplement_H.json` and `H_trace.json` (from `causal/H_trace_items.jsonl`), n = 300 items, all with a located cited sentence.

Deletion check, n = 57 items with both deletions. Deleting the top-attributed sentence changes the log-odds by 1.91 [1.47, 2.38] nats in absolute value (median 1.13). Deleting a random sentence of similar length changes it by 0.25 [0.20, 0.31] (median 0.16). The difference is 1.65 [1.24, 2.13], sign-flip p < 0.001.

What it shows. The gradient trace finds the cited sentence about thirty times more often than chance, and deleting the traced sentence moves the grade far more than deleting a random one. The grade at the slot does depend on the cited text, so the citation is not decorative in most cases. In about one item in five the cited sentence is not among the top three traced sentences.

What it does not show. The trace is not clearly better than matching the title to the sentences with a small text encoder. The interval of the top-one difference contains zero. The top-three rate is higher for the trace (81% against 64%), but that comparison was not pre-declared as a test. The slot prefix contains the model's own title, so part of the trace may follow the title's wording to the sentence. The comparison with the sentence the model names in RQ2 module A was not run, because no file with a candidate id and a named sentence exists.

## I. What fine-tuning changes in grading

Question. After fine-tuning, is the base model's judgment of a clause still present and usable inside the fine-tuned model, and how far do the adapters move the clause representation?

What was done (patching). 400 Stage A candidates of the zero-shot run were sampled with a fixed seed, non-bad items first, from 25 services. Both models read the identical token sequence. The base pass ran with the adapter disabled on the same weights, unmerged. At 18 layers the fine-tuned model's residual at the grade slot was replaced by a donor vector. "Own" is the base model's vector for the same item. "Discordant" is the base vector of an item from another service with the other base grade class (bad against not bad). "Concordant" is one from another service with the same class. "Identity" is the fine-tuned model's own vector. The run was made twice, in the chat format the base model was served in and in the bare format the adapters were served in.

Gates. The base readout reproduces the run's grade for 81.0% of items in chat format and 81.2% in bare format (bar 80%), with median label mass 1.00. The identity patch changed no prediction in any of the four runs.

### I1. Share of items returning the base model's grade (chat format)

| arm | slice (n) | layer | unpatched | own donor | discordant donor | concordant donor | own against discordant, p | own against concordant, p |
|---|---|---|---|---|---|---|---|---|
| FT-ToS;DR | base bad (106) | 16 | 15% | 15% [10, 23] | 17% [11, 25] | 15% [10, 23] | 0.500 | 1.000 |
| FT-ToS;DR | base bad (106) | 31 | 15% | 25% [18, 35] | 2% [1, 7] | 20% [13, 28] | < 0.001 | 0.362 |
| FT-ToS;DR | base bad (106) | 40 | 15% | 34% [26, 43] | 0% [0, 3] | 32% [24, 41] | < 0.001 | 0.868 |
| FT-ToS;DR | base bad (106) | 53 | 15% | 75% [65, 82] | 1% [0, 5] | 78% [70, 85] | < 0.001 | 0.618 |
| FT-ToS;DR | base bad (106) | 60 | 15% | 94% [88, 97] | 0% [0, 3] | 92% [86, 96] | < 0.001 | 0.774 |
| FT-ToS;DR | base not bad (294) | 16 | 85% | 84% [80, 88] | 85% [80, 88] | 85% [80, 88] | 1.000 | 1.000 |
| FT-ToS;DR | base not bad (294) | 31 | 85% | 89% [85, 92] | 67% [62, 72] | 67% [61, 72] | < 0.001 | < 0.001 |
| FT-ToS;DR | base not bad (294) | 40 | 85% | 96% [93, 97] | 46% [40, 52] | 62% [57, 68] | < 0.001 | < 0.001 |
| FT-ToS;DR | base not bad (294) | 53 | 85% | 98% [95, 99] | 18% [14, 22] | 60% [55, 66] | < 0.001 | < 0.001 |
| FT-ToS;DR | base not bad (294) | 60 | 85% | 100% [98, 100] | 6% [4, 9] | 59% [53, 65] | < 0.001 | < 0.001 |
| FT-aug | base bad (106) | 16 | 30% | 32% [24, 41] | 32% [24, 41] | 32% [24, 41] | 1.000 | 1.000 |
| FT-aug | base bad (106) | 31 | 30% | 35% [27, 44] | 1% [0, 5] | 31% [23, 40] | < 0.001 | 0.572 |
| FT-aug | base bad (106) | 40 | 30% | 57% [47, 66] | 0% [0, 3] | 50% [41, 59] | < 0.001 | 0.382 |
| FT-aug | base bad (106) | 53 | 30% | 76% [67, 83] | 0% [0, 3] | 80% [72, 87] | < 0.001 | 0.627 |
| FT-aug | base bad (106) | 60 | 30% | 91% [83, 95] | 0% [0, 3] | 90% [82, 94] | < 0.001 | 1.000 |
| FT-aug | base not bad (294) | 16 | 83% | 82% [77, 86] | 81% [76, 85] | 81% [76, 85] | 0.500 | 1.000 |
| FT-aug | base not bad (294) | 31 | 83% | 93% [89, 95] | 73% [67, 78] | 69% [63, 74] | < 0.001 | < 0.001 |
| FT-aug | base not bad (294) | 40 | 83% | 96% [93, 98] | 30% [25, 35] | 62% [56, 67] | < 0.001 | < 0.001 |
| FT-aug | base not bad (294) | 53 | 83% | 97% [95, 99] | 16% [12, 20] | 60% [54, 65] | < 0.001 | < 0.001 |
| FT-aug | base not bad (294) | 60 | 83% | 99% [98, 100] | 8% [6, 12] | 59% [53, 65] | < 0.001 | < 0.001 |

Source: `results/v4/rq3_matcher_only/supplement_I.json` and `I_finetune.json` (from `patch_ft_tosdr/patch_items.jsonl` and `patch_ft_aug/patch_items.jsonl`). Brackets are Wilson 95% intervals in percent. The p-values are exact McNemar tests on the same items.

The "not bad" class mixes good and neutral, so a concordant donor can carry the other of the two grades. Restricting to concordant donors with exactly the item's base grade removes that mix.

| arm, format | layer | n | own donor returns base | concordant donor with the same exact grade returns base | difference, interval | p |
|---|---|---|---|---|---|---|
| FT-ToS;DR, chat | 31 | 171 | 88% | 96% | -0.08 [-0.14, -0.03] | 0.004 |
| FT-ToS;DR, chat | 40 | 171 | 96% | 100% | -0.04 [-0.07, -0.02] | 0.016 |
| FT-ToS;DR, chat | 53 | 171 | 98% | 99% | -0.02 [-0.04, 0.00] | 0.375 |
| FT-aug, chat | 31 | 171 | 92% | 97% | -0.05 [-0.09, -0.01] | 0.039 |
| FT-aug, chat | 40 | 171 | 97% | 100% | -0.03 [-0.05, -0.01] | 0.062 |
| FT-aug, chat | 53 | 171 | 97% | 99% | -0.02 [-0.04, -0.01] | 0.219 |
| FT-ToS;DR, bare | 31 | 171 | 89% | 98% | -0.08 [-0.12, -0.05] | < 0.001 |
| FT-ToS;DR, bare | 40 | 171 | 96% | 100% | -0.04 [-0.07, -0.02] | 0.016 |
| FT-ToS;DR, bare | 53 | 171 | 98% | 100% | -0.02 [-0.04, 0.00] | 0.250 |
| FT-aug, bare | 31 | 171 | 94% | 98% | -0.04 [-0.08, -0.01] | 0.065 |
| FT-aug, bare | 40 | 171 | 96% | 100% | -0.04 [-0.06, -0.01] | 0.031 |
| FT-aug, bare | 53 | 171 | 98% | 99% | -0.02 [-0.04, 0.01] | 0.375 |

Source: same file, key `own_vs_concordant_same_exact_grade`, slice base not bad.

Bare format (the adapters' served format). The pattern is the same. On the base-bad slice at layer 53 the own donor returns the base grade for 75% [66, 82] of items in FT-ToS;DR and the concordant donor for 69% [60, 77]. For FT-aug the values are 78% [69, 85] and 75% [66, 82]. Unpatched, the fine-tuned models return the base grade on 14% and 30% of base-bad items.

Log-odds (the pre-registered metric), FT-ToS;DR, chat, base-bad slice. The base model's mean log-odds is 12.89 [10.99, 14.35] and the unpatched fine-tuned model's is -2.36 [-3.13, -1.51]. With the own donor it is -0.99 [-1.53, -0.45] at layer 31, 0.00 [-0.47, 0.37] at layer 40, and 2.48 [1.71, 3.06] at layer 53. With the concordant donor it is -1.22 [-1.60, -0.77], -0.26 [-0.53, 0.04], and 2.05 [1.59, 2.55].

What the patching shows.

- Fine-tuning changes the grade at this slot a great deal. Of 106 items the base model grades bad, FT-ToS;DR keeps 15% and FT-aug 30%. The fine-tuned models write bad or blocker for 39 and 58 of the 400 items, against 106 for the base model.
- The base model's residual, patched in, restores the base grade more with depth, from no effect up to layer 24 to 91% to 98% at layer 60 across arms and formats. From layer 31 on, the own donor beats the discordant donor on both slices in both arms. That meets the design's fixed criterion.
- The design also fixed the reading of the concordant control, and it applies. A vector from a different clause of another service with the same base grade restores the base grade as often as the item's own vector. On the base-bad slice no layer separates the two. On the not-bad slice the apparent advantage of the own donor disappears, and reverses slightly at layers 31 and 40, once the donor has the same exact grade. The patch therefore transfers a grade direction and not the clause. Nothing here shows that clause-specific base judgment survives inside the fine-tuned model.
- The transfer needs late layers. At layer 31 the own donor moves only 5 to 13 points of the base-bad slice. The grade is still being formed between layers 31 and 60 at this position, in both models.
- The fine-tuned model reads a prefix in the base model's answer layout (fenced, indented JSON with a category field). Its own answers are compact JSON with no category. No gate checks the fine-tuned readout in this layout. The bare-format runs put the prompt, but not the prefix, on the adapters' format, and they agree with the chat runs.

### I2. Difference of means on identical quote spans

The designed comparison (base in chat format, adapter in bare format) changes two things at once. A base capture in bare format was added so the adapter effect can be read on identical tokens.

| comparison | layer | per-item relative change of the residual | per-item cosine | shift along the F direction (training sd) | cosine of the mean shift with the F direction |
|---|---|---|---|---|---|
| ft_tosdr_bare_vs_base_bare (adapter effect, same tokens) | 16 | 0.016 [0.016, 0.017] | 1.000 [1.000, 1.000] | -0.09 [-0.10, -0.09] | -0.584 |
| ft_tosdr_bare_vs_base_bare (adapter effect, same tokens) | 31 | 0.044 [0.043, 0.046] | 0.999 [0.999, 0.999] | 0.21 [0.19, 0.24] | 0.226 |
| ft_tosdr_bare_vs_base_bare (adapter effect, same tokens) | 40 | 0.098 [0.096, 0.100] | 0.996 [0.996, 0.996] | -0.01 [-0.03, 0.01] | -0.003 |
| ft_tosdr_bare_vs_base_bare (adapter effect, same tokens) | 53 | 0.125 [0.122, 0.128] | 0.993 [0.992, 0.993] | 0.01 [-0.04, 0.07] | 0.003 |
| ft_aug_bare_vs_base_bare (adapter effect, same tokens) | 16 | 0.022 [0.022, 0.023] | 1.000 [1.000, 1.000] | 0.10 [0.09, 0.11] | 0.508 |
| ft_aug_bare_vs_base_bare (adapter effect, same tokens) | 31 | 0.052 [0.050, 0.054] | 0.999 [0.999, 0.999] | 0.29 [0.26, 0.32] | 0.240 |
| ft_aug_bare_vs_base_bare (adapter effect, same tokens) | 40 | 0.087 [0.085, 0.090] | 0.997 [0.997, 0.998] | 0.02 [0.00, 0.03] | 0.005 |
| ft_aug_bare_vs_base_bare (adapter effect, same tokens) | 53 | 0.109 [0.107, 0.111] | 0.995 [0.995, 0.995] | 0.43 [0.39, 0.46] | 0.099 |
| base_bare_vs_base_chat (format effect, same weights) | 16 | 0.008 [0.007, 0.009] | 1.000 [1.000, 1.000] | -0.04 [-0.04, -0.03] | -0.575 |
| base_bare_vs_base_chat (format effect, same weights) | 31 | 0.016 [0.014, 0.018] | 1.000 [1.000, 1.000] | 0.07 [0.05, 0.08] | 0.261 |
| base_bare_vs_base_chat (format effect, same weights) | 40 | 0.019 [0.017, 0.022] | 1.000 [1.000, 1.000] | 0.03 [0.02, 0.03] | 0.068 |
| base_bare_vs_base_chat (format effect, same weights) | 53 | 0.024 [0.021, 0.027] | 1.000 [1.000, 1.000] | -0.13 [-0.16, -0.10] | -0.151 |

Source: `results/v4/rq3_matcher_only/supplement_I.json`, key `difference_of_means`, 1,088 quote spans. The 95th percentile of the absolute cosine with a random direction is about 0.029.

What it shows. At the quote tokens of the prompt-only pass the adapters move the residual little. The relative change grows from about 2% at layer 16 to 11% to 12% at layer 53, and the per-item cosine stays at 0.99 or above. The format change alone moves it by 1% to 2%. The mean shift has a nonzero cosine with the F direction, but the shift caused by the format alone has one too, and the shift along that direction is at most about 0.4 training standard deviations. Fine-tuning does not relocate how a clause is represented while the document is read. Its large effect appears at the answer, as I1 shows.

### I3. SAE feature shift

| layer | arm | selected features | features with sign-flip p below 0.05 | mean absolute shift, selected | mean absolute shift, random live sets | p |
|---|---|---|---|---|---|---|
| 16 | FT-ToS;DR | 88 | 84 | 1.36 | 0.29 | 0.005 |
| 16 | FT-aug | 88 | 84 | 1.50 | 0.47 | 0.005 |
| 31 | FT-ToS;DR | 72 | 70 | 18.48 | 4.29 | 0.005 |
| 31 | FT-aug | 72 | 69 | 18.17 | 4.03 | 0.005 |
| 40 | FT-ToS;DR | 81 | 79 | 52.97 | 12.46 | 0.005 |
| 40 | FT-aug | 81 | 77 | 48.26 | 10.38 | 0.005 |
| 53 | FT-ToS;DR | 77 | 76 | 135.85 | 36.42 | 0.005 |
| 53 | FT-aug | 77 | 71 | 93.98 | 28.71 | 0.005 |

Source: `results/v4/rq3_matcher_only/sae_zero_shot.json`, keys `shift_ft_tosdr` and `shift_ft_aug`. The selected features are the union over folds of the univariate top-32 features of G5 for the quote-anchored label.

What it shows, and why it is weak. The selected features shift three to five times more than random live feature sets. Three things limit this. The base codes were computed in chat format and the adapter codes in bare format, so format and adapter are confounded. The selected features are among the more active ones on quotes, and more active features have larger absolute shifts. Nearly every selected feature shifts significantly, which says the shift is general and not specific. No crosscoder was trained, as planned. This result should not be used for a claim.

## J. Seen but not reported

Question. When the model does not report a clause that the volunteers recorded, does its state at that sentence look like the state at sentences it reports?

What was done. Of 697 live points, 318 have an evidence sentence that is located verbatim in a document, and 379 do not and are excluded. The located points fall in three groups. For 123 the rule matches a finding (matched). For 20 no finding is matched but a Stage A candidate quotes the sentence. For 174 no finding is matched and no candidate quotes the sentence, and these are the test group. One located point has no scored sentence and is left out. A selection probe at layer 31 (sentence quoted by any candidate against not) gives every sentence a score from a model that never saw its service. The rule was fixed in advance. A sentence is "noticed" when its score reaches the 20th percentile of the reported sentences' scores in its fold. The comparison group is the 10,564 unreported sentences that no located point cites.

### J1. The pre-declared rule, with text-only controls in the same folds

| selection score from | AUC, quoted against not | noticed, reported sentences | noticed, random unreported | noticed, missed and not quoted points | missed minus random, interval | noticed, matched points |
|---|---|---|---|---|---|---|
| layer 31 residual | 0.887 | 80.0% | 18.2% | 49.4% | 31.3 points [19.8, 46.7] | 88.6% |
| bag of words (text only) | 0.677 | 80.0% | 56.6% | 77.0% | 20.4 points [14.5, 25.7] | 94.3% |
| MiniLM embedding (text only) | 0.636 | 80.0% | 61.7% | 83.9% | 22.2 points [14.2, 28.1] | 92.7% |
| length plus position | 0.657 | 80.0% | 60.9% | 76.4% | 15.6 points [9.8, 23.9] | 82.9% |

Source: `results/v4/rq3_matcher_only/supplement_J.json`, key `rule`. The layer-31 row reproduces `J_seen_not_reported.json`, where the designed bootstrap, which resamples only services that hold a missed point, gives a difference interval of [19.8, 46.7] points.

The threshold rule is not comparable across scores, because a weaker score marks most unreported sentences as noticed. A threshold-free comparison is the AUC that separates the missed, not quoted points from random unreported sentences.

| score | AUC, missed and not quoted points against random unreported | interval | layer 31 minus this, interval | AUC on points located on one sentence |
|---|---|---|---|---|
| layer 31 residual | 0.744 | [0.689, 0.800] |  | 0.733 [0.671, 0.795] |
| bag of words | 0.639 | [0.601, 0.675] | [0.058, 0.158] | 0.619 [0.574, 0.657] |
| MiniLM embedding | 0.684 | [0.639, 0.721] | [-0.005, 0.125] | 0.664 [0.615, 0.701] |
| length plus position | 0.605 | [0.557, 0.668] | [0.061, 0.206] | 0.622 [0.573, 0.685] |

Source: same file, keys `point_vs_random_unreported_auc`, `point_vs_random_unreported_auc_hidden_minus`, and `point_vs_random_unreported_auc_one_sentence_points` (151 of 174 missed points lie on one sentence; the paired intervals use 500 draws).

### J2. Is the grade represented at missed points?

A grade probe trained on quote-anchored candidate quotes of other services was applied at each point's sentence, and scored against the point's ToS;DR grade (adverse against not). The control is a bag-of-words grade classifier trained on the same quotes.

| group | n (adverse) | layer 31 residual AUC | interval | bag of words AUC | interval | residual minus bag of words, interval |
|---|---|---|---|---|---|---|
| matched points | 123 (39) | 0.811 | [0.711, 0.914] | 0.780 | [0.675, 0.888] | [-0.022, 0.086] |
| missed, not quoted | 174 (38) | 0.839 | [0.782, 0.909] | 0.795 | [0.709, 0.869] | [-0.021, 0.129] |
| missed, quoted at Stage A | 20 (6) | 0.732 | [0.309, 0.974] | 0.827 | [0.513, 1.000] | [-0.312, 0.078] |

Source: same file, key `grade_probe_at_point_sentences`.

### J3. G features at the sentences

Mean number of the fold's top-32 G features (65k SAE) that are active on a sentence. A point takes the maximum over its sentences.

| layer | random unreported | reported | matched points | missed, not quoted | missed minus random unreported, interval |
|---|---|---|---|---|---|
| 16 | 3.46 | 3.00 | 3.58 | 3.74 | 0.27 [-0.38, 0.86] |
| 31 | 3.00 | 4.20 | 5.53 | 4.16 | 1.16 [0.57, 1.82] |
| 40 | 4.55 | 4.96 | 6.08 | 5.43 | 0.88 [0.19, 1.67] |
| 53 | 4.10 | 4.85 | 6.28 | 5.33 | 1.23 [0.49, 2.05] |

Source: same file, key `g_features_at_sentences`. The random and reported columns use a seeded sample of up to 3,000 sentences each.

What J shows.

- By the pre-declared rule, 49% of missed, not quoted points are noticed, against 18% of random unreported sentences and 89% of matched points. The difference from random is well above zero. Sentences the volunteers recorded and the model never quoted look more like reported sentences than other unreported text does.
- The text-only controls limit the reading. Wording alone also separates those sentences from random unreported text. The layer-31 score separates them better than the bag of words, and it is not distinguishable from the MiniLM embedding, whose difference interval contains zero. So part, and possibly all, of the signal is that point-worthy clauses read like point-worthy clauses.
- About half of the missed, not quoted points fall below the threshold. For those the probe gives no evidence that the model registered the clause as reportable.
- The grade probe ranks the volunteers' grade at missed sentences at 0.84, close to its 0.81 at matched points. The bag-of-words control reaches 0.80 at missed sentences, and the interval of the difference, [-0.021, 0.129], contains zero. A grade signal is present at clauses the model did not report, and it cannot be separated from wording at this sample size.
- More of the attribution-selected G features are active on missed point sentences than on random unreported sentences at layers 31, 40, and 53. The differences are about one feature out of 32, and the same holds for reported sentences in general.

What J does not show. It does not show that the model "noticed and dropped" these clauses. The model never produced a candidate for them, and no intervention was made. The 20 points that were quoted at Stage A and still have no matched finding are the only directly observed drops, and that group is too small to analyze. The rule matches mostly by shared passage, so a missed point can still be one the model reported from another sentence. More than half of the live points (379 of 697) could not be located verbatim and are outside this analysis.

## Summary

What the internal state tells us about how the model judges clauses.

- The model's state while it reads a clause carries a strong, early signal of whether it will quote that clause (AUC about 0.89 at layer 31, text baselines 0.60 to 0.68). This is the most robust probe result.
- The same state carries the volunteers' grade (AUC 0.87 on pairs matched by rule v2.3), a little above what the wording gives (0.80) and far above the grade the model writes (0.60 to 0.62). On the larger quote-anchored sample, and with one row per distinct quote, the margin over wording is not established.
- The decodable grade direction is not what the model uses to write the grade. Erasing or adding it barely moves the output, and adding it moves the output the wrong way. The written grade is formed late, at the answer position between layers 31 and 60, and depends on the cited sentence (analysis H).
- At the answer position a very small number of SAE features at layer 40 have a reproducible causal effect on the grade across services and across three SAEs. They act toward the non-adverse grades. Half of the attribution lies outside the SAE features.

Legal expertise or judgment style. Nothing in these results is a measure of legal expertise. The findings fit a judgment style better. The model has a stable sense of which clauses are worth reporting, readable before it writes anything. Its written grade follows its own standard, which differs from the volunteers'. The volunteers' standard is learnable from the clause text and from the state about equally well, so the state adds little that the words do not already carry.

What fine-tuning changed internally. The adapters leave the representation of clauses during reading almost unchanged (cosine 0.99 or above, shift along the grade direction at most 0.4 standard deviations). They change the grade written at the answer position strongly, and far fewer items are graded bad. Patching the base model's late-layer state restores the base grade, yet a state from a different clause with the same grade does so equally well. The base model's grade direction is still readable by the fine-tuned model's late layers. Clause-specific base judgment was not shown to survive. The fine-tuned arms also contradict themselves on a third to a half of sentences they grade twice, already at Stage A.

Strength of each result.

| result | strength | reason |
|---|---|---|
| Gate 0, SAEs usable on whole documents | strong | all layers, weight sets, and buckets pass with margin; lenient metric stated |
| Selection legible in the state (F3) | strong | large margin over every baseline, 12,333 sentences, 25 services |
| Grade probe beats the model's written grade (F1) | strong as a number, limited as a claim | a bag of words beats the written grade too |
| Grade probe beats wording (F1, F2) | weak | small margin with a lower end near 0.02; not established on the quote-anchored sample or with one row per quote |
| Decodable direction is not used for the grade (F4) | moderate negative | consistent across layers; direction fitted at another position |
| Layer-40 feature ablation and steering (G) | moderate | held out by service, random controls, three SAEs agree; no semantic reading; sign is toward non-adverse |
| Layer-31 features (G) | not usable | seed-dependent |
| Grade depends on the cited sentence (H, deletion) | moderate | clear deletion effect on 57 items; trace not better than a title match at top one |
| Patching transfers a grade direction, not the clause (I1) | strong negative | concordant control at every layer, two arms, two formats |
| Adapters barely move clause representations (I2) | moderate | identical tokens; one position type only |
| SAE feature shift (I3) | weak | format confound, activity confound |
| Missed points look reportable (J1) | weak to moderate | above random; not separable from a text embedding |
| Grade present at missed points (J2) | weak | not separable from wording |
| Fine-tuned arms contradict themselves at Stage A (F5) | moderate | large counts; wide service intervals |

## Verification

- Rows. Capture: 73 of 73 documents, no refused prompt, 1,088 candidate spans and 12,333 sentence spans, none unmapped, no non-finite value. F edits: 200 of 200 items. G attribution and edits: 300 of 300 items in each of three SAE variants. H: 300 of 300 items, 60 deletion items of which 57 have both deletions. Patching: 400 of 400 items in each of four runs. Sources: the `*_report.json` files beside each output and the row counts of the `.jsonl` files.
- Controls that ran. Text-only baselines in the same folds for every probe (F1 to F3) and for J. Random directions for F4. Five random feature sets per edit and held-out services for G. A random sentence of similar length for the H deletion. Identity, discordant, and concordant donors at all 18 layers for patching. The first patching jobs ran without the two donor controls because of a code error, and they were discarded and rerun.
- Selection apart from evaluation. Probe scores are out of fold with whole services held out. The F direction used on an item was fitted without that item's service (all 25 services of the edited items are in the fold map). G features used on an item were selected without that item's service. The J selection and grade scores come from models that did not see the sentence's service. The univariate SAE table selects inside training folds.
- One selection is not held out. The I3 feature list is the union over folds, so the shift is measured on rows that helped select the features. I3 is rated weak for this and other reasons.
- Reading-position check. The capture reads no generated token. The grade-slot analyses read the model's own title, category, and topic, and are reported apart from the probe results.

## What could not be done, and deviations

- H, comparison with the sentence the model names in RQ2 module A. No answers file with a candidate id and a named sentence exists, so this comparison was not run.
- G seed check at layers 16 and 53. Only layers 31 and 40 have 262k SAEs here, as planned. The layer-53 ablation result has no seed check.
- The third adapter (`aux_only`, arm `g327b-ft-aux`) is not part of the RQ3 design and was not analyzed.
- S3 sentence contrasts were fitted at the four reported layers and not at all 22, after the first probe job ran out of time. The cause was a slow AUC routine and a slow PCA solver, both replaced by equivalent faster code. Candidate contrasts kept the full sweep.
- F4 quote-token edits cover the first 40 items in document order, so they come from few services, and the unrelated-sentence control exists for 26 of them.
- The probe classifier standardizes before PCA and does not standardize again after it, although design rule R6 says it does. The code was left as tested, and the layer-31 AUC is nearly the same with 32 components and with no PCA.
- Prompts above 12,000 tokens were fed through the cache in pieces of 4,096 in analyses F, G, and H, to fit in memory. On the same candidates the unedited log-odds differs from the one-pass capture by a median of 0.12 nats for prompts fed in pieces and 0.08 for prompts fed in one pass, and the grade agrees for 97% and 99% of items (`supplement_check.json`).
- Grade log-odds are read with a float32 unembedding of the model's bf16 final state. The 262k SAEs ran in bf16.
- The patching and slot analyses give the fine-tuned model a prefix in the base model's answer layout. No gate verifies the fine-tuned readout in that layout.
- The grade-slot readout reproduces the run's grade for 83% of candidates and not for all, because the prefix makes each candidate the first object of the answer.
- J covers the 318 points whose evidence sentence is located verbatim. The other 379 live points are outside it. Its located groups hold 317 points, because one located point has no scored sentence.
- `docs/v4/RQ3_V4_REPORT.md` (the v3 against v4 side-by-side table of `rq3_v4_report.py`) was not regenerated in this run.
- One model, one spine run. No analysis was repeated on the two zero-shot repeat runs.

## Files

- Results: `results/v4/rq3_matcher_only/` (`gate0_fidelity.json`, `sae_fidelity_{base,ft_tosdr,ft_aug}.json`, `s1_zero_shot.json`, `s2_zero_shot.json`, `s3cand_zero_shot.json`, `s3sent_zero_shot.json`, `F_probes.json`, `s5_{zero_shot,ft_tosdr,ft_aug}.json`, `G_selection_{main,seed0_262k,seed1_262k}.json`, `G_sae_features.json`, `sae_zero_shot.json`, `H_trace.json`, `I_finetune.json`, `J_seen_not_reported.json`, and `supplement_{check,F,G,H,I,J}.json`).
- Per-item outputs and activations: the activation store `experiments_v4/rq3_v4_matcher/` (`zero_shot/items` rebuilt on rule v2.3 pairs, `zero_shot/acts`, `zero_shot__ft_tosdr/acts`, `zero_shot__ft_aug/acts`, `zero_shot__base_bare/acts`, `sae/`, `causal/`, `patch_ft_*`, and the per-item folders, which are links to the first RQ3 v4 store because they do not depend on the pairing).
- Code: `scripts/rq3_v4_*.py`. Config: `configs/v4/rq3_v4_matcher.yaml`, which differs from `configs/v4/rq3_v4.yaml` only in `pairing` and `outputs`.
- 262k SAEs: `gemma_scope2/resid_post/layer_{31,40}_width_262k_l0_medium{,_seed_1}/` on the cluster scratch.
