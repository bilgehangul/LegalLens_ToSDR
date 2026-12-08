# Where each result comes from

## Paper to file

| In the paper | File |
|---|---|
| Table 1, hand check of the matcher | `results/v4/human_review/summary_author_coding.json` |
| Table 2, findings, coverage, same grade | `results/v4/matcher_only/rq1_arms.json` (also `.csv`) |
| Figure 4, grades given by the models | `results/v4/matcher_only/rq1_arms.json` and `data/evaluation_set/gt_staleness.csv` |
| Repeat-run ranges | `results/v4/matcher_only/rq1_repeats.json` |
| Second run of Gemma-4 26B-MoE FT-aux (Section 4.1) | `results/v4/matcher_only/second_run_moe_ft_aux.json`, run folder `v4_moe-ft-aux-rerun_1116_2050` |
| Differences between arms, with intervals | `results/v4/matcher_only/rq1_paired.json` |
| Table 3, agreement between two runs | `results/v4/matcher_only/cross_model.json` |
| Table 4 and Figure 5, RQ2 | `results/v4/rq2/` and `results/v4/rq2_matcher_only/` |
| Table 5, RQ3 | `results/v4/rq3_matcher_only/` |
| Table 8, memory probe (Appendix C) | `results/v4/memory_v4/memory_summary.csv` (also `.json`); the answers of each model are in `results/v4/memory_v4/runs/<model>/`; the correlation with RQ1 coverage is in `results/v4/memory_v4/memory_link_rq1.csv` |
| Stage B check in Section 3.2 | `results/v4/stage_b_grounding/` |

The Excel workbook `results/v4/workbook/v4_results_for_review.xlsx` holds all of this in one
place, including all 29 arms with their 95% intervals.

## One run folder

Each folder in `results/runs/` is one run of one arm.

| File | Content |
|---|---|
| `candidates.jsonl` | Stage A output: one clause per line, with title, grade, explanation, and quote |
| `findings.jsonl` | Stage B output: the final findings, each with the Stage A ids it came from |
| `stage_a_report.json`, `stage_b_report.json` | Counts, parse failures, and responses cut at the output limit |
| `config.resolved.yaml` | The full configuration of the run |
| `gt_match_v2_3/matches.csv` | Every finding-point pair the matcher accepted, with the reason |
| `gt_match_v2_3/unmatched_findings.csv` | Findings without a match |
| `gt_match_v2_3/unmatched_points.csv` | Points without a match |
| `gt_match_v2_3/summary.json` | Coverage, matched share, and grade agreement of the run |

`configs/v4/runs_v4.json` lists which folder belongs to which arm. Run names follow
`v4_<model>-<approach>_<date>`, for example `v4_31b-ft-tosdr_1113_1719`.

| Short name | Model |
|---|---|
| `e2b`, `e4b` | Gemma-4 2B, Gemma-4 4B |
| `moe` | Gemma-4 26B-MoE |
| `g327b` | Gemma-3 27B |
| `31b` | Gemma-4 31B |
| `gpt54`, `sonnet5`, `gemini38flash`, `grok43` | The four hosted models |

| Short name | Approach |
|---|---|
| `zs` | Zero-shot |
| `rag` | Retrieval-augmented generation |
| `ft-tosdr` | Fine-tuned on ToS;DR points |
| `ft-aug` | Fine-tuned on ToS;DR points and auxiliary corpora |
| `ft-aux` | Fine-tuned on auxiliary corpora only |

## Terms

| Term | Meaning |
|---|---|
| Finding | One clause an arm reports for a service, after Stage B |
| Point | One clause a ToS;DR volunteer recorded |
| Coverage | Points matched by at least one finding, out of 697 |
| Matched share | Findings matched to at least one point, out of all findings of the arm |
| Same grade | Matched pairs where model and volunteers chose the same of the four grades |
| Adverse | The grades bad and blocker together |

## Detailed notes

`docs/v4/` holds the full result notes for RQ1, RQ2, and RQ3, with every table, its
source file, and what each result does and does not show.
