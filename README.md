# Can LLMs do what ToS;DR volunteers do? Artifact

This is the anonymized artifact of the paper. It contains the code, the evaluation data, the
outputs of every run, and the result files behind every table and figure.

## What the study does

A model reads the terms of service and privacy documents of a service. It reports the clauses a
user should know about and grades each one as good, neutral, bad, or blocker. We compare these
findings with the points that ToS;DR volunteers recorded for the same service.

- 25 services, 73 documents, 697 scorable ToS;DR points.
- 29 arms: five local Gemma models under five approaches, and four hosted models (zero-shot).
- One fixed, rule-based matcher pairs findings with points. No model judges the output.

## Where to start

| You want to | Go to |
|---|---|
| See all results in one file | `results/v4/workbook/v4_results_for_review.xlsx` |
| Understand the data | `docs/DATA.md` |
| Find the file behind a table or figure | `docs/RESULTS.md` |
| Re-run something | `docs/REPRODUCE.md` |
| Read the two prompts | `prompts/stage_a/v4_extract.txt`, `prompts/consolidate/v4_consolidate.txt` |

## Folders

| Folder | Content |
|---|---|
| `prompts/` | The Stage A and Stage B prompts used by every arm, and the RQ2 question prompts |
| `configs/v4/` | Run configuration, model settings, fine-tuning settings, matcher settings, list of runs |
| `src/`, `scripts/` | Pipeline, matcher, analysis, table and figure code |
| `data/evaluation_set/` | The 25 services, their 73 documents, and the ToS;DR points |
| `results/runs/` | One folder per run: Stage A output, Stage B findings, and the matches |
| `results/v4/` | Aggregated results for RQ1, RQ2, RQ3, the memory probe, the hand check, and the Stage B check |
| `docs/` | Guides, and the detailed result notes in `docs/v4/` |

## Quick check without a GPU

These commands recompute tables from the stored run outputs. They need Python 3.11 and the
packages in `requirements.txt`. Run them from this folder.

```bash
pip install -r requirements.txt openpyxl
python scripts/rq1_matcher_tables.py          # RQ1 tables from the stored matches
python scripts/stage_b_grounding_check.py     # the Stage B check of Section 3.2
python scripts/human_review_summary.py        # the hand check of the matcher
python scripts/build_results_workbook.py      # the Excel workbook
```

## What is not included

- Model weights and the 15 fine-tuned adapters, because of their size.
- The fine-tuning data and the retrieval store. They are built from public corpora, and
  `docs/REPRODUCE.md` names the scripts that build them.
- Raw model responses before parsing, and the cached activations of RQ3.
- API keys. Hosted runs read keys from environment variables.

## Notes

- Paths written as `DATA_ROOT`, `SCRATCH`, or `HOME` replace machine paths that were removed
  for anonymity. Set them to your own locations before a full re-run.
- Names of people and institutions were removed. The hand check was done by one author.
