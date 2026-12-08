# Reproducing the results

There are three levels. Level 1 needs no GPU and takes minutes.

## Level 1: recompute the tables from stored outputs

```bash
pip install -r requirements.txt openpyxl
python scripts/rq1_matcher_tables.py        # writes results/v4/matcher_only/
python scripts/stage_b_grounding_check.py   # writes results/v4/stage_b_grounding/
python scripts/second_run_summary.py       # writes results/v4/matcher_only/second_run_moe_ft_aux.*
python scripts/human_review_summary.py      # writes results/v4/human_review/summary_author_coding.json
python scripts/build_results_workbook.py    # writes the Excel workbook
python -m pytest tests/test_rq1_matcher_tables.py
```

## Level 2: run the matcher again

The matcher needs two public models, `BAAI/bge-large-en-v1.5` and
`cross-encoder/nli-deberta-v3-base`. A GPU helps but is not required.

```bash
python scripts/match_findings_to_gt_v2.py match --run-dir results/runs/<run>
python scripts/matcher_v2_cross.py run      # finding against finding, for Table 3
```

The matcher settings are in `configs/v4/matcher_v2_3_rule.json` and
`configs/v4/matcher_v2_calibration.json`. The grade is never used to match.

## Level 3: run a model again

Local models are served with vLLM on one 80 GB GPU (two for Gemma-4 31B). Decoding uses
temperature 0. Repeated runs still differ slightly, as the paper reports.

```bash
# Stage A, then Stage B, for one local arm
python scripts/run_stage_a.py configs/v4/v4_zeroshot.yaml "model._ref=models/vllm_gemma4_4b.yaml" \
    generation.stage_a_max_tokens=16384 generation.stage_b_max_tokens=16384 --arm zero_shot --run-id <id>
python scripts/consolidate.py --run-dir <run folder>

# one hosted arm (reads the API key from the environment)
bash scripts/run_v4_hosted_arm.sh v4/models/api_gpt54.yaml gpt54 <USD per Mtok in> <USD per Mtok out> 0
```

Before a full run, replace `DATA_ROOT`, `SCRATCH`, and `HOME` in `configs/` and in the shell
script with your paths, and download the Gemma models.

### Fine-tuning

```bash
python scripts/v4_finetune_dataprep.py                              # builds and checks the training data
python scripts/run_v4_finetune.py configs/v4/finetune/<arm>.yaml    # trains one adapter
```

Settings: rank 16, alpha 32, dropout 0.05, three epochs, learning rate 2e-4. The three
training sets are described in Section 3.3 of the paper.

### Retrieval

`scripts/build_kb.py` builds the retrieval store from the public corpora and excludes every
evaluation service.

### RQ2 and RQ3

- RQ2: `scripts/rq2_v4_*.py` run the four tests on the stored findings, and `scripts/rq2_matcher_only.py` scores the answers. The raw answers are not in this package, so RQ2 cannot be rescored without running the models. The question prompts
  are in `prompts/interview/` and `prompts/rq2_v4/`.
- RQ3: `scripts/rq3_v4_*.py`, in the order items, capture, probes, sae, causal, patch,
  analyses, supplement. It needs Gemma-3 27B and the public Gemma Scope 2 autoencoders.
  The configuration is `configs/v4/rq3_v4.yaml`.

### Memory probe

`scripts/memory_probe_v4.py` asks the nine base models five questions about ToS;DR with no
document shown (`run`), scores the answers (`score`), and builds the summary (`report`). The
prompts are in the script. The stored answers are in `results/v4/memory_v4/runs/`. The paths at the
top of the script must be set to your own locations before a re-run.

## Compute used in the paper

| Part | GPU-hours (A100 80 GB) |
|---|---|
| Fine-tuning the 15 adapters | 81.9 |
| Inference, 25 local arms and repeats | 23.6 |
| RQ3 | 15.6 |
