#!/usr/bin/env python3
"""CPU-only preflight for the v4 LoRA retrain: build the training data with the v4
findings prompt, measure it, and check it for test leakage. Nothing is trained.

For each of the three data arms (tosdr_only, augmented, aux_only) and each of the five
base models, this builds the SFT dataset exactly as ``src/training/data_prep.py`` would
inside the training job, once with the v3 training prompt (the code default,
``prompts/stage_a/v2_extract.txt``) and once with ``prompts/stage_a/v4_extract.txt``,
and reports:

  * example counts per task (findings / category), and whether every model of an arm
    gets the byte-identical dataset;
  * one rendered example per arm and task, written to a text file;
  * token lengths of prompt + completion with each base model's tokenizer, counted the
    way the trainer's over-length filter counts them (``trainer._drop_overlong``) and
    the way TRL 1.5.1 builds the sequence (the same plus the EOS it appends);
  * how many examples exceed a given ``max_seq_length`` and the smallest length that
    keeps at least 99.5 percent of every arm whole for every model;
  * the judgment distribution and findings-per-example distribution of the
    findings-task completions;
  * leakage: training ToS;DR services against the seed-42 test and val service lists,
    the v3_20 list and the v4_25 list (when it exists), plus a 12-word shingle check of
    every training row against the test and val ToS;DR quotes.

Usage (from the repo root, CPU node is fine):
    python scripts/v4_finetune_dataprep.py \
        --out DATA_ROOT/experiments_v4/finetune/_prep
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports

from src.training.data_prep import prepare_sft_data
from src.utils.config import load_experiment_config

V4_PROMPT = "prompts/stage_a/v4_extract.txt"
V2_PROMPT = "prompts/stage_a/v2_extract.txt"
CAT_PROMPT = "prompts/stage_a/v2_categorize.txt"
SPLIT_DIR = Path("data/processed/splits/seed_42")
V4_25 = Path("data/evaluation_set/services.json")
V3_20 = Path("data/processed/splits/v3_20/services.json")

MODELS = {
    "e2b": ("gemma4_2b", "SCRATCH/models/gemma-4-e2b-it"),
    "e4b": ("gemma4_4b", "SCRATCH/models/gemma-4-e4b-it"),
    "moe": ("gemma4_26bmoe", "SCRATCH/models/gemma-4-26b-a4b-it"),
    "31b": ("gemma4_31b", "SCRATCH/models/gemma-4-31b-it"),
    "g327b": ("gemma3_27b", "SCRATCH/models/gemma-3-27b-it"),
}
ARMS = {"tosdr_only": "tosdr_only", "augmented": "augmented", "aux_only": "auxonly_v3"}


def v3_config(model_key: str, arm: str) -> Path:
    return Path("configs/finetune") / f"lora_{MODELS[model_key][0]}_{ARMS[arm]}.yaml"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dataset_digest(ds) -> str:
    h = hashlib.sha256()
    for ex in ds:
        h.update(ex["prompt"].encode())
        h.update(b"\x00")
        h.update(ex["completion"].encode())
        h.update(b"\x01")
    return h.hexdigest()


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))
    return xs[k]


def min_len_keeping(lengths, share):
    """Smallest L with at least `share` of `lengths` <= L."""
    xs = sorted(lengths)
    import math
    k = math.ceil(share * len(xs)) - 1
    return xs[max(k, 0)]


_NORM = re.compile(r"[^a-z0-9]+")


def norm_name(s: str) -> str:
    s = str(s or "").lower()
    s = re.sub(r"^\d+_", "", s)            # opp115 "105_amazon.com"
    s = re.sub(r"^www\.", "", s)
    s = re.sub(r"\.(com|net|org|io|co|me|de|fr|uk|info|app)(\.[a-z]{2})?$", "", s)
    return _NORM.sub("", s)


def shingles(text: str, n: int = 12):
    w = _NORM.sub(" ", str(text or "").lower()).split()
    return {" ".join(w[i:i + n]) for i in range(0, max(0, len(w) - n + 1))}


def leakage(out: dict) -> None:
    import pandas as pd
    man = json.loads((SPLIT_DIR / "split_manifest.json").read_text())
    test_s, val_s = set(man["test_services"]), set(man["val_services"])
    v320 = set(json.loads(V3_20.read_text())["services"])
    v425 = set(json.loads(V4_25.read_text())["services"]) if V4_25.exists() else None
    res = {"seed42_test_services": len(test_s), "seed42_val_services": len(val_s),
           "v3_20_subset_of_test": sorted(v320 - test_s) == [],
           "v4_25_file_present": v425 is not None}
    if v425 is not None:
        res["v4_25_n"] = len(v425)
        res["v4_25_not_in_seed42_test"] = sorted(v425 - test_s)

    test = pd.read_parquet(SPLIT_DIR / "test.parquet")
    val = pd.read_parquet(SPLIT_DIR / "val.parquet")
    held_sh = set()
    for t in list(test.text) + list(val.text):
        held_sh |= shingles(t)
    held_names = {norm_name(s): s for s in test_s | val_s}

    for fname in ("train.parquet", "train_augmented.parquet", "train_aux_only.parquet"):
        d = pd.read_parquet(SPLIT_DIR / fname)
        r = {"rows": len(d)}
        tos = d[d.dataset.isin(["tosdr", "tosdr_services"])]
        svc = set(tos.service_name.dropna())
        r["tosdr_services"] = len(svc)
        r["tosdr_services_in_seed42_test"] = sorted(svc & test_s)
        r["tosdr_services_in_seed42_val"] = sorted(svc & val_s)
        r["tosdr_services_in_v3_20"] = sorted(svc & v320)
        if v425 is not None:
            r["tosdr_services_in_v4_25"] = sorted(svc & v425)
        # aux corpora: name-level match of their source documents to held-out services
        name_hits = {}
        for ds, g in d[~d.dataset.isin(["tosdr", "tosdr_services"])].groupby("dataset"):
            hits = sorted({f"{s} ~ {held_names[norm_name(s)]}"
                           for s in set(g.service_name.dropna()) | set(g.source.dropna())
                           if norm_name(s) in held_names and norm_name(s)})
            name_hits[ds] = hits
        r["aux_source_names_matching_heldout_services"] = name_hits
        # text-level: any 12-word shingle shared with a test/val ToS;DR quote
        shared = Counter()
        examples = {}
        for ds, t in zip(d.dataset, d.text):
            if shingles(t) & held_sh:
                shared[ds] += 1
                examples.setdefault(ds, str(t)[:160])
        r["rows_sharing_12gram_with_test_or_val_quotes"] = dict(shared)
        r["shared_12gram_example"] = examples
        res[fname] = r
    out["leakage"] = res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--keep-share", type=float, default=0.995)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)

    from transformers import AutoTokenizer

    v4_head = Path(V4_PROMPT).read_text()[:120]
    v2_head = Path(V2_PROMPT).read_text()[:120]
    cat_head = Path(CAT_PROMPT).read_text()[:120]

    report: dict = {
        "prompts": {p: sha256_file(Path(p)) for p in (V4_PROMPT, V2_PROMPT, CAT_PROMPT)},
        "max_len_checked": args.max_len, "keep_share": args.keep_share,
        "arms": {},
    }
    toks = {m: AutoTokenizer.from_pretrained(path, local_files_only=True)
            for m, (_, path) in MODELS.items()}
    report["tokenizer_sha256"] = {m: sha256_file(Path(p) / "tokenizer.json")
                                  for m, (_, p) in MODELS.items()}
    report["eos_token"] = {m: t.eos_token for m, t in toks.items()}

    for arm in ARMS:
        A = report["arms"][arm] = {"digests": {}, "per_model": {}}
        built = {}
        for prompt_tag, fprompt in (("v3_as_trained", V2_PROMPT), ("v4", V4_PROMPT)):
            digests = {}
            for m in MODELS:
                cfg = load_experiment_config(
                    v3_config(m, arm),
                    cli_overrides=[f"training.findings_prompt_path={fprompt}"])
                ds = prepare_sft_data(cfg)
                digests[m] = dataset_digest(ds)
                built.setdefault(prompt_tag, ds)
            A["digests"][prompt_tag] = digests
            A[f"identical_across_models_{prompt_tag}"] = len(set(digests.values())) == 1

        for prompt_tag, ds in built.items():
            head = v4_head if prompt_tag == "v4" else v2_head
            kinds = ["findings" if ex["prompt"].startswith(head) else
                     ("category" if ex["prompt"].startswith(cat_head) else "UNKNOWN")
                     for ex in ds]
            A[f"counts_{prompt_tag}"] = dict(Counter(kinds), total=len(ds))

            if prompt_tag == "v4":
                # one rendered example per task, verbatim, to a file
                with open(args.out / f"example_{arm}.txt", "w") as f:
                    for kind in ("findings", "category"):
                        idx = [i for i, k in enumerate(kinds) if k == kind]
                        if not idx:
                            f.write(f"##### {arm}: no {kind}-task examples\n\n")
                            continue
                        ex = ds[idx[0]]
                        f.write(f"##### {arm}: {kind}-task example (dataset index {idx[0]}"
                                f" of {len(ds)})\n##### PROMPT\n{ex['prompt']}\n"
                                f"##### COMPLETION\n{ex['completion']}\n\n")
                # judgment and findings-per-example on the findings task
                judg = Counter()
                nper = []
                keysets = Counter()
                for ex, k in zip(ds, kinds):
                    if k != "findings":
                        continue
                    objs = json.loads(ex["completion"])
                    nper.append(len(objs))
                    for o in objs:
                        judg[o.get("judgment")] += 1
                        keysets[",".join(o.keys())] += 1
                A["findings_task"] = {
                    "judgment": dict(judg),
                    "judgment_share": {k: round(v / sum(judg.values()), 4)
                                       for k, v in judg.items()},
                    "objects": sum(nper),
                    "findings_per_example": {
                        "mean": round(statistics.mean(nper), 2),
                        "median": statistics.median(nper), "min": min(nper),
                        "max": max(nper), "hist": dict(sorted(Counter(nper).items()))},
                    "object_key_layouts": dict(keysets),
                    "examples_with_all_four_grades": sum(
                        1 for ex, k in zip(ds, kinds) if k == "findings" and
                        {o["judgment"] for o in json.loads(ex["completion"])} >=
                        {"good", "neutral", "bad", "blocker"}),
                    "examples_with_one_grade_only": sum(
                        1 for ex, k in zip(ds, kinds) if k == "findings" and
                        len({o["judgment"] for o in json.loads(ex["completion"])}) == 1),
                }

            for m, tok in toks.items():
                P = A["per_model"].setdefault(m, {})
                eos = tok.eos_token or ""
                n_filter, n_trl, n_comp, n_prompt = [], [], [], []
                for ex in ds:
                    pc = ex["prompt"] + ex["completion"]
                    n = len(tok(pc, add_special_tokens=True)["input_ids"])
                    n_filter.append(n)
                    n_trl.append(len(tok(pc + eos, add_special_tokens=True)["input_ids"]))
                    n_prompt.append(len(tok(ex["prompt"], add_special_tokens=True)["input_ids"]))
                    n_comp.append(n - n_prompt[-1])
                fk = [n for n, k in zip(n_filter, kinds) if k == "findings"]
                ck = [n for n, k in zip(n_filter, kinds) if k == "category"]
                kept = [n for n in n_trl if n <= args.max_len]
                P[prompt_tag] = {
                    "all": {"n": len(n_filter), "median": pct(n_filter, 50),
                            "p95": pct(n_filter, 95), "p99": pct(n_filter, 99),
                            "max": max(n_filter)},
                    "findings": {"n": len(fk), "median": pct(fk, 50), "p95": pct(fk, 95),
                                 "p99": pct(fk, 99), "max": max(fk) if fk else None},
                    "category": {"n": len(ck), "median": pct(ck, 50),
                                 "max": max(ck) if ck else None},
                    "prompt_median": pct(n_prompt, 50),
                    "completion_median": pct(n_comp, 50), "completion_max": max(n_comp),
                    f"over_{args.max_len}_dropped_by_filter":
                        sum(n > args.max_len for n in n_filter),
                    f"over_{args.max_len}_findings": sum(n > args.max_len for n in fk),
                    f"over_{args.max_len}_category": sum(n > args.max_len for n in ck),
                    f"eos_cut_at_{args.max_len}": sum(
                        1 for a, b in zip(n_filter, n_trl) if a <= args.max_len < b),
                    "min_len_keep_share_all": min_len_keeping(n_trl, args.keep_share),
                    "min_len_keep_share_findings":
                        min_len_keeping([n for n, k in zip(n_trl, kinds)
                                         if k == "findings"], args.keep_share),
                    "min_len_keep_all": max(n_trl),
                    "tokens_total_kept_at_max_len": sum(kept),
                    "tokens_total_all": sum(n_trl),
                    "n_kept_at_max_len": len(kept),
                    "over_thresholds": {L: sum(n > L for n in n_trl)
                                        for L in (4096, 4608, 5120, 5632, 6144, 8192)},
                }
        print(f"[{arm}] done", file=sys.stderr, flush=True)

    leakage(report)
    (args.out / "dataprep_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({a: {k: v for k, v in r.items() if k.startswith("counts") or
                          k.startswith("identical")} for a, r in report["arms"].items()},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
