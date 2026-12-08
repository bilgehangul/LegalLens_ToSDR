#!/usr/bin/env python3
"""Generate the 15 v4 fine-tuning configs from the 15 v3 configs that trained.

Each v4 config is the v3 config of the same model and data arm (the files named in
``configs/finetune/V2_ARMS``, which are the configs whose saved copies sit in the v3
adapter directories) with exactly these keys changed or added:

  campaign                          v4
  tracking.experiments_dir          DATA_ROOT/experiments_v4
                                    (run_experiment.py puts the run at
                                    <experiments_dir>/finetune/<run_id>)
  training.findings_prompt_path     prompts/stage_a/v4_extract.txt
  training.findings_prompt_sha256   sha256 of that file, checked again at job start
  training.category_prompt_path     prompts/stage_a/v2_categorize.txt (the v3 default,
                                    now explicit; text unchanged)
  training.category_prompt_sha256   sha256 of that file
  training.max_seq_length           --max-seq-length (default 4096, the v3 value)
  slurm.job_name / slurm.time       v4 job name; wall time from --time-table
  v4_source_config                  the v3 config this was derived from

Every other key, hyper-parameter and data path is the v3 value. ``--check`` proves that
by resolving both configs and diffing them key by key, and fails on any other
difference.

Usage:
    python scripts/make_v4_finetune_configs.py --max-seq-length 4096         # write
    python scripts/make_v4_finetune_configs.py --max-seq-length 4096 --check # verify
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

V3_DIR = ROOT / "configs" / "finetune"
V4_DIR = ROOT / "configs" / "v4" / "finetune"
V4_PROMPT = "prompts/stage_a/v4_extract.txt"
CAT_PROMPT = "prompts/stage_a/v2_categorize.txt"
EXPERIMENTS_V4 = "DATA_ROOT/experiments_v4"

# (model tag, v3 config stem, arm) in small-to-large submission order.
ARMS = [
    ("e2b", "gemma4_2b", "tosdr_only"), ("e2b", "gemma4_2b", "augmented"),
    ("e2b", "gemma4_2b", "aux_only"),
    ("e4b", "gemma4_4b", "tosdr_only"), ("e4b", "gemma4_4b", "augmented"),
    ("e4b", "gemma4_4b", "aux_only"),
    ("moe", "gemma4_26bmoe", "tosdr_only"), ("moe", "gemma4_26bmoe", "augmented"),
    ("moe", "gemma4_26bmoe", "aux_only"),
    ("g327b", "gemma3_27b", "tosdr_only"), ("g327b", "gemma3_27b", "augmented"),
    ("g327b", "gemma3_27b", "aux_only"),
    ("31b", "gemma4_31b", "tosdr_only"), ("31b", "gemma4_31b", "augmented"),
    ("31b", "gemma4_31b", "aux_only"),
]

# v3 job ids and elapsed hours (results/archive/ledger/gpu_jobs.csv), for the header.
V3_LEDGER = {
    ("e2b", "tosdr_only"): (9313240, 0.929), ("e2b", "augmented"): (9313241, 1.972),
    ("e2b", "aux_only"): (9512059, 2.926),
    ("e4b", "tosdr_only"): (9313229, 1.326), ("e4b", "augmented"): (9313230, 2.870),
    ("e4b", "aux_only"): (9512065, 4.263),
    ("moe", "tosdr_only"): (9416113, 1.792), ("moe", "augmented"): (9416117, 3.788),
    ("moe", "aux_only"): (9512067, 5.701),
    ("31b", "tosdr_only"): (9313235, 5.210), ("31b", "augmented"): (9313236, 9.740),
    ("31b", "aux_only"): (9512070, 14.604),
    ("g327b", "tosdr_only"): (9313242, 3.071), ("g327b", "augmented"): (9313244, 6.290),
    ("g327b", "aux_only"): (9513369, 9.392),
}

ALLOWED_DIFF = {
    "campaign", "tracking", "training.findings_prompt_path",
    "training.findings_prompt_sha256", "training.category_prompt_path",
    "training.category_prompt_sha256", "training.max_seq_length", "slurm.job_name",
    "slurm.time", "v4_source_config", "dataset.train_file",
}


def v3_name(stem: str, arm: str) -> str:
    return f"lora_{stem}_{'auxonly_v3' if arm == 'aux_only' else arm}.yaml"


def v4_name(stem: str, arm: str) -> str:
    return f"lora_{stem}_{arm}_v4.yaml"


def sha(p: str) -> str:
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def wall(hours: float) -> str:
    h = int(hours)
    m = int(round((hours - h) * 60))
    return f"{h:02d}:{m:02d}:00"


def build(tag, stem, arm, max_len, walltimes) -> tuple[str, str]:
    src = V3_DIR / v3_name(stem, arm)
    cfg = yaml.safe_load(src.read_text())
    out = copy.deepcopy(cfg)
    out["campaign"] = "v4"
    out["v4_source_config"] = f"configs/finetune/{src.name}"
    # runs_csv too: FineTunePipeline's failure handler defaults to the relative path
    # experiments/runs.csv (src/pipelines/finetune.py:98-100).
    out["tracking"] = {"experiments_dir": EXPERIMENTS_V4,
                       "runs_csv": f"{EXPERIMENTS_V4}/runs.csv"}
    t = out["training"]
    t["findings_prompt_path"] = V4_PROMPT
    t["findings_prompt_sha256"] = sha(V4_PROMPT)
    t["category_prompt_path"] = CAT_PROMPT
    t["category_prompt_sha256"] = sha(CAT_PROMPT)
    t["max_seq_length"] = int(max_len)
    # Tumblr is a v4_25 evaluation service and its privacy policy is in ppgdpr: the v4
    # auxiliary training files are the v3 ones without source www.tumblr.com (172 rows).
    if arm in ("augmented", "aux_only"):
        out["dataset"]["train_file"] = out["dataset"]["train_file"].replace(".parquet", "_v4.parquet")
    out.setdefault("slurm", {})
    out["slurm"]["job_name"] = f"ll4ft_{tag}_{arm}"
    out["slurm"]["time"] = walltimes[(tag, arm)]
    job, h = V3_LEDGER[(tag, arm)]
    header = (
        f"# GENERATED by scripts/make_v4_finetune_configs.py -- do not hand-edit.\n"
        f"# v4 retrain of the v3 adapter trained from configs/finetune/{src.name}\n"
        f"# (v3 job {job}, {h} A100-80GB hours). Differs from it only in: campaign,\n"
        f"# tracking.experiments_dir, the findings prompt (v4_extract.txt, sha256 below,\n"
        f"# rechecked at job start), the explicit category prompt (the unchanged v3\n"
        f"# default), training.max_seq_length, dataset.train_file (Tumblr rows removed from\n"
        f"# the auxiliary arms), and the slurm job name and wall time.\n"
        f"# `make_v4_finetune_configs.py --check` verifies this key by key.\n"
    )
    return v4_name(stem, arm), header + yaml.safe_dump(out, sort_keys=False)


def flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = d
    return out


def check_resolved(v3_path: Path, v4_path: Path) -> list[str]:
    from omegaconf import OmegaConf
    from src.utils.config import load_experiment_config
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        a = flat(OmegaConf.to_container(load_experiment_config(v3_path), resolve=True))
        b = flat(OmegaConf.to_container(load_experiment_config(v4_path), resolve=True))
    finally:
        os.chdir(cwd)
    bad = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k) and not any(k == p or k.startswith(p + ".")
                                             for p in ALLOWED_DIFF):
            bad.append(f"{k}: v3={a.get(k)!r} v4={b.get(k)!r}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seq-length", type=int, required=True)
    ap.add_argument("--time-table", type=Path,
                    default=ROOT / "configs/v4/finetune/walltimes.json",
                    help="JSON {'<tag>:<arm>': 'HH:MM:SS'}")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    walltimes = {tuple(k.split(":")): v for k, v in
                 json.loads(args.time_table.read_text()).items()}
    V4_DIR.mkdir(parents=True, exist_ok=True)
    names, stale, bad = [], [], {}
    for tag, stem, arm in ARMS:
        name, text = build(tag, stem, arm, args.max_seq_length, walltimes)
        names.append(name)
        dest = V4_DIR / name
        if args.check:
            if not dest.exists() or dest.read_text() != text:
                stale.append(name)
                continue
            diffs = check_resolved(V3_DIR / v3_name(stem, arm), dest)
            if diffs:
                bad[name] = diffs
            continue
        dest.write_text(text)
        print(f"wrote {dest.relative_to(ROOT)}")

    manifest = ("# The 15 v4 fine-tuning arms, in submission order. Generated by\n"
                "# scripts/make_v4_finetune_configs.py; read by\n"
                "# scripts/slurm/submit_v4_finetune.sh.\n" + "\n".join(names) + "\n")
    mpath = V4_DIR / "V4_ARMS"
    if args.check:
        if not mpath.exists() or mpath.read_text() != manifest:
            stale.append("V4_ARMS")
        for n, d in bad.items():
            print(f"UNEXPECTED DIFFERENCE in {n}:", *d, sep="\n  ", file=sys.stderr)
        if stale:
            print("stale or missing: " + ", ".join(stale), file=sys.stderr)
        if stale or bad:
            return 1
        print(f"all {len(names)} v4 configs match the generator and differ from their "
              f"v3 source only in {sorted(ALLOWED_DIFF)}")
        return 0
    mpath.write_text(manifest)
    print(f"wrote {mpath.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
