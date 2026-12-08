#!/usr/bin/env python3
"""Entry point for one v4 fine-tuning job: run_experiment.py plus a provenance stamp.

It does what ``scripts/run_experiment.py`` does (resolve the config, create the run
directory under ``tracking.experiments_dir``, dispatch the finetune pipeline) and adds
three things the v3 adapters lacked:

  1. Before anything is created it refuses a config that is not ``campaign: v4``, whose
     experiments directory is not ``experiments_v4``, or whose prompt files no longer
     hash to the ``*_prompt_sha256`` values written into the config.
  2. It writes ``provenance_v4.json`` into the run directory before training starts:
     both prompt paths and sha256, the config path and sha256, the train file sha256,
     the git commit (read here, and the one recorded by the submit script), whether the
     training-relevant paths were dirty, library versions, host, GPU and Slurm job id.
     v3 adapters have ``git_hash.txt = no-git`` and no prompt record (AUDIT A9).
  3. It passes the v4 experiments directory to ``run_full_experiment`` so runs.csv is
     updated there, not in a relative ``experiments/`` directory.

Usage (inside the Slurm job):
    python scripts/run_v4_finetune.py configs/v4/finetune/<arm>.yaml
"""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import logging
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports

from omegaconf import OmegaConf

from src.utils.config import load_experiment_config

EXPERIMENTS_V4 = "DATA_ROOT/experiments_v4"
TRAINING_PATHS = ["src/training", "src/pipelines/finetune.py", "src/utils/config.py",
                  "scripts/run_v4_finetune.py", "configs/v4/finetune",
                  "prompts/stage_a/v4_extract.txt", "prompts/stage_a/v2_categorize.txt"]
LIBS = ["torch", "transformers", "trl", "peft", "bitsandbytes", "datasets",
        "accelerate", "safetensors", "tokenizers", "omegaconf", "pandas", "pyarrow"]


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args) -> str | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else f"ERROR: {r.stderr.strip()}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def preflight(cfg) -> dict:
    if str(OmegaConf.select(cfg, "campaign")) != "v4":
        raise SystemExit("refusing: config is not campaign: v4")
    exp = str(OmegaConf.select(cfg, "tracking.experiments_dir") or "")
    if exp.rstrip("/") != EXPERIMENTS_V4:
        raise SystemExit(f"refusing: tracking.experiments_dir={exp!r}, expected "
                         f"{EXPERIMENTS_V4}")
    prompts = {}
    for key in ("findings", "category"):
        path = OmegaConf.select(cfg, f"training.{key}_prompt_path")
        want = OmegaConf.select(cfg, f"training.{key}_prompt_sha256")
        if not path or not want:
            raise SystemExit(f"refusing: training.{key}_prompt_path/sha256 not set")
        got = sha256(path)
        if got != want:
            raise SystemExit(f"refusing: {path} sha256 {got} != config {want}")
        prompts[key] = {"path": str(path), "sha256": got}
    return prompts


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    config_path = Path(sys.argv[1])
    cfg = load_experiment_config(config_path)
    prompts = preflight(cfg)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_experiment import initialize_experiment, run_full_experiment

    resolved, run_dir, run_id = initialize_experiment(config_path)
    versions = {}
    for lib in LIBS:
        try:
            versions[lib] = md.version(lib)
        except md.PackageNotFoundError:
            versions[lib] = None
    gpu = None
    try:
        import torch
        versions["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    train_file = str(OmegaConf.select(resolved, "dataset.train_file"))
    dirty = git("status", "--porcelain", "--", *TRAINING_PATHS)
    prov = {
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config": {"path": str(config_path), "sha256": sha256(config_path),
                   "v3_source": OmegaConf.select(resolved, "v4_source_config")},
        "prompts": prompts,
        "train_file": {"path": train_file, "sha256": sha256(train_file)},
        "max_seq_length": int(OmegaConf.select(resolved, "training.max_seq_length")),
        "git": {"commit_at_job_start": git("rev-parse", "HEAD"),
                "commit_at_submit": os.environ.get("LL4_GIT_COMMIT"),
                "dirty_training_paths_at_job_start": dirty.splitlines() if dirty else [],
                "dirty_training_paths_at_submit":
                    os.environ.get("LL4_GIT_DIRTY", "").split(";") if
                    os.environ.get("LL4_GIT_DIRTY") else []},
        "versions": versions,
        "python": sys.version,
        "platform": platform.platform(),
        "host": socket.gethostname(),
        "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    (run_dir / "provenance_v4.json").write_text(json.dumps(prov, indent=2))
    # The v3 runs wrote git_hash.txt = no-git; write the real commit beside it.
    (run_dir / "git_commit_v4.txt").write_text(str(prov["git"]["commit_at_job_start"]))
    print(f"Experiment {run_id} initialized. Artifact directory: {run_dir}", flush=True)
    print(json.dumps(prov, indent=2), flush=True)

    run_full_experiment(resolved, run_dir, run_id,
                        experiments_dir=Path(EXPERIMENTS_V4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
