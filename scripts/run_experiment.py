"""Experiment entry point: loads config, validates, initializes tracking.

Core functions:
    (resolve_refs / load_experiment_config / validate_context_fit now live in
     src/utils/config.py and are re-exported here for existing call sites.)

Usage:
    python scripts/run_experiment.py configs/example.yaml [cli overrides...]

Example:
    python scripts/run_experiment.py configs/example.yaml model.name=gpt-4o-mini pipeline=few_shot

The entry point wires together:
    - Config loading with _ref resolution (OmegaConf)
    - Prompt file read-only verification
    - Context window validation
    - Experiment run directory sealing
    - runs.csv row tracking
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

import _bootstrap  # noqa: F401  -- must precede src imports; see scripts/_bootstrap.py

from src.tracking.snapshot import (
    seal_run_directory,
    append_run_row,
    get_git_hash,
    verify_prompt_readonly,
)
from src.tracking.registry import generate_run_id
from src.pipelines import get_pipeline


# ---------------------------------------------------------------------------
# _ref resolution and config loading
# ---------------------------------------------------------------------------

# Both live in src/utils/config.py so the Stage A and Stage B entry points can resolve
# configs identically without importing this module's pipeline registry. Re-exported
# here because tests and older call sites import them from this name.
from src.utils.config import (  # noqa: E402
    load_experiment_config,
    resolve_refs,
    validate_context_fit,
    _resolve_container,  # noqa: F401  -- re-exported for tests
)



# ---------------------------------------------------------------------------
# Experiment initialization
# ---------------------------------------------------------------------------


def initialize_experiment(
    config_path: Path,
    cli_overrides: list[str] | None = None,
    experiments_dir: Path | None = None,
) -> tuple[DictConfig, Path, str]:
    """Full experiment initialization flow.

    Steps:
        1. Load and resolve config via load_experiment_config()
        2. Verify prompt file is read-only (if prompt.path exists in config)
        3. Validate context window (empty chunks for now, Phase 2 passes real)
        4. Create run directory: experiments/{pipeline}/{run_id}_{timestamp}/
        5. Seal run directory with resolved config
        6. Append row to experiments/runs.csv

    Returns:
        Tuple of (resolved_config, run_dir, run_id).
    """
    # 1. Load and resolve config
    resolved = load_experiment_config(config_path, cli_overrides=cli_overrides)

    # Output location comes from the config, not from the process working directory.
    # v2 writes to /scratch (see configs/infra/cluster_v2.yaml); home is near its quota
    # and cannot hold experiment outputs.
    #
    # Two keys because `infra._ref: infra/cluster_v2.yaml` nests that file's contents
    # under `infra`. The top-level key wins so a single experiment can be redirected
    # without editing the shared infra config.
    if experiments_dir is None:
        configured = (OmegaConf.select(resolved, "tracking.experiments_dir")
                      or OmegaConf.select(resolved, "infra.tracking.experiments_dir"))
        if not configured:
            raise ValueError(
                "experiments_dir is not configured. Add `infra._ref: infra/cluster_v2.yaml` "
                "to the experiment config, set `tracking.experiments_dir`, or pass "
                "experiments_dir explicitly. v1 defaulted to the relative path "
                "'experiments', which silently wrote outputs into whichever directory "
                "the job happened to start in."
            )
        experiments_dir = Path(str(configured))

    # 2. Verify prompt file read-only (if prompt key exists)
    try:
        prompt_path = resolved.prompt.path
        verify_prompt_readonly(Path(prompt_path))
    except (AttributeError, KeyError):
        # No prompt.path in config — skip verification
        pass

    # Context window validation runs inside pipeline.run() after chunking

    # 4. Create run directory with a human-readable name
    cfg_dict = OmegaConf.to_container(resolved, resolve=True)
    pipeline = cfg_dict.get("pipeline", "default")
    model_name = (cfg_dict.get("model") or {}).get("name", "")
    strategy = (cfg_dict.get("training_data_strategy", "")
                or (cfg_dict.get("prompting") or {}).get("strategy", "")
                or pipeline)
    split_dir = str((cfg_dict.get("dataset") or {}).get("split_dir", ""))
    seed_str = ("seed" + split_dir.split("seed_")[-1]) if "seed_" in split_dir else ""
    chunking = str((cfg_dict.get("chunking") or {}).get("strategy", ""))
    run_id = generate_run_id(
        model=model_name, strategy=strategy, seed=seed_str, chunking=chunking
    )
    run_dir = experiments_dir / pipeline / run_id
    # exist_ok=False on purpose: a collision means two runs would interleave their
    # outputs in one directory, which is how v1 ended up with arms that could not be
    # told apart afterwards. Fail loudly instead.
    run_dir.mkdir(parents=True, exist_ok=False)

    # 5. Seal run directory
    seal_run_directory(run_dir, resolved, status="initialized")

    # 6. Append row to runs.csv
    timestamp = datetime.now(timezone.utc).isoformat()
    model_cfg = cfg_dict.get("model") or {}
    dataset_cfg = cfg_dict.get("dataset") or {}
    split_dir = str(dataset_cfg.get("split_dir") or "")
    append_run_row(
        experiments_dir / "runs.csv",
        {
            "run_id": run_id,
            "pipeline": pipeline,
            "model": model_cfg.get("name") or "unknown",
            "dataset": dataset_cfg.get("name") or "unknown",
            "training_data_strategy": cfg_dict.get("training_data_strategy") or "",
            "train_file": dataset_cfg.get("train_file") or "",
            "seed": split_dir.split("seed_")[-1] if "seed_" in split_dir else "",
            "timestamp": timestamp,
            "config_path": str(config_path),
            "git_hash": get_git_hash(),
            "status": "initialized",
        },
    )

    return resolved, run_dir, run_id


# ---------------------------------------------------------------------------
# Pipeline dispatch
# ---------------------------------------------------------------------------


def run_full_experiment(
    cfg: DictConfig,
    run_dir: Path,
    run_id: str,
    experiments_dir: Path | None = None,
) -> None:
    """Dispatch to the correct pipeline and run the full experiment.

    After ``initialize_experiment()`` returns, call this to:
    1. Create the pipeline via :func:`get_pipeline`.
    2. Call ``pipeline.run()``.
    3. Update runs.csv status to ``completed`` or ``failed``.

    Parameters
    ----------
    cfg:
        Fully resolved experiment config from ``initialize_experiment()``.
    run_dir:
        Run artifact directory.
    run_id:
        Unique run identifier.
    experiments_dir:
        Base experiments directory containing ``runs.csv``.
    """
    import csv
    import logging

    logger = logging.getLogger(__name__)

    if experiments_dir is None:
        experiments_dir = Path("experiments")

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    pipeline_type = cfg_dict.get("pipeline", "zero_shot")
    pipeline = get_pipeline(pipeline_type, cfg, run_dir, run_id)

    logger.info("Dispatching to %s pipeline for run %s", pipeline_type, run_id)

    try:
        pipeline.run()
        _update_run_status(experiments_dir / "runs.csv", run_id, "completed")
        logger.info("Run %s completed successfully", run_id)
    except Exception as e:
        _update_run_status(experiments_dir / "runs.csv", run_id, "failed", str(e))
        logger.error("Run %s failed: %s", run_id, e)
        raise


def _update_run_status(
    runs_csv: Path, run_id: str, status: str, error: str | None = None
) -> None:
    """Update the status column for *run_id* in *runs_csv*.

    Reads the entire CSV, updates the matching row, and rewrites.
    """
    import csv

    runs_csv = Path(runs_csv)
    if not runs_csv.exists():
        return

    rows = []
    fieldnames = None
    with open(runs_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            if row.get("run_id") == run_id:
                row["status"] = status
                if error and "error" in (fieldnames or []):
                    row["error"] = error
            rows.append(row)

    if fieldnames:
        with open(runs_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # Nothing in this codebase configured logging, so the root logger sat at its
    # default WARNING and every logger.info() ever written was discarded. That
    # included the per-5-chunk "Progress i/N | ... | elapsed | ETA" line from
    # BasePipeline._run_chunks_with_progress -- the only progress signal a
    # multi-hour inference job emits, which had never once reached a log file.
    # Parse-failure warnings did get through, so the logs looked populated enough
    # that the missing progress read as normal.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if len(sys.argv) < 2:
        print("Usage: python scripts/run_experiment.py <config.yaml> [overrides...]")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    overrides = sys.argv[2:] if len(sys.argv) > 2 else None

    resolved_cfg, run_dir, run_id = initialize_experiment(
        config_path, cli_overrides=overrides
    )
    print(f"Experiment {run_id} initialized. Artifact directory: {run_dir}")
    print(f"\nResolved config:\n{OmegaConf.to_yaml(resolved_cfg)}")

    run_full_experiment(resolved_cfg, run_dir, run_id)
