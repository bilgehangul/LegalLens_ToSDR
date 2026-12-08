"""Runs registry — thin wrapper around snapshot.append_run_row.

Generates run IDs and constructs run directory paths from pipeline/experiment patterns.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.tracking.snapshot import append_run_row, seal_run_directory


def generate_run_id(
    model: str = "",
    strategy: str = "",
    seed: str = "",
    chunking: str = "",
) -> str:
    """Generate a human-readable run ID.

    Format: ``{model}_{strategy}_{seed}_{chunking}_{timestamp}_{uuid}``.
    Falls back to ``{timestamp}_{uuid}`` if no context provided.

    ``chunking`` is part of the ID on purpose. In v1 it was not, so two runs of the
    same model that had consumed completely different inputs -- whole documents under
    the paragraph chunker versus real fragments under fixed_token -- produced colliding
    IDs and were silently treated as the same arm. The 4-character uuid closes the
    remaining collision window within a single minute.
    """
    parts = [p for p in [model, strategy, seed, chunking] if p]
    ts_short = datetime.now(timezone.utc).strftime("%m%d_%H%M")
    suffix = uuid.uuid4().hex[:4]
    if parts:
        base = "_".join(parts).replace(" ", "-").replace("/", "-")
        # Sanitize to filesystem-safe characters
        import re
        base = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
        return f"{base}_{ts_short}_{suffix}"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def create_run(
    base_dir: Path,
    pipeline: str,
    exp_id: str,
    resolved_cfg,
    status: str = "complete",
    extra_row: dict | None = None,
) -> Path:
    """Create a tracked experiment run.

    1. Generates a run ID.
    2. Seals the run directory at ``base_dir / pipeline / exp_id / run_id``.
    3. Appends a row to ``base_dir / runs.csv``.

    Returns the run directory path.
    """
    run_id = generate_run_id()
    run_dir = base_dir / pipeline / exp_id / run_id
    seal_run_directory(run_dir, resolved_cfg, status=status)

    row = {
        "run_id": run_id,
        "pipeline": pipeline,
        "exp_id": exp_id,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if extra_row:
        row.update(extra_row)

    append_run_row(base_dir / "runs.csv", row)
    return run_dir
