"""Checkpoint resume and partial status handling.

Functions:
    setup_checkpoint_resume: Detect existing checkpoints and return latest path.
    handle_training_failure: Write partial status and error log.
"""

from __future__ import annotations

import csv
import logging
import re
import traceback
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def setup_checkpoint_resume(run_dir: Path) -> Optional[str]:
    """Scan *run_dir*/checkpoints/ for ``checkpoint-*`` dirs.

    Returns the path to the latest checkpoint (highest step number)
    if any exist, ``None`` otherwise.
    """
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None

    checkpoints: list[tuple[int, Path]] = []
    for entry in ckpt_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("checkpoint-"):
            match = re.search(r"checkpoint-(\d+)", entry.name)
            if match:
                step = int(match.group(1))
                checkpoints.append((step, entry))

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda x: x[0])
    latest = checkpoints[-1][1]
    logger.info("Resuming from checkpoint: %s", latest)
    return str(latest)


def handle_training_failure(
    run_dir: Path,
    runs_csv: Path,
    run_id: str,
    error: Exception,
) -> None:
    """Write ``partial`` status to *runs_csv* and save error traceback.

    Updates the matching row in *runs_csv* (by ``run_id``) to
    ``status=partial``.  Writes the full traceback to
    *run_dir*/error.log.
    """
    # Write error log
    run_dir.mkdir(parents=True, exist_ok=True)
    error_log = run_dir / "error.log"
    tb = traceback.format_exception(type(error), error, error.__traceback__)
    error_log.write_text(f"{error}\n\n{''.join(tb)}")
    logger.error("Training failure logged to %s", error_log)

    # Update runs.csv
    if not runs_csv.exists():
        logger.warning("runs.csv not found at %s", runs_csv)
        return

    rows: list[dict] = []
    with open(runs_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for row in reader:
            if row.get("run_id") == run_id:
                row["status"] = "partial"
                row["error"] = str(error)
            rows.append(row)

    # Filter out None fieldnames that can appear from schema-evolution edge cases
    fieldnames = [f for f in fieldnames if f is not None]
    with open(runs_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Updated runs.csv: %s -> partial", run_id)
