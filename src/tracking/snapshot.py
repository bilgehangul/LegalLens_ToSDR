"""Run directory sealing and prompt versioning.

Functions:
    get_git_hash: Get current git commit hash.
    seal_run_directory: Create sealed artifact directory for an experiment run.
    append_run_row: Append a row to runs.csv (creates header if needed).
    seal_prompt_file: Make a prompt file read-only.
    verify_prompt_readonly: Raise RuntimeError if prompt file is writable.
"""

from __future__ import annotations

import csv
import os
import platform
import stat
import subprocess
import warnings
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def get_git_hash() -> str:
    """Return the current git commit hash, or ``'no-git'`` if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return "no-git"


def seal_run_directory(
    run_dir: Path,
    resolved_cfg: DictConfig,
    status: str = "complete",
) -> None:
    """Create a sealed artifact directory for an experiment run.

    Creates ``run_dir`` (and parents) containing:
    - ``config.yaml``: The fully resolved experiment config.
    - ``git_hash.txt``: Current git commit hash.
    - ``status.txt``: Run status string.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config
    OmegaConf.save(resolved_cfg, str(run_dir / "config.yaml"))

    # Save git hash
    (run_dir / "git_hash.txt").write_text(get_git_hash() + "\n")

    # Save status
    (run_dir / "status.txt").write_text(status + "\n")


def append_run_row(runs_csv: Path, row_dict: dict) -> None:
    """Append a row to *runs_csv*.

    If the file does not exist, creates it with a header row first.
    """
    runs_csv = Path(runs_csv)
    file_exists = runs_csv.exists()
    fieldnames = list(row_dict.keys())

    # If file exists, read existing fieldnames to preserve column order
    if file_exists:
        with open(runs_csv, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                # Add any new fields not yet in the header
                for k in row_dict:
                    if k not in fieldnames:
                        fieldnames.append(k)

    with open(runs_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def seal_prompt_file(path: Path) -> None:
    """Make *path* read-only.

    On Windows, this is a no-op with a warning (chmod is unreliable).
    """
    path = Path(path)
    if platform.system() == "Windows":
        warnings.warn(
            "seal_prompt_file: chmod not reliable on Windows; skipping.",
            stacklevel=2,
        )
        return
    # Remove write permission for owner, group, others
    current = path.stat().st_mode
    path.chmod(current & ~(stat.S_IWRITE | stat.S_IWGRP | stat.S_IWOTH))


def verify_prompt_readonly(path: Path) -> None:
    """Raise :class:`RuntimeError` if *path* is writable.

    On Windows, issues a warning and returns (cannot reliably check).
    """
    path = Path(path)
    if platform.system() == "Windows":
        warnings.warn(
            "verify_prompt_readonly: chmod not reliable on Windows; skipping check.",
            stacklevel=2,
        )
        return
    mode = path.stat().st_mode
    if mode & stat.S_IWRITE:
        raise RuntimeError(
            f"Prompt file is writable: {path}. "
            f"Use seal_prompt_file() to enforce immutability."
        )
