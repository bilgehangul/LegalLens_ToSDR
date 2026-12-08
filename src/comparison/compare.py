"""Side-by-side and grouped comparison engine for experiment runs.

Functions:
    load_runs: Load runs.csv into a DataFrame, optionally filtering by run IDs.
    compare_runs: Return DataFrame with run_id as index and metric columns.
    grouped_comparison: Group runs by a config variable and aggregate metrics.
    best_per_group: Return the best run per group for a given metric.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# Columns that are always config (non-metric) columns.
_CONFIG_COLS = {
    "run_id",
    "pipeline",
    "model",
    "chunking_strategy",
    "retrieval_method",
    "prompting_strategy",
    "status",
    "run_dir",
    "git_hash",
    "timestamp",
}


def load_runs(
    runs_csv: Path,
    run_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Read runs.csv and optionally filter by *run_ids*.

    Numeric columns are coerced automatically.  Returns a DataFrame with all
    config and metric columns present in the CSV.
    """
    df = pd.read_csv(runs_csv)
    # Coerce numeric columns
    for col in df.columns:
        if col not in _CONFIG_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if run_ids is not None:
        df = df[df["run_id"].isin(run_ids)].reset_index(drop=True)
    return df


def _metric_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that are numeric (metric) columns."""
    return [c for c in df.select_dtypes(include="number").columns if c not in _CONFIG_COLS]


def compare_runs(
    runs_df: pd.DataFrame,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame with *run_id* as index and selected metric columns.

    If *metrics* is ``None``, all numeric metric columns are included.
    """
    if metrics is None:
        metrics = _metric_columns(runs_df)
    result = runs_df.set_index("run_id")[metrics].copy()
    result.index.name = "run_id"
    return result


def grouped_comparison(
    runs_df: pd.DataFrame,
    group_by: str,
    metrics: list[str] | None = None,
    agg: str = "mean",
) -> pd.DataFrame:
    """Group runs by a config variable and compute mean + std for each metric.

    Returns a DataFrame with *group_by* as index and multi-level columns
    ``(metric, 'mean')`` and ``(metric, 'std')``.
    """
    if metrics is None:
        metrics = _metric_columns(runs_df)
    grouped = runs_df.groupby(group_by)[metrics].agg(["mean", "std"])
    grouped.index.name = group_by
    return grouped


def best_per_group(
    runs_df: pd.DataFrame,
    group_by: str,
    metric: str,
    maximize: bool = True,
) -> pd.DataFrame:
    """Return the best run per group for a given metric."""
    if maximize:
        idx = runs_df.groupby(group_by)[metric].idxmax()
    else:
        idx = runs_df.groupby(group_by)[metric].idxmin()
    return runs_df.loc[idx].set_index(group_by)
