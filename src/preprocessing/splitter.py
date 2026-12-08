"""Service-level stratified splitting with exclusion list support.

Uses GroupShuffleSplit to ensure no service (or policy) appears in
more than one of train/val/test splits. Two-pass approach:
  1. First split: train vs remaining (70/30)
  2. Second split: val vs test from remaining (50/50 -> 15/15)
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def make_splits(
    df: pd.DataFrame,
    group_col: str = "service_name",
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    exclusion_list: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame with no group overlap between train/val/test.

    Args:
        df: Input DataFrame with a group column.
        group_col: Column to group by (no group in multiple splits).
        seed: Random seed for reproducibility.
        train_ratio: Fraction of groups for training (~0.70).
        val_ratio: Fraction of groups for validation (~0.15).
        exclusion_list: Group values to exclude from all splits.

    Returns:
        (train_df, val_df, test_df) tuple of DataFrames.
    """
    working = df.copy()

    # Apply exclusion list
    if exclusion_list:
        working = working[~working[group_col].isin(exclusion_list)]

    groups = working[group_col]

    # First split: train vs remaining
    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, remaining_idx = next(gss1.split(working, groups=groups))

    train_df = working.iloc[train_idx]
    remaining_df = working.iloc[remaining_idx]

    # Second split: val vs test from remaining (50/50)
    remaining_groups = remaining_df[group_col]
    val_fraction = val_ratio / (1.0 - train_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_fraction, random_state=seed)
    val_idx, test_idx = next(gss2.split(remaining_df, groups=remaining_groups))

    val_df = remaining_df.iloc[val_idx]
    test_df = remaining_df.iloc[test_idx]

    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save train/val/test splits as Parquet files.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        test_df: Test split DataFrame.
        output_dir: Directory to write Parquet files into.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(output_dir / "train.parquet", index=False)
    val_df.to_parquet(output_dir / "val.parquet", index=False)
    test_df.to_parquet(output_dir / "test.parquet", index=False)
