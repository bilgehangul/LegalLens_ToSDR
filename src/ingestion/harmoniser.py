"""Harmoniser: converts raw loader dicts to normalised DataFrames.

Applies LabelMapper for judgment and topic normalisation, adds
dataset_source metadata, and produces DataFrames ready for splitting
(must have service_name column for GroupShuffleSplit).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocessing.label_mapper import LabelMapper


def harmonise_records(
    records: list[dict],
    dataset_name: str,
    mapping_yaml: Path,
) -> pd.DataFrame:
    """Convert raw loader output to a harmonised DataFrame.

    Args:
        records: List of dicts from a dataset loader.
        dataset_name: Name of the source dataset (e.g. "tosdr").
        mapping_yaml: Path to the YAML mapping file for this dataset.

    Returns:
        DataFrame with normalised labels and dataset_source column.
    """
    mapper = LabelMapper(mapping_yaml)

    harmonised = []
    for rec in records:
        row = dict(rec)  # shallow copy

        # Apply topic mapping if present
        if "topic" in row and row["topic"]:
            row["topic_raw"] = row["topic"]
            row["topic"] = mapper.map_topic(row["topic"])

        # Apply judgment mapping if present and mapper has judgments
        if "judgment" in row and row["judgment"] and mapper.judgment_map:
            row["judgment_raw"] = row["judgment"]
            row["judgment"] = mapper.map_judgment(row["judgment"])

        # Normalise service name
        if "service_name" in row:
            row["service_name"] = row["service_name"].strip().lower()

        # Add dataset source metadata
        row["dataset_source"] = dataset_name

        harmonised.append(row)

    return pd.DataFrame(harmonised)
