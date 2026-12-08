"""YAML-configurable label mapping for Legal Lens datasets.

Maps dataset-specific labels (judgments, topics) to the unified
canonical taxonomy defined in configs/taxonomy/unified.yaml.

Usage:
    mapper = LabelMapper(Path("configs/taxonomy/mappings/claudette.yaml"))
    canonical_judgment = mapper.map_judgment("unfair")  # -> "bad"
    canonical_topic = mapper.map_topic("limitation of liability")  # -> "liability"
"""

from __future__ import annotations

from pathlib import Path

import yaml


class LabelMapper:
    """Map dataset-specific labels to unified taxonomy via YAML config.

    The YAML file must contain:
        judgment_map: dict mapping raw judgment strings to canonical values
        topic_map: dict mapping raw topic strings to canonical values

    Judgment mapping raises ValueError on unmapped labels.
    Topic mapping falls back to "other" for unmapped topics.
    """

    def __init__(self, mapping_yaml: Path) -> None:
        with open(mapping_yaml) as f:
            cfg = yaml.safe_load(f)
        self.judgment_map: dict[str, str] = cfg.get("judgment_map", {})
        self.topic_map: dict[str, str] = cfg.get("topic_map", {})

    def map_judgment(self, raw_label: str) -> str:
        """Map dataset-specific judgment label to canonical value.

        Raises ValueError if the label is not in the mapping.
        """
        key = raw_label.strip().lower()
        if key not in self.judgment_map:
            raise ValueError(
                f"Unmapped judgment label: {raw_label!r}. "
                f"Add to mapping YAML."
            )
        return self.judgment_map[key]

    def map_topic(self, raw_topic: str) -> str:
        """Map dataset-specific topic to canonical value.

        Returns "other" for unmapped topics (fallback).
        """
        key = raw_topic.strip().lower()
        return self.topic_map.get(key, "other")
