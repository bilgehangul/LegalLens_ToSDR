"""Semantic deduplication of findings using cosine similarity.

Groups findings by doc_id and removes duplicates where the cosine
similarity of title+explanation embeddings exceeds a threshold.
"""

from __future__ import annotations

from itertools import groupby
from operator import attrgetter
from typing import Any, Protocol

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.schema import Finding


class Embedder(Protocol):
    """Minimal embedder interface for dependency injection."""

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray: ...


def deduplicate_findings(
    findings: list[Finding],
    threshold: float = 0.85,
    embedder: Embedder | None = None,
) -> list[Finding]:
    """Remove semantically duplicate findings per document.

    Groups findings by doc_id, encodes title + explanation, and greedily
    removes findings whose cosine similarity to any kept finding >= threshold.

    Args:
        findings: List of Finding objects.
        threshold: Cosine similarity threshold for deduplication.
        embedder: Optional embedder for dependency injection (testing).

    Returns:
        Deduplicated list of Finding objects.
    """
    if not findings:
        return []

    # Group by doc_id
    sorted_findings = sorted(findings, key=attrgetter("doc_id"))
    kept: list[Finding] = []

    for _doc_id, group in groupby(sorted_findings, key=attrgetter("doc_id")):
        group_list = list(group)
        if len(group_list) <= 1:
            kept.extend(group_list)
            continue

        texts = [f"{f.title} {f.explanation}" for f in group_list]

        if embedder is None:
            # Fallback: keep all if no embedder provided
            kept.extend(group_list)
            continue

        embeddings = embedder.encode(texts)
        sim_matrix = cosine_similarity(embeddings)

        # Greedy dedup: iterate in order, skip if too similar to any kept
        keep_indices: list[int] = []
        for i in range(len(group_list)):
            if keep_indices:
                # Vectorized: check similarity against all kept at once
                sims = sim_matrix[i, keep_indices]
                if np.any(sims >= threshold):
                    continue
            keep_indices.append(i)

        kept.extend(group_list[i] for i in keep_indices)

    return kept
