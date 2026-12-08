"""Semantic chunker — splits at low-similarity sentence boundaries."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.preprocessing.chunkers.base import BaseChunker, count_tokens
from src.utils.schema import Chunk, Document


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticChunker(BaseChunker):
    """Split document where consecutive sentence embeddings diverge.

    Encodes sentences via a sentence-transformer model (from shared embedding
    config). Splits at points where cosine similarity drops below a
    configurable percentile threshold.

    Args:
        embedder: Injected embedding model with ``encode(sentences)`` method.
            If None, loads from configs/embedding/minilm.yaml (requires
            sentence-transformers installed).
        threshold_percentile: Split below this percentile of similarities (default 25).
    """

    strategy_name = "semantic"

    def __init__(
        self,
        embedder: Any | None = None,
        threshold_percentile: int = 25,
    ) -> None:
        self.embedder = embedder
        self.threshold_percentile = threshold_percentile

    def _get_embedder(self) -> Any:
        if self.embedder is not None:
            return self.embedder
        # Lazy-load from shared config
        import yaml
        from pathlib import Path
        from sentence_transformers import SentenceTransformer

        cfg = yaml.safe_load(Path("configs/embedding/minilm.yaml").read_text())
        return SentenceTransformer(cfg["model_name"])

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        sentences = re.split(r"(?<=[.!?])\s+", doc.raw_text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            return [self._make_chunk(doc.doc_id, doc.raw_text, 0,
                                     service_name=doc.service_name,
                                     document_type=doc.document_type)]

        embedder = self._get_embedder()
        embeddings = embedder.encode(sentences)

        # Compute consecutive cosine similarities
        similarities = [
            _cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]

        if not similarities:
            return [self._make_chunk(doc.doc_id, doc.raw_text, 0,
                                     service_name=doc.service_name,
                                     document_type=doc.document_type)]

        threshold = float(np.percentile(similarities, self.threshold_percentile))

        # Build chunks by splitting at low-similarity points
        groups: list[list[str]] = [[sentences[0]]]
        for i, sim in enumerate(similarities):
            if sim < threshold:
                groups.append([sentences[i + 1]])
            else:
                groups[-1].append(sentences[i + 1])

        return [
            self._make_chunk(doc.doc_id, " ".join(group), idx,
                             service_name=doc.service_name,
                             document_type=doc.document_type)
            for idx, group in enumerate(groups)
            if " ".join(group).strip()
        ]
