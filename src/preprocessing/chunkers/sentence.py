"""Sentence chunker — splits on sentence boundaries using regex."""

from __future__ import annotations

import re

from src.preprocessing.chunkers.base import BaseChunker, count_tokens
from src.utils.schema import Chunk, Document


class SentenceChunker(BaseChunker):
    """Split document into one chunk per sentence.

    Uses regex sentence boundary detection. Supports min_tokens to merge
    short sentences into the previous chunk.
    """

    strategy_name = "sentence"

    def __init__(self, min_tokens: int = 0) -> None:
        self.min_tokens = min_tokens

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        # Split on sentence-ending punctuation followed by whitespace
        sentences = re.split(r"(?<=[.!?])\s+", doc.raw_text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        # Merge short sentences if min_tokens configured
        if self.min_tokens > 0:
            merged: list[str] = []
            for s in sentences:
                if merged and count_tokens(merged[-1]) < self.min_tokens:
                    merged[-1] = merged[-1] + " " + s
                else:
                    merged.append(s)
            sentences = merged

        return [
            self._make_chunk(doc.doc_id, s, i,
                             service_name=doc.service_name,
                             document_type=doc.document_type)
            for i, s in enumerate(sentences)
        ]
