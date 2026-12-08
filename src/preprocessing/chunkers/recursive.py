"""Recursive chunker — hierarchical splitting by separator priority."""

from __future__ import annotations

from src.preprocessing.chunkers.base import BaseChunker, count_tokens
from src.utils.schema import Chunk, Document


_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " "]


class RecursiveChunker(BaseChunker):
    """Split document hierarchically using a priority list of separators.

    Splits by the first separator; if any resulting chunk exceeds max_tokens,
    recursively splits with the next separator in the list.

    Args:
        max_tokens: Maximum tokens per chunk (default 512).
        separators: Ordered list of separators to try.
    """

    strategy_name = "recursive"

    def __init__(
        self,
        max_tokens: int = 512,
        separators: list[str] | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.separators = separators or list(_DEFAULT_SEPARATORS)

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        pieces = self._recursive_split(doc.raw_text, 0)
        return [
            self._make_chunk(doc.doc_id, text, i,
                             service_name=doc.service_name,
                             document_type=doc.document_type)
            for i, text in enumerate(pieces)
            if text.strip()
        ]

    def _recursive_split(self, text: str, sep_idx: int) -> list[str]:
        """Recursively split text using separators at increasing granularity."""
        if count_tokens(text) <= self.max_tokens:
            return [text] if text.strip() else []

        if sep_idx >= len(self.separators):
            # No more separators — return text as-is (may exceed max_tokens)
            return [text] if text.strip() else []

        sep = self.separators[sep_idx]
        parts = text.split(sep)
        result: list[str] = []

        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue
            if count_tokens(part_stripped) <= self.max_tokens:
                result.append(part_stripped)
            else:
                # Recursively split with next separator
                result.extend(self._recursive_split(part_stripped, sep_idx + 1))

        return result
