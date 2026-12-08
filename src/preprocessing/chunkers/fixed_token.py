"""Fixed-token chunker — sliding window with configurable overlap."""

from __future__ import annotations

from src.preprocessing.chunkers.base import BaseChunker, decode_tokens, encode_tokens
from src.utils.schema import Chunk, Document


class FixedTokenChunker(BaseChunker):
    """Split document into fixed-size token windows with overlap.

    Args:
        max_tokens: Maximum tokens per chunk (default 512).
        overlap: Number of overlapping tokens between chunks (default 64).
    """

    strategy_name = "fixed_token"

    def __init__(self, max_tokens: int = 512, overlap: int = 64) -> None:
        self.max_tokens = max_tokens
        self.overlap = overlap

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        tokens = encode_tokens(doc.raw_text)
        chunks: list[Chunk] = []
        step = max(1, self.max_tokens - self.overlap)
        idx = 0
        start = 0
        while start < len(tokens):
            end = min(start + self.max_tokens, len(tokens))
            text = decode_tokens(tokens[start:end])
            if text.strip():
                chunks.append(self._make_chunk(doc.doc_id, text, idx,
                                               service_name=doc.service_name,
                                               document_type=doc.document_type))
                idx += 1
            start += step
        return chunks
