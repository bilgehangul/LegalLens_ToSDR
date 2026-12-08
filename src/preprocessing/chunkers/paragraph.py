"""Paragraph chunker — splits on double-newline boundaries."""

from __future__ import annotations

from src.preprocessing.cleaner import clean_text
from src.preprocessing.chunkers.base import BaseChunker
from src.utils.schema import Chunk, Document


class ParagraphChunker(BaseChunker):
    """Split document into chunks at paragraph boundaries (\\n\\n)."""

    strategy_name = "paragraph"

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        paragraphs = doc.raw_text.split("\n\n")
        chunks: list[Chunk] = []
        idx = 0
        for para in paragraphs:
            cleaned = clean_text(para)
            if not cleaned.strip():
                continue
            chunks.append(self._make_chunk(doc.doc_id, cleaned, idx,
                                            service_name=doc.service_name,
                                            document_type=doc.document_type))
            idx += 1
        return chunks
