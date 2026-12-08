"""Structure-aware chunker — splits on document section boundaries."""

from __future__ import annotations

import re

from src.preprocessing.chunkers.base import BaseChunker
from src.utils.schema import Chunk, Document


# Patterns for detecting headings in raw text
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_HTML_HEADING = re.compile(r"<h([1-6])>(.*?)</h\1>", re.IGNORECASE)


class StructureAwareChunker(BaseChunker):
    """Split document by section boundaries.

    If the Document has non-empty ``sections``, each section becomes one chunk
    with ``section_heading`` populated. Otherwise, falls back to detecting
    markdown (``## Heading``) or HTML (``<h2>``) headings in ``raw_text``.
    """

    strategy_name = "structure_aware"

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        if doc.sections:
            return self._chunk_by_sections(doc)
        return self._chunk_by_headings(doc)

    def _chunk_by_sections(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for i, section in enumerate(doc.sections):
            text = section.text.strip()
            if not text:
                continue
            chunks.append(self._make_chunk(
                doc.doc_id, text, i, section_heading=section.heading,
                service_name=doc.service_name, document_type=doc.document_type,
            ))
        return chunks

    def _chunk_by_headings(self, doc: Document) -> list[Chunk]:
        """Fall back to regex heading detection on raw_text."""
        # Try markdown headings first
        parts = self._split_by_markdown_headings(doc.raw_text)
        if len(parts) > 1:
            return [
                self._make_chunk(doc.doc_id, text, i, section_heading=heading,
                                 service_name=doc.service_name,
                                 document_type=doc.document_type)
                for i, (heading, text) in enumerate(parts)
                if text.strip()
            ]

        # Try HTML headings
        parts = self._split_by_html_headings(doc.raw_text)
        if len(parts) > 1:
            return [
                self._make_chunk(doc.doc_id, text, i, section_heading=heading,
                                 service_name=doc.service_name,
                                 document_type=doc.document_type)
                for i, (heading, text) in enumerate(parts)
                if text.strip()
            ]

        # No headings found — single chunk
        return [self._make_chunk(doc.doc_id, doc.raw_text, 0,
                                 service_name=doc.service_name,
                                 document_type=doc.document_type)]

    @staticmethod
    def _split_by_markdown_headings(text: str) -> list[tuple[str | None, str]]:
        """Split text at markdown heading boundaries."""
        matches = list(_MARKDOWN_HEADING.finditer(text))
        if not matches:
            return [(None, text)]

        parts: list[tuple[str | None, str]] = []
        # Text before first heading (if any)
        pre = text[: matches[0].start()].strip()
        if pre:
            parts.append((None, pre))

        for i, m in enumerate(matches):
            heading = m.group(2).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                parts.append((heading, body))

        return parts

    @staticmethod
    def _split_by_html_headings(text: str) -> list[tuple[str | None, str]]:
        """Split text at HTML heading boundaries."""
        matches = list(_HTML_HEADING.finditer(text))
        if not matches:
            return [(None, text)]

        parts: list[tuple[str | None, str]] = []
        pre = text[: matches[0].start()].strip()
        if pre:
            parts.append((None, pre))

        for i, m in enumerate(matches):
            heading = m.group(2).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                parts.append((heading, body))

        return parts
