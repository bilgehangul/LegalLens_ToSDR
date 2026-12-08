"""Base chunker protocol and helper class for Legal Lens.

Provides:
    ChunkerProtocol: runtime_checkable Protocol all chunkers satisfy.
    BaseChunker: Mixin with _make_chunk() for consistent Chunk creation.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import tiktoken

from src.utils.schema import Chunk, Document


_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base encoding."""
    return len(_ENCODING.encode(text))


def encode_tokens(text: str) -> list[int]:
    """Encode text to token ids."""
    return _ENCODING.encode(text)


def decode_tokens(token_ids: list[int]) -> str:
    """Decode token ids back to text."""
    return _ENCODING.decode(token_ids)


@runtime_checkable
class ChunkerProtocol(Protocol):
    """Protocol for chunking strategies."""

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]: ...


class BaseChunker:
    """Base class providing _make_chunk helper for consistent Chunk creation."""

    strategy_name: str = "base"

    def _make_chunk(
        self,
        doc_id: str,
        text: str,
        index: int,
        section_heading: str | None = None,
        service_name: str = "unknown",
        document_type: str = "unknown",
    ) -> Chunk:
        """Create a Chunk with auto-generated chunk_id and accurate token_count."""
        return Chunk(
            chunk_id=f"{doc_id}_chunk_{index}",
            doc_id=doc_id,
            service_name=service_name,
            document_type=document_type,
            text=text,
            chunk_index=index,
            chunking_strategy=self.strategy_name,
            section_heading=section_heading,
            token_count=count_tokens(text),
        )
