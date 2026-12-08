"""Chunker registry — routes to the correct chunking strategy by name.

Functions:
    get_chunker: Create a chunker instance from a strategy name string.

Protocol:
    ChunkerProtocol: Any object with ``chunk(doc, **kwargs) -> list[Chunk]``.
"""

from __future__ import annotations

from src.preprocessing.chunkers.base import ChunkerProtocol


def get_chunker(strategy: str, **kwargs) -> ChunkerProtocol:
    """Return the appropriate chunker for *strategy*.

    Supported strategies: legal_structure, paragraph, sentence, fixed_token,
    recursive, structure_aware, semantic, late_chunking.

    ``legal_structure`` is the only one v2 runs. The others are kept so v1 outputs
    remain loadable and so ``scripts/verify_chunking.py --compare`` can show what they
    do on this corpus -- which, for ``paragraph`` (1281/1281 documents to a single
    chunk) and ``structure_aware`` (1276/1281), is nothing.

    Raises :class:`ValueError` for unknown strategies.
    """
    strategy = strategy.lower().strip()

    if strategy == "legal_structure":
        from src.preprocessing.chunkers.legal_structure import LegalStructureChunker
        return LegalStructureChunker(**kwargs)

    elif strategy == "paragraph":
        from src.preprocessing.chunkers.paragraph import ParagraphChunker
        return ParagraphChunker(**kwargs)

    elif strategy == "sentence":
        from src.preprocessing.chunkers.sentence import SentenceChunker
        return SentenceChunker(**kwargs)

    elif strategy == "fixed_token":
        from src.preprocessing.chunkers.fixed_token import FixedTokenChunker
        return FixedTokenChunker(**kwargs)

    elif strategy == "recursive":
        from src.preprocessing.chunkers.recursive import RecursiveChunker
        return RecursiveChunker(**kwargs)

    elif strategy == "structure_aware":
        from src.preprocessing.chunkers.structure_aware import StructureAwareChunker
        return StructureAwareChunker(**kwargs)

    elif strategy == "semantic":
        from src.preprocessing.chunkers.semantic import SemanticChunker
        return SemanticChunker(**kwargs)

    elif strategy == "late_chunking":
        from src.preprocessing.chunkers.late_chunking import LateChunker
        return LateChunker(**kwargs)

    else:
        raise ValueError(
            f"Unknown chunking strategy: '{strategy}'. "
            f"Supported: legal_structure, paragraph, sentence, fixed_token, "
            f"recursive, structure_aware, semantic, late_chunking."
        )


__all__ = ["get_chunker", "ChunkerProtocol"]
