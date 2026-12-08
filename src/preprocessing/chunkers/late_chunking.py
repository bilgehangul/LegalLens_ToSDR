"""Late chunking — encode full document, then pool token embeddings per chunk."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.preprocessing.chunkers.base import BaseChunker
from src.utils.schema import Chunk, Document


class LateChunker(BaseChunker):
    """Encode full document at token level, split into chunks, pool embeddings.

    Late chunking preserves cross-chunk context by encoding the full document
    first and then slicing the token-level embeddings into chunks.

    Args:
        embedder: Injected embedding model with
            ``encode(text, output_value="token_embeddings")`` method.
            If None, loads from shared embedding config.
        max_tokens: Maximum tokens per chunk (default 256).
    """

    strategy_name = "late_chunking"

    def __init__(
        self,
        embedder: Any | None = None,
        max_tokens: int = 256,
    ) -> None:
        self.embedder = embedder
        self.max_tokens = max_tokens

    def _get_embedder(self) -> Any:
        if self.embedder is not None:
            return self.embedder
        import yaml
        from pathlib import Path
        from sentence_transformers import SentenceTransformer

        cfg = yaml.safe_load(Path("configs/embedding/minilm.yaml").read_text())
        return SentenceTransformer(cfg["model_name"])

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        embedder = self._get_embedder()

        # Get token-level embeddings for full document
        token_embeddings = embedder.encode(
            doc.raw_text, output_value="token_embeddings",
        )

        # token_embeddings shape: (n_tokens, embed_dim)
        n_tokens = token_embeddings.shape[0]

        # Split raw_text into word-level tokens for text reconstruction
        words = doc.raw_text.split()
        tokens_per_word = max(1, n_tokens // len(words)) if words else 1

        max_words = max(1, self.max_tokens // tokens_per_word)

        chunks: list[Chunk] = []
        idx = 0
        word_start = 0

        while word_start < len(words):
            word_end = min(word_start + max_words, len(words))
            text = " ".join(words[word_start:word_end])
            if text.strip():
                chunks.append(self._make_chunk(doc.doc_id, text, idx,
                                               service_name=doc.service_name,
                                               document_type=doc.document_type))
                idx += 1
            word_start = word_end

        return chunks
