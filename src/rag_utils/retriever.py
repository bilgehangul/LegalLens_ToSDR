"""Retrieval dispatch for all 6 RAG modes.

Modes:
    dense: Embedding cosine similarity via FAISS.
    bm25: Sparse term matching via BM25Okapi.
    hybrid: Dense + BM25 merged via Reciprocal Rank Fusion.
    hybrid_rerank: Hybrid + cross-encoder re-scoring.
    hyde: Hypothetical Document Embeddings (generate then retrieve).
    multi_query: Query expansion with deduplication.

Functions:
    retrieve: Main dispatch function.
    reciprocal_rank_fusion: Merge multiple ranked lists via RRF.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[str]:
    """Merge multiple ranked lists via Reciprocal Rank Fusion.

    Parameters
    ----------
    ranked_lists : list[list[str]]
        Each inner list is an ordered sequence of item IDs (best first).
    k : int
        RRF constant (default 60 per original paper).

    Returns
    -------
    list[str]
        Merged ranking, best first.
    """
    scores: dict[str, float] = defaultdict(float)
    for rlist in ranked_lists:
        for rank, item_id in enumerate(rlist):
            scores[item_id] += 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)


# ---------------------------------------------------------------------------
# Internal retrieval helpers
# ---------------------------------------------------------------------------


def _dense_retrieve(
    query: str,
    index_data: tuple,
    embedder,
    top_k: int,
) -> list[dict]:
    """Retrieve by embedding similarity."""
    faiss_index, _, metadata = index_data
    q_vec = embedder.encode([query])
    n = min(top_k, faiss_index.ntotal)
    scores, indices = faiss_index.search(q_vec, n)
    results = []
    for idx in indices[0]:
        if 0 <= idx < len(metadata):
            results.append(metadata[idx])
    return results[:top_k]


def _bm25_retrieve(
    query: str,
    index_data: tuple,
    top_k: int,
) -> list[dict]:
    """Retrieve by BM25 term matching.

    Note: May return fewer than *top_k* results when fewer than *top_k*
    documents have non-zero BM25 scores for the query terms. This is
    acceptable for RRF fusion (variable-length inputs are handled correctly)
    and for standalone use (zero-score documents are not useful results).
    """
    _, bm25_index, metadata = index_data
    tokens = query.lower().split()
    scores = bm25_index.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [metadata[i] for i in top_indices if scores[i] > 0][:top_k]


def _hybrid_retrieve(
    query: str,
    index_data: tuple,
    embedder,
    top_k: int,
) -> list[dict]:
    """Dense + BM25 merged via RRF."""
    faiss_index, bm25_index, metadata = index_data
    fetch_k = min(top_k * 2, len(metadata))

    # Dense results
    dense_results = _dense_retrieve(query, index_data, embedder, fetch_k)
    dense_ids = [r["finding_id"] for r in dense_results]

    # BM25 results
    bm25_results = _bm25_retrieve(query, index_data, fetch_k)
    bm25_ids = [r["finding_id"] for r in bm25_results]

    # RRF merge
    merged_ids = reciprocal_rank_fusion([dense_ids, bm25_ids])

    # Map IDs back to metadata
    id_to_meta = {m["finding_id"]: m for m in metadata}
    return [id_to_meta[fid] for fid in merged_ids if fid in id_to_meta][:top_k]


def _hybrid_rerank_retrieve(
    query: str,
    index_data: tuple,
    embedder,
    top_k: int,
    reranker,
) -> list[dict]:
    """Hybrid retrieval + cross-encoder re-ranking."""
    candidates = _hybrid_retrieve(query, index_data, embedder, top_k * 3)
    if not candidates:
        return []

    # Build pairs for cross-encoder
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs)
    ranked_indices = np.argsort(scores)[::-1][:top_k]
    return [candidates[i] for i in ranked_indices]


def _hyde_retrieve(
    query: str,
    index_data: tuple,
    embedder,
    top_k: int,
    model,
) -> list[dict]:
    """Hypothetical Document Embeddings: generate then retrieve."""
    prompt = (
        f"Write a brief legal document finding about: {query}\n"
        "Include a title and explanation as if from a terms-of-service analysis."
    )
    hypothetical = model.generate(prompt)
    return _dense_retrieve(hypothetical, index_data, embedder, top_k)


def _multi_query_retrieve(
    query: str,
    index_data: tuple,
    embedder,
    top_k: int,
    model,
) -> list[dict]:
    """Generate query variants, retrieve per variant, deduplicate."""
    prompt = (
        f"Generate 3 alternative search queries for: {query}\n"
        "Return one query per line, numbered."
    )
    raw = model.generate(prompt)
    # Parse variants from numbered lines
    variants = []
    for line in raw.strip().split("\n"):
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            variants.append(cleaned)
    variants = variants[:5]  # cap at 5

    # Retrieve per variant
    all_ranked_ids: list[list[str]] = []
    _, _, metadata = index_data
    id_to_meta = {m["finding_id"]: m for m in metadata}

    for variant in variants:
        results = _dense_retrieve(variant, index_data, embedder, top_k)
        all_ranked_ids.append([r["finding_id"] for r in results])

    # Also include original query
    orig_results = _dense_retrieve(query, index_data, embedder, top_k)
    all_ranked_ids.append([r["finding_id"] for r in orig_results])

    merged_ids = reciprocal_rank_fusion(all_ranked_ids)
    return [id_to_meta[fid] for fid in merged_ids if fid in id_to_meta][:top_k]


# ---------------------------------------------------------------------------
# Main dispatch
# ---------------------------------------------------------------------------


def retrieve(
    query: str,
    mode: str,
    index_data: tuple,
    embedder,
    top_k: int = 10,
    model=None,
    reranker=None,
) -> list[dict]:
    """Retrieve findings from the knowledge base.

    Parameters
    ----------
    query : str
        Search query.
    mode : str
        One of: dense, bm25, hybrid, hybrid_rerank, hyde, multi_query.
    index_data : tuple
        (faiss_index, bm25_index, metadata) from :func:`load_index`.
    embedder
        Object with ``encode(texts) -> np.ndarray``.
    top_k : int
        Number of results to return.
    model : ModelProvider | None
        Required for hyde and multi_query modes.
    reranker
        Cross-encoder for hybrid_rerank mode.

    Returns
    -------
    list[dict]
        Ranked metadata entries.
    """
    if mode == "dense":
        return _dense_retrieve(query, index_data, embedder, top_k)
    elif mode == "bm25":
        return _bm25_retrieve(query, index_data, top_k)
    elif mode == "hybrid":
        return _hybrid_retrieve(query, index_data, embedder, top_k)
    elif mode == "hybrid_rerank":
        if reranker is None:
            raise ValueError("hybrid_rerank mode requires a reranker")
        return _hybrid_rerank_retrieve(query, index_data, embedder, top_k, reranker)
    elif mode == "hyde":
        if model is None:
            raise ValueError("hyde mode requires a model")
        return _hyde_retrieve(query, index_data, embedder, top_k, model)
    elif mode == "multi_query":
        if model is None:
            raise ValueError("multi_query mode requires a model")
        return _multi_query_retrieve(query, index_data, embedder, top_k, model)
    else:
        raise ValueError(f"Unknown retrieval mode: {mode!r}")
