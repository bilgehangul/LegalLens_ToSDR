"""RAG as a context provider for Stage A.

In v1 RAG was a separate pipeline class, which is how it drifted: it grew its own
prompt, its own parser and its own response-handling quirks, so a difference between
the RAG arm and the zero-shot arm could be retrieval or could be any of those. Here
retrieval is the *only* thing that differs. Same chunks, same extraction prompt, same
parser, same output contract -- the retrieved passages are prepended and nothing else
changes, so the comparison measures retrieval.

Retrieval is also now logged. v1 recorded nothing about what came back, which made
retrieval quality unmeasurable after the fact: if the RAG arm did worse there was no
way to tell whether retrieval had returned junk or the model had ignored good context.
Every chunk's retrieved ids and scores are written to ``retrieval_log.jsonl``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from src.utils.schema import Chunk

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 4000


def build_context_provider(cfg: DictConfig, run_dir: Path | None = None):
    """Return a ``(chunk) -> (context_text, retrieved_ids)`` callable.

    The index, embedder and reranker are loaded once and closed over, not rebuilt per
    chunk.
    """
    from src.rag_utils.embedder import Embedder
    from src.rag_utils.index_builder import load_index
    from src.rag_utils.retriever import retrieve

    # combined_v2, not combined: "combined" is the v1 index, which holds all 534
    # evaluation services and leaks the answers into retrieval (gate V9). Every v2 config
    # sets this key explicitly, so no run has ever taken the default -- but a default that
    # is only safe because nobody reaches it is a trap, and configs/v2_zeroshot.yaml:84
    # warns in as many words that deleting the key restores the leak silently.
    kb_name = str(OmegaConf.select(cfg, "retrieval.kb_name", default="combined_v2"))
    data_dir = Path(str(OmegaConf.select(cfg, "retrieval.data_dir", default="data")))
    mode = str(OmegaConf.select(cfg, "retrieval.method", default="dense"))
    top_k = int(OmegaConf.select(cfg, "retrieval.top_k", default=5))

    # Checked before the index loads, so a bad method fails in the first second of the
    # job rather than after the model is on the GPU. hybrid_rerank is deliberately not
    # here: retriever.retrieve accepts it, but v2 has no reranker module to supply, and
    # a missing import would surface as a ModuleNotFoundError mid-run.
    supported = {"dense", "bm25", "hybrid", "hyde", "multi_query"}
    if mode not in supported:
        raise ValueError(
            f"retrieval.method={mode!r} is not available in v2. Supported: "
            f"{sorted(supported)}. hybrid_rerank needs a cross-encoder that this repo "
            f"does not carry.")

    index_data = load_index(kb_name, data_dir)
    embedder = Embedder.get_or_create()
    reranker = None

    model = None
    if mode in ("hyde", "multi_query"):
        from src.models.registry import get_model
        model = get_model(OmegaConf.to_container(cfg.model, resolve=True))

    log_path = Path(run_dir) / "retrieval_log.jsonl" if run_dir else None
    log_file = open(log_path, "w") if log_path else None

    def provider(chunk: Chunk) -> tuple[str, list[str]]:
        try:
            hits = retrieve(chunk.text, mode, index_data, embedder,
                            top_k=top_k, model=model, reranker=reranker)
        except Exception as exc:
            logger.warning("retrieval failed for %s: %s", chunk.chunk_id, exc)
            hits = []

        ids, parts = [], []
        for i, h in enumerate(hits, 1):
            hid = str(h.get("finding_id") or h.get("id") or f"{mode}_{i}")
            ids.append(hid)
            title = h.get("title", "Untitled")
            body = h.get("text") or h.get("explanation") or ""
            parts.append(f"{i}. {title}: {body}")

        # The cap is unchanged from v3. What is new is that the log says when it cut,
        # which v3 did not record (AUDIT Part 1, Surprise 8).
        full = "\n".join(parts)
        context = full[:MAX_CONTEXT_CHARS]

        if log_file is not None:
            log_file.write(json.dumps({
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "service_name": chunk.service_name,
                "method": mode,
                "top_k": top_k,
                "n_hits": len(hits),
                "retrieved": [
                    {"id": ids[i], "score": _score(h)} for i, h in enumerate(hits)
                ],
                "context_chars_before_cap": len(full),
                "context_truncated": len(full) > MAX_CONTEXT_CHARS,
            }) + "\n")
            log_file.flush()

        return context, ids

    provider.close = lambda: log_file.close() if log_file else None  # type: ignore[attr-defined]
    return provider


def _score(hit: dict) -> float | None:
    for key in ("score", "rrf_score", "similarity", "rerank_score"):
        if key in hit:
            try:
                return round(float(hit[key]), 5)
            except (TypeError, ValueError):
                return None
    return None
