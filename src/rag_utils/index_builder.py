"""Build and load FAISS + BM25 indices from Finding objects.

Functions:
    build_index: Create FAISS + BM25 index on disk with optional service exclusion.
    load_index: Load previously saved index from disk.
"""

from __future__ import annotations

import json
import pickle
import re
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from src.utils.schema import Finding


# ---------------------------------------------------------------------------
# Service name normalization (mirrors tosdr_services.py)
# ---------------------------------------------------------------------------

_LEGAL_SUFFIXES = re.compile(
    r"\s+(?:Inc|Ltd|LLC|AB|GmbH|Corp|Co|SA|SAS|BV|NV|Pty|PLC|SE|AG)\s*\.?\s*$",
    re.IGNORECASE,
)

# Everything that is not a letter or a digit, applied after the normaliser above.
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Leading "200_" in KB names like "200_washingtonpost.com" -- a row index carried in
# from the source dataset, not part of the service's name.
_DATASET_PREFIX = re.compile(r"^\d+_")


def _normalize_service_name(name: str) -> str:
    """Lowercase and strip legal suffixes from *name*."""
    name = name.strip()
    name = _LEGAL_SUFFIXES.sub("", name)
    return name.strip().lower()


def _squash_service_name(name: str) -> str:
    """Normalise, then remove punctuation and spaces entirely.

    An exclusion list is only as good as its matcher. The split file says
    ``'disney+'`` and the knowledge base says ``'Disney'``; exact matching after
    suffix-stripping calls those two different services and indexes the annotated
    clauses of a service the model is about to be evaluated on. Squashing makes
    them the same string, along with ``brax.me``/``braxme`` and
    ``crain's chicago business``/``crains chicago business``.
    """
    return _NON_ALNUM.sub("", _normalize_service_name(name))


def _domain_core(name: str) -> str:
    """The second-to-last dotted label, or "" if *name* has no dot.

    A third of this corpus names services by hostname -- ``www.netflix.com``,
    ``policy.pinterest.com``, ``200_washingtonpost.com`` -- while the splits name
    the same services ``netflix``, ``pinterest``, ``washington post``. Squashing
    punctuation does not close that gap, because the host has extra labels rather
    than different punctuation.

    Second-to-last rather than "strip www. and the TLD" because it is the rule that
    gets the awkward cases right in both directions. It reduces
    ``d1e1zkmrelw7ap.cloudfront.net`` to ``cloudfront``, which correctly does *not*
    match the evaluation service ``pcloud``, and ``thunder.free-signal.com`` to
    ``freesignal``, which correctly does not match ``signal``. Applied to reverse-DNS
    Android package ids it lands on the vendor label, so ``com.creditkarma.mobile``
    reduces to ``creditkarma`` and is excluded, while
    ``com.andrewshu.android.reddit`` -- a third-party client, not Reddit -- reduces
    to ``android`` and is not.
    """
    n = _DATASET_PREFIX.sub("", _normalize_service_name(name))
    parts = [p for p in n.split(".") if p]
    if len(parts) < 2:
        return ""
    return _NON_ALNUM.sub("", parts[-2])


def _finding_text(f: Finding) -> str:
    """Return the text representation used for embedding and BM25."""
    return f"{f.title} {f.explanation}"


# ---------------------------------------------------------------------------
# Build index
# ---------------------------------------------------------------------------


def build_index(
    findings: list[Finding],
    kb_name: str,
    exclusion_list: list[str] | None = None,
    embedder=None,
    data_dir: Path = Path("data"),
) -> Path:
    """Build FAISS + BM25 index and persist to disk.

    Parameters
    ----------
    findings : list[Finding]
        Source findings to index.
    kb_name : str
        Name for the knowledge base (becomes subdirectory).
    exclusion_list : list[str] | None
        Service names to exclude (normalized for comparison).
    embedder
        Object with ``encode(texts) -> np.ndarray``.  If *None* a default
        :class:`Embedder` is created.
    data_dir : Path
        Root data directory.  Index saved to ``data_dir/indices/{kb_name}/``.

    Returns
    -------
    Path
        Directory where index files were written.
    """
    if embedder is None:
        from src.rag_utils.embedder import Embedder
        embedder = Embedder()

    # --- Filter by exclusion list ----------------------------------------
    if exclusion_list:
        norm_exclusions = {_normalize_service_name(s) for s in exclusion_list}
        # Both the squashed name and its domain core, on both sides: the split may
        # hold the hostname ("mozilla.org") and the KB the bare name ("Mozilla"), or
        # the other way round ("netflix" vs "www.netflix.com").
        keys_exclusions: set[str] = set()
        for s in exclusion_list:
            keys_exclusions |= {_squash_service_name(s), _domain_core(s)}
        keys_exclusions.discard("")

        def _excluded(service_name: str) -> bool:
            if _normalize_service_name(service_name) in norm_exclusions:
                return True
            keys = {_squash_service_name(service_name), _domain_core(service_name)}
            keys.discard("")
            return bool(keys & keys_exclusions)

        findings = [f for f in findings if not _excluded(f.service_name)]

    # --- Prepare texts ---------------------------------------------------
    texts = [_finding_text(f) for f in findings]
    tokenized = [t.lower().split() for t in texts]

    # --- Build embeddings & FAISS index ----------------------------------
    embeddings = embedder.encode(texts)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # --- Build BM25 index ------------------------------------------------
    bm25 = BM25Okapi(tokenized)

    # --- Prepare metadata ------------------------------------------------
    metadata = []
    for f, text in zip(findings, texts):
        metadata.append({
            "finding_id": f.finding_id,
            "service_name": f.service_name,
            "title": f.title,
            "text": text,
        })

    # --- Save to disk ----------------------------------------------------
    out_dir = Path(data_dir) / "indices" / kb_name
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / "index.faiss"))

    with open(out_dir / "bm25.pkl", "wb") as fh:
        pickle.dump(bm25, fh)

    with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for rec in metadata:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    config = {
        "kb_name": kb_name,
        "n_items": len(findings),
        "embedding_dim": dim,
        "embedding_model": getattr(embedder, "_model_name", "unknown"),
        "exclusion_list": exclusion_list or [],
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.dump(config, fh, default_flow_style=False)

    return out_dir


# ---------------------------------------------------------------------------
# Load index
# ---------------------------------------------------------------------------


def load_index(
    kb_name: str,
    data_dir: Path = Path("data"),
) -> tuple[faiss.Index, BM25Okapi, list[dict]]:
    """Load a previously built index from disk.

    Returns
    -------
    tuple[faiss.Index, BM25Okapi, list[dict]]
        (FAISS index, BM25 index, metadata list).
    """
    idx_dir = Path(data_dir) / "indices" / kb_name

    faiss_index = faiss.read_index(str(idx_dir / "index.faiss"))

    with open(idx_dir / "bm25.pkl", "rb") as fh:
        bm25 = pickle.load(fh)

    metadata = []
    with open(idx_dir / "metadata.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                metadata.append(json.loads(line))

    return faiss_index, bm25, metadata
