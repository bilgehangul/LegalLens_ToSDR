"""Multi-signal semantic finding matcher with one-to-many matching.

Scores pairs of findings using weighted combination of:
- Embedding cosine similarity (title + explanation)
- Keyword overlap (Jaccard)
- Severity proximity (1 - |diff|/100)

Judgment is intentionally excluded from matching weights to avoid circularity
(using judgment agreement to select matches would inflate judgment_accuracy).
Judgment metrics are computed post-hoc on the semantically matched pairs.

Greedy one-to-many assignment: one GT finding can match multiple generated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from src.utils.schema import Finding


# ---------------------------------------------------------------------------
# Stopwords for keyword extraction (minimal, domain-aware)
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "shall should may might can could of in to for on with at by from as into "
    "through during before after above below between out off over under again "
    "further then once here there when where why how all both each few more most "
    "other some such no nor not only own same so than too very and but if or "
    "because until while about against that this these those it its they them "
    "their he she his her we you your".split()
)


# ---------------------------------------------------------------------------
# Default weights
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, float] = {
    "embedding": 0.65,
    "judgment": 0.00,
    "keyword": 0.25,
    "severity": 0.10,
}


# ---------------------------------------------------------------------------
# Embedder protocol (duck-typed)
# ---------------------------------------------------------------------------
class EmbedderLike(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# MatchScore
# ---------------------------------------------------------------------------
@dataclass
class MatchScore:
    """Stores individual signal scores and computes weighted combination."""

    embedding_sim: float = 0.0
    judgment_match: float = 0.0
    keyword_overlap: float = 0.0
    severity_proximity: float = 0.0

    def combined(self, weights: dict[str, float] | None = None) -> float:
        """Return weighted combination of all signals."""
        w = weights or DEFAULT_WEIGHTS
        return (
            w["embedding"] * self.embedding_sim
            + w["judgment"] * self.judgment_match
            + w["keyword"] * self.keyword_overlap
            + w["severity"] * self.severity_proximity
        )


# ---------------------------------------------------------------------------
# FindingMatcher
# ---------------------------------------------------------------------------
class FindingMatcher:
    """Multi-signal semantic finding matcher.

    Parameters
    ----------
    embedder : object with encode(list[str]) -> np.ndarray
        Embedding provider. If None, creates Embedder with legal-bert config.
    weights : dict
        Signal weights for combined score.
    """

    def __init__(
        self,
        embedder: Any | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        if embedder is None:
            from src.rag_utils.embedder import Embedder
            embedder = Embedder.get_or_create("configs/embedding/legal_bert.yaml")
        self._embedder = embedder
        self._weights = weights or DEFAULT_WEIGHTS

    @staticmethod
    def _extract_keywords(text: str) -> set[str]:
        """Extract lowercase keywords, filtering stopwords."""
        tokens = text.lower().split()
        return {t.strip(".,;:!?()[]{}\"'") for t in tokens} - _STOPWORDS - {""}

    @staticmethod
    def _finding_text(f: Finding) -> str:
        """Combine title and explanation for embedding."""
        return f"{f.title}. {f.explanation}"

    def score_pair(self, finding_a: Finding, finding_b: Finding) -> MatchScore:
        """Compute all 4 signal scores between two findings."""
        # Embedding similarity
        texts = [self._finding_text(finding_a), self._finding_text(finding_b)]
        vecs = self._embedder.encode(texts)
        # Cosine similarity (vectors may or may not be normalized)
        norm_a = np.linalg.norm(vecs[0])
        norm_b = np.linalg.norm(vecs[1])
        if norm_a > 0 and norm_b > 0:
            emb_sim = float(np.dot(vecs[0], vecs[1]) / (norm_a * norm_b))
        else:
            emb_sim = 0.0
        # Clamp to [0, 1]
        emb_sim = max(0.0, min(1.0, emb_sim))

        # Judgment match
        judgment_match = 1.0 if finding_a.judgment == finding_b.judgment else 0.0

        # Keyword overlap (Jaccard)
        kw_a = self._extract_keywords(f"{finding_a.title} {finding_a.explanation}")
        kw_b = self._extract_keywords(f"{finding_b.title} {finding_b.explanation}")
        if kw_a or kw_b:
            keyword_overlap = len(kw_a & kw_b) / len(kw_a | kw_b)
        else:
            keyword_overlap = 0.0

        # Severity proximity
        severity_proximity = 1.0 - abs(finding_a.severity_score - finding_b.severity_score) / 100.0

        return MatchScore(
            embedding_sim=emb_sim,
            judgment_match=judgment_match,
            keyword_overlap=keyword_overlap,
            severity_proximity=severity_proximity,
        )

    def compute_pairwise_scores(
        self, gt: list[Finding], gen: list[Finding],
    ) -> np.ndarray:
        """Return (len_gt, len_gen) matrix of combined scores.

        Batch-encodes all texts up front to avoid O(n²) encoder calls.
        """
        n_gt, n_gen = len(gt), len(gen)
        if n_gt == 0 or n_gen == 0:
            return np.zeros((n_gt, n_gen), dtype=np.float32)

        wt = self._weights

        # --- Batch encode all texts in one shot ---
        gt_texts = [self._finding_text(f) for f in gt]
        gen_texts = [self._finding_text(f) for f in gen]
        all_vecs = self._embedder.encode(gt_texts + gen_texts).astype(np.float32)
        gt_vecs = all_vecs[:n_gt]
        gen_vecs = all_vecs[n_gt:]

        # Cosine similarity matrix  (n_gt, n_gen)
        gt_norms = np.linalg.norm(gt_vecs, axis=1, keepdims=True).clip(min=1e-9)
        gen_norms = np.linalg.norm(gen_vecs, axis=1, keepdims=True).clip(min=1e-9)
        emb_sim = np.clip(
            (gt_vecs / gt_norms) @ (gen_vecs / gen_norms).T, 0.0, 1.0
        )  # (n_gt, n_gen)

        # --- Judgment match matrix ---
        if wt.get("judgment", 0.0) > 0:
            gt_j = np.array([f.judgment for f in gt])
            gen_j = np.array([f.judgment for f in gen])
            judgment_mat = (gt_j[:, None] == gen_j[None, :]).astype(np.float32)
        else:
            judgment_mat = np.zeros((n_gt, n_gen), dtype=np.float32)

        # --- Severity proximity matrix ---
        gt_sev = np.array([f.severity_score for f in gt], dtype=np.float32)
        gen_sev = np.array([f.severity_score for f in gen], dtype=np.float32)
        severity_mat = 1.0 - np.abs(gt_sev[:, None] - gen_sev[None, :]) / 100.0

        # --- Keyword overlap: vectorised Jaccard via binary vocab matrix ---
        gt_kw = [self._extract_keywords(f"{f.title} {f.explanation}") for f in gt]
        gen_kw = [self._extract_keywords(f"{f.title} {f.explanation}") for f in gen]
        vocab = {tok: idx for idx, tok in enumerate(
            sorted({tok for kw in gt_kw + gen_kw for tok in kw})
        )}
        v = len(vocab)
        if v > 0:
            gt_bin = np.zeros((n_gt, v), dtype=np.float32)
            gen_bin = np.zeros((n_gen, v), dtype=np.float32)
            for i, kw in enumerate(gt_kw):
                for tok in kw:
                    gt_bin[i, vocab[tok]] = 1.0
            for j, kw in enumerate(gen_kw):
                for tok in kw:
                    gen_bin[j, vocab[tok]] = 1.0
            intersection = gt_bin @ gen_bin.T          # (n_gt, n_gen)
            union = (gt_bin.sum(axis=1, keepdims=True)
                     + gen_bin.sum(axis=1, keepdims=True).T
                     - intersection).clip(min=1e-9)
            keyword_mat = (intersection / union).astype(np.float32)
        else:
            keyword_mat = np.zeros((n_gt, n_gen), dtype=np.float32)

        scores = (
            wt.get("embedding", 0.65) * emb_sim
            + wt.get("judgment", 0.00) * judgment_mat
            + wt.get("keyword", 0.25) * keyword_mat
            + wt.get("severity", 0.10) * severity_mat
        ).astype(np.float32)
        return scores

    def match_findings(
        self,
        gt: list[Finding],
        gen: list[Finding],
        threshold: float,
    ) -> list[tuple[Finding, Finding, float]]:
        """Greedy one-to-many matching.

        For each GT finding, find all generated findings above threshold
        (sorted by score descending). A generated finding can only match
        one GT finding (the highest-scoring one).

        Returns list of (gt_finding, gen_finding, score) tuples.
        """
        if not gt or not gen:
            return []

        scores = self.compute_pairwise_scores(gt, gen)
        matches: list[tuple[Finding, Finding, float]] = []
        matched_gen: set[int] = set()

        # Process GT findings: for each, collect all gen above threshold
        # Sort GT by max score descending to prioritize strongest matches
        gt_order = sorted(
            range(len(gt)),
            key=lambda i: float(scores[i].max()),
            reverse=True,
        )

        for i in gt_order:
            # Get gen indices above threshold, sorted by score desc
            gen_scores = [(j, float(scores[i, j])) for j in range(len(gen))
                          if j not in matched_gen and scores[i, j] >= threshold]
            gen_scores.sort(key=lambda x: x[1], reverse=True)

            for j, sc in gen_scores:
                matches.append((gt[i], gen[j], sc))
                matched_gen.add(j)

        return matches


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def match_findings(
    gt: list[Finding],
    gen: list[Finding],
    threshold: float,
    embedder: Any | None = None,
    weights: dict[str, float] | None = None,
) -> list[tuple[Finding, Finding, float]]:
    """Convenience wrapper around FindingMatcher.match_findings."""
    matcher = FindingMatcher(embedder=embedder, weights=weights)
    return matcher.match_findings(gt, gen, threshold)
