"""Service-level aggregation of findings with A-F grading.

Groups findings by (doc_id, service_name, document_type) and produces
ServiceSummary objects with judgment counts and a letter grade.
"""

from __future__ import annotations

from itertools import groupby
from operator import attrgetter

from src.utils.schema import Finding, ServiceSummary

# Judgment ratio weights for grade score calculation.
# Calibrated against 451 ToS;DR services (kappa=0.787, acc=72.3%).
# Score = 100 * (good_ratio * 1.0 + neutral_ratio * 0.5
#                - bad_ratio * 0.5 - blocker_ratio * 1.5), clamped 0-100.
_RATIO_WEIGHTS: dict[str, float] = {
    "good": 1.0,
    "neutral": 0.5,
    "bad": -0.5,
    "blocker": -1.5,
}

# Grade boundaries: (min_score, letter)
# Calibrated to reproduce ToS;DR A-E distribution.
_GRADE_MAP: list[tuple[int, str]] = [
    (75, "A"),
    (55, "B"),
    (35, "C"),
    (18, "D"),
    (0, "E"),
]


def _compute_grade_score(findings: list[Finding]) -> int:
    """Compute grade score 0-100 from judgment ratio distribution.

    Uses the ratio of each judgment type (not raw severity) so the score
    is independent of how many findings were generated. Weights were
    calibrated against ToS;DR service ratings via grid search.
    """
    if not findings:
        return 100

    n = len(findings)
    counts: dict[str, int] = {"good": 0, "bad": 0, "neutral": 0, "blocker": 0}
    for f in findings:
        if f.judgment in counts:
            counts[f.judgment] += 1

    score = 100.0 * sum(
        (counts[j] / n) * w for j, w in _RATIO_WEIGHTS.items()
    )
    return max(0, min(100, int(score)))


def _score_to_grade(score: int) -> str:
    """Map numeric score to letter grade."""
    for min_score, letter in _GRADE_MAP:
        if score >= min_score:
            return letter
    return "E"


def aggregate_findings(
    findings: list[Finding],
    run_id: str,
) -> list[ServiceSummary]:
    """Aggregate findings into per-service summaries with grading.

    Groups by (doc_id, service_name, document_type) and computes:
    - Judgment counts (n_bad, n_blocker, n_neutral, n_good)
    - Grade score (0-100) from weighted severity distribution
    - Letter grade (A-F)

    Args:
        findings: List of Finding objects (should be post-dedup).
        run_id: Run identifier.

    Returns:
        List of ServiceSummary objects.
    """
    if not findings:
        return []

    def key_fn(f: Finding) -> tuple[str, str, str]:
        return (f.doc_id, f.service_name, f.document_type)

    sorted_findings = sorted(findings, key=key_fn)
    summaries: list[ServiceSummary] = []

    for (doc_id, service_name, document_type), group in groupby(
        sorted_findings, key=key_fn
    ):
        group_list = list(group)
        n_bad = sum(1 for f in group_list if f.judgment == "bad")
        n_blocker = sum(1 for f in group_list if f.judgment == "blocker")
        n_neutral = sum(1 for f in group_list if f.judgment == "neutral")
        n_good = sum(1 for f in group_list if f.judgment == "good")
        grade_score = _compute_grade_score(group_list)

        summaries.append(
            ServiceSummary(
                doc_id=doc_id,
                service_name=service_name,
                document_type=document_type,
                grade=_score_to_grade(grade_score),
                grade_score=grade_score,
                n_findings=len(group_list),
                n_bad=n_bad,
                n_blocker=n_blocker,
                n_neutral=n_neutral,
                n_good=n_good,
                findings=group_list,
                run_id=run_id,
            )
        )

    return summaries
