"""Auto-pair generation and PR curve threshold calibration.

Generates positive/negative finding pairs from service data and
selects the match threshold at max F1 using precision-recall analysis.
"""

from __future__ import annotations

import itertools
import random
from typing import Callable

from src.utils.schema import Finding


def _title_jaccard(a: str, b: str) -> float:
    """Jaccard similarity of lowercased title tokens."""
    tokens_a = set(a.lower().split())
    tokens_b = set(b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def generate_calibration_pairs(
    services: dict[str, list[Finding]],
    n_positive: int = 500,
    n_negative: int = 500,
    title_sim_threshold: float = 0.6,
    min_pairs_per_service: int = 3,
) -> list[tuple[Finding, Finding, int]]:
    """Generate positive and negative finding pairs for calibration.

    Positive pairs: same service, title Jaccard >= threshold.
    Negative pairs: random cross-service pairing.

    Returns list of (finding_a, finding_b, is_match) where is_match is 1 or 0.
    """
    positives: list[tuple[Finding, Finding, int]] = []
    negatives: list[tuple[Finding, Finding, int]] = []

    service_names = list(services.keys())

    # Generate positive pairs (intra-service, similar titles)
    for svc, findings in services.items():
        if len(positives) >= n_positive:
            break
        svc_pairs = 0
        for i, j in itertools.combinations(range(len(findings)), 2):
            if _title_jaccard(findings[i].title, findings[j].title) >= title_sim_threshold:
                positives.append((findings[i], findings[j], 1))
                svc_pairs += 1
                if len(positives) >= n_positive:
                    break

        # Ensure minimum pairs per service by relaxing threshold if needed
        if svc_pairs < min_pairs_per_service and len(findings) >= 2:
            # Add closest pairs even below threshold
            for i in range(min(min_pairs_per_service - svc_pairs, len(findings) - 1)):
                if i + 1 < len(findings):
                    positives.append((findings[i], findings[i + 1], 1))

    # Generate negative pairs (cross-service)
    if len(service_names) >= 2:
        all_findings_by_svc = [(svc, f) for svc, fs in services.items() for f in fs]
        attempts = 0
        while len(negatives) < n_negative and attempts < n_negative * 10:
            attempts += 1
            svc_a, f_a = random.choice(all_findings_by_svc)
            svc_b, f_b = random.choice(all_findings_by_svc)
            if svc_a != svc_b:
                negatives.append((f_a, f_b, 0))

    # Truncate to requested sizes
    positives = positives[:n_positive]
    negatives = negatives[:n_negative]

    return positives + negatives


def calibrate_threshold(
    pairs: list[tuple[Finding, Finding, int]],
    scorer_fn: Callable[[Finding, Finding], float],
) -> tuple[float, dict]:
    """Select match threshold at max F1 using precision-recall curve.

    Parameters
    ----------
    pairs : list of (finding_a, finding_b, is_match)
    scorer_fn : callable(finding_a, finding_b) -> float score

    Returns
    -------
    threshold : float
        Score threshold at maximum F1.
    report : dict
        Calibration report with threshold, best_f1, precision_at_threshold,
        recall_at_threshold, n_positive, n_negative.
    """
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    scores = np.array([scorer_fn(fa, fb) for fa, fb, _ in pairs])
    labels = np.array([label for _, _, label in pairs])

    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive

    if n_positive == 0 or n_negative == 0:
        return 0.5, {
            "threshold": 0.5,
            "best_f1": 0.0,
            "precision_at_threshold": 0.0,
            "recall_at_threshold": 0.0,
            "n_positive": n_positive,
            "n_negative": n_negative,
        }

    precision, recall, thresholds = precision_recall_curve(labels, scores)

    # F1 = 2 * P * R / (P + R), handle division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_scores = np.where(
            (precision + recall) > 0,
            2 * precision * recall / (precision + recall),
            0.0,
        )

    # precision_recall_curve returns len(thresholds) = len(precision) - 1
    # Last element of precision/recall is (1.0, 0.0) sentinel
    f1_scores = f1_scores[:-1]
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    return best_threshold, {
        "threshold": best_threshold,
        "best_f1": float(f1_scores[best_idx]),
        "precision_at_threshold": float(precision[best_idx]),
        "recall_at_threshold": float(recall[best_idx]),
        "n_positive": n_positive,
        "n_negative": n_negative,
    }
