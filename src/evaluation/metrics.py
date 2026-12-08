"""All metric computation functions for Legal Lens evaluation.

Computes 8 core metrics from matched finding pairs:
1. finding_recall
2. finding_precision
3. judgment_accuracy
4. cohen_kappa
5. severity_spearman_rho (+ p-value)
6. topic_f1_macro
7. quote_containment
8. grade_agreement (accuracy + weighted kappa)
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from src.utils.schema import Finding


# ---------------------------------------------------------------------------
# Grade ordinal mapping for weighted kappa
# ---------------------------------------------------------------------------
_GRADE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}


def compute_metrics(
    matched_pairs: list[tuple[Finding, Finding, float]],
    all_gt: list[Finding],
    all_gen: list[Finding],
) -> dict:
    """Compute all core metrics from matched pairs.

    Parameters
    ----------
    matched_pairs : list of (gt_finding, gen_finding, score)
    all_gt : all ground truth findings
    all_gen : all generated findings

    Returns
    -------
    dict with metric name -> value
    """
    n_gt = len(all_gt)
    n_gen = len(all_gen)
    n_matched = len(matched_pairs)

    # Unique GT and gen findings that were matched
    matched_gt_ids = {f.finding_id for f, _, _ in matched_pairs}
    matched_gen_ids = {f.finding_id for _, f, _ in matched_pairs}
    n_gt_matched = len(matched_gt_ids)
    n_gen_matched = len(matched_gen_ids)

    # Recall and Precision
    finding_recall = n_gt_matched / n_gt if n_gt > 0 else 0.0
    finding_precision = n_gen_matched / n_gen if n_gen > 0 else 0.0

    # Judgment metrics
    if n_matched >= 1:
        gt_judgments = [gt.judgment for gt, _, _ in matched_pairs]
        gen_judgments = [gen.judgment for _, gen, _ in matched_pairs]
        judgment_accuracy = float(accuracy_score(gt_judgments, gen_judgments))
        if n_matched >= 2 and len(set(gt_judgments)) > 1:
            kappa = float(cohen_kappa_score(gt_judgments, gen_judgments))
        else:
            kappa = 0.0
    else:
        judgment_accuracy = 0.0
        kappa = 0.0

    # Severity Spearman rho
    if n_matched >= 2:
        gt_sevs = [gt.severity_score for gt, _, _ in matched_pairs]
        gen_sevs = [gen.severity_score for _, gen, _ in matched_pairs]
        if len(set(gt_sevs)) > 1 and len(set(gen_sevs)) > 1:
            rho, p_value = stats.spearmanr(gt_sevs, gen_sevs)
            severity_rho = float(rho) if not np.isnan(rho) else 0.0
            severity_p = float(p_value) if not np.isnan(p_value) else 1.0
        else:
            severity_rho = 0.0
            severity_p = 1.0
    else:
        severity_rho = 0.0
        severity_p = 1.0

    # Quote containment
    if n_matched > 0:
        verified_count = sum(
            1 for _, gen, _ in matched_pairs if gen.quote_verified
        )
        quote_containment = verified_count / n_matched
    else:
        quote_containment = 0.0

    return {
        "finding_recall": finding_recall,
        "finding_precision": finding_precision,
        "judgment_accuracy": judgment_accuracy,
        "cohen_kappa": kappa,
        "severity_spearman_rho": severity_rho,
        "severity_p_value": severity_p,
        "quote_containment": quote_containment,
        "n_gt": n_gt,
        "n_gen": n_gen,
        "n_matched": n_matched,
    }


def compute_topic_f1(gt_topics: list[str], gen_topics: list[str]) -> float:
    """Compute macro F1 on topic labels.

    Parameters
    ----------
    gt_topics : ground truth topic labels
    gen_topics : generated topic labels (must be same length)

    Returns
    -------
    float : macro F1 score
    """
    if not gt_topics or not gen_topics:
        return 0.0
    return float(f1_score(gt_topics, gen_topics, average="macro", zero_division=0))


def compute_grade_agreement(
    gt_grades: list[str],
    gen_grades: list[str],
) -> dict:
    """Compute grade agreement metrics.

    Parameters
    ----------
    gt_grades : ground truth grades (A-F)
    gen_grades : generated grades (A-F)

    Returns
    -------
    dict with accuracy and weighted_kappa
    """
    if not gt_grades or not gen_grades:
        return {"accuracy": 0.0, "weighted_kappa": 0.0}

    accuracy = float(accuracy_score(gt_grades, gen_grades))

    if len(gt_grades) >= 2 and len(set(gt_grades + gen_grades)) > 1:
        # Map to ordinal for weighted kappa
        all_labels = sorted(set(gt_grades + gen_grades))
        kappa = float(cohen_kappa_score(
            gt_grades, gen_grades, weights="linear",
            labels=all_labels,
        ))
    else:
        kappa = 0.0 if gt_grades != gen_grades else 1.0

    return {"accuracy": accuracy, "weighted_kappa": kappa}
