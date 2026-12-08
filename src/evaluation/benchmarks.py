"""Academic and real-world benchmark runners for Legal Lens evaluation.

Provides:
    evaluate_opp115: Compute topic F1 on OPP-115 test split.
    evaluate_claudette: Compute judgment accuracy and kappa on CLAUDETTE test split.
    evaluate_realworld: Evaluate on real-world ToS;DR services filtered by min point count.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.metrics import compute_metrics, compute_topic_f1
from src.utils.schema import Finding

logger = logging.getLogger(__name__)


def _findings_from_parquet(path: Path) -> list[Finding]:
    """Load findings from a Parquet file, tolerating missing optional fields."""
    df = pd.read_parquet(path)
    findings = []
    for _, row in df.iterrows():
        data = row.to_dict()
        # Fill optional fields with defaults if missing
        data.setdefault("pipeline", "ground_truth")
        data.setdefault("model", "human")
        data.setdefault("prompt_version", "v1")
        data.setdefault("run_id", "gt-run")
        data.setdefault("timestamp", "2024-01-01T00:00:00Z")
        data.setdefault("doc_id", data.get("doc_id", "unknown"))
        data.setdefault("service_name", data.get("service_name", "unknown"))
        data.setdefault("document_type", data.get("document_type", "terms_of_service"))
        data.setdefault("title", data.get("title", ""))
        data.setdefault("topic", data.get("topic", "other"))
        data.setdefault("judgment", data.get("judgment", "neutral"))
        data.setdefault("severity_score", data.get("severity_score", 50))
        data.setdefault("explanation", data.get("explanation", ""))
        data.setdefault("evidence_quote", data.get("evidence_quote", ""))
        findings.append(Finding(**data))
    return findings


def evaluate_opp115(
    predictions: list[Finding],
    split_path: Path,
) -> dict:
    """Evaluate on OPP-115 test split for topic classification.

    Parameters
    ----------
    predictions : generated findings with topic labels
    split_path : path to OPP-115 test parquet (must have 'topic' column)

    Returns
    -------
    dict with topic_f1_macro and per-topic details
    """
    df = pd.read_parquet(split_path)
    gt_topics = df["topic"].tolist()

    # Use prediction topics in order (truncate/pad to match GT length)
    gen_topics = [f.topic for f in predictions]

    # Align lengths
    min_len = min(len(gt_topics), len(gen_topics))
    gt_topics = gt_topics[:min_len]
    gen_topics = gen_topics[:min_len]

    topic_f1 = compute_topic_f1(gt_topics, gen_topics)

    return {
        "topic_f1_macro": topic_f1,
        "n_gt": len(gt_topics),
        "n_predictions": len(predictions),
        "n_evaluated": min_len,
    }


def evaluate_claudette(
    predictions: list[Finding],
    split_path: Path,
    matcher: Any,
    threshold: float = 0.5,
) -> dict:
    """Evaluate on CLAUDETTE test split for judgment accuracy and agreement.

    Parameters
    ----------
    predictions : generated findings
    split_path : path to CLAUDETTE test parquet
    matcher : FindingMatcher instance
    threshold : matching threshold

    Returns
    -------
    dict with judgment_accuracy, cohen_kappa, and match statistics
    """
    from sklearn.metrics import accuracy_score, cohen_kappa_score as sk_kappa

    gt_findings = _findings_from_parquet(split_path)
    matched = matcher.match_findings(gt_findings, predictions, threshold)

    if not matched:
        return {
            "judgment_accuracy": 0.0,
            "cohen_kappa": 0.0,
            "n_gt": len(gt_findings),
            "n_predictions": len(predictions),
            "n_matched": 0,
        }

    gt_judgments = [gt.judgment for gt, _, _ in matched]
    gen_judgments = [gen.judgment for _, gen, _ in matched]

    accuracy = float(accuracy_score(gt_judgments, gen_judgments))

    if len(matched) >= 2 and len(set(gt_judgments)) > 1:
        kappa = float(sk_kappa(gt_judgments, gen_judgments))
    else:
        kappa = 0.0

    return {
        "judgment_accuracy": accuracy,
        "cohen_kappa": kappa,
        "n_gt": len(gt_findings),
        "n_predictions": len(predictions),
        "n_matched": len(matched),
    }


def evaluate_realworld(
    predictions: list[Finding],
    tosdr_data: dict[str, list[Finding]],
    min_points: int = 15,
    matcher: Any | None = None,
    threshold: float = 0.5,
) -> dict:
    """Evaluate on real-world ToS;DR services filtered by minimum point count.

    Parameters
    ----------
    predictions : generated findings
    tosdr_data : dict of service_name -> list of ToS;DR findings (ground truth)
    min_points : minimum number of ToS;DR findings to include a service
    matcher : FindingMatcher instance (if None, only computes coverage stats)
    threshold : matching threshold

    Returns
    -------
    dict with per_service and aggregate metrics
    """
    # Filter services by minimum point count
    eligible_services = {
        svc: findings for svc, findings in tosdr_data.items()
        if len(findings) >= min_points
    }

    logger.info(
        "Real-world eval: %d/%d services meet min_points=%d",
        len(eligible_services), len(tosdr_data), min_points,
    )

    per_service: dict[str, dict] = {}
    all_matched = []
    all_gt = []
    all_gen = []

    for svc, gt_findings in eligible_services.items():
        # Filter predictions for this service
        svc_preds = [f for f in predictions if f.service_name == svc]

        if matcher is not None and svc_preds:
            matched = matcher.match_findings(gt_findings, svc_preds, threshold)
            metrics = compute_metrics(matched, gt_findings, svc_preds)
            all_matched.extend(matched)
        else:
            metrics = {
                "finding_recall": 0.0,
                "finding_precision": 0.0,
                "n_gt": len(gt_findings),
                "n_gen": len(svc_preds),
                "n_matched": 0,
            }

        per_service[svc] = metrics
        all_gt.extend(gt_findings)
        all_gen.extend(svc_preds)

    # Aggregate metrics
    if matcher is not None and all_matched:
        aggregate = compute_metrics(all_matched, all_gt, all_gen)
    else:
        aggregate = {
            "finding_recall": 0.0,
            "finding_precision": 0.0,
            "n_gt": len(all_gt),
            "n_gen": len(all_gen),
            "n_matched": 0,
        }

    aggregate["n_services_evaluated"] = len(eligible_services)
    aggregate["n_services_total"] = len(tosdr_data)

    return {
        "per_service": per_service,
        "aggregate": aggregate,
    }
