"""Evaluation engine for Legal Lens.

Provides semantic finding matching, threshold calibration, metric computation,
LLM-as-judge evaluation, benchmark runners, and statistical significance testing.
"""

from src.evaluation.benchmarks import evaluate_claudette, evaluate_opp115, evaluate_realworld
from src.evaluation.calibration import calibrate_threshold, generate_calibration_pairs
from src.evaluation.judge import JUDGE_PROMPT_V1, JudgeEvaluator, evaluate_batch_multiprovider
from src.evaluation.matcher import FindingMatcher, MatchScore, match_findings
from src.evaluation.metrics import (
    compute_grade_agreement,
    compute_metrics,
    compute_topic_f1,
)
from src.evaluation.significance import paired_bootstrap_test

__all__ = [
    "FindingMatcher",
    "MatchScore",
    "match_findings",
    "generate_calibration_pairs",
    "calibrate_threshold",
    "compute_metrics",
    "compute_topic_f1",
    "compute_grade_agreement",
    "JudgeEvaluator",
    "JUDGE_PROMPT_V1",
    "evaluate_batch_multiprovider",
    "evaluate_opp115",
    "evaluate_claudette",
    "evaluate_realworld",
    "paired_bootstrap_test",
]
