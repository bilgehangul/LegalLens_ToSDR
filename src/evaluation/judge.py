"""LLM-as-judge evaluation with 1-5 holistic rubric and multi-provider agreement.

Provides:
    JUDGE_PROMPT_V1: Template for reference-based evaluation.
    JudgeEvaluator: Scores explanation quality 1-5 using an LLM.
    evaluate_batch_multiprovider: Cross-validates two+ providers, reports inter-judge kappa.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sklearn.metrics import cohen_kappa_score

from src.utils.schema import Finding

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Judge prompt template (holistic 1-5 rubric, reference-based)
# ---------------------------------------------------------------------------
JUDGE_PROMPT_V1 = """You are an expert legal analyst evaluating the quality of a generated privacy policy finding against a ground truth reference.

## Ground Truth Finding
**Title:** {gt_title}
**Judgment:** {gt_judgment}
**Explanation:** {gt_explanation}

## Generated Finding
**Title:** {gen_title}
**Judgment:** {gen_judgment}
**Explanation:** {gen_explanation}

## Scoring Rubric (1-5)
1 = Nonsensical: The generated finding is irrelevant, incoherent, or contradicts the ground truth.
2 = Vague: The finding vaguely relates to the same topic but misses key concerns or is misleading.
3 = Correct but generic: Identifies the right issue but explanation is generic, lacking specificity.
4 = Clear and specific: Accurately captures the concern with clear, specific language.
5 = Expert-quality: Precise legal language, captures all nuances of the ground truth concern.

## Instructions
Evaluate how well the generated finding captures the same concern as the ground truth.
Respond with ONLY a JSON object: {{"score": <int 1-5>, "rationale": "<brief explanation>"}}
"""

_REPAIR_PROMPT = """Your previous response was not valid JSON. Please respond with ONLY a JSON object in this exact format:
{{"score": <int 1-5>, "rationale": "<brief explanation>"}}
"""


# ---------------------------------------------------------------------------
# JudgeEvaluator
# ---------------------------------------------------------------------------
class JudgeEvaluator:
    """Scores explanation quality 1-5 using an LLM with a holistic rubric.

    Parameters
    ----------
    model_provider : object with generate(prompt: str) -> str, or None
        If None, judge is disabled and evaluate_finding returns score=None.
    rubric_version : str
        Rubric version identifier (default "v1").
    """

    def __init__(
        self,
        model_provider: Any | None = None,
        rubric_version: str = "v1",
    ) -> None:
        self._model = model_provider
        self._rubric_version = rubric_version

    def evaluate_finding(self, gt: Finding, gen: Finding) -> dict:
        """Score a single generated finding against ground truth.

        Returns dict with keys: score (int 1-5 or None), rationale (str).
        On parse failure after retry, includes 'error' key.
        """
        if self._model is None:
            return {"score": None, "rationale": "judge_disabled"}

        prompt = JUDGE_PROMPT_V1.format(
            gt_title=gt.title,
            gt_judgment=gt.judgment,
            gt_explanation=gt.explanation,
            gen_title=gen.title,
            gen_judgment=gen.judgment,
            gen_explanation=gen.explanation,
        )

        # First attempt
        raw = self._model.generate(prompt)
        result = self._parse_response(raw)
        if result is not None:
            return result

        # Retry with repair prompt
        logger.warning("Judge parse failure, retrying with repair prompt")
        raw_retry = self._model.generate(_REPAIR_PROMPT)
        result = self._parse_response(raw_retry)
        if result is not None:
            return result

        # Both attempts failed
        logger.error("Judge parse failure after retry: %s", raw[:200])
        return {
            "score": None,
            "rationale": "parse_failure",
            "error": f"Could not parse judge response: {raw[:200]}",
        }

    def evaluate_batch(
        self, matched_pairs: list[tuple[Finding, Finding, float]],
    ) -> list[dict]:
        """Evaluate all matched pairs, return list of judge results."""
        results = []
        for gt, gen, _score in matched_pairs:
            results.append(self.evaluate_finding(gt, gen))
        return results

    @staticmethod
    def _parse_response(raw: str) -> dict | None:
        """Parse JSON response from model. Returns dict or None on failure."""
        try:
            data = json.loads(raw.strip())
            score = data.get("score")
            rationale = data.get("rationale", "")
            if isinstance(score, int) and 1 <= score <= 5:
                return {"score": score, "rationale": str(rationale)}
            return None
        except (json.JSONDecodeError, AttributeError, TypeError):
            return None


# ---------------------------------------------------------------------------
# Multi-provider cross-validation
# ---------------------------------------------------------------------------
def evaluate_batch_multiprovider(
    matched_pairs: list[tuple[Finding, Finding, float]],
    providers: list[dict],
) -> dict:
    """Cross-validate judge scores across multiple LLM providers.

    Parameters
    ----------
    matched_pairs : list of (gt_finding, gen_finding, match_score)
    providers : list of {"name": str, "model_provider": object}

    Returns
    -------
    dict with inter_judge_kappa, per_provider_scores, agreement_report
    """
    per_provider_scores: dict[str, list[dict]] = {}

    for provider_cfg in providers:
        name = provider_cfg["name"]
        model = provider_cfg["model_provider"]
        judge = JudgeEvaluator(model_provider=model)
        scores = judge.evaluate_batch(matched_pairs)
        per_provider_scores[name] = scores

    provider_names = list(per_provider_scores.keys())

    if len(provider_names) < 2:
        return {
            "inter_judge_kappa": None,
            "per_provider_scores": per_provider_scores,
            "agreement_report": {
                "n_findings": len(matched_pairs),
                "note": "Only one provider; inter-judge agreement not computed.",
                "provider_names": provider_names,
            },
        }

    # Compute inter-judge agreement between first two providers
    scores_a = [r["score"] for r in per_provider_scores[provider_names[0]]]
    scores_b = [r["score"] for r in per_provider_scores[provider_names[1]]]

    # Filter out None scores (parse failures)
    valid_pairs = [
        (a, b) for a, b in zip(scores_a, scores_b)
        if a is not None and b is not None
    ]

    if len(valid_pairs) < 2:
        kappa = 0.0
    else:
        valid_a, valid_b = zip(*valid_pairs)
        kappa = float(cohen_kappa_score(
            list(valid_a), list(valid_b),
            labels=[1, 2, 3, 4, 5],
        ))

    # Agreement stats
    n_agreed_exact = sum(1 for a, b in valid_pairs if a == b)
    n_agreed_within_1 = sum(1 for a, b in valid_pairs if abs(a - b) <= 1)
    n_valid = len(valid_pairs)

    return {
        "inter_judge_kappa": kappa,
        "per_provider_scores": per_provider_scores,
        "agreement_report": {
            "n_findings": len(matched_pairs),
            "n_valid": n_valid,
            "n_agreed_exact": n_agreed_exact,
            "pct_agreed_within_1": n_agreed_within_1 / n_valid if n_valid > 0 else 0.0,
            "provider_names": provider_names,
        },
    }
