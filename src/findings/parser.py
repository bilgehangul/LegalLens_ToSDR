"""LLM output parser with retry logic for finding extraction.

Parses raw JSON output from LLMs into validated Finding objects.
On parse failure, calls a repair prompt function and retries once.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Protocol

from src.utils.schema import Finding

logger = logging.getLogger(__name__)


class ModelProvider(Protocol):
    """Minimal model interface for repair calls."""

    def generate(self, prompt: str, **kwargs: Any) -> str: ...


def parse_findings(
    raw_output: str,
    model: ModelProvider,
    context: dict[str, Any],
    repair_prompt_fn: Callable[[str, str], str],
) -> tuple[list[Finding], list[dict[str, Any]]]:
    """Parse LLM output into validated Finding objects with one retry.

    Args:
        raw_output: Raw JSON string from LLM.
        model: Model provider for repair calls.
        context: Dict with doc_id, service_name, pipeline, etc. to merge.
        repair_prompt_fn: Callable(raw_output, error_str) -> repair prompt.

    Returns:
        Tuple of (list of Finding objects, list of failure records).
    """
    findings, error = _try_parse(raw_output, context)
    if findings is not None:
        return findings, []

    # Retry with repair prompt
    logger.warning("First parse failed (%s), attempting repair", error)
    repair_prompt = repair_prompt_fn(raw_output, str(error))
    repaired_output = model.generate(repair_prompt)

    findings, error2 = _try_parse(repaired_output, context)
    if findings is not None:
        return findings, []

    # Total failure
    logger.error("Repair parse also failed: %s", error2)
    failure_record = {
        "raw_output": raw_output,
        "error": str(error2),
        "context": context,
    }
    return [], [failure_record]


def _try_parse(
    raw_output: str, context: dict[str, Any]
) -> tuple[list[Finding] | None, str | None]:
    """Attempt to parse raw_output into Finding objects.

    Returns (findings, None) on success or (None, error_string) on failure.
    """
    try:
        data = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError) as exc:
        return None, str(exc)

    findings_list = data if isinstance(data, list) else data.get("findings", [])
    if not isinstance(findings_list, list):
        return None, "Expected 'findings' array in JSON output"

    try:
        findings = []
        for item in findings_list:
            merged = {**item, **context}
            findings.append(Finding(**merged))
        return findings, None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)
