"""Evidence quote verification.

Verifies that evidence quotes from findings appear (verbatim or near-verbatim) in the
source text the model was actually shown.

The v1 implementation slid a window of twice the quote's length across the source and
scored each window with ``token_set_ratio``. That rejects quotes which are byte-exact
substrings of the source: measured on a 587-candidate mock run where every quote had
been copied verbatim out of its chunk, it marked 9 of them unverified. The mechanism is
that once a single token differs -- a quote ending "privacy@example." where the source
reads "privacy@example.com" -- the token-set shortcut no longer applies, and the score
is then computed against a window carrying twice as many tokens as the quote, so the
surplus drags it under the threshold. A wider window scores *worse*, which is the wrong
direction for a similarity measure and is why the window grid never lined up.

``partial_ratio`` is the right tool here: it finds the best-matching span of the source
of the quote's own length, so the score does not depend on how much unrelated text
happens to sit around the match. It is not the more permissive choice -- fabricated
quotes, and text lifted from the prompt's own instructions, score 44-49 against a real
chunk, well under the 85 threshold.
"""

from __future__ import annotations

import re

from rapidfuzz.fuzz import partial_ratio

from src.utils.schema import Finding

_WS = re.compile(r"\s+")


def verify_quotes(
    findings: list[Finding],
    source_text: str,
    threshold: float = 85.0,
) -> list[Finding]:
    """Verify evidence quotes against source text.

    Args:
        findings: Objects carrying ``evidence_quote``. Duck-typed: anything with that
            attribute and ``model_copy`` works, which is how Stage A verifies
            ``Candidate`` objects with the same function.
        source_text: The exact text the model was shown -- the chunk, not the whole
            document. Verifying against the document would pass a quote the model could
            not have seen, which is the thing this check exists to catch.
        threshold: Minimum ``partial_ratio`` score (0-100) for verification.

    Returns:
        New list of objects with ``quote_verified`` updated.
    """
    results = []
    for finding in findings:
        verified = _check_quote(finding.evidence_quote, source_text, threshold)
        results.append(finding.model_copy(update={"quote_verified": verified}))
    return results


def _check_quote(quote: str, source: str, threshold: float) -> bool:
    """Is *quote* present in *source*, verbatim or close to it?

    Three tiers, cheapest first. The first two are exact tests and cannot produce a
    false positive, so they run before any scoring: a quote that really was copied out
    of the chunk should never depend on a threshold.
    """
    if not quote or not source:
        return False

    if quote in source:
        return True

    # A model copying across a line break, or out of text carrying non-breaking spaces,
    # reproduces the words exactly and the whitespace differently. That is still a
    # verbatim quote by any reading, so it must not be left to the fuzzy tier.
    if _WS.sub(" ", quote).strip() in _WS.sub(" ", source):
        return True

    return partial_ratio(quote, source) >= threshold
