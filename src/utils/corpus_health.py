"""Detect scraped files that are not usable legal text.

v1 had no such check, so two files in ``data/scraped/`` that are raw PDF binaries
saved under a ``.txt`` extension were fed to models as documents:

    cisco/end_user_license_agreement.txt   358 KB, starts with ``%PDF-1.x``
    gandi/point_source.txt                 655 KB, starts with ``%PDF-1.7``

``cisco`` is in the seed-42 test set, so one arm's "Cisco EULA findings" were produced
from PDF stream objects. Nothing downstream could have noticed: the pipeline chunked
the bytes, the model returned *something*, and it was written to predictions.

Two independent checks, both cheap and both on the head of the file:

``binary``    -- the file begins with a known non-text magic signature, or holds enough
                 non-printable characters that it cannot be prose.
``unspaced``  -- the mean whitespace-delimited word length exceeds 15 characters. This
                 catches PDF text extraction that dropped the spaces
                 (``C ustomerwillnotpermitanyUsertoaccess...``). Measured on this
                 corpus: healthy English policies sit at 5.5, ``heroku`` at 21.3 and
                 ``cisco`` at 29.9 -- a wide, unambiguous gap. Mean rather than a
                 long-word count on purpose: an OSS attribution file full of URLs and
                 hashes (``kaspersky``) trips a long-word threshold but has a mean of
                 12.9, and it is perfectly good text.

                 Scripts written without word spaces -- CJK, Thai, Lao, Khmer, Myanmar
                 -- would all fail this by nature, so the check is skipped when the
                 sample is substantially in one of them. Without the exemption every
                 Chinese and Thai policy in the corpus is a false positive.
"""

from __future__ import annotations

from dataclasses import dataclass

# Leading bytes that mean the file is not text. Checked as decoded strings because the
# corpus is read with ``errors="ignore"`` everywhere else.
_MAGIC: dict[str, str] = {
    "%PDF": "pdf",
    "PK\x03\x04": "zip/docx",
    "\x89PNG": "png",
    "GIF8": "gif",
    "\xff\xd8\xff": "jpeg",
    "%!PS": "postscript",
}

_SAMPLE = 20_000
_MEAN_WORD_LEN = 15.0   # healthy English ~5.5; space-stripped PDF text 21-30
_NONPRINT_FRAC = 0.05
_NOSPACE_SCRIPT_FRAC = 0.20

# Scripts that do not separate words with spaces, so mean word length is meaningless.
_NOSPACE_RANGES = (
    ("぀", "ヿ"),   # hiragana + katakana
    ("㐀", "䶿"),   # CJK ext A
    ("一", "鿿"),   # CJK unified
    ("가", "힯"),   # hangul syllables
    ("฀", "๿"),   # Thai
    ("຀", "໿"),   # Lao
    ("ក", "៿"),   # Khmer
    ("က", "႟"),   # Myanmar
)


@dataclass(frozen=True)
class HealthVerdict:
    ok: bool
    reason: str = ""
    detail: str = ""


def _nospace_script_fraction(s: str) -> float:
    """Fraction of characters belonging to a script that does not use word spaces."""
    if not s:
        return 0.0
    n = sum(1 for c in s if any(lo <= c <= hi for lo, hi in _NOSPACE_RANGES))
    return n / len(s)


def check_text(raw: str) -> HealthVerdict:
    """Classify one document's raw text. Pure function -- no I/O."""
    if not raw.strip():
        return HealthVerdict(False, "empty", "no non-whitespace content")

    head = raw[:_SAMPLE]

    for sig, kind in _MAGIC.items():
        if raw.startswith(sig):
            return HealthVerdict(False, "binary", f"{kind} magic signature")

    nonprint = sum(1 for c in head if not (c.isprintable() or c in "\n\r\t"))
    frac = nonprint / len(head)
    if frac > _NONPRINT_FRAC:
        return HealthVerdict(False, "binary", f"{frac:.0%} non-printable characters")

    if _nospace_script_fraction(head) < _NOSPACE_SCRIPT_FRAC:
        words = head.split()
        if words:
            mean_len = sum(len(w) for w in words) / len(words)
            if mean_len > _MEAN_WORD_LEN:
                return HealthVerdict(
                    False, "unspaced", f"mean word length {mean_len:.1f} chars"
                )

    return HealthVerdict(True)
