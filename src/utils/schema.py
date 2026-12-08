"""Pydantic V2 schema models for Legal Lens.

Central contract imported by every pipeline module. All inter-component
data exchange uses these models — never pass raw dicts downstream.

Models:
    DocumentSection: A section within a legal document.
    Document: A parsed legal document with metadata and sections.
    Chunk: A text chunk produced by a chunking strategy.
    Finding: A single analysis finding with normalization pre-validators.
    ServiceSummary: Aggregated findings for a service with grading.

Constants:
    SEVERITY_LABEL_MAP: Maps string severity labels to canonical 0-100 int values.
    JUDGMENT_SYNONYM_MAP: Maps judgment synonyms to canonical values.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, field_validator


# ---------------------------------------------------------------------------
# Normalization maps
# ---------------------------------------------------------------------------

SEVERITY_LABEL_MAP: dict[str, int] = {
    "minor": 10,
    "low": 20,
    "low_risk": 20,
    "medium": 50,
    "moderate": 50,
    "medium_risk": 50,
    "high": 75,
    "high_risk": 75,
    "significant": 75,
    "major": 75,
    "critical": 90,
    "severe": 90,
    "blocker": 90,
}

JUDGMENT_SYNONYM_MAP: dict[str, str] = {
    "bad": "bad",
    "negative": "bad",
    "unfair": "bad",
    "harmful": "bad",
    # Polarity-bearing wordings observed in the campaign logs (#66). All of these carry
    # an unambiguous direction, so mapping them is recovery, not imputation.
    "very bad": "bad",
    "very_bad": "bad",
    "slightly_bad": "bad",
    "slightly bad": "bad",
    "potentially_bad": "bad",
    "potentially bad": "bad",
    "concerning": "bad",
    "good": "good",
    "positive": "good",
    "fair": "good",
    "excellent": "good",
    "neutral": "neutral",
    "mixed": "neutral",
    "n/a": "neutral",
    "blocker": "blocker",
    "block": "blocker",
}

# Deliberately NOT in the map above. These appeared in the judgment field 299 times
# across the campaign, but every one of them is a SEVERITY word or number that the model
# put in the wrong field -- "medium" (132), "high" (73), "low" (64), "critical" (11),
# "moderate", "severe", "minor", "*_risk", and bare scores like "75".
#
# A severity has no direction: "high" describes how much is at stake, not whether the
# clause is good or bad for the user. Mapping "medium" to neutral would manufacture a
# polarity the model never expressed -- the exact error that imputed 87.4% NULL polarity
# to neutral in v1 and collapsed the aux_only adapters to all-neutral. So these resolve
# to "unparsed" and are counted, not guessed.
SEVERITY_IN_JUDGMENT: frozenset[str] = frozenset({
    "minor", "low", "medium", "moderate", "high", "critical", "severe", "significant",
    "major", "caution", "low_risk", "medium_risk", "high_risk",
})


# ---------------------------------------------------------------------------
# Document models
# ---------------------------------------------------------------------------

class DocumentSection(BaseModel):
    """A section within a legal document."""

    heading: Optional[str] = None
    text: str


class Document(BaseModel):
    """A parsed legal document with metadata and extracted sections."""

    doc_id: str
    service_name: str
    document_type: str  # terms_of_service, privacy_policy, cookie_policy, eula
    source: str  # URL or file path
    raw_text: str
    sections: list[DocumentSection] = []
    ingested_at: str  # ISO 8601


# ---------------------------------------------------------------------------
# Chunk model
# ---------------------------------------------------------------------------

class Chunk(BaseModel):
    """A text chunk produced by a chunking strategy.

    The offset fields are optional so chunks written by v1 strategies still load.
    Chunkers that set them must satisfy two invariants, both checked by
    ``scripts/verify_chunking.py``:

    1. ``doc.raw_text[start_char:end_char] == text`` -- the chunk is a literal slice
       of the source, so any quote a model returns can be located in the original.
    2. The ``core_start_char``/``core_end_char`` spans of a document's chunks tile
       ``[0, len(raw_text))`` exactly: contiguous, no gaps, no double-coverage. The
       core span excludes the overlap region, so coverage is provable even though
       ``[start_char, end_char)`` spans do overlap.

    v1 had neither invariant, and no chunk identifier in its outputs at all, which is
    why a chunker that silently returned one chunk per document went unnoticed.
    """

    chunk_id: str
    doc_id: str
    service_name: str = "unknown"
    document_type: str = "unknown"
    text: str
    chunk_index: int
    chunking_strategy: str
    section_heading: Optional[str] = None
    token_count: int

    # Provenance back into the source document.
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    core_start_char: Optional[int] = None
    core_end_char: Optional[int] = None
    # Enclosing headings, outermost first, e.g. ["TERMS OF USE", "3. Your Content"].
    heading_path: list[str] = []


# ---------------------------------------------------------------------------
# Candidate model (Stage A)
# ---------------------------------------------------------------------------

# Stage A may return a judgment it cannot map. v1 raised on those and discarded the
# whole chunk's output, so a single bad word cost every finding in that chunk and the
# loss was invisible downstream. A candidate records "unparsed" instead and stays in
# the manifest; Stage B decides what to do with it. Finding keeps the strict four --
# nothing reaches the final set without a real judgment.
CANDIDATE_JUDGMENTS = ("good", "bad", "neutral", "blocker", "unparsed")


class Candidate(BaseModel):
    """One unreviewed observation Stage A extracted from a single chunk.

    A candidate is *not* a finding. It is what one model said about one ~700-token
    window with no view of the rest of the service, so the same clause seen through
    three overlapping chunks yields three candidates. Stage B reads all of a service's
    candidates at once and decides what survives, what merges, and how it is worded.

    ``chunk_id`` is mandatory and is the field v1 never wrote. Without it there was no
    way to ask which chunks produced output and which silently produced none, which is
    how a chunker that emitted one chunk per document went unnoticed for months.
    """

    candidate_id: str
    chunk_id: str
    doc_id: str
    service_name: str
    document_type: str

    title: str
    topic: str
    judgment: str  # one of CANDIDATE_JUDGMENTS
    severity_score: int
    explanation: str
    evidence_quote: str
    quote_verified: bool = False

    # Controlled-vocabulary sibling of the freeform `topic` above (v3). `topic` is left
    # exactly as it is: every existing run, workbook and fine-tuning target uses it, and
    # replacing it would invalidate the campaign's topic analysis. See
    # `src/utils/topics.normalize_category` for why an off-list answer is preserved rather
    # than coerced, and why `category_source` has to be reported alongside `category`.
    #
    # Plain `str`, deliberately not a `Literal`: `judgment` was a Literal and it raised 361
    # times, costing a finding on every raise (defect #66). A closed type on a
    # model-supplied field is a trap, not a guarantee.
    category: str = ""
    category_raw: Optional[str] = None   # what the model actually wrote, unmodified
    category_source: str = "missing"     # one of topics.CATEGORY_SOURCES

    # Provenance. Recorded per candidate so a mixed run is still auditable.
    pipeline: str
    model: str
    prompt_version: str
    chunking_strategy: str
    retrieval_method: Optional[str] = None
    retrieved_ids: list[str] = []
    run_id: str
    timestamp: str

    @field_validator("judgment", mode="before")
    @classmethod
    def normalize_judgment(cls, v: object) -> str:
        """Map a judgment synonym, or fall back to ``"unparsed"`` without raising."""
        if isinstance(v, str):
            key = v.strip().lower()
            if key in JUDGMENT_SYNONYM_MAP:
                return JUDGMENT_SYNONYM_MAP[key]
        return "unparsed"

    @field_validator("severity_score", mode="before")
    @classmethod
    def normalize_severity(cls, v: object) -> int:
        """Map a severity label or clamp a number. Unrecognised values become 50."""
        if isinstance(v, str):
            key = v.strip().lower()
            if key in SEVERITY_LABEL_MAP:
                return SEVERITY_LABEL_MAP[key]
            try:
                v = int(float(key))
            except ValueError:
                return 50
        if isinstance(v, (int, float)):
            return max(0, min(100, int(v)))
        return 50


class ParseFailure(BaseModel):
    """A chunk whose Stage A response could not be turned into candidates.

    Written to its own file rather than dropped. Together with ``candidates.jsonl``
    these account for every chunk in the manifest -- that identity is gate V4, and it
    is the reason a silent coverage loss cannot recur.
    """

    chunk_id: str
    doc_id: str
    service_name: str
    reason: str
    raw_response: str
    run_id: str
    timestamp: str


# ---------------------------------------------------------------------------
# Finding model
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    """A single analysis finding from a legal document.

    Pre-validators normalize upstream data:
    - severity_score: string labels ('high', 'low', etc.) -> int 0-100
    - judgment: synonyms ('unfair', 'positive', etc.) -> canonical values
    """

    finding_id: str
    doc_id: str
    service_name: str
    document_type: str
    title: str
    topic: str
    topic_raw: Optional[str] = None
    # "unparsed" is a real state, not a failure to handle one. Candidate.judgment has
    # always been able to hold it, but Finding's Literal could not, so Stage B raised on
    # its own upstream value and the whole finding was discarded (#66). Anything counting
    # judgments must treat "unparsed" as its own bucket and never fold it into neutral.
    judgment: Literal["good", "bad", "neutral", "blocker", "unparsed"]
    severity: Optional[str] = None  # human-readable label, kept from source
    severity_score: int  # canonical 0-100, required
    explanation: str
    evidence_quote: str
    quote_verified: bool = False
    regulation_refs: list[str] = []
    ground_truth_title: Optional[str] = None
    ground_truth_judgment: Optional[str] = None
    ground_truth_severity_score: Optional[int] = None
    ground_truth_source: Optional[str] = None
    pipeline: str
    model: str
    chunking_strategy: Optional[str] = None
    retrieval_method: Optional[str] = None
    prompt_version: str
    retrieved_cases: list[str] = []
    run_id: str
    schema_version: str = "1.0"
    timestamp: str

    # Stage B provenance. Empty for a v1-style single-stage run; required and checked
    # for anything Stage B produced (gate V8 in src/pipelines/stage_b.py). These are
    # the Stage A candidates this finding was consolidated from, which is what makes
    # "the model made this up" a decidable question rather than a suspicion.
    source_candidate_ids: list[str] = []
    source_chunk_ids: list[str] = []

    # Every parent's evidence quote, keyed by the candidate it came from (v3).
    #
    # `evidence_quote` above is the ONE the consolidator chose, or an abridgement it wrote.
    # When N candidates merge into one finding the other N-1 quotes are equally valid support
    # for the same clause, and until now they survived only in candidates.jsonl with nothing
    # linking them back. That made one whole class of question unanswerable: asking the model
    # "which sentence drove this finding?" has a SET of right answers, and scoring the reply
    # against a single arbitrary string counts a valid alternative as an error. v2's Leak 2
    # was uninterpretable for exactly this reason.
    #
    # A dict rather than a list so the quote can be joined back to its candidate and chunk,
    # and so two parents with byte-identical quotes stay two entries.
    #
    # Does NOT include this finding's own `evidence_quote`: that may be a consolidator-written
    # abridgement (defect #80), which is a different kind of object. Code scoring against the
    # valid set wants `set(source_evidence_quotes.values()) | {evidence_quote}`.
    source_evidence_quotes: dict[str, str] = {}

    # Controlled-vocabulary category (v3). Derived from the parents by Stage B rather than
    # re-asked of the model -- asking would change `render_candidates` output, which changes
    # `count_tokens`, which can flip a service from level 0 to level 1, trigger a merge round
    # and destroy findings while looking like model variance. See Candidate.category.
    category: str = ""
    category_raw: Optional[str] = None
    category_source: str = "missing"

    @field_validator("severity_score", mode="before")
    @classmethod
    def normalize_severity(cls, v: int | str) -> int:
        """Map a severity label, parse a number, or fall back to 50 without raising.

        Mirrors Candidate.normalize_severity. This raised historically and never fired,
        but the judgment validator beside it raised 361 times and cost a finding every
        time (#66); leaving a second raise on the same constructor just moves where the
        next silent loss happens. Unlike judgment, a mid-scale default is defensible
        here: severity is an intensity that downstream code already treats as
        approximate, whereas a polarity guess would be a fabricated claim.
        """
        if isinstance(v, str):
            key = v.strip().lower()
            if key in SEVERITY_LABEL_MAP:
                return SEVERITY_LABEL_MAP[key]
            try:
                v = int(float(key))
            except ValueError:
                return 50
        if isinstance(v, (int, float)):
            return max(0, min(100, int(v)))
        return 50

    @field_validator("judgment", mode="before")
    @classmethod
    def normalize_judgment(cls, v: str) -> str:
        """Map a judgment synonym, or fall back to ``"unparsed"`` without raising.

        This used to raise, and Stage B caught the error and dropped the finding --
        361 findings across the campaign, every one of them on this field, and 73% of
        them from the two e2b arms while the 31b arm lost none. Raising therefore did
        not just lose data, it lost *more data from the weaker models*, biasing exactly
        the cross-model finding-count comparison the campaign exists to make.

        Falling back keeps the finding, with its polarity honestly marked unknown.
        """
        if isinstance(v, str):
            key = v.strip().lower()
            if key in JUDGMENT_SYNONYM_MAP:
                return JUDGMENT_SYNONYM_MAP[key]
        return "unparsed"


# ---------------------------------------------------------------------------
# ServiceSummary model
# ---------------------------------------------------------------------------

class ServiceSummary(BaseModel):
    """Aggregated findings for a service with overall grading."""

    doc_id: str
    service_name: str
    document_type: str
    grade: str  # A-F
    grade_score: int  # 0-100
    n_findings: int
    n_bad: int
    n_blocker: int
    n_neutral: int
    n_good: int
    findings: list[Finding] = []
    run_id: str
