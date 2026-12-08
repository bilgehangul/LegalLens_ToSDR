#!/usr/bin/env python3
"""Building blocks of the tiered matcher (scripts/match_findings_to_gt_v2.py).

Everything here is deterministic and free of model calls, so it can be unit-tested
without torch: text normalisation with an offset map, locating a quote in a document
as character spans, span overlap, loading findings / points / documents, and the tier
rule itself (`decide`). The scores a pair needs from a model (embedding cosine) are
passed in as plain floats.

Vocabulary: a FINDING is one model-generated statement about a document; a POINT is
one ToS;DR entry; an ARM is one run directory.
"""
from __future__ import annotations

import collections
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------------------
# Fixed constants of the rule. They are the same for every run. Where a value was
# calibrated, the calibration is described in docs/v4/MATCHER_V2_DESIGN.md and was
# done once on the v3 gold set (results/v3/matcher_gold.json), never on a v4 run.
# --------------------------------------------------------------------------------------
RULE_VERSION = "v2.2"
MIN_SPAN_OVERLAP = 0.50      # tier 1: shared characters / shorter span
MIN_OVERLAP_CHARS = 20       # tier 1: and at least this many shared characters
FUZZY_LOCATE = 85.0          # rapidfuzz partial_ratio to accept a non-exact location
PIECE_LOCATE = 90.0          # the same, for a fragment of a quote
MIN_PIECE_CHARS = 25         # fragments shorter than this are not located on their own
MIN_PIECE_COVER = 0.50       # located fragments must cover this share of the quote
UNCOMPARABLE = ("ABSENT", "NO LEGAL DOC")   # as in the v1 matcher
LABELS = ("bad", "good", "neutral", "blocker")
COARSE = {"bad": "adverse", "blocker": "adverse", "neutral": "neutral", "good": "good"}

EVIDENCE = Path("data/evaluation_set/tosdr_point_evidence.jsonl")

_TAG = re.compile(r"<[^>]{0,200}>")
_ELLIPSIS = re.compile(r"\s*(?:\[\s*(?:\.\.\.|…)\s*\]|\.\.\.+|…)\s*")
_SENT = re.compile(r"(?<=[.;:!?])\s+")
_CHARMAP = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
            " ": " ", "‑": "-", "′": "'"}


def norm_service(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def clean_quote(s: object) -> str:
    """A ToS;DR quote as text: HTML tags and entities removed (they are scrape residue)."""
    return html.unescape(_TAG.sub(" ", str(s or ""))).strip()


def normalise(text: str) -> tuple[str, list[int]]:
    """Fold typography and whitespace, lowercase, and keep an offset map.

    Returns (normalised text, map) where map[i] is the index in `text` of the character
    that produced normalised character i. Spans found in the normalised text can then be
    reported in the coordinates of the file on disk.
    """
    out: list[str] = []
    idx: list[int] = []
    prev_space = True                      # drops leading whitespace
    for i, ch in enumerate(text):
        ch = _CHARMAP.get(ch, ch)
        for c in unicodedata.normalize("NFKC", ch):
            c = _CHARMAP.get(c, c)
            if c.isspace():
                if prev_space:
                    continue
                out.append(" ")
                idx.append(i)
                prev_space = True
            else:
                out.append(c.lower())
                idx.append(i)
                prev_space = False
    if out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def norm(text: object) -> str:
    return normalise(str(text or ""))[0]


@dataclass(frozen=True)
class Span:
    """A located quote. start/end index the NORMALISED document text (end exclusive)."""
    doc_id: str
    start: int
    end: int
    method: str        # exact | fuzzy | piece
    score: float       # 100 for exact, else rapidfuzz partial_ratio

    def __len__(self) -> int:
        return self.end - self.start


def _find_all(needle: str, hay: str, limit: int = 20) -> list[tuple[int, int]]:
    out, at = [], hay.find(needle)
    while at != -1 and len(out) < limit:
        out.append((at, at + len(needle)))
        at = hay.find(needle, at + 1)
    return out


def split_pieces(quote_raw: str) -> list[str]:
    """Fragments of a quote that may sit apart in the document.

    Models abridge with an ellipsis and ToS;DR volunteers join separate sentences with a
    line break, so a quote that is not one contiguous run can still be made of runs that
    are. Split on ellipses and line breaks first, then on sentence ends.
    """
    parts: list[str] = []
    for seg in re.split(r"[\r\n]+", str(quote_raw or "")):
        for p in _ELLIPSIS.split(seg):
            p = norm(p)
            if p:
                parts.append(p)
    if len(parts) <= 1:
        parts = [norm(p) for p in _SENT.split(" ".join(str(quote_raw or "").split())) if norm(p)]
    return parts


def locate(quote_raw: str, docs: dict[str, str], prefer: str | None = None) -> list[Span]:
    """Where a quote sits in a set of normalised documents.

    1. exact   the normalised quote is a substring. Every occurrence is returned, in
               every document, because boilerplate repeats and either copy may be cited.
    2. fuzzy   else the best-aligned run of the quote's own length (rapidfuzz
               partial_ratio >= FUZZY_LOCATE), in the best document only.
    3. piece   else each fragment (see split_pieces) located on its own, exact or
               partial_ratio >= PIECE_LOCATE, kept if the fragments found cover at least
               MIN_PIECE_COVER of the quote.
    `prefer` restricts the search to one document when it is known (a finding's own
    document) and falls back to all documents only if nothing is found there.
    """
    q = norm(quote_raw)
    if len(q) < 8 or not docs:
        return []
    if prefer is not None and prefer in docs:
        got = locate(quote_raw, {prefer: docs[prefer]})
        if got or len(docs) == 1:
            return got
        return locate(quote_raw, {k: v for k, v in docs.items() if k != prefer})

    spans = [Span(d, a, b, "exact", 100.0) for d, t in docs.items() for a, b in _find_all(q, t)]
    if spans:
        return spans

    from rapidfuzz.fuzz import partial_ratio_alignment
    best: Span | None = None
    for d, t in docs.items():
        al = partial_ratio_alignment(q, t)
        if al is not None and al.score >= FUZZY_LOCATE and (best is None or al.score > best.score):
            best = Span(d, al.dest_start, al.dest_end, "fuzzy", float(al.score))
    if best is not None:
        return [best]

    pieces = [p for p in split_pieces(quote_raw) if len(p) >= MIN_PIECE_CHARS]
    if len(pieces) < 1 or (len(pieces) == 1 and pieces[0] == q):
        return []
    found: list[Span] = []
    covered = 0
    for p in pieces:
        hits = [Span(d, a, b, "piece", 100.0) for d, t in docs.items() for a, b in _find_all(p, t)]
        if not hits:
            cand = None
            for d, t in docs.items():
                al = partial_ratio_alignment(p, t)
                if al is not None and al.score >= PIECE_LOCATE and (cand is None or al.score > cand.score):
                    cand = Span(d, al.dest_start, al.dest_end, "piece", float(al.score))
            hits = [cand] if cand else []
        if hits:
            covered += len(p)
            found += hits
    total = sum(len(p) for p in split_pieces(quote_raw)) or 1
    return found if covered / total >= MIN_PIECE_COVER else []


def span_overlap(fs: list[Span], ps: list[Span]) -> dict:
    """Best overlap between any span of a finding and any span of a point.

    overlap_chars  characters shared by the two spans (same document)
    overlap_frac   overlap_chars / length of the shorter span. Containment, not Jaccard:
                   a point that cites one sentence inside the paragraph a finding quotes
                   is the same passage.
    overlap_frac_longer  the same characters / length of the longer span (of that pair)
    gap_chars      for spans in the same document that do not overlap, the distance
                   between them; None when the two sides share no document.
    """
    best = {"overlap_chars": 0, "overlap_frac": 0.0, "overlap_frac_longer": 0.0, "gap_chars": None,
            "same_doc": False, "f_span": None, "p_span": None}
    for a in fs:
        for b in ps:
            if a.doc_id != b.doc_id:
                continue
            best["same_doc"] = True
            ov = min(a.end, b.end) - max(a.start, b.start)
            if ov > 0:
                frac = ov / max(1, min(len(a), len(b)))
                if (frac, ov) > (best["overlap_frac"], best["overlap_chars"]):
                    best.update(overlap_chars=ov, overlap_frac=frac, gap_chars=0,
                                overlap_frac_longer=ov / max(1, len(a), len(b)),
                                f_span=a, p_span=b)
            elif best["overlap_chars"] == 0:
                gap = -ov
                if best["gap_chars"] is None or gap < best["gap_chars"]:
                    best.update(gap_chars=gap, f_span=a, p_span=b)
    return best


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_documents(scraped_root: Path, services: set[str]) -> dict[str, dict[str, dict]]:
    """service -> doc_id -> {"norm": text, "map": offsets, "path": file}.

    Uses the pipeline's own resolver and its doc_id rule (`<service>_<file stem>`), so a
    document here is the file the model was shown.
    """
    import _bootstrap  # noqa: F401
    from src.pipelines.base import build_scraped_index, find_scraped_dir
    index = build_scraped_index(scraped_root)
    out: dict[str, dict[str, dict]] = {}
    for svc in sorted(services):
        d = find_scraped_dir(svc, scraped_root, index)
        out[svc] = {}
        if d is None:
            continue
        for p in sorted(d.glob("*.txt")):
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            if not raw:
                continue
            n, m = normalise(raw)
            out[svc][f"{svc}_{p.stem}"] = {"norm": n, "map": m, "path": str(p)}
    return out


def load_points(split: Path, staleness: Path, services: set[str],
                evidence: Path = EVIDENCE) -> list[dict]:
    """ToS;DR points of the listed services, with quote, case, grade, and staleness."""
    import pandas as pd
    ev: dict[int, dict] = {}
    for line in Path(evidence).read_text(errors="replace").splitlines():
        if line.strip():
            r = json.loads(line)
            ev[r["point_id"]] = r
    if not Path(staleness).exists():
        raise SystemExit(f"staleness table not found: {staleness}")
    s = pd.read_csv(staleness)
    stale = {int(p): str(v) for p, v in zip(s.point_id, s.verdict) if pd.notna(p)}
    out = []
    for _, r in pd.read_parquet(split).iterrows():
        svc = norm_service(r["service_name"])
        if svc not in services:
            continue
        extra = r["extra"] if isinstance(r["extra"], dict) else json.loads(r["extra"])
        try:
            case_title = "; ".join(str(x) for x in list(r.get("labels")))
        except Exception:
            case_title = ""
        pid = int(extra.get("point_id"))
        text = str(r["text"] or "")
        quote = clean_quote((ev.get(pid) or {}).get("evidence_text") or "")
        out.append({
            "point_id": pid, "service": svc, "grade": str(r["polarity"] or "").lower(),
            "case_id": extra.get("case_id"), "case_title": case_title,
            "topic_id": extra.get("topic_id"),
            "summary": str(extra.get("summary") or "").strip() or case_title,
            "text": text, "case_description": str(extra.get("case_description") or ""),
            "cite_label": str(extra.get("cite_label") or ""),
            "quote": quote, "has_quote": bool(quote.strip()),
            "doc_verdict": stale.get(pid, "UNKNOWN"),
        })
    return out


def load_findings(run_dir: Path) -> list[dict]:
    out = []
    for line in (run_dir / "findings.jsonl").read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        f = json.loads(line)
        srcq = f.get("source_evidence_quotes") or {}
        quotes = [str(f.get("evidence_quote") or "")]
        if isinstance(srcq, dict):
            quotes += [str(v) for v in srcq.values()]
        seen, quote_set = set(), []
        for q in quotes:
            k = norm(q)
            if k and k not in seen:
                seen.add(k)
                quote_set.append(q)
        out.append({
            "finding_id": str(f.get("finding_id")), "service": norm_service(f.get("service_name")),
            "doc_id": str(f.get("doc_id") or ""), "title": str(f.get("title") or ""),
            "explanation": str(f.get("explanation") or ""),
            "grade": str(f.get("judgment") or "").lower(),
            "category": f.get("category"), "quote": str(f.get("evidence_quote") or ""),
            "quote_set": quote_set,
        })
    return out


def locate_all(findings: list[dict], points: list[dict], docs: dict[str, dict[str, dict]]) -> None:
    """Attach `spans` to every finding and point (in place)."""
    for f in findings:
        d = {k: v["norm"] for k, v in docs.get(f["service"], {}).items()}
        spans: list[Span] = []
        for q in f["quote_set"]:
            spans += locate(q, d, prefer=f["doc_id"] if f["doc_id"] in d else None)
        f["spans"] = spans
    for p in points:
        d = {k: v["norm"] for k, v in docs.get(p["service"], {}).items()}
        p["spans"] = locate(p["quote"], d) if p["has_quote"] else []


def f_claim(f: dict) -> str:
    """The finding's claim: its title and explanation."""
    return " ".join(x for x in (f["title"], f["explanation"]) if x.strip())


def p_claim(p: dict) -> str:
    """The point's claim: the volunteer's statement and the title of its ToS;DR case."""
    if p["case_title"].strip() and norm(p["case_title"]) != norm(p["summary"]):
        return f"{p['summary']}. {p['case_title']}"
    return p["summary"]


def kappa(a: list, b: list) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else None


# --------------------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------------------
# reason code -> (tier, is a match, sentence template)
REASONS: dict[str, tuple[int | None, bool, str]] = {
    "T1_SAME_PASSAGE": (1, True,
        "Both cite the same passage in {doc}: the quotes share {ov_chars} characters, {ov_pct}% of the "
        "shorter quote and {ovl_pct}% of the longer one. Meaning checks, recorded only: {corr}"),
    "T1_CONTAINED_PASSAGE_CONFIRMED": (1, True,
        "One quote lies inside the other in {doc} ({ov_pct}% of the shorter quote, {ov_chars} characters, "
        "{ovl_pct}% of the longer one), and the claim is confirmed: {corr}"),
    "T2_SAME_DOCUMENT_SAME_CLAIM": (2, True,
        "The quotes sit in the same document ({doc}) but do not share a passage ({pos}). The two are each "
        "other's closest partner in the service, and both meaning checks hold: {corr}"),
    "T3_OTHER_DOCUMENT_SAME_CLAIM": (3, True,
        "The quotes sit in different documents. The two are each other's closest partner in the service, "
        "and both meaning checks hold: {corr}"),
    "T3_UNLOCATED_SAME_CLAIM": (3, True,
        "Position gives no evidence ({pos}). The two are each other's closest partner in the service, "
        "and both meaning checks hold: {corr}"),
    "N_SAME_CLAIM_NOT_CLOSEST": (None, False,
        "No shared passage ({pos}). Both meaning checks hold, but the two are not each other's closest "
        "partner in the service, so the pair is not counted: {corr}"),
    "N_CONTAINED_PASSAGE_UNCONFIRMED": (None, False,
        "One quote lies inside the other ({ov_pct}% of the shorter quote but only {ovl_pct}% of the longer "
        "one), so the longer quote may cover other practices, and no meaning check confirms the claim: {corr}"),
    "N_SIMILAR_ONLY": (None, False,
        "No shared passage ({pos}). The claims are similar, but that alone is not enough: {corr}"),
    "N_ENTAILED_ONLY": (None, False,
        "No shared passage ({pos}). The entailment check holds, but that alone is not enough: {corr}"),
    "N_NO_EVIDENCE": (None, False,
        "No criterion is met: no shared passage ({pos}); {corr}"),
}


def decide(*, overlap_frac: float, overlap_frac_longer: float, overlap_chars: int, same_doc: bool,
           gap_chars: int | None, f_located: bool, p_located: bool, sim: float, sim_cutoff: float,
           entail_title: bool, entail_quote: bool, mutual_best: bool, doc: str = "",
           min_overlap: float = MIN_SPAN_OVERLAP, min_chars: int = MIN_OVERLAP_CHARS) -> dict:
    """The match decision for one finding-point pair of the same service.

    Criteria and their fixed rules:

      contained   the located quotes share at least `min_chars` characters and at least
                  `min_overlap` of the SHORTER quote
      same        contained, and the shared part is also at least `min_overlap` of the
                  LONGER quote: the two quotes are mostly the same text
      similarity  cosine(finding claim, point claim) >= `sim_cutoff`, one fixed number
      entailment  the NLI model's own label is "entailment" for (finding title -> point
                  statement) or for (finding quote -> point statement)
      closest     within the service, the point is the finding's most similar point and
                  the finding is the point's most similar finding (no cutoff)

    Decision:

      same passage                               -> match, tier 1 (position alone)
      contained and (similarity or entailment)   -> match, tier 1
      similarity and entailment and closest      -> match, tier 2 (same document) or 3
      anything else                              -> no match

    Why position alone is enough only for "same": if one quote is a small part of the
    other, the longer quote may cover several practices, so a meaning check must confirm
    which one is meant. Why meaning alone needs all three: each meaning check passes a
    few unrelated pairs in a hundred, and a point is compared with every finding of its
    service. Without "closest", an arm that writes more findings gets more chances.
    """
    contained = overlap_frac >= min_overlap and overlap_chars >= min_chars
    same = contained and overlap_frac_longer >= min_overlap
    p_sim = sim >= sim_cutoff
    p_ent = bool(entail_title or entail_quote)
    if same:
        code = "T1_SAME_PASSAGE"
    elif contained and (p_sim or p_ent):
        code = "T1_CONTAINED_PASSAGE_CONFIRMED"
    elif p_sim and p_ent and not mutual_best:
        code = "N_SAME_CLAIM_NOT_CLOSEST"
    elif p_sim and p_ent:
        if not (f_located and p_located):
            code = "T3_UNLOCATED_SAME_CLAIM"
        elif same_doc:
            code = "T2_SAME_DOCUMENT_SAME_CLAIM"
        else:
            code = "T3_OTHER_DOCUMENT_SAME_CLAIM"
    elif contained:
        code = "N_CONTAINED_PASSAGE_UNCONFIRMED"
    elif p_sim:
        code = "N_SIMILAR_ONLY"
    elif p_ent:
        code = "N_ENTAILED_ONLY"
    else:
        code = "N_NO_EVIDENCE"
    tier, is_match, tmpl = REASONS[code]
    if not f_located and not p_located:
        pos = "neither quote was located in the documents"
    elif not p_located:
        pos = "the point's quote was not located in the documents"
    elif not f_located:
        pos = "the finding's quote was not located in the documents"
    elif not same_doc:
        pos = "the quotes are in different documents"
    elif overlap_chars > 0:
        pos = f"the quotes share only {overlap_chars} characters, {round(100 * overlap_frac)}% of the shorter quote"
    else:
        pos = f"the quotes are {gap_chars} characters apart"
    ent = ("entailment holds for " + " and ".join(k for k, v in (("the title", entail_title), ("the quote", entail_quote)) if v)
           if p_ent else "entailment does not hold")
    corr = (f"claim similarity {sim:.2f} is {'at or above' if p_sim else 'below'} the cutoff {sim_cutoff:.2f}, "
            f"and {ent}.")
    reason = tmpl.format(ov_pct=round(100 * overlap_frac), ovl_pct=round(100 * overlap_frac_longer),
                         ov_chars=overlap_chars, doc=doc, pos=pos, corr=corr)
    crit = (("same_passage", same), ("contained_passage", contained), ("similarity", p_sim),
            ("entailment", p_ent), ("closest", bool(mutual_best)))
    return {"pass_same_passage": same, "pass_contained_passage": contained,
            "pass_similarity": p_sim, "pass_entailment": p_ent, "pass_closest": bool(mutual_best),
            "n_evidence": int(contained) + int(p_sim) + int(p_ent),
            "match": is_match, "tier": tier, "reason_code": code, "reason": reason,
            "passed": ",".join(k for k, v in crit if v), "failed": ",".join(k for k, v in crit if not v)}


def rank_key(rec: dict) -> tuple:
    """Preference order of pairs: matches by tier, then more evidence, more overlap, higher
    similarity. Used for the one-to-one view and for "nearest" in the unmatched lists."""
    return (rec["tier"] if rec["tier"] is not None else 9, -rec["n_evidence"],
            -int(rec["pass_same_passage"]), -rec["overlap_frac"], -rec["similarity"])


def one_to_one(matches: list[dict]) -> list[dict]:
    """Greedy one-to-one subset of the matches, best pair first (see rank_key)."""
    used_f, used_p, out = set(), set(), []
    for r in sorted(matches, key=lambda r: (rank_key(r), r["finding_id"], r["point_id"])):
        if r["finding_id"] in used_f or r["point_id"] in used_p:
            continue
        used_f.add(r["finding_id"])
        used_p.add(r["point_id"])
        out.append(r)
    return out


EXP_V4 = Path("DATA_ROOT/experiments_v4")
FIRST_RUNS = [            # (arm, group, run directory under EXP_V4): the fourteen first runs
    ("31b", "local zero-shot", "zero_shot/v4_31b-zs_1113_0113"),
    ("e2b", "local zero-shot", "zero_shot/v4_e2b-zs_1112_2130"),
    ("e4b", "local zero-shot", "zero_shot/v4_e4b-zs_1112_2130"),
    ("g327b", "local zero-shot", "zero_shot/v4_g327b-zs_1112_2130"),
    ("moe", "local zero-shot", "zero_shot/v4_moe-zs_1112_2130"),
    ("31b", "local RAG", "rag/v4_31b-rag_1113_0113"),
    ("e2b", "local RAG", "rag/v4_e2b-rag_1113_0113"),
    ("e4b", "local RAG", "rag/v4_e4b-rag_1112_2130"),
    ("g327b", "local RAG", "rag/v4_g327b-rag_1112_2130"),
    ("moe", "local RAG", "rag/v4_moe-rag_1112_2130"),
    ("gemini38flash", "hosted zero-shot", "zero_shot/v4_gemini38flash-zs_1112"),
    ("gpt54", "hosted zero-shot", "zero_shot/v4_gpt54-zs_1112"),
    ("grok43", "hosted zero-shot", "zero_shot/v4_grok43-zs_1112"),
    ("sonnet5", "hosted zero-shot", "zero_shot/v4_sonnet5-zs_1112"),
]


# --------------------------------------------------------------------------------------
# Rule variants (v2.3 ladder). `decide` above is v2.2 and is left as it is.
# --------------------------------------------------------------------------------------
VARIANTS: dict[str, dict] = {
    "A": {"tier1": "confirmed", "route": "closest AND similarity AND entailment",
          "text": "v2.2: same passage; or contained passage with similarity or entailment; or similarity "
                  "with entailment between closest partners."},
    "B": {"tier1": "contained", "route": "closest AND similarity AND entailment",
          "text": "contained passage (no confirmation needed); or similarity with entailment between "
                  "closest partners."},
    "C": {"tier1": "contained", "route": "closest AND (similarity OR entailment)",
          "text": "contained passage; or closest partners with similarity or entailment."},
    "D": {"tier1": "contained", "route": "closest AND similarity",
          "text": "contained passage; or closest partners with similarity (entailment recorded only)."},
    "E": {"tier1": "contained", "route": "similarity AND (finding is the point's best OR point is the finding's best)",
          "text": "contained passage; or similarity where one side is the other's best partner."},
    "G": {"tier1": "contained", "route": "closest AND ((similarity AND entailment) OR similarity at the 99.9th percentile)",
          "text": "contained passage; or closest partners with similarity and entailment, or with "
                  "similarity at the stricter 99.9th-percentile cutoff alone."},
    "F": {"tier1": "contained", "route": "closest AND similarity, both on the quote-inclusive claim view",
          "text": "contained passage; or closest partners with similarity, where the point's claim text "
                  "also includes its quoted sentence."},
}


def meaning_route(variant: str, *, S: bool, E: bool, mb: bool, fb: bool, pb: bool, S999: bool) -> bool:
    """Does the claim route of a variant accept the pair? Position is not looked at.

    S similarity at the cutoff, E entailment, mb closest partners (mutual), fb the point is
    the finding's most similar point, pb the finding is the point's most similar finding,
    S999 similarity at the 99.9th-percentile cutoff. For variant F the caller passes S and
    mb computed on the quote-inclusive view.
    """
    if variant in ("A", "B"):
        return mb and S and E
    if variant == "C":
        return mb and (S or E)
    if variant in ("D", "F"):
        return mb and S
    if variant == "E":
        return S and (fb or pb)
    if variant == "G":
        return mb and ((S and E) or S999)
    raise ValueError(f"unknown variant {variant!r}")


def decide_variant(variant: str, *, same: bool, contained: bool, S: bool, E: bool, mb: bool,
                   fb: bool, pb: bool, S999: bool, same_doc: bool, located: bool) -> tuple[bool, int | None, str]:
    """(match, tier, reason code) under a variant, from criteria that are already decided."""
    if same:
        return True, 1, "T1_SAME_PASSAGE"
    if contained and (S or E):
        return True, 1, "T1_CONTAINED_PASSAGE_CONFIRMED"
    if contained and VARIANTS[variant]["tier1"] == "contained":
        return True, 1, "T1_CONTAINED_PASSAGE"
    if meaning_route(variant, S=S, E=E, mb=mb, fb=fb, pb=pb, S999=S999):
        if not located:
            return True, 3, "T3_UNLOCATED_SAME_CLAIM"
        return (True, 2, "T2_SAME_DOCUMENT_SAME_CLAIM") if same_doc else (True, 3, "T3_OTHER_DOCUMENT_SAME_CLAIM")
    if contained:
        return False, None, "N_CONTAINED_PASSAGE_UNCONFIRMED"
    if S and E:
        return False, None, "N_SAME_CLAIM_NOT_CLOSEST"
    if S:
        return False, None, "N_SIMILAR_ONLY"
    if E:
        return False, None, "N_ENTAILED_ONLY"
    return False, None, "N_NO_EVIDENCE"
