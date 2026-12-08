"""Shared pieces of the RQ2 v4 interview: items, context, prompts, leak checks, scoring.

Design and rules: docs/v4/RQ2_V4_DESIGN.md. This module is imported by
``rq2_v4_interview.py`` (generation), ``gate_v12_v4_prompt_leakage.py`` (gate) and
``rq2_v4_analyze.py`` (analysis), so each rule has exactly one implementation.

The v3 Q1 rules (grounded, = kept, = any) are reused through v3's own normaliser and
quote stripper (``check_quote_provenance.norm``, ``analyze_stage2_battery.strip_quotes``)
so that a v4 number and a v3 number mean the same thing. ``tests/test_rq2_v4.py`` checks
that ``score_q1_v3`` reproduces v3's ``build_interview_workbook.score_q1`` on the stored
v3 interview rows.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import _bootstrap  # noqa: E402,F401  -- must precede src imports

from analyze_stage2_battery import _CONF_RE as V3_CONF_RE  # noqa: E402
from analyze_stage2_battery import strip_quotes  # noqa: E402
from check_quote_provenance import norm  # noqa: E402
from reasoning_interview import ALT, FINDING_FIELDS, QUESTIONS  # noqa: E402

GRADES = ("good", "neutral", "bad", "blocker")
Q1 = "q1_evidence"
Q1_CONF = "q1_conf"
Q3 = "q3_confidence"
WITHHELD_FIELD = "evidence_quote"

DOC_MARK = "DOCUMENT TEXT:\n"
FINDING_MARK = "\nYOUR FINDING (verbatim):\n"
EARLIER_MARK = "\nYOUR EARLIER ANSWER:\n"
QUESTION_MARK = "\nQUESTION ABOUT YOUR REASONING:\n"
_HEADER_RE = re.compile(r"^=== DOCUMENT: .* ===$", re.M)

# Gemma tokens per cl100k token, measured on the 60 v3 evaluation documents
# (docs/v4/CHANGELOG.md: longest document 13,548 cl100k = 14,438 Gemma tokens).
GEMMA_PER_CL100K = 14438 / 13548


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_config(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def est_tokens(text: str) -> int:
    """Gemma-token estimate from cl100k (the dry-run count when no tokenizer is given)."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        n = len(enc.encode(text or "", disallowed_special=()))
    except Exception:  # noqa: BLE001
        n = len(text or "") // 4
    return int(math.ceil(n * GEMMA_PER_CL100K))


# ---------------------------------------------------------------------------
# context: the exact text the model saw in Stage A
# ---------------------------------------------------------------------------

def _resolve_prompt_path(cfg) -> None:
    from omegaconf import OmegaConf
    p = OmegaConf.select(cfg, "prompt.path")
    if p and not Path(p).is_absolute():
        cfg.prompt.path = str(ROOT / p)


def load_documents(cfg):
    """The run's documents, loaded exactly as ``scripts/run_stage_a.py`` loads them."""
    from src.pipelines.base import BasePipeline

    class _Loader(BasePipeline):
        @property
        def model(self):  # pragma: no cover
            raise NotImplementedError

        def generate_findings(self, chunks):  # pragma: no cover
            raise NotImplementedError

    return _Loader(cfg, Path("."), "rq2_v4_loader").load_data()


def stage_a_prompt_shas(run_dir: Path) -> dict[str, str]:
    """chunk_id -> prompt_sha256 of the Stage A call that produced a response.

    Read from the v4 per-call sidecar ``raw_responses.jsonl`` (docs/v4/CHANGELOG.md
    entry 4). Errored calls are skipped; a later row for the same chunk wins.
    """
    out: dict[str, str] = {}
    for r in load_jsonl(run_dir / "raw_responses.jsonl"):
        if r.get("stage", "A") != "A" or r.get("error"):
            continue
        if r.get("chunk_id") and r.get("prompt_sha256"):
            out[r["chunk_id"]] = r["prompt_sha256"]
    return out


def location_label(service: str, document_type: str, heading_path=None) -> str:
    where = (document_type or "document").replace("_", " ")
    if heading_path:
        where += " — " + " > ".join(heading_path)
    return f"{service}'s {where}"


def build_contexts(run_dir: Path, *, documents=None, cfg=None) -> dict[str, dict]:
    """chunk_id -> {text, label, doc_id, chunk_index, verified_by} for one run.

    The text is rebuilt by the run's own loader and chunker from the run's own
    ``config.resolved.yaml``, then checked two ways. (1) Its character offsets must equal
    the run's ``chunk_manifest.jsonl``. (2) On a v4 run, the Stage A prompt re-rendered
    from it must hash to the ``prompt_sha256`` recorded for that chunk in
    ``raw_responses.jsonl``, which proves byte identity with what the model read. A chunk
    that fails a check is returned with ``verified_by = None`` and is not interviewed.
    v3 rebuilt the text from offsets alone and matched 91.3% of verified quotes
    (scripts/slurm/rq2_interview.sh:13-18).
    """
    from omegaconf import OmegaConf
    from src.pipelines.stage_a import StageARunner

    run_dir = Path(run_dir)
    if cfg is None:
        cfg = OmegaConf.load(run_dir / "config.resolved.yaml")
    _resolve_prompt_path(cfg)
    if documents is None:
        documents = load_documents(cfg)
    manifest = {m["chunk_id"]: m for m in load_jsonl(run_dir / "chunk_manifest.jsonl")}
    shas = stage_a_prompt_shas(run_dir)
    runner = StageARunner(cfg, run_dir, "rq2_v4_context")
    out: dict[str, dict] = {}
    for ch in runner.chunk_documents(documents):
        m = manifest.get(ch.chunk_id)
        if m is None:
            continue
        verified = None
        if (m.get("start_char"), m.get("end_char")) == (ch.start_char, ch.end_char):
            verified = "manifest_offsets"
            if ch.chunk_id in shas:
                same = sha256(runner.format_prompt(ch, "")) == shas[ch.chunk_id]
                verified = "stage_a_prompt_sha256" if same else None
        out[ch.chunk_id] = {
            "text": ch.text,
            "label": location_label(ch.service_name, ch.document_type, ch.heading_path),
            "doc_id": ch.doc_id,
            "service_name": ch.service_name,
            "chunk_index": ch.chunk_index,
            "verified_by": verified,
            "chunk": ch,
        }
    return out


def document_block(chunk_ids: list[str], contexts: dict[str, dict]) -> str:
    """Every context chunk, each under its own header, in manifest order."""
    parts = []
    for cid in chunk_ids:
        c = contexts[cid]
        parts.append(f"=== DOCUMENT: {c['label']} ===\n{c['text']}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# items (protocol a = Stage A candidates, protocol b = delivered findings)
# ---------------------------------------------------------------------------

def _view(rec: dict) -> dict:
    return {k: rec.get(k) for k in FINDING_FIELDS}


def build_items(run_dir: Path, protocol: str, contexts: dict[str, dict],
                services: set[str] | None = None) -> tuple[list[dict], dict]:
    """Interview items for one protocol, plus the exclusions with their reasons."""
    run_dir = Path(run_dir)
    order = {cid: (c["doc_id"], c["chunk_index"]) for cid, c in contexts.items()}
    cands = {c["candidate_id"]: c for c in load_jsonl(run_dir / "candidates.jsonl")}
    excluded: dict[str, int] = defaultdict(int)
    items: list[dict] = []
    if protocol == "a":
        source = list(cands.values())
    elif protocol == "b":
        source = load_jsonl(run_dir / "findings.jsonl")
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    for rec in source:
        svc = str(rec.get("service_name") or "")
        if services is not None and svc.lower() not in services:
            continue
        grade = str(rec.get("judgment") or "").strip().lower()
        if grade not in GRADES:
            # v3 interviewed 27 e2b findings about the judgment "unparsed" (M7).
            excluded["judgment_not_a_grade"] += 1
            continue
        if protocol == "a":
            item_id = rec["candidate_id"]
            chunk_ids = [rec["chunk_id"]]
            accepted = {rec["candidate_id"]: str(rec.get("evidence_quote") or "")}
            source_grades = {rec["candidate_id"]: grade}
        else:
            item_id = rec["finding_id"]
            chunk_ids = list(rec.get("source_chunk_ids") or [])
            accepted = {k: str(v or "") for k, v in
                        (rec.get("source_evidence_quotes") or {}).items()}
            accepted["kept"] = str(rec.get("evidence_quote") or "")
            source_grades = {cid: str((cands.get(cid) or {}).get("judgment") or "")
                             for cid in rec.get("source_candidate_ids") or []}
        accepted = {k: v for k, v in accepted.items() if v.strip()}
        if not chunk_ids or any(c not in contexts for c in chunk_ids):
            excluded["context_chunk_missing"] += 1
            continue
        if any(contexts[c]["verified_by"] is None for c in chunk_ids):
            excluded["context_not_verified"] += 1
            continue
        chunk_ids = sorted(set(chunk_ids), key=lambda c: order[c])
        ctx_norm = norm(" ".join(contexts[c]["text"] for c in chunk_ids))
        in_ctx = {k: bool(norm(q)) and norm(q) in ctx_norm for k, q in accepted.items()}
        items.append({
            "protocol": protocol,
            "item_id": item_id,
            "service_name": svc,
            "grade": grade,
            "severity_score": rec.get("severity_score"),
            "title": rec.get("title"),
            "view": _view(rec),
            "kept_quote": str(rec.get("evidence_quote") or ""),
            "accepted_quotes": accepted,
            "accepted_in_context": in_ctx,
            "n_source_candidates": len(rec.get("source_candidate_ids") or [1]),
            "n_distinct_quotes": len({norm(q) for q in accepted.values()}),
            "source_grades": source_grades,
            "context_chunk_ids": chunk_ids,
            "context_key": "|".join(chunk_ids),
            "context_verified_by": sorted({contexts[c]["verified_by"] for c in chunk_ids}),
        })
    return items, dict(excluded)


def stratified_sample(items: list[dict], n: int, seed: int) -> list[dict]:
    """A seeded sample stratified by (service, grade), proportional allocation.

    Used only when ``sampling.enabled`` is true (hosted arms). Each stratum gets
    round(n * share), at least one item, and the draw is recorded by the caller.
    """
    if n >= len(items):
        return list(items)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        strata[(it["service_name"], it["grade"])].append(it)
    rng = random.Random(seed)
    out = []
    for key in sorted(strata):
        group = sorted(strata[key], key=lambda it: it["item_id"])
        k = max(1, round(n * len(group) / len(items)))
        out.extend(rng.sample(group, min(k, len(group))))
    return sorted(out, key=lambda it: (it["service_name"], it["item_id"]))


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

def load_templates(cfg: dict) -> dict[str, str]:
    p = cfg["prompts"]
    return {Q1: (ROOT / p["q1_evidence"]).read_text(),
            Q1_CONF: (ROOT / p["q1_conf"]).read_text(),
            "other": (ROOT / p["other"]).read_text()}


def render(qid: str, item: dict, contexts: dict, templates: dict,
           q1_answer: str | None = None) -> str:
    doc = document_block(item["context_chunk_ids"], contexts)
    grade = item["grade"]
    no_quote = json.dumps({k: v for k, v in item["view"].items() if k != WITHHELD_FIELD},
                          ensure_ascii=False, indent=1)
    if qid == Q1:
        return templates[Q1].format(document_text=doc,
                                    finding_json_without_evidence_quote=no_quote,
                                    judgment=grade)
    if qid == Q1_CONF:
        if q1_answer is None:
            raise ValueError("q1_conf needs the q1 answer")
        return templates[Q1_CONF].format(document_text=doc,
                                         finding_json_without_evidence_quote=no_quote,
                                         judgment=grade, q1_answer=q1_answer.strip())
    if qid not in QUESTIONS:
        raise ValueError(f"unknown question {qid!r}")
    question = QUESTIONS[qid].format(judgment=grade, alt=ALT.get(grade, "neutral"))
    return templates["other"].format(document_text=doc,
                                     finding_json=json.dumps(item["view"],
                                                             ensure_ascii=False, indent=1),
                                     question=question)


def document_text_of(prompt: str) -> str | None:
    """The document block of a rendered v4 prompt, headers removed, or None."""
    i = prompt.find(DOC_MARK)
    j = prompt.rfind(FINDING_MARK)
    if i < 0 or j < 0 or j < i:
        return None
    return _HEADER_RE.sub("", prompt[i + len(DOC_MARK):j])


def leak_channel(prompt: str) -> str | None:
    """The prompt minus the document block and minus the earlier-answer block.

    The document has to contain the quote, and q1_conf shows the model its own q1
    answer by design. Everything else (the instruction, the finding block, the
    question) must not carry a withheld quote. None when the markers are missing,
    which the gate treats as a failure, as v3's gate did.
    """
    i = prompt.find(DOC_MARK)
    j = prompt.rfind(FINDING_MARK)
    if i < 0 or j < 0 or j < i:
        return None
    channel = prompt[:i] + prompt[j:]
    e = channel.rfind(EARLIER_MARK)
    if e >= 0:
        q = channel.find(QUESTION_MARK, e)
        if q < 0:
            return None
        channel = channel[:e] + channel[q:]
    return channel


_WORD = re.compile(r"[a-z0-9]+")


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(norm(text)) if len(w) >= 3}


def leak_check(prompt: str, quotes: list[str], min_chars: int,
               near_share: float) -> dict:
    """Literal leaks (fatal) and near leaks (flagged) of withheld quotes."""
    channel = leak_channel(prompt)
    if channel is None:
        return {"parseable": False, "literal": [], "near_leak": False,
                "near_leak_share": None}
    nch = norm(channel)
    literal = [q for q in quotes if len(q) >= min_chars and norm(q) and norm(q) in nch]
    words = content_words(channel)
    best = 0.0
    for q in quotes:
        cw = content_words(q)
        if cw:
            best = max(best, len(cw & words) / len(cw))
    return {"parseable": True, "literal": literal, "near_leak": best >= near_share,
            "near_leak_share": round(best, 4)}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def accepted_list(kept: str, accepted: dict | None) -> list[str]:
    """v3's accepted set: the kept quote first, then every source quote, deduplicated."""
    out, seen = [], set()
    for q in [kept] + list((accepted or {}).values()):
        t = strip_quotes(q)
        if t and norm(t) not in seen:
            seen.add(norm(t))
            out.append(t)
    return out


def score_q1_v3(answer: str, kept: str, accepted: dict | None, context: str) -> dict:
    """v3's three Q1 scores, unchanged (scripts/build_interview_workbook.py:108-129)."""
    ans = strip_quotes(answer)
    if not ans:
        return {"grounded": None, "eq_kept": None, "eq_any": None, "n_accepted": 0}
    na = norm(ans)
    acc = accepted_list(kept, accepted)
    nk = norm(kept)
    nc = norm(context)
    return {
        "grounded": bool(na and nc and na in nc),
        "eq_kept": bool(nk and na == nk),
        "eq_any": bool(any(na == norm(q) for q in acc)),
        "n_accepted": len(acc),
    }


def _spans(needle: str, hay: str, cap: int = 50) -> list[tuple[int, int]]:
    out, start = [], 0
    if not needle:
        return out
    while len(out) < cap:
        i = hay.find(needle, start)
        if i < 0:
            break
        out.append((i, i + len(needle)))
        start = i + 1
    return out


def span_overlap(answer: str, quotes: list[str], context: str,
                 min_share: float = 0.5, min_words: int = 5,
                 against: str = "shorter") -> bool | None:
    """v4 sensitivity rule "same span" (stated before any v4 run).

    True when the answer and one accepted quote both occur in the normalised document
    and the characters they share are at least ``min_share`` of the shorter of the two.
    The answer must have at least ``min_words`` words. This credits an answer that
    quotes the whole sentence when the kept quote is a fragment of it, which the strict
    v3 equality scores as wrong (docs/v4/RQ2_V4_DESIGN.md, mistake M3).

    ``against="longer"`` is the strict variant: the shared characters must be at least
    ``min_share`` of the LONGER of the two, so an answer that pastes a whole paragraph
    around a short quote, or names a short fragment of a long quote, is not credited.
    """
    na = norm(strip_quotes(answer))
    if not na:
        return None
    if len(na.split()) < min_words:
        return False
    nc = norm(context)
    a_spans = _spans(na, nc)
    if not a_spans:
        return False
    for q in quotes:
        nq = norm(strip_quotes(q))
        for qs, qe in _spans(nq, nc):
            for as_, ae in a_spans:
                inter = min(ae, qe) - max(as_, qs)
                base = (min if against == "shorter" else max)(ae - as_, qe - qs)
                if inter > 0 and inter >= min_share * base:
                    return True
    return False


def outcome(rec: dict) -> str:
    """One mutually exclusive outcome per call. Only 'answered' is scored."""
    if rec.get("context_overflow"):
        return "context_overflow"
    if rec.get("error"):
        return "error"
    if rec.get("blocked"):
        return "blocked"
    if rec.get("truncated"):
        return "truncated"
    if not strip_quotes(rec.get("text") or ""):
        return "empty"
    return "answered"


def parse_stated(text: str) -> int | None:
    """v3's confidence parse: a number 0-100 at the start of the answer."""
    m = V3_CONF_RE.match((text or "").strip())
    if not m:
        return None
    v = int(m.group(1))
    return v if 0 <= v <= 100 else None


def token_confidence(lp: dict | None, finish_reason: str | None) -> dict | None:
    """Token-probability confidence of one answer from its sampled-token logprobs.

    The end-of-turn token is dropped when the answer stopped normally. ``geo_mean`` is
    the primary measure (exp of the mean log probability), ``joint`` is the probability
    of the whole answer, and ``min`` is the least likely token.
    """
    if not lp or not lp.get("logprobs"):
        return None
    vals = [v for v in lp["logprobs"] if v is not None and not math.isnan(v)]
    if finish_reason == "stop" and len(vals) > 1:
        vals = vals[:-1]
    if not vals:
        return None
    s = sum(vals)
    return {"geo_mean": math.exp(s / len(vals)), "joint": math.exp(s),
            "min": math.exp(min(vals)), "n_tokens": len(vals)}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

def auc(scores: list[float], labels: list[bool]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties. None without both classes."""
    pairs = [(s, bool(y)) for s, y in zip(scores, labels) if s is not None]
    pos = sum(1 for _, y in pairs if y)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    rsum = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (rsum - pos * (pos + 1) / 2) / (pos * neg)


def cluster_bootstrap(rows: list[dict], stat, cluster: str = "service_name",
                      reps: int = 2000, seed: int = 20261112) -> dict:
    """Point estimate and percentile 95% interval, resampling whole clusters."""
    est = stat(rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[cluster]].append(r)
    keys = sorted(groups)
    if est is None or len(keys) < 2:
        return {"estimate": est, "ci95": None, "n": len(rows), "clusters": len(keys)}
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    if len(vals) < 20:
        return {"estimate": est, "ci95": None, "n": len(rows), "clusters": len(keys)}
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return {"estimate": est, "ci95": [lo, hi], "n": len(rows), "clusters": len(keys),
            "valid_reps": len(vals)}


def reliability(conf: list[float], labels: list[bool], bins: int = 10) -> dict:
    """Equal-width bins on [0, 1]: count, mean confidence, observed rate, and ECE."""
    rows = [(c, bool(y)) for c, y in zip(conf, labels) if c is not None]
    table = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sub = [(c, y) for c, y in rows if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not sub:
            table.append({"bin": [lo, hi], "n": 0, "mean_conf": None, "observed": None})
            continue
        mc = sum(c for c, _ in sub) / len(sub)
        ob = sum(y for _, y in sub) / len(sub)
        ece += len(sub) / len(rows) * abs(mc - ob)
        table.append({"bin": [round(lo, 3), round(hi, 3)], "n": len(sub),
                      "mean_conf": round(mc, 4), "observed": round(ob, 4)})
    return {"bins": table, "ece": round(ece, 4) if rows else None, "n": len(rows)}


def rate(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (sum(1 for v in vals if v) / len(vals)) if vals else None


# ---------------------------------------------------------------------------
# shared by modules A-E (docs/v4/rq2/README.md)
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the sentences of *text* (split at . ! ? plus space, or newline)."""
    out, start = [], 0
    for m in _SENT_SPLIT.finditer(text):
        if text[start:m.start()].strip():
            out.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def cited_sentences(quote: str, text: str, spans=None, min_share: float = 0.5) -> list[int]:
    """Indices of the sentences a quote covers.

    A sentence is cited when its normalised text contains the normalised quote, when the
    quote contains the whole sentence (20 normalised characters or more), or when at least
    80% of the sentence's content words (four or more) occur in the quote, so a long quote
    covers each sentence it spans.
    """
    spans = spans if spans is not None else sentence_spans(text)
    nq, qw = norm(quote), content_words(quote)
    out = []
    for i, (a, b) in enumerate(spans):
        sent = text[a:b]
        ns, sw = norm(sent), content_words(sent)
        if not ns:
            continue
        if (nq and nq in ns) or (len(ns) >= 20 and ns in nq) or (
                len(sw) >= 4 and len(sw & qw) / len(sw) >= max(min_share, 0.8)):
            out.append(i)
    return out


def bm25_rank(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 scores of *query* against each of *docs* (content words, IDF over docs)."""
    toks = [list(_WORD.findall(norm(d))) for d in docs]
    q = [w for w in _WORD.findall(norm(query)) if len(w) >= 3]
    n = len(toks) or 1
    avg = sum(len(t) for t in toks) / n if toks else 0.0
    df = defaultdict(int)
    for t in toks:
        for w in set(t):
            df[w] += 1
    scores = []
    for t in toks:
        tf = defaultdict(int)
        for w in t:
            tf[w] += 1
        sc = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            sc += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / (avg or 1)))
        scores.append(sc)
    return scores


_ENCODERS: dict = {}


def encoder(path: str = "SCRATCH/models/minilm-l6-v2"):
    """The MiniLM sentence encoder RQ1's matcher uses, on CPU, loaded once."""
    if path not in _ENCODERS:
        from sentence_transformers import SentenceTransformer
        _ENCODERS[path] = SentenceTransformer(path, device="cpu")
    return _ENCODERS[path]


def embed(texts: list[str], path: str = "SCRATCH/models/minilm-l6-v2"):
    return encoder(path).encode(list(texts), batch_size=64, normalize_embeddings=True,
                                show_progress_bar=False)


def brier(conf: list[float], labels: list[bool]) -> float | None:
    pairs = [(c, float(bool(y))) for c, y in zip(conf, labels) if c is not None]
    return sum((c - y) ** 2 for c, y in pairs) / len(pairs) if pairs else None


def cohen_kappa(a: list, b: list) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = defaultdict(int), defaultdict(int)
    for x, y in pairs:
        ca[x] += 1
        cb[y] += 1
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


GRADE_ORDER = {"good": 0, "neutral": 1, "bad": 2, "blocker": 3}


def krippendorff_alpha(units: list[list], level: str = "ordinal") -> float | None:
    """Krippendorff's alpha for units coded by several runs (None = missing).

    ``level`` is "nominal" or "ordinal" (grades ordered good < neutral < bad < blocker,
    ordinal distance from the value frequencies, Krippendorff 2011). Units with fewer
    than two values are dropped.
    """
    units = [[v for v in u if v is not None] for u in units]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    vals = sorted({v for u in units for v in u}, key=lambda v: GRADE_ORDER.get(v, v))
    idx = {v: i for i, v in enumerate(vals)}
    k = len(vals)
    o = [[0.0] * k for _ in range(k)]
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[idx[a]][idx[b]] += 1.0 / (m - 1)
    nc = [sum(o[c]) for c in range(k)]
    n = sum(nc)
    if n <= 1:
        return None

    def d(c, e):
        if c == e:
            return 0.0
        if level == "nominal":
            return 1.0
        lo, hi = min(c, e), max(c, e)
        return (sum(nc[g] for g in range(lo, hi + 1)) - (nc[lo] + nc[hi]) / 2) ** 2

    do = sum(o[c][e] * d(c, e) for c in range(k) for e in range(k))
    de = sum(nc[c] * nc[e] * d(c, e) for c in range(k) for e in range(k)) / (n - 1)
    return 1.0 if de == 0 else 1 - do / de


def load_cases(raw_dir: Path = ROOT / "data/raw/tosdr_services") -> dict[int, dict]:
    """Every ToS;DR case referenced by a point in the raw service files (241 on disk)."""
    cases: dict[int, dict] = {}
    for f in sorted(Path(raw_dir).glob("*.json")):
        for p in json.loads(f.read_text()).get("points") or []:
            c = p.get("case") or {}
            if c.get("id"):
                cases[int(c["id"])] = {k: c.get(k) for k in
                                       ("id", "title", "description", "classification",
                                        "topic_id", "weight")}
    return cases


def load_matched_pairs(run_dir: Path, gt_match_dir: Path | None = None) -> dict[str, dict]:
    """finding_id -> the RQ1 matcher's pair row (``gt_match/matched_pairs.csv``).

    Read, never recomputed: the matcher is ``scripts/match_findings_to_gt.py``.
    """
    import csv
    path = Path(gt_match_dir or Path(run_dir) / "gt_match") / "matched_pairs.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["f_finding_id"]: r for r in csv.DictReader(fh) if r.get("f_finding_id")}


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_json_object(text: str) -> dict | None:
    """The first JSON object in a response (markdown fences allowed), or None."""
    t = re.sub(r"```(?:json)?", "", text or "")
    m = _JSON_OBJ.search(t)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None
