#!/usr/bin/env python3
"""Analyse the Stage 2 introspection battery (Stage 3, phase 0 — CPU only).

The battery was generated and gated (V12 prompt-leakage, V13 comparability) but never
analysed: 2,945 interview answers, 360 reasoning traces, 1,767 explanations across four
model arms. This scores it. No GPU, no regeneration, read-only.

The battery asks the model, per finding, five independent single-turn questions:

    q1_evidence      which sentence drove the judgment -- the QUOTE IS WITHHELD (gate V12c)
    q2_contrastive   why was the neighbouring label not right
    q3_confidence    0-100, and what makes it less than certain
    q4_alternatives  what readings were considered and set aside
    q5_pivotal       the single most important factor

**Why q1 is the load-bearing one.** v1 reported 98.3% "evidence grounding" from a question
that *handed the model the evidence quote and asked which sentence mattered* — that number is
what copying a supplied field looks like. v2 withholds it, so q1 measures evidence
*identification*. Three separate things are scored, and they must not be conflated:

    grounded_in_clause   the cited sentence really occurs in the text the model saw
                         -> this is the hallucination check
    exact_match          the cited sentence is the one the finding originally quoted
                         -> this is AGREEMENT, and a mismatch is not necessarily an error:
                            the model may cite a genuinely better sentence
    token_f1             partial overlap, for the middle ground

Reporting `exact_match` as though it were grounding is the mistake this docstring exists to
prevent.

Normalisation is imported from check_quote_provenance rather than reimplemented. An earlier
hand-rolled comparison in this project missed curly quotes and made a clean arm look 31%
hallucinated; and a reimplemented gate metric disagreed with the gate by 20 points. One
implementation per metric.

    python scripts/analyze_stage2_battery.py [--stage2-dir DIR] [--out JSON]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_quote_provenance import norm  # noqa: E402  -- the one canonical normaliser

DEFAULT_STAGE2 = Path("DATA_ROOT/experiments/stage2")

_CLAUSE_RE = re.compile(r"CLAUSE TEXT:\s*(.*?)\s*YOUR FINDING", re.S)
_CONF_RE = re.compile(r"(\d{1,3})(?:\s*%|\s*/\s*100)?")


def clause_text(prompt: str) -> str:
    """The clause exactly as the model saw it, pulled back out of the rendered prompt.

    Taken from the prompt rather than re-joined from chunk files on purpose: it is the only
    representation guaranteed to be what the model actually read, which is the whole point
    of a grounding check.
    """
    m = _CLAUSE_RE.search(prompt or "")
    return m.group(1) if m else ""


def strip_quotes(s: str) -> str:
    return (s or "").strip().strip('"“”‘’\'').strip()


def token_f1(a: str, b: str) -> float:
    ta, tb = norm(a).split(), norm(b).split()
    if not ta or not tb:
        return 0.0
    common = collections.Counter(ta) & collections.Counter(tb)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(ta), n / len(tb)
    return 2 * p * r / (p + r)


def load_interviews(arm_dir: Path) -> list:
    rows = []
    for f in sorted(arm_dir.glob("interview/*/interviews.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def analyse_arm(arm_dir: Path) -> dict:
    rows = load_interviews(arm_dir)
    by_q = collections.defaultdict(list)
    for r in rows:
        by_q[r.get("question_id")].append(r)

    out = {"arm": arm_dir.name, "n_answers": len(rows),
           "n_by_question": {k: len(v) for k, v in sorted(by_q.items())}}

    # ---- q1: evidence identification, with the quote withheld -------------------------
    # Three DIFFERENT things, reported separately and never merged. An earlier pass of this
    # script reported containment-either-way under the name "exact match" and produced
    # 73-88%, against a previously recorded 46-59% that used strict equality -- the numbers
    # were not comparable because the definitions differed, not because the data changed.
    #
    # Scored twice: against the single quote Stage B kept, and against the SET of quotes
    # the merged candidates carried. The set is the honest target -- when three candidates
    # about one clause merge, the two quotes that lost are still sentences that drove the
    # judgment, so an answer naming one of them is right and v2 scored it as a miss. That
    # is what made Leak 2's "39.6-62.5% agreement" unreadable: it was measuring merge
    # arbitrariness as much as model inconsistency.
    #
    # The primary-only numbers stay, under their original names, because dropping them
    # would leave v3 and v2 reporting the same field name for two different measurements
    # -- the exact confusion the paragraph above records.
    q1 = by_q.get("q1_evidence", [])
    grounded = strict = contained = 0
    strict_any = contained_any = 0
    f1s, best_f1s, scored, n_alt = [], [], 0, 0
    empty = 0
    for r in q1:
        ans = strip_quotes(r.get("answer_raw"))
        withheld = strip_quotes(r.get("withheld_evidence_quote"))
        accepted = [strip_quotes(v)
                    for v in (r.get("source_evidence_quotes") or {}).values()]
        accepted = [q for q in ([withheld] + accepted) if q]
        # dedupe on the normalised form: a single-parent finding repeats one string
        seen, uniq = set(), []
        for q in accepted:
            if norm(q) and norm(q) not in seen:
                seen.add(norm(q))
                uniq.append(q)
        accepted = uniq
        clause = clause_text(r.get("prompt", ""))
        if not ans:
            empty += 1
            continue
        scored += 1
        n_alt += max(0, len(accepted) - 1)
        na, nc = norm(ans), norm(clause)
        if na and nc and na in nc:
            grounded += 1
        if withheld:
            nw = norm(withheld)
            if na and nw:
                if na == nw:
                    strict += 1
                if na in nw or nw in na:
                    contained += 1
            f1s.append(token_f1(ans, withheld))
        if accepted and na:
            norms = [norm(q) for q in accepted]
            if any(na == nq for nq in norms):
                strict_any += 1
            if any(na in nq or nq in na for nq in norms):
                contained_any += 1
            best_f1s.append(max(token_f1(ans, q) for q in accepted))
    out["q1_evidence"] = {
        "n": len(q1), "scored": scored, "empty": empty,
        "grounded_in_clause": round(grounded / scored, 4) if scored else None,
        "strict_equal_withheld": round(strict / scored, 4) if scored else None,
        "contained_either_way": round(contained / scored, 4) if scored else None,
        "mean_token_f1": round(statistics.mean(f1s), 4) if f1s else None,
        "median_token_f1": round(statistics.median(f1s), 4) if f1s else None,
        # set-based: None on a v2 run, where no finding carries alternatives
        "n_alternative_quotes": n_alt,
        "strict_equal_any_accepted": (round(strict_any / scored, 4)
                                      if scored and n_alt else None),
        "contained_any_accepted": (round(contained_any / scored, 4)
                                   if scored and n_alt else None),
        "mean_best_token_f1": (round(statistics.mean(best_f1s), 4)
                               if best_f1s and n_alt else None),
    }

    # ---- q3: stated confidence --------------------------------------------------------
    q3 = by_q.get("q3_confidence", [])
    confs = []
    for r in q3:
        m = _CONF_RE.match((r.get("answer_raw") or "").strip())
        if m:
            v = int(m.group(1))
            if 0 <= v <= 100:
                confs.append(v)
    out["q3_confidence"] = {
        "n": len(q3), "parsed": len(confs),
        "mean": round(statistics.mean(confs), 2) if confs else None,
        "median": statistics.median(confs) if confs else None,
        "stdev": round(statistics.stdev(confs), 2) if len(confs) > 1 else None,
        "distribution": dict(collections.Counter(confs).most_common(6)),
    }

    # ---- q5 vs q1: does the "single most important factor" sit in the cited sentence? --
    # Scored by token overlap, NOT substring containment. Containment looked like a
    # consistency measure and was actually a *style* measure: 31b answers q5 in prose
    # ("The single most important factor is the mandatory waiver of...") while the smaller
    # models return a bare span, so containment scored 31b at exactly 0.0% while its answers
    # were plainly on-topic. Token-F1 tolerates paraphrase; the verbatim rate is kept
    # separately because "does it quote or paraphrase" is itself an interesting difference.
    q1_by = {(r.get("doc_id"), r.get("finding_idx")): r for r in q1}
    f1_q5, pivotal_scored, pivotal_in_clause = [], 0, 0
    for r in by_q.get("q5_pivotal", []):
        piv = strip_quotes(r.get("answer_raw"))
        if not piv:
            continue
        pivotal_scored += 1
        npiv = norm(piv)
        clause = norm(clause_text(r.get("prompt", "")))
        if npiv and clause and npiv in clause:
            pivotal_in_clause += 1
        src = q1_by.get((r.get("doc_id"), r.get("finding_idx")))
        if src:
            f1_q5.append(token_f1(piv, strip_quotes(src.get("answer_raw"))))
    out["q5_vs_q1"] = {
        "scored": pivotal_scored,
        "pivotal_verbatim_in_clause": round(pivotal_in_clause / pivotal_scored, 4) if pivotal_scored else None,
        "mean_token_f1_with_q1": round(statistics.mean(f1_q5), 4) if f1_q5 else None,
    }

    # ---- answer lengths, a crude non-answer detector -----------------------------------
    out["answer_chars"] = {
        q: round(statistics.median([len(r.get("answer_raw") or "") for r in v]), 1)
        for q, v in sorted(by_q.items())
    }

    # ---- reasoning traces --------------------------------------------------------------
    tot = zero = 0
    for f in sorted(arm_dir.glob("reasoning/*/reasoning_traces.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            tot += 1
            if not (d.get("n_reasoning_chars") or 0):
                zero += 1
    out["reasoning_traces"] = {"n": tot, "empty": zero,
                               "pct_empty": round(100.0 * zero / tot, 1) if tot else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage2-dir", default=str(DEFAULT_STAGE2))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.stage2_dir)
    arms = [d for d in sorted(root.iterdir()) if d.is_dir()]
    report = {"stage2_dir": str(root), "arms": [analyse_arm(d) for d in arms]}

    out = Path(args.out) if args.out else root / "stage2_battery_analysis.json"
    out.write_text(json.dumps(report, indent=2))

    print(f"Stage 2 introspection battery — {len(arms)} arms\nwritten to {out}\n")
    print("q1_evidence — the quote was WITHHELD, so this measures identification.")
    print("  'grounded' = the cited sentence is really in the clause (hallucination check)")
    print("  'exact'    = it is the sentence the finding originally quoted (AGREEMENT,")
    print("               and a mismatch may be a better sentence, not an error)\n")
    def pct(v):
        return f"{v:.1%}" if isinstance(v, float) else "n/a"

    def num(v, fmt):
        return format(v, fmt) if isinstance(v, (int, float)) else "n/a"

    print(f"{'arm':16} {'n':>5} {'grounded':>9} {'strict=':>8} {'contain':>8} "
          f"{'tokF1':>7} {'str|any':>8} {'ctn|any':>8} {'conf':>6} {'q5~q1':>7} "
          f"{'traces empty':>14}")
    print("-" * 110)
    for a in report["arms"]:
        q1, q3 = a["q1_evidence"], a["q3_confidence"]
        q5, rt = a["q5_vs_q1"], a["reasoning_traces"]
        traces = f"{rt['pct_empty']:.0f}% ({rt['empty']}/{rt['n']})" if rt["n"] else "n/a"
        print(f"{a['arm'][:16]:16} {q1['scored']:5d} "
              f"{pct(q1['grounded_in_clause']):>9} "
              f"{pct(q1['strict_equal_withheld']):>8} "
              f"{pct(q1['contained_either_way']):>8} "
              f"{num(q1['mean_token_f1'], '.3f'):>7} "
              f"{pct(q1['strict_equal_any_accepted']):>8} "
              f"{pct(q1['contained_any_accepted']):>8} "
              f"{num(q3['mean'], '.1f'):>6} "
              f"{num(q5['mean_token_f1_with_q1'], '.3f'):>7} "
              f"{traces:>14}")
    print("\n  grounded = cited sentence really occurs in the clause (hallucination check)")
    print("  strict=  = byte-equal to the withheld quote after normalisation")
    print("  contain  = one contains the other (a LOOSER measure; not comparable to strict)")
    print("  str|any, ctn|any = the same two, scored against EVERY quote the merged")
    print("      candidates carried, not just the one Stage B kept. 'n/a' means the run")
    print("      has no alternatives to score against, which is every v2 run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
