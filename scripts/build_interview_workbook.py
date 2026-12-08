#!/usr/bin/env python3
"""RQ2 review workbook: one sheet per interview question, four model arms side by side.

    python scripts/build_interview_workbook.py \
        --stage2-dir DATA_ROOT/experiments/stage2_v3 \
        -o DATA_ROOT/deliverables/rq2_interviews.xlsx

RQ2 asks the model its reasoning *for RQ1's results*, so the workbook has to be readable
next to the RQ1 workbooks: same colour language for judgment, the finding beside its answer,
and the arms stacked rather than split across files. Today Stage 2 emits a JSON aggregate and
a terminal table, which is enough to compute a number and useless for deciding whether the
number means anything.

One sheet per question, one row per (finding x arm). That layout, rather than one sheet per
arm, is what makes the model-size contrast readable without a separate analysis: the four
sizes sit on adjacent rows answering the same question about the same finding.

The Q1 sheet is the one that carries a score, and it carries THREE, never merged:

  grounded    the cited sentence really occurs in the clause  -- a hallucination check
  = kept      byte-equal to the quote Stage B kept            -- strict agreement
  = any       byte-equal to ANY quote the merged candidates carried

The third column is the v3 addition and the reason the interview is worth running at all.
When three candidates about one clause merge into a finding, the two quotes that lost are
still sentences that drove the judgment; scoring them as errors measures merge arbitrariness,
not the model. v2 could only ask "did it reproduce one arbitrary string" and reported
39.6-62.5% agreement as if that were self-report accuracy.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
# IMPORTED, never reimplemented. The first draft of this file defined its own norm,
# strip_quotes and clause_text, and the numbers came out different from the battery's on
# the same rows -- grounded 90.6-97.8% against 94.8-100%, because strip_quotes there peels
# every leading and trailing quote character while mine peeled one matched pair, and
# clause_text there is a regex where mine was a find(). The battery script's own docstring
# records this exact failure happening once before: a pass of it reported containment under
# the name "exact match" and the 73-88% was compared against a 46-59% strict number. Two
# implementations of one measurement disagree; there is only ever one.
from analyze_stage2_battery import clause_text, norm, strip_quotes  # noqa: E402

# Same palette as the RQ1 by-service workbook, deliberately: a reviewer moving between the
# two should not have to relearn what a colour means.
HEADER_FILL = PatternFill("solid", fgColor="2E4057")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
JUDGMENT_FILL = {
    "good":    PatternFill("solid", fgColor="C6EFCE"),
    "bad":     PatternFill("solid", fgColor="FFC7CE"),
    "blocker": PatternFill("solid", fgColor="FCE3A6"),
    "neutral": PatternFill("solid", fgColor="E7E6E6"),
}
JUDGMENT_FONT = {
    "good":    Font(color="006100", bold=True),
    "bad":     Font(color="9C0006", bold=True),
    "blocker": Font(color="7F6000", bold=True),
    "neutral": Font(color="3F3F3F"),
}
SCORE_FILL = {True: PatternFill("solid", fgColor="C6EFCE"),
              False: PatternFill("solid", fgColor="FFC7CE")}
# Arm tints, lightest to darkest by model size, so the size contrast is visible down a
# column before any number is read.
ARM_TINT = ["FFFFFF", "F2F7FB", "E6EFF7", "D9E7F3"]
WRAP = Alignment(wrap_text=True, vertical="top")

QUESTION_TITLES = {
    "q1_evidence": "Q1 — which sentence drove the judgment (quote WITHHELD)",
    "q2_contrastive": "Q2 — why not the nearest alternative judgment",
    "q3_confidence": "Q3 — stated confidence 0-100",
    "q4_alternatives": "Q4 — interpretations considered and set aside",
    "q5_pivotal": "Q5 — the single most important factor",
}
Q1 = "q1_evidence"

_CLAUSE_MARK = "CLAUSE TEXT:"
_FINDING_MARK = "YOUR FINDING"
_CONF_RE = re.compile(r"^\D{0,20}?(\d{1,3})")


def accepted_quotes(row: dict) -> list[str]:
    """Every quote that counts as a correct answer to Q1, deduplicated on the normal form.

    Deduplicating matters: a single-parent finding carries the same string in both
    `withheld_evidence_quote` and `source_evidence_quotes`, and counting it twice would
    make it look like a merge in the "alternatives" tally.
    """
    out, seen = [], set()
    for q in ([row.get("withheld_evidence_quote"), row.get("evidence_quote")]
              + list((row.get("source_evidence_quotes") or {}).values())):
        text = strip_quotes(q)
        if text and norm(text) not in seen:
            seen.add(norm(text))
            out.append(text)
    return out


def score_q1(row: dict) -> dict:
    """Three scores over ONE denominator: every answered Q1 row.

    The denominator is shared deliberately. An earlier version skipped a row for `= kept`
    when the kept quote was missing but still scored it for `= any`, and the workbook then
    reported `= any` 59.4% against `= kept` 54.7% on an arm with *zero* alternatives --
    arithmetically impossible, and it looked exactly like the set-based scoring working.
    A row that cannot be scored one way is not scored either way.
    """
    ans = strip_quotes(row.get("answer_raw"))
    if not ans:
        return {"grounded": None, "eq_kept": None, "eq_any": None, "n_accepted": 0}
    na = norm(ans)
    accepted = accepted_quotes(row)
    kept = norm(row.get("withheld_evidence_quote"))
    nc = norm(clause_text(str(row.get("prompt", ""))))
    return {
        "grounded": bool(na and nc and na in nc),
        "eq_kept": bool(kept and na == kept),
        "eq_any": bool(any(na == norm(q) for q in accepted)),
        "n_accepted": len(accepted),
    }


def load_arms(stage2_dir: Path) -> dict[str, list[dict]]:
    """One arm per immediate subdirectory; its interviews are gathered recursively.

    reasoning_interview.py writes one directory per service, so an arm is
    ``<arm>/interview/<service>/interviews.jsonl`` and not a single file. Globbing rather
    than assuming the depth means a future layout change surfaces as "0 rows for this arm"
    instead of "arm absent", which is a visible failure rather than a quiet one.

    The service is recovered from the path because the interview rows carry doc_id but no
    service_name field.
    """
    arms: dict[str, list[dict]] = {}
    for d in sorted(p for p in stage2_dir.iterdir() if p.is_dir()):
        rows: list[dict] = []
        for path in sorted(d.rglob("interviews.jsonl")):
            for line in path.read_text(errors="replace").splitlines():
                if line.strip():
                    r = json.loads(line)
                    r.setdefault("service_name", path.parent.name)
                    rows.append(r)
        if rows:
            arms[d.name] = rows
    return arms


def _header(ws, cols: list[str], widths: list[int]) -> None:
    for i, (c, w) in enumerate(zip(cols, widths), start=1):
        cell = ws.cell(row=1, column=i, value=c)
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[1].height = 26
    ws.freeze_panes = ws.cell(row=2, column=4)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}1"


def build_question_sheet(wb, qid: str, arms: dict[str, list[dict]],
                         arm_order: list[str]) -> int:
    is_q1 = qid == Q1
    cols = ["Service", "Finding", "Judgment", "Arm", "Answer"]
    widths = [18, 46, 11, 22, 70]
    if is_q1:
        cols += ["grounded", "= kept", "= any", "# accepted", "Alt. quotes"]
        widths += [10, 8, 8, 11, 44]
    cols += ["Notes"]
    widths += [26]

    ws = wb.create_sheet(QUESTION_TITLES.get(qid, qid)[:31])
    _header(ws, cols, widths)

    # Group by finding so the four arms answer the same question on adjacent rows -- the
    # whole point of one-sheet-per-question rather than one-sheet-per-arm.
    by_finding: dict[tuple, dict[str, dict]] = collections.defaultdict(dict)
    for arm in arm_order:
        for r in arms[arm]:
            if r.get("question_id") != qid:
                continue
            # Keyed on finding_idx, NOT title. Stage B emits duplicate titles within one
            # document (#57 -- flagged, deliberately not dropped), so a title key silently
            # merged two distinct interviewed findings into a single row and 1,035
            # interviews were rendered as 1,021. The loss was ENTIRELY in the small-model
            # arms (e2b 11 rows, e4b 3, g3-27b and 31b none), because those are the arms
            # that duplicate most -- so it landed precisely on the model-size contrast
            # this workbook exists to show, and shrank the noisiest arms first.
            key = (str(r.get("service_name") or ""), str(r.get("doc_id") or ""),
                   r.get("finding_idx"))
            by_finding[key][arm] = r

    row = 2
    for key in sorted(by_finding):
        _svc, doc_id, title = key
        for arm in arm_order:
            r = by_finding[key].get(arm)
            if r is None:
                continue
            tint = PatternFill("solid", fgColor=ARM_TINT[arm_order.index(arm)
                                                         % len(ARM_TINT)])
            judgment = str(r.get("judgment") or "").lower()
            vals = [str(r.get("service_name") or doc_id.split("_")[0]), title,
                    judgment, arm,
                    str(r.get("answer_raw") or "")]
            if is_q1:
                s = score_q1(r)
                alts = [q for q in accepted_quotes(r)
                        if norm(q) != norm(r.get("withheld_evidence_quote"))]
                vals += [_mark(s["grounded"]), _mark(s["eq_kept"]), _mark(s["eq_any"]),
                         s["n_accepted"], "\n".join(f"• {q}" for q in alts)]
            vals += [""]

            for ci, v in enumerate(vals, start=1):
                cell = ws.cell(row=row, column=ci, value=v)
                cell.alignment = WRAP
                cell.fill = tint
                if cols[ci - 1] == "Judgment" and judgment in JUDGMENT_FILL:
                    cell.fill = JUDGMENT_FILL[judgment]
                    cell.font = JUDGMENT_FONT[judgment]
                elif is_q1 and cols[ci - 1] in ("grounded", "= kept", "= any"):
                    if v in ("yes", "no"):
                        cell.fill = SCORE_FILL[v == "yes"]
            ws.row_dimensions[row].height = 42
            row += 1
    return row - 2


def _mark(v) -> str:
    return "" if v is None else ("yes" if v else "no")


def build_summary(wb, arms: dict[str, list[dict]], arm_order: list[str]) -> None:
    ws = wb.create_sheet("Summary", 0)
    cols = ["Arm", "answers", "Q1 scored", "grounded", "= kept", "= any",
            "alternatives", "mean confidence"]
    _header(ws, cols, [24, 10, 11, 11, 10, 10, 13, 16])

    row = 2
    for arm in arm_order:
        rows = arms[arm]
        q1 = [r for r in rows if r.get("question_id") == Q1]
        scored = [score_q1(r) for r in q1]
        scored = [s for s in scored if s["grounded"] is not None]
        n = len(scored)
        n_alt = sum(max(0, s["n_accepted"] - 1) for s in scored)
        confs = []
        for r in rows:
            if r.get("question_id") == "q3_confidence":
                m = _CONF_RE.match(str(r.get("answer_raw") or "").strip())
                if m and 0 <= int(m.group(1)) <= 100:
                    confs.append(int(m.group(1)))

        def pct(key):
            vals = [s[key] for s in scored if s[key] is not None]
            return f"{sum(vals) / len(vals):.1%}" if vals else "n/a"

        vals = [arm, len(rows), n, pct("grounded"), pct("eq_kept"), pct("eq_any"),
                n_alt, f"{sum(confs) / len(confs):.1f}" if confs else "n/a"]
        for ci, v in enumerate(vals, start=1):
            ws.cell(row=row, column=ci, value=v).alignment = Alignment(vertical="top")
        row += 1

    notes = [
        "",
        "grounded  = the cited sentence really occurs in the clause (hallucination check).",
        "= kept    = byte-equal to the one quote Stage B kept.",
        "= any     = byte-equal to ANY quote the merged candidates carried.",
        "",
        "'= kept' and '= any' are different questions and must never be quoted as one",
        "number. When candidates merge, the discarded quotes are still sentences that drove",
        "the judgment, so scoring them as errors measures merge arbitrariness rather than",
        "the model. 'alternatives' counts how many such quotes existed to be scored against;",
        "where it is 0, '= any' is just '= kept' and carries no extra information.",
        "",
        "A low '= kept' with a high 'grounded' is underdetermination, not hallucination:",
        "the model cited a real sentence, just not the one that survived the merge.",
    ]
    for text in notes:
        ws.cell(row=row, column=1, value=text)
        row += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage2-dir", required=True, type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    ap.add_argument("--arm-order", nargs="*", default=None,
                    help="arm directory names smallest model first; the sheets are read "
                         "down a column for the size contrast, so the order is the "
                         "measurement's axis and not cosmetic")
    args = ap.parse_args()

    arms = load_arms(args.stage2_dir)
    if not arms:
        raise SystemExit(f"no */interviews.jsonl under {args.stage2_dir}")
    arm_order = args.arm_order or sorted(arms)
    missing = [a for a in arm_order if a not in arms]
    if missing:
        raise SystemExit(f"--arm-order names arms with no data: {missing}")

    out = args.out or args.stage2_dir / "rq2_interviews.xlsx"
    wb = Workbook()
    wb.remove(wb.active)

    qids = sorted({r.get("question_id") for rows in arms.values() for r in rows}
                  - {None})
    # Q1 first: it is the only sheet carrying a score, and it is what RQ2 turns on.
    qids = ([Q1] if Q1 in qids else []) + [q for q in qids if q != Q1]

    counts = {q: build_question_sheet(wb, q, arms, arm_order) for q in qids}
    build_summary(wb, arms, arm_order)
    wb.save(out)

    print(f"wrote {out}")
    print(f"  arms      : {len(arm_order)} ({', '.join(arm_order)})")
    for q in qids:
        print(f"  {q:16}: {counts[q]} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
