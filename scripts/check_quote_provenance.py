#!/usr/bin/env python3
"""Where did each finding's evidence_quote come from? (failure-register #80)

Read-only, over finished artefacts. For every Stage B finding this asks whether its
``evidence_quote`` traces to a parent candidate's QUOTE -- the only legitimate source --
or to a parent's own TITLE / EXPLANATION, which is Stage B copying its own generated
prose into a field the reader will take as verbatim contract text.

Deliberately checked against the finding's OWN parent candidates rather than the scraped
corpus. Two reasons: it needs no fuzzy service-name-to-directory matching (a known source
of error in this project), and it isolates the specific defect #80 describes -- Stage B
inventing a quote -- from the separate question of whether Stage A quoted correctly.

    grounded        quote matches a parent candidate's evidence_quote
    stage_b_prose   quote matches a parent's title or explanation instead   <- #80
    unmatched       matches nothing in any parent

`unmatched` is NOT automatically a hallucination: Stage B may abridge with an ellipsis or
trim, and either breaks a substring test. The abridgement column separates those out.

Normalisation is load-bearing. An earlier hand-check of this used a plain strip('"') that
missed curly quotes and made a clean arm look 31% hallucinated. Curly quotes, curly
apostrophes, ellipsis characters and whitespace are all folded here before comparing.

    python scripts/check_quote_provenance.py RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

# The exact characters that made a previous manual pass wrong.
_FOLD = {
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "–": "-", "—": "-", "−": "-",
    " ": " ", "…": "...",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    for a, b in _FOLD.items():
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def load(path: Path) -> list:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def analyse(run_dir: Path) -> dict:
    cands = {c.get("candidate_id"): c for c in load(run_dir / "candidates.jsonl")}
    finds = load(run_dir / "findings.jsonl")

    counts = {"grounded": 0, "stage_b_prose": 0, "unmatched": 0, "no_parents": 0}
    abridged = 0
    examples = {"stage_b_prose": [], "unmatched": []}

    for f in finds:
        q = norm(f.get("evidence_quote"))
        ids = f.get("source_candidate_ids") or []
        if isinstance(ids, str):
            try:
                ids = json.loads(ids.replace("'", '"'))
            except Exception:
                ids = []
        parents = [cands[i] for i in ids if i in cands]
        if not q or not parents:
            counts["no_parents"] += 1
            continue

        pq = [norm(p.get("evidence_quote")) for p in parents]
        pp = [norm(p.get("title")) for p in parents] + \
             [norm(p.get("explanation")) for p in parents]

        if any(q and (q in s or s in q) for s in pq if s):
            counts["grounded"] += 1
        elif any(q and (q in s or s in q) for s in pp if s):
            counts["stage_b_prose"] += 1
            if len(examples["stage_b_prose"]) < 2:
                examples["stage_b_prose"].append(str(f.get("evidence_quote"))[:130])
        else:
            counts["unmatched"] += 1
            # an ellipsis-abridged quote whose head and tail both appear in a parent
            raw = str(f.get("evidence_quote") or "")
            if "..." in raw or "…" in raw:
                head = norm(re.split(r"\.\.\.|…", raw)[0])[:40]
                if head and any(head in s for s in pq if s):
                    abridged += 1
            if len(examples["unmatched"]) < 2:
                examples["unmatched"].append(raw[:130])

    total = sum(counts.values())
    return {"run": run_dir.name, "n_findings": total, "counts": counts,
            "abridged_of_unmatched": abridged, "examples": examples}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+")
    args = ap.parse_args()

    print(f"{'run':36} {'n':>6} {'grounded':>9} {'sB-prose':>9} {'unmatched':>10} {'(abridged)':>11}")
    print("-" * 86)
    for rd in args.run_dirs:
        p = Path(rd)
        if not p.is_dir():
            print(f"  no such run dir: {rd}", file=sys.stderr)
            continue
        r = analyse(p)
        n = max(r["n_findings"], 1)
        c = r["counts"]
        print(f"{r['run'][:36]:36} {r['n_findings']:6d} "
              f"{c['grounded']/n:8.1%} {c['stage_b_prose']/n:8.1%} "
              f"{c['unmatched']/n:9.1%} {r['abridged_of_unmatched']:11d}")
        if c["no_parents"]:
            print(f"{'':36} ({c['no_parents']} with no resolvable parent or empty quote)")
        for kind in ("stage_b_prose", "unmatched"):
            for ex in r["examples"][kind]:
                print(f"{'':4}[{kind}] {ex!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
