#!/usr/bin/env python3
"""Does ToS;DR's cited sentence still exist in the document we actually gave the model?

    python scripts/check_gt_staleness.py [--split ...] [-o out.csv]

## Why this exists

Every "the model missed this ToS;DR point" and every "the model disagreed with ToS;DR" is
ambiguous between two very different causes:

    the model got it wrong                        <- a model failure
    the clause is no longer in the policy         <- ToS;DR is stale, the model is fine

Until they are separated, gt-only counts and judgment disagreements cannot be attributed.
ToS;DR annotations carry `evidence_text` -- the sentence a volunteer copied out of the policy
at annotation time (93.9% of our v3 points). We scraped those same policies years later. So
the separation is directly measurable: look for ToS;DR's sentence in our document.

## Matching, and why it is fuzzy

Exact substring matching would report staleness for a changed comma. So the test is:

  1. normalise whitespace, quotes, dashes, case
  2. exact normalised substring -> PRESENT
  3. else slide a window over the document and take the best token-level F1 against the
     ToS;DR sentence; >= --strong is PRESENT (reworded but same clause), >= --weak is PARTIAL
  4. else ABSENT -- the clause is not in the document in any recognisable form

PARTIAL is reported separately and never silently folded into either side: it is exactly the
"policy was edited but the practice survives" case, and which way it should count depends on
the question being asked.

## What a high ABSENT rate means

It is NOT a defect in our pipeline and NOT a defect in ToS;DR. It is a measurement: the rate
at which a volunteer-curated registry drifts out of date against the live web. That number is
a finding in its own right -- it bounds how much of the model/GT disagreement is even
attributable to the model, and it is the direct evidence for why this task needs to be
automated at all.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports
import pandas as pd

from src.pipelines.base import build_scraped_index, find_scraped_dir

EVIDENCE = Path("data/evaluation_set/tosdr_point_evidence.jsonl")
SPLIT = Path("data/processed/splits/v3_20/test.parquet")
SCRAPED = Path("data/scraped")


def normalise(s: str) -> str:
    """Fold the differences that are typography rather than meaning."""
    s = unicodedata.normalize("NFKC", str(s or ""))
    s = (s.replace("‘", "'").replace("’", "'")
          .replace("“", '"').replace("”", '"')
          .replace("–", "-").replace("—", "-").replace(" ", " "))
    return re.sub(r"\s+", " ", s).strip().lower()


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s)


def best_window_f1(needle: list[str], hay: list[str]) -> float:
    """Best token-F1 of `needle` against any same-length window of `hay`.

    Bag-of-tokens inside the window rather than sequence alignment: an inserted clause or a
    reordered subclause should still count as the same sentence, and that is the common shape
    of a policy edit. Counter intersection handles repeated tokens correctly.
    """
    n = len(needle)
    if n == 0 or len(hay) < 1:
        return 0.0
    want = collections.Counter(needle)
    win = min(n, len(hay))
    cur = collections.Counter(hay[:win])
    best = 0.0

    def f1(c: collections.Counter) -> float:
        overlap = sum((c & want).values())
        if not overlap:
            return 0.0
        p, r = overlap / win, overlap / n
        return 2 * p * r / (p + r)

    best = f1(cur)
    for i in range(win, len(hay)):
        cur[hay[i]] += 1
        out = hay[i - win]
        cur[out] -= 1
        if cur[out] <= 0:
            del cur[out]
        v = f1(cur)
        if v > best:
            best = v
            if best >= 0.999:
                break
    return best


def norm_service(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def find_docs(service: str, root: Path, index: dict) -> list[Path]:
    """Resolve via the PIPELINE's own resolver, never a local reimplementation.

    An earlier version of this reimplemented the match with a substring fallback and
    resolved "atlassian" to the directory `as` -- "atlassian"[3:5] is "as", a substring but
    not a prefix. That reported atlassian as 100% stale when in fact it was 100% mismatched
    documents, i.e. a fabricated finding about ToS;DR produced entirely by this script.
    The pipeline's resolver uses prefix/suffix only and requires a UNIQUE candidate, so it
    got atlassian right. Any staleness number must be computed against the same bytes the
    model actually read, which means calling the same function the pipeline calls.
    """
    d = find_scraped_dir(service, root, index)
    return sorted(d.glob("*.txt")) if d else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--evidence", default=str(EVIDENCE))
    ap.add_argument("--scraped", default=str(SCRAPED))
    ap.add_argument("--strong", type=float, default=0.75,
                    help="token-F1 at or above which the clause counts as PRESENT")
    ap.add_argument("--weak", type=float, default=0.50,
                    help="token-F1 at or above which it counts as PARTIAL")
    ap.add_argument("-o", "--out", default="data/processed/splits/v3_20/gt_staleness.csv")
    args = ap.parse_args()

    ev = {}
    for line in Path(args.evidence).read_text(errors="replace").splitlines():
        if line.strip():
            r = json.loads(line)
            ev[r["point_id"]] = r

    df = pd.read_parquet(args.split)
    scraped_root = Path(args.scraped)
    index = build_scraped_index(scraped_root)
    docs: dict[str, list[str]] = {}
    print("resolved documents (same resolver the pipeline used):")
    for svc in sorted({norm_service(s) for s in df.service_name}):
        paths = find_docs(svc, scraped_root, index)
        docs[svc] = [normalise(p.read_text(errors="replace")) for p in paths]
        src_dir = paths[0].parent.name if paths else "NONE"
        print(f"  {svc:26} -> {src_dir:34} {len(paths)} file(s)")
        if not paths:
            print(f"  WARNING no scraped docs for {svc!r} -- its points cannot be tested")

    rows = []
    for _, r in df.iterrows():
        extra = r["extra"] if isinstance(r["extra"], dict) else json.loads(r["extra"])
        pid = extra.get("point_id")
        quote = (ev.get(pid) or {}).get("evidence_text")
        svc = norm_service(r["service_name"])
        rec = {"service": svc, "point_id": pid, "polarity": r["polarity"],
               "topic_id": extra.get("topic_id"), "summary": r["text"],
               "evidence_text": quote, "cite_label": extra.get("cite_label"),
               "source_url": extra.get("source_url")}
        if not quote:
            rows.append({**rec, "verdict": "NO QUOTE", "score": None})
            continue
        if not docs.get(svc):
            rows.append({**rec, "verdict": "NO DOCS", "score": None})
            continue
        nq = normalise(quote)
        if any(nq in d for d in docs[svc]):
            rows.append({**rec, "verdict": "PRESENT", "score": 1.0})
            continue
        tq = tokens(nq)
        score = max(best_window_f1(tq, tokens(d)) for d in docs[svc])
        verdict = ("PRESENT" if score >= args.strong
                   else "PARTIAL" if score >= args.weak else "ABSENT")
        rows.append({**rec, "verdict": verdict, "score": round(score, 3)})

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"\nToS;DR points in split: {len(out)}")
    c = collections.Counter(out.verdict)
    for k in ("PRESENT", "PARTIAL", "ABSENT", "NO QUOTE", "NO DOCS"):
        if c.get(k):
            print(f"  {k:9} {c[k]:4}  ({c[k]/len(out):5.1%})")

    test = out[out.verdict.isin(["PRESENT", "PARTIAL", "ABSENT"])]
    if len(test):
        print(f"\nof the {len(test)} testable points: "
              f"{(test.verdict=='PRESENT').mean():.1%} still in the document, "
              f"{(test.verdict=='ABSENT').mean():.1%} gone")
        print("\nper service (testable points only):")
        print(f"  {'service':26}{'n':>4}{'present':>9}{'partial':>9}{'absent':>8}")
        g = test.groupby("service").verdict
        for svc, sub in sorted(g, key=lambda kv: -(kv[1] == "ABSENT").mean()):
            n = len(sub)
            print(f"  {svc:26}{n:4}{(sub=='PRESENT').mean():9.0%}"
                  f"{(sub=='PARTIAL').mean():9.0%}{(sub=='ABSENT').mean():8.0%}")
        print("\nabsent rate by ToS;DR polarity (does staleness hit one label harder?):")
        for pol, sub in test.groupby("polarity").verdict:
            print(f"  {pol:10} n={len(sub):4}  absent {(sub=='ABSENT').mean():5.1%}")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
