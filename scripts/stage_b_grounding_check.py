#!/usr/bin/env python3
"""Does Stage B add anything that Stage A did not produce?

    python scripts/stage_b_grounding_check.py

For every arm in configs/v4/runs_v4.json this compares findings.jsonl (Stage B output) with
candidates.jsonl (Stage A output) of the same run and counts, per finding:

  sources_exist      every id in source_candidate_ids is a Stage A candidate of the same service
  quote_identical    the finding's quote equals the quote of one of its source candidates
  quote_within       not identical, but it is contained in a source quote or contains one
  quote_other_cand   none of the above, but it equals or overlaps the quote of another candidate
                     of the same service that the finding does not name as a source
  quote_new          the quote overlaps no Stage A quote of the service
  quote_in_document  quote_verified, the pipeline's own check that the quote is in the document
  grade_kept         the finding's grade equals the grade of at least one source candidate

Quotes are compared after lower-casing and collapsing whitespace and quote characters.
Reads only. Writes results/v4/stage_b_grounding/{per_arm.csv,summary.json,new_quotes.csv}.
"""
import collections
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/v4/stage_b_grounding"


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"[‘’“”\"'`]", "", s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def load(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, new = [], []
    for a in json.loads((REPO / "configs/v4/runs_v4.json").read_text())["arms"]:
        run = Path(a["run_dir"])
        cands = load(run / "candidates.jsonl")
        finds = load(run / "findings.jsonl")
        by_id = {c["candidate_id"]: c for c in cands}
        by_svc = collections.defaultdict(list)
        for c in cands:
            by_svc[c["service_name"]].append(c)
        r = collections.Counter()
        for f in finds:
            r["findings"] += 1
            src = [by_id[i] for i in f.get("source_candidate_ids") or [] if i in by_id]
            ok = bool(src) and len(src) == len(f.get("source_candidate_ids") or []) and \
                all(s["service_name"] == f["service_name"] for s in src)
            r["sources_exist"] += ok
            r["one_source"] += len(src) == 1
            q = norm(f.get("evidence_quote"))
            sq = [norm(s.get("evidence_quote")) for s in src]
            if q and q in sq:
                r["quote_identical"] += 1
            elif q and any(x and (q in x or x in q) for x in sq):
                r["quote_within"] += 1
            else:
                others = [norm(c.get("evidence_quote")) for c in by_svc[f["service_name"]]]
                if q and any(x and (q in x or x in q) for x in others):
                    r["quote_other_cand"] += 1
                else:
                    r["quote_new"] += 1
                    new.append({"arm": a["arm"], "service": f["service_name"], "finding_id": f["finding_id"],
                                "in_document": bool(f.get("quote_verified")), "finding_quote": f.get("evidence_quote"),
                                "source_quotes": " || ".join(s.get("evidence_quote") or "" for s in src)})
            r["quote_in_document"] += bool(f.get("quote_verified"))
            r["grade_kept"] += any(str(s.get("judgment")).lower() == str(f.get("judgment")).lower() for s in src)
        rows.append({"arm": a["arm"], "model": a["model"], "approach": a["approach"], "stage_a_candidates": len(cands),
                     **{k: r[k] for k in ("findings", "sources_exist", "one_source", "quote_identical", "quote_within",
                                           "quote_other_cand", "quote_new", "quote_in_document", "grade_kept")}})
    with open(OUT / "per_arm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(OUT / "new_quotes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new[0]) if new else ["arm"])
        w.writeheader(); w.writerows(new)
    tot = collections.Counter()
    for x in rows:
        for k, v in x.items():
            if isinstance(v, int):
                tot[k] += v
    n = tot["findings"]
    summ = {"arms": len(rows), "totals": dict(tot), "shares_of_findings": {k: v / n for k, v in tot.items() if k not in ("findings", "stage_a_candidates")},
            "new_quote_in_document": sum(x["in_document"] for x in new), "new_quote_total": len(new)}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    for x in rows:
        f = x["findings"]
        print(f"{x['arm']:18s} cand {x['stage_a_candidates']:5d} find {f:5d} src_ok {x['sources_exist']:5d} ident {x['quote_identical']:5d} "
              f"within {x['quote_within']:4d} other {x['quote_other_cand']:3d} new {x['quote_new']:3d} in_doc {x['quote_in_document']:5d} grade_kept {x['grade_kept']:5d}")


if __name__ == "__main__":
    main()
