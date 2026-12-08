#!/usr/bin/env python3
"""RQ2 v4 module D: repeat test. Do independent reruns of one arm find the same things?

    python scripts/rq2_v4_d_repeat.py --runs e2b-zs=<run1>,<run2>,<run3> [--runs ...]
        [--gt-match e2b-zs=<dir1>,<dir2>,<dir3>]

CPU only. It reads finished RQ1 run directories (local or hosted arms alike); the
orchestrator launches the reruns. Every run of an arm must have the same chunk manifest
(chunk ids and offsets); only chunks common to all runs are compared, and the count is
reported.

Sentence level. Each Stage A candidate's quote is located to the document sentences it
covers (``rq2_v4_common.cited_sentences``). Reported: the share of one run's cited
sentences that another run also cites (mean over ordered run pairs), the Jaccard overlap
of the two sets, and the share cited by every run.

Finding level. Each delivered finding is located by its kept quote. A finding recurs in
another run when a finding of that run cites at least one of the same sentences.

Grade agreement. On sentences cited in at least two runs, the grade each run gave them
(the most frequent grade among that run's candidates on the sentence, ties to the more
severe) is compared with Krippendorff's alpha, ordinal (good < neutral < bad < blocker)
and nominal, with a 95% interval that resamples services.

RQ1 spread. The matcher's own ``summary.json`` of every run
(``scripts/match_findings_to_gt.py``; never recomputed here): mean, standard deviation,
minimum and maximum of each headline metric. A run without matcher output is listed with
the command that produces it.

Greedy decoding is not proof of determinism, so this measures the reproducibility a
reader of one run can expect; it says nothing about which run is right.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402

MATCHER_KEYS = ("n_findings", "n_matched", "coverage_live_points", "judgment_exact",
                "same_clause_exact", "n_same_clause")


def _manifest(run: Path) -> dict:
    return {m["chunk_id"]: (m["start_char"], m["end_char"])
            for m in C.load_jsonl(run / "chunk_manifest.jsonl")}


def _grade_of(gs: list[str]) -> str:
    c = Counter(gs)
    top = max(c.values())
    return max((g for g in c if c[g] == top), key=lambda g: C.GRADE_ORDER.get(g, -1))


def sentence_table(run: Path, texts: dict[str, str], spans: dict, common: set) -> tuple:
    """(cited: {(chunk, sent): grade}, findings: list[(service, set(sentences))])."""
    per = defaultdict(list)
    svc_of = {}
    for c in C.load_jsonl(run / "candidates.jsonl"):
        cid = c.get("chunk_id")
        g = str(c.get("judgment") or "").lower()
        if cid not in common or g not in C.GRADES:
            continue
        for i in C.cited_sentences(str(c.get("evidence_quote") or ""), texts[cid], spans[cid]):
            per[(cid, i)].append(g)
            svc_of[(cid, i)] = c.get("service_name")
    cited = {k: _grade_of(v) for k, v in per.items()}
    findings = []
    for f in C.load_jsonl(run / "findings.jsonl"):
        g = str(f.get("judgment") or "").lower()
        sents = set()
        for cid in f.get("source_chunk_ids") or []:
            if cid in common:
                sents.update((cid, i) for i in C.cited_sentences(
                    str(f.get("evidence_quote") or ""), texts[cid], spans[cid]))
        if sents:
            findings.append({"service_name": f.get("service_name"), "grade": g,
                             "sentences": sents})
    return cited, findings, svc_of


def analyze_arm(runs: list[Path], gt_dirs: list[Path] | None, reps: int, seed: int) -> dict:
    mans = [_manifest(r) for r in runs]
    common = set.intersection(*(set(m) for m in mans))
    same = {c for c in common if len({m[c] for m in mans}) == 1}
    contexts = C.build_contexts(runs[0])
    texts = {c: contexts[c]["text"] for c in same if c in contexts}
    spans = {c: C.sentence_spans(t) for c, t in texts.items()}
    common = set(texts)
    tabs = [sentence_table(r, texts, spans, common) for r in runs]
    svc_of = {}
    for _, _, s in tabs:
        svc_of.update(s)
    cited = [set(t[0]) for t in tabs]
    pair_share, pair_jac = [], []
    for a, b in itertools.permutations(range(len(runs)), 2):
        if cited[a]:
            pair_share.append(len(cited[a] & cited[b]) / len(cited[a]))
    for a, b in itertools.combinations(range(len(runs)), 2):
        u = cited[a] | cited[b]
        if u:
            pair_jac.append(len(cited[a] & cited[b]) / len(u))
    union = set().union(*cited)
    in_all = set.intersection(*cited) if cited else set()
    # findings
    rec = []
    for a, b in itertools.permutations(range(len(runs)), 2):
        other = set().union(*(f["sentences"] for f in tabs[b][1])) if tabs[b][1] else set()
        for f in tabs[a][1]:
            rec.append({"service_name": f["service_name"], "recurs": bool(f["sentences"] & other)})
    # grade agreement
    units = []
    for k in union:
        vals = [t[0].get(k) for t in tabs]
        if sum(v is not None for v in vals) >= 2:
            units.append({"service_name": svc_of.get(k), "vals": vals})

    def alpha(rows, level):
        return C.krippendorff_alpha([r["vals"] for r in rows], level)

    out = {
        "runs": [str(r) for r in runs], "chunks_compared": len(common),
        "chunks_dropped_manifest_mismatch": len(set.intersection(*(set(m) for m in mans)))
        - len(common),
        "cited_sentences_per_run": [len(c) for c in cited],
        "sentence_recurrence_mean": statistics.mean(pair_share) if pair_share else None,
        "sentence_jaccard_mean": statistics.mean(pair_jac) if pair_jac else None,
        "sentences_cited_by_every_run_share": len(in_all) / len(union) if union else None,
        "findings_per_run": [len(t[1]) for t in tabs],
        "finding_recurrence": C.cluster_bootstrap(rec, lambda rs: C.rate(rs, "recurs"),
                                                  reps=reps, seed=seed),
        "grade_units": len(units),
        "alpha_ordinal": C.cluster_bootstrap(units, lambda rs: alpha(rs, "ordinal"),
                                             reps=reps, seed=seed),
        "alpha_nominal": C.cluster_bootstrap(units, lambda rs: alpha(rs, "nominal"),
                                             reps=reps, seed=seed),
        "alpha_ordinal_by_first_grade": {
            g: alpha([u for u in units if next(v for v in u["vals"] if v) == g], "ordinal")
            for g in C.GRADES},
    }
    summaries, missing = [], []
    for i, r in enumerate(runs):
        d = (gt_dirs[i] if gt_dirs else r / "gt_match")
        p = Path(d) / "summary.json"
        if p.exists():
            summaries.append(json.loads(p.read_text()))
        else:
            missing.append(f"python scripts/match_findings_to_gt.py --run-dir {r} "
                           f"--split data/evaluation_set/"
                           f"test.parquet --staleness DATA_ROOT/data_v4/"
                           f"splits/v4_25/gt_staleness.csv")
    spread = {}
    for k in MATCHER_KEYS:
        v = [s[k] for s in summaries if isinstance(s.get(k), (int, float))]
        if v:
            spread[k] = {"mean": statistics.mean(v),
                         "sd": statistics.stdev(v) if len(v) > 1 else None,
                         "min": min(v), "max": max(v), "n_runs": len(v)}
    out["rq1_matcher_spread"] = spread
    out["matcher_missing_commands"] = missing
    return out


def report(res: dict) -> str:
    from rq2_v4_analyze import _num, _pct
    L = ["# Module D. Repeat test", "",
         "Independent reruns of the same arm are compared. This measures how reproducible "
         "one run's findings and grades are, which puts an error bar on the RQ1 numbers. "
         "It does not say which run is right. Design: `docs/v4/RQ2_V4_DESIGN.md`, "
         "module D.", "", f"Generated {res['generated']} from `results/v4/rq2/D_repeat.json`.",
         "", "| arm | runs | cited sentences recurring | Jaccard | cited by every run "
         "| findings recurring [95% CI] | grade alpha, ordinal [95% CI] | alpha, nominal |",
         "|---|---|---|---|---|---|---|---|"]
    if not res["arms"]:
        L.append("| pending | | | | | | | |")
    for arm, a in res["arms"].items():
        L.append(f"| {arm} | {len(a['runs'])} | {_pct(a['sentence_recurrence_mean'])} | "
                 f"{_pct(a['sentence_jaccard_mean'])} | "
                 f"{_pct(a['sentences_cited_by_every_run_share'])} | "
                 f"{_pct(a['finding_recurrence'])} | {_num(a['alpha_ordinal'])} | "
                 f"{_num(a['alpha_nominal'])} |")
    L += ["", "## Spread of the RQ1 matcher metrics across runs", "",
          "| arm | metric | mean | sd | min | max | runs |", "|---|---|---|---|---|---|---|"]
    for arm, a in res["arms"].items():
        for k, v in a["rq1_matcher_spread"].items():
            L.append(f"| {arm} | {k} | {_num(v['mean'])} | {_num(v['sd'])} | "
                     f"{_num(v['min'])} | {_num(v['max'])} | {v['n_runs']} |")
        for cmd in a["matcher_missing_commands"]:
            L.append(f"| {arm} | matcher output missing; run `{cmd}` | | | | | |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--runs", action="append", default=[], help="arm=dir1,dir2,...")
    ap.add_argument("--gt-match", action="append", default=[], help="arm=dir1,dir2,...")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args(argv)
    cfg = C.load_config(ROOT / args.config)
    m = cfg["modules"]["D"]
    gts = {a: [Path(x) for x in v.split(",")] for a, v in
           (s.split("=", 1) for s in args.gt_match)}
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}}
    for spec in args.runs:
        arm, dirs = spec.split("=", 1)
        runs = [Path(x).resolve() for x in dirs.split(",") if x]
        if len(runs) < 2:
            raise SystemExit(f"{arm}: need at least two run directories")
        res["arms"][arm] = analyze_arm(runs, gts.get(arm),
                                       int(cfg["confidence"]["bootstrap_reps"]),
                                       int(cfg["confidence"]["bootstrap_seed"]))
    oj = Path(args.out_json or ROOT / m["results_json"])
    om = Path(args.out_md or ROOT / m["report_md"])
    oj.parent.mkdir(parents=True, exist_ok=True)
    om.parent.mkdir(parents=True, exist_ok=True)
    oj.write_text(json.dumps(res, indent=2, default=str))
    om.write_text(report(res))
    print(f"wrote {oj}\nwrote {om}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
