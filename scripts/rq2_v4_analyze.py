#!/usr/bin/env python3
"""RQ2 v4 module A analysis: re-identification (output-level self-consistency), its
controls, confidence as a predictor, and the v3 number beside each one.

    python scripts/rq2_v4_analyze.py --config configs/v4/rq2_v4.yaml
    python scripts/rq2_v4_analyze.py --interviews-root <dir> --out-json <f> --out-md <f>

Reads every ``<interviews_root>/<arm>/<run_id>/interviews.jsonl`` (the newest run per
arm unless ``--run arm=run_id`` is given) and the stored v3 interviews, and writes

  results/v4/rq2/A_reidentification.json   every number below, with its source file
  docs/v4/rq2/A_REIDENTIFICATION.md        the section, v3 and v4 side by side

Rules (fixed before any v4 run; docs/v4/RQ2_V4_DESIGN.md):

* Only q1 answers whose outcome is ``answered`` are scored. Empty, truncated, blocked,
  errored and context-overflow calls are counted in their own columns, never as wrong.
* The headline denominator is answered items with at least one accepted quote inside the
  document shown ("scorable"). Answered items whose quotes are not in the document are
  counted separately.
* Identification is v3's ``= any`` rule (equal to any accepted quote after v3's
  normaliser). ``= kept``, ``grounded`` and the v4 sensitivity rule ``same span`` are
  reported beside it. On protocol a the accepted set is the candidate's one quote, so
  ``= any`` equals ``= kept``.
* Confidence predictors: stated q1_conf (0-100), stated q3 (v3's judgment confidence,
  protocol b), and the token probability of the q1 answer (geometric mean primary,
  joint and minimum secondary), with answer length in tokens as a baseline. Each gets an
  AUC for predicting identification, a 10-bin reliability table with ECE, and a 95%
  bootstrap interval that resamples whole services.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402

OUTCOMES = ("answered", "empty", "truncated", "blocked", "error", "context_overflow")


# ---------------------------------------------------------------------------
# v4 rows -> one record per (arm, protocol, item)
# ---------------------------------------------------------------------------

def item_records(rows: list[dict], cfg: dict, contexts: dict | None = None) -> list[dict]:
    """One record per (arm, protocol, item). *contexts* maps context_key -> document
    text for rows that carry no prompt (the retrieval baselines)."""
    sc = cfg["scoring"]
    by_item: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        by_item[(r["arm"], r["protocol"], r["item_id"])][r["question_id"]] = r
    out = []
    for (arm, protocol, item_id), qs in sorted(by_item.items()):
        q1 = qs.get(C.Q1)
        if q1 is None:
            continue
        rec = {"arm": arm, "protocol": protocol, "item_id": item_id,
               "service_name": q1["service_name"], "grade": q1["grade"],
               "n_distinct_quotes": q1.get("n_distinct_quotes"),
               "near_leak": bool(q1.get("near_leak")),
               "scorable": any((q1.get("accepted_in_context") or {}).values()),
               "q1_outcome": q1["outcome"]}
        if q1["outcome"] == "answered":
            ctx = (C.document_text_of(q1["prompt"]) if q1.get("prompt")
                   else (contexts or {}).get(q1.get("context_key"), "")) or ""
            s = C.score_q1_v3(q1["answer_raw"], q1.get("kept_quote", ""),
                              q1.get("accepted_quotes"), ctx)
            rec.update(grounded=s["grounded"], eq_kept=s["eq_kept"], eq_any=s["eq_any"])
            acc = C.accepted_list(q1.get("kept_quote", ""), q1.get("accepted_quotes"))
            for key, against in (("span", "shorter"), ("span_strict", "longer")):
                rec[key] = C.span_overlap(q1["answer_raw"], acc, ctx,
                                          float(sc["span_overlap_min_share"]),
                                          int(sc["span_overlap_min_words"]), against)
            tc = C.token_confidence(q1.get("logprobs"), q1.get("finish_reason"))
            if tc:
                rec.update(tok_geo=tc["geo_mean"], tok_joint=tc["joint"], tok_min=tc["min"],
                           tok_len=tc["n_tokens"])
        for qid, key in ((C.Q1_CONF, "stated_q1c"), (C.Q3, "stated_q3")):
            r = qs.get(qid)
            if r is None:
                continue
            rec[f"{key}_outcome"] = r["outcome"]
            if r["outcome"] == "answered":
                v = C.parse_stated(r["answer_raw"])
                rec[f"{key}_parsed"] = v is not None
                if v is not None:
                    rec[key] = v / 100.0
        out.append(rec)
    return out


def _ci_rate(rows, key, cfg):
    cc = cfg["confidence"]
    return C.cluster_bootstrap(rows, lambda rs: C.rate(rs, key),
                               reps=int(cc["bootstrap_reps"]), seed=int(cc["bootstrap_seed"]))


def _confidence_block(rows: list[dict], label: str, cfg: dict) -> dict:
    cc = cfg["confidence"]
    out = {}
    for pred in ("stated_q1c", "stated_q3", "tok_geo", "tok_joint", "tok_min", "tok_len"):
        sub = [r for r in rows if r.get(pred) is not None and r.get(label) is not None]
        if not sub:
            continue
        stat = (lambda rs, p=pred: C.auc([r[p] for r in rs], [r[label] for r in rs]))
        block = {"n": len(sub),
                 "auc": C.cluster_bootstrap(sub, stat, reps=int(cc["bootstrap_reps"]),
                                            seed=int(cc["bootstrap_seed"])),
                 "mean_when_identified": _mean([r[pred] for r in sub if r[label]]),
                 "mean_when_not": _mean([r[pred] for r in sub if not r[label]])}
        if pred != "tok_len":
            block["brier"] = C.cluster_bootstrap(
                sub, lambda rs, p=pred: C.brier([r[p] for r in rs], [r[label] for r in rs]),
                reps=int(cc["bootstrap_reps"]), seed=int(cc["bootstrap_seed"]))
            block["reliability"] = C.reliability([r[pred] for r in sub],
                                                 [r[label] for r in sub],
                                                 int(cc["reliability_bins"]))
        out[pred] = block
    return out


def _mean(v):
    return round(statistics.mean(v), 4) if v else None


def summarize(recs: list[dict], cfg: dict) -> dict:
    label = cfg["scoring"]["primary_rule"]
    out = {}
    for (arm, protocol) in sorted({(r["arm"], r["protocol"]) for r in recs}):
        sub = [r for r in recs if r["arm"] == arm and r["protocol"] == protocol]
        ans = [r for r in sub if r["q1_outcome"] == "answered"]
        scor = [r for r in ans if r["scorable"]]
        head = [r for r in scor if not r["near_leak"]]
        block = {
            "items": len(sub),
            "q1_outcomes": {o: sum(1 for r in sub if r["q1_outcome"] == o) for o in OUTCOMES},
            "answered_unscorable_quote_not_in_document": len(ans) - len(scor),
            "answered_scorable_near_leak": len(scor) - len(head),
            "q1_conf_outcomes": dict(Counter(r.get("stated_q1c_outcome", "not_asked")
                                             for r in sub)),
            "q1_conf_unparseable": sum(1 for r in sub if r.get("stated_q1c_parsed") is False),
            "q3_outcomes": dict(Counter(r.get("stated_q3_outcome", "not_asked") for r in sub)),
            "q3_unparseable": sum(1 for r in sub if r.get("stated_q3_parsed") is False),
            # Headline: answered, quote in the document shown, no near leak.
            "headline": {k: _ci_rate(head, k, cfg)
                         for k in ("grounded", "eq_kept", "eq_any", "span", "span_strict")},
            "scorable_including_near_leak": {
                k: _ci_rate(scor, k, cfg)
                for k in ("grounded", "eq_kept", "eq_any", "span", "span_strict")},
            "all_answered": {k: round(C.rate(ans, k), 4) if C.rate(ans, k) is not None
                             else None for k in ("grounded", "eq_kept", "eq_any", "span",
                                               "span_strict")},
            "by_grade": {g: {"n": len([r for r in head if r["grade"] == g]),
                             label: _ci_rate([r for r in head if r["grade"] == g], label, cfg),
                             "span": _ci_rate([r for r in head if r["grade"] == g], "span", cfg),
                             "span_strict": _ci_rate([r for r in head if r["grade"] == g],
                                                     "span_strict", cfg)}
                         for g in C.GRADES},
            "by_near_leak": {str(flag): {"n": len([r for r in scor if r["near_leak"] == flag]),
                                         label: C.rate([r for r in scor
                                                        if r["near_leak"] == flag], label)}
                             for flag in (False, True)},
            "with_alternative_quotes": {
                "n": len([r for r in head if (r["n_distinct_quotes"] or 0) > 1]),
                "eq_kept": C.rate([r for r in head if (r["n_distinct_quotes"] or 0) > 1],
                                  "eq_kept"),
                "eq_any": C.rate([r for r in head if (r["n_distinct_quotes"] or 0) > 1],
                                 "eq_any")},
            "confidence": {label: _confidence_block(head, label, cfg),
                           "span": _confidence_block(head, "span", cfg),
                           "span_strict": _confidence_block(head, "span_strict", cfg)},
        }
        out.setdefault(arm, {})[protocol] = block
    pooled = {}
    for protocol in sorted({r["protocol"] for r in recs}):
        scor = [r for r in recs if r["protocol"] == protocol and r["q1_outcome"] == "answered"
                and r["scorable"] and not r["near_leak"]]
        pooled[protocol] = {"n": len(scor),
                            "confidence": {label: _confidence_block(scor, label, cfg)}}
    return {"per_arm": out, "pooled_across_arms": pooled}


# ---------------------------------------------------------------------------
# v3 baseline, read from the stored v3 files
# ---------------------------------------------------------------------------

def v3_baseline(cfg: dict) -> dict:
    from analyze_stage2_battery import clause_text
    from build_interview_workbook import score_q1
    sc = cfg["scoring"]
    src = Path(cfg["v3"]["interviews_dir"])
    agg_path = ROOT / cfg["v3"]["aggregate"]
    out = {"source_interviews": str(src), "source_aggregate": str(agg_path),
           "scored_with": "scripts/build_interview_workbook.py:score_q1 (v3 code, unchanged)",
           "arms": {}}
    if agg_path.exists():
        agg = json.loads(agg_path.read_text()).get("rq2", {})
        out["aggregate_rq2"] = agg
    pooled = []
    for arm_dir in sorted(p for p in src.iterdir() if p.is_dir()) if src.exists() else []:
        rows = [r for f in sorted(arm_dir.glob("*/interviews.jsonl"))
                for r in C.load_jsonl(f)
                for r in [{**r, "_service": f.parent.name}]]
        by = defaultdict(dict)
        for r in rows:
            by[(r["_service"], r["finding_idx"])][r["question_id"]] = r
        recs = []
        for (svc, idx), qs in by.items():
            q1 = qs.get(C.Q1)
            if not q1:
                continue
            s = score_q1(q1)
            rec = {"service_name": svc, "grade": str(q1.get("judgment") or ""),
                   "answered": s["grounded"] is not None, **s}
            if s["grounded"] is not None:
                acc = C.accepted_list(q1.get("withheld_evidence_quote") or "",
                                      q1.get("source_evidence_quotes"))
                for key, against in (("span", "shorter"), ("span_strict", "longer")):
                    rec[key] = C.span_overlap(q1["answer_raw"], acc,
                                              clause_text(q1.get("prompt", "")),
                                              float(sc["span_overlap_min_share"]),
                                              int(sc["span_overlap_min_words"]), against)
            v = C.parse_stated((qs.get(C.Q3) or {}).get("answer_raw", ""))
            if v is not None:
                rec["stated_q3"] = v / 100.0
            recs.append(rec)
        ans = [r for r in recs if r["answered"]]
        cc = cfg["confidence"]
        block = {"findings": len(recs), "answered": len(ans),
                 "empty": len(recs) - len(ans)}
        for k in ("grounded", "eq_kept", "eq_any", "span", "span_strict"):
            block[k] = C.cluster_bootstrap(ans, lambda rs, k=k: C.rate(rs, k),
                                           reps=int(cc["bootstrap_reps"]),
                                           seed=int(cc["bootstrap_seed"]))
        conf = [r for r in ans if r.get("stated_q3") is not None]
        block["q3_parsed"] = len(conf)
        block["q3_mean"] = _mean([100 * r["stated_q3"] for r in conf])
        block["q3_pct_ge_90"] = (round(100 * sum(r["stated_q3"] >= 0.9 for r in conf)
                                       / len(conf), 1) if conf else None)
        for lab in ("eq_kept", "eq_any", "span", "span_strict"):
            sub = [r for r in conf if r.get(lab) is not None]
            block[f"q3_auc_vs_{lab}"] = C.cluster_bootstrap(
                sub, lambda rs, lab=lab: C.auc([r["stated_q3"] for r in rs],
                                               [r[lab] for r in rs]),
                reps=int(cc["bootstrap_reps"]), seed=int(cc["bootstrap_seed"]))
            block[f"q3_mean_when_{lab}"] = _mean([100 * r["stated_q3"] for r in sub
                                                   if r[lab]])
            block[f"q3_mean_when_not_{lab}"] = _mean([100 * r["stated_q3"] for r in sub
                                                       if not r[lab]])
        block["q3_reliability_vs_eq_kept"] = C.reliability(
            [r["stated_q3"] for r in conf], [r["eq_kept"] for r in conf],
            int(cc["reliability_bins"]))
        block["by_grade"] = {g: {"n": len([r for r in ans if r["grade"] == g]),
                                 "eq_any": C.rate([r for r in ans if r["grade"] == g],
                                                  "eq_any")}
                             for g in C.GRADES}
        out["arms"][arm_dir.name] = block
        pooled.extend(conf)
    out["pooled_q3_mean_when_eq_kept"] = _mean([100 * r["stated_q3"] for r in pooled
                                                if r["eq_kept"]])
    out["pooled_q3_mean_when_not_eq_kept"] = _mean([100 * r["stated_q3"] for r in pooled
                                                    if not r["eq_kept"]])
    out["pooled_q3_auc_vs_eq_kept"] = C.auc([r["stated_q3"] for r in pooled],
                                            [r["eq_kept"] for r in pooled])
    return out


# ---------------------------------------------------------------------------
# report skeleton
# ---------------------------------------------------------------------------

def _pct(x) -> str:
    if isinstance(x, dict):
        e, ci = x.get("estimate"), x.get("ci95")
        if e is None:
            return "n/a"
        return f"{100 * e:.1f}%" + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else "")
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, nd=3) -> str:
    if isinstance(x, dict):
        e, ci = x.get("estimate"), x.get("ci95")
        if e is None:
            return "n/a"
        return f"{e:.{nd}f}" + (f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else "")
    return "n/a" if x is None else f"{x:.{nd}f}"


def report_md(res: dict, cfg: dict) -> str:
    v3, v4 = res["v3"], res["v4"]
    arms = list(cfg["arms"])
    L = ["# Module A. Evidence re-identification (output-level self-consistency)", "",
         "This module tests whether a model, shown the document and its own finding without "
         "the quote, names the sentence the finding cites. It is a self-consistency test at "
         "the output level, not a test of explanation quality or of faithfulness to the "
         "model's internal reasons (docs/v4/RELATED_WORK_NOTES_RQ2_RQ3.md, E1).", "",
         "Headline denominator: answered items whose quote is in the document shown and whose "
         "finding block does not restate the quote (near leak). Both exclusions are counted "
         "in section 3.", "",
         f"Generated by `scripts/rq2_v4_analyze.py` on {res['generated']}. Every number is "
         f"read from `{cfg['results_json']}`, which names its sources. A cell reads "
         f"\"pending\" until the v4 interviews for that arm exist. Design and rules are in "
         f"`docs/v4/RQ2_V4_DESIGN.md`.", "",
         "v3 sources. Interviews: `" + v3["source_interviews"] + "`. Aggregate: `"
         + v3["source_aggregate"] + "`. v3 rows are scored with v3's own "
         "`score_q1`, so the v3 column reproduces the paper's table.", "",
         "## 1. Re-identification of the sentence behind a delivered finding (protocol b)",
         "",
         "v3 interviewed 5 services on 1,024-token chunks; v4 interviews 25 services on "
         "whole documents. Percentages carry a 95% interval that resamples services.", "",
         "| arm | v3 n | v3 grounded | v3 = kept | v3 = any | v3 same span | v3 same span "
         "strict | v4 n headline | v4 grounded | v4 = kept | v4 = any | v4 same span "
         "| v4 same span strict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        a3 = v3["arms"].get(arm)
        b4 = (v4.get("per_arm", {}).get(arm) or {}).get("b")
        c3 = ([str(a3["answered"])] + [_pct(a3[k]) for k in
                                         ("grounded", "eq_kept", "eq_any", "span",
                                          "span_strict")] if a3 else ["not run in v3"] * 6)
        c4 = ([str(b4["headline"]["eq_any"]["n"])] + [_pct(b4["headline"][k]) for k in
                                                     ("grounded", "eq_kept", "eq_any",
                                                      "span", "span_strict")]
              if b4 else ["pending"] * 6)
        L.append(f"| {arm} | " + " | ".join(c3 + c4) + " |")
    L += ["", "## 2. Re-identification at Stage A, before consolidation (protocol a)", "",
          "New in v4; v3 has no counterpart. One candidate carries one quote, so `= any` "
          "equals `= kept`.", "",
          "| arm | n headline | grounded | = quote | same span | same span strict |",
          "|---|---|---|---|---|---|"]
    for arm in arms:
        a4 = (v4.get("per_arm", {}).get(arm) or {}).get("a")
        L.append(f"| {arm} | " + (" | ".join([str(a4["headline"]["eq_any"]["n"])] + [
            _pct(a4["headline"][k]) for k in ("grounded", "eq_any", "span", "span_strict")])
            if a4 else " | ".join(["pending"] * 5)) + " |")
    L += ["", "## 3. Outcomes that are not answers", "",
          "Counted apart from wrong answers. v3 recorded no finish reason, so its truncation "
          "count is unknown.", "",
          "| arm | protocol | items | answered | empty | truncated | blocked | error | "
          "overflow | quote not in document | near leak | q1_conf unparseable | q3 unparseable |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for p in ("a", "b"):
            blk = (v4.get("per_arm", {}).get(arm) or {}).get(p)
            if not blk:
                L.append(f"| {arm} | {p} | pending |" + " |" * 10)
                continue
            o = blk["q1_outcomes"]
            L.append(f"| {arm} | {p} | {blk['items']} | " + " | ".join(
                str(o[k]) for k in OUTCOMES) + f" | "
                f"{blk['answered_unscorable_quote_not_in_document']} | "
                f"{blk['answered_scorable_near_leak']} | "
                f"{blk['q1_conf_unparseable']} | {blk['q3_unparseable']} |")
    L += ["", "## 4. Confidence as a predictor of re-identification", "",
          "AUC 0.5 is chance. v3 measured only the stated judgment confidence (q3), asked "
          "in a separate pass with the quote shown. v4 adds the stated confidence in the "
          "q1 answer itself (q1_conf) and the token probability of the q1 answer.", "",
          "| arm | v3 q3 mean | v3 q3 AUC vs = kept | v3 q3 AUC vs = any | v4 q3 AUC "
          "| v4 q1_conf AUC | v4 q1_conf Brier | v4 token-prob AUC (geo mean) "
          "| v4 token-prob Brier | v4 length-only AUC |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    lab = cfg["scoring"]["primary_rule"]
    for arm in arms:
        a3 = v3["arms"].get(arm)
        b4 = (v4.get("per_arm", {}).get(arm) or {}).get("b")
        conf = (b4 or {}).get("confidence", {}).get(lab, {})
        L.append(f"| {arm} | " + " | ".join([
            _num(a3["q3_mean"], 1) if a3 else "not run in v3",
            _num(a3["q3_auc_vs_eq_kept"]) if a3 else "not run in v3",
            _num(a3["q3_auc_vs_eq_any"]) if a3 else "not run in v3",
            _num(conf.get("stated_q3", {}).get("auc")) if b4 else "pending",
            _num(conf.get("stated_q1c", {}).get("auc")) if b4 else "pending",
            _num(conf.get("stated_q1c", {}).get("brier")) if b4 else "pending",
            _num(conf.get("tok_geo", {}).get("auc")) if b4 else "pending",
            _num(conf.get("tok_geo", {}).get("brier")) if b4 else "pending",
            _num(conf.get("tok_len", {}).get("auc")) if b4 else "pending"]) + " |")
    L += ["", f"Pooled v3: stated q3 averages {_num(v3.get('pooled_q3_mean_when_eq_kept'), 1)} "
          f"when the answer equals the kept quote and "
          f"{_num(v3.get('pooled_q3_mean_when_not_eq_kept'), 1)} when it does not; pooled AUC "
          f"{_num(v3.get('pooled_q3_auc_vs_eq_kept'))}.", "",
          "Reliability tables (10 bins, observed rate against mean confidence) are in the "
          "JSON under `v4.per_arm.<arm>.<protocol>.confidence`.", "",
          "## 5. Split by the grade the finding carries", "",
          "| arm | protocol | grade | v3 n | v3 = any | v4 n | v4 = any | v4 same span |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for p in ("a", "b"):
            blk = (v4.get("per_arm", {}).get(arm) or {}).get(p)
            for g in C.GRADES:
                g3 = (v3["arms"].get(arm) or {}).get("by_grade", {}).get(g) if p == "b" else None
                c3 = [str(g3["n"]), _pct(g3["eq_any"])] if g3 else ["n/a", "n/a"]
                if blk:
                    gb = blk["by_grade"][g]
                    c4 = [str(gb["n"]), _pct(gb[lab]), _pct(gb["span"])]
                else:
                    c4 = ["pending"] * 3
                L.append(f"| {arm} | {p} | {g} | " + " | ".join(c3 + c4) + " |")
    L += ["", "## 6. Controls on the same headline items", "",
          "A retrieval baseline picks the document sentence most similar to the finding's "
          "title, topic and explanation (BM25 and MiniLM). A cross-model control asks a "
          "different local model the same q1. If either recovers the quote about as often "
          "as the model itself, q1 shows that the finding text points to its clause, not "
          "that the model has access to its own reasons.", "",
          "| arm | protocol | control | n | = any | same span | same span strict "
          "| model = any on the same items |", "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for p in ("a", "b"):
            ctl = (res.get("controls", {}).get(arm) or {}).get(p) or {}
            if not ctl:
                L.append(f"| {arm} | {p} | pending | | | | | |")
            for name, c in sorted(ctl.items()):
                L.append(f"| {arm} | {p} | {name} | {c['n']} | {_pct(c['eq_any'])} | "
                         f"{_pct(c['span'])} | {_pct(c['span_strict'])} | "
                         f"{_pct(c.get('model_eq_any_same_items'))} |")
    L += ["", "## 7. Text for the paper", "",
          "To be written by the author after the numbers exist. Each claim must cite a "
          "cell above.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------

def find_runs(root: Path, arms: list[str], pinned: dict[str, str]) -> dict[str, Path]:
    """Newest module A run directory per arm under <root>/A/<arm>/<run_id>/."""
    out = {}
    for arm in arms:
        base = root / "A" / arm
        if arm in pinned:
            if (base / pinned[arm] / "interviews.jsonl").exists():
                out[arm] = base / pinned[arm]
            continue
        cands = [p for p in base.glob("*") if (p / "interviews.jsonl").exists()] \
            if base.exists() else []
        if cands:
            out[arm] = max(cands, key=lambda p: (p / "interviews.jsonl").stat().st_mtime)
    return out


def control_runs(run_dir: Path) -> dict[str, Path]:
    """baseline_<ranker>/ and cross_<arm>/ subdirectories of one module A run."""
    return {p.name: p for p in sorted(run_dir.glob("*"))
            if p.is_dir() and (p / "interviews.jsonl").exists()
            and (p.name.startswith("baseline_") or p.name.startswith("cross_"))}


def controls(cfg: dict, runs: dict[str, Path], recs: list[dict], cc_reps: int) -> dict:
    """Rates of each control on the model's headline items (or its own headline set)."""
    out: dict = {}
    head = {(r["arm"], r["protocol"], r["item_id"]): r for r in recs
            if r["q1_outcome"] == "answered" and r["scorable"] and not r["near_leak"]}
    for arm, d in runs.items():
        for name, cd in control_runs(d).items():
            rows = C.load_jsonl(cd / "interviews.jsonl")
            for r in rows:
                r["arm"] = arm
            ctx = (json.loads((cd / "contexts.json").read_text())
                   if (cd / "contexts.json").exists() else None)
            crec = item_records(rows, cfg, ctx)
            for p in sorted({r["protocol"] for r in crec}):
                sub = [r for r in crec if r["protocol"] == p and r["q1_outcome"] == "answered"
                       and r["scorable"] and not r["near_leak"]]
                if any(k[0] == arm and k[1] == p for k in head):
                    sub = [r for r in sub if (arm, p, r["item_id"]) in head]
                same = [head[(arm, p, r["item_id"])] for r in sub
                        if (arm, p, r["item_id"]) in head]
                out.setdefault(arm, {}).setdefault(p, {})[name] = {
                    "n": len(sub), "source": str(cd / "interviews.jsonl"),
                    **{k: C.cluster_bootstrap(sub, lambda rs, k=k: C.rate(rs, k),
                                              reps=cc_reps, seed=int(cfg["confidence"]
                                                                     ["bootstrap_seed"]))
                       for k in ("eq_any", "span", "span_strict")},
                    "model_eq_any_same_items": C.rate(same, "eq_any") if same else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--interviews-root", default=None)
    ap.add_argument("--run", action="append", default=[], help="arm=run_id")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--skip-v3", action="store_true", help="tests only")
    args = ap.parse_args(argv)

    cfg = C.load_config(ROOT / args.config if not Path(args.config).is_absolute()
                        else args.config)
    root = Path(args.interviews_root or cfg["out_root"])
    pinned = dict(s.split("=", 1) for s in args.run)
    runs = find_runs(root, list(cfg["arms"]), pinned)
    rows = []
    for arm, d in runs.items():
        rows.extend(C.load_jsonl(d / "interviews.jsonl"))
    recs = item_records(rows, cfg)
    res = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": args.config,
        "rules": {"primary": cfg["scoring"]["primary_rule"],
                  "span": {"min_share": cfg["scoring"]["span_overlap_min_share"],
                           "min_words": cfg["scoring"]["span_overlap_min_words"]},
                  "token_prob_primary": cfg["confidence"]["token_prob_primary"]},
        "v4_sources": {arm: str(d / "interviews.jsonl") for arm, d in runs.items()},
        "v4": summarize(recs, cfg) if recs else {},
        "controls": controls(cfg, runs, recs, int(cfg["confidence"]["bootstrap_reps"])),
        "v3": v3_baseline(cfg) if not args.skip_v3 else {
            "arms": {}, "source_interviews": "(skipped)", "source_aggregate": "(skipped)"},
    }
    out_json = Path(args.out_json) if args.out_json else ROOT / cfg["results_json"]
    out_md = Path(args.out_md) if args.out_md else ROOT / cfg["report_md"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, default=str))
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report_md(res, cfg))
    print(f"v4 arms with interviews: {sorted(runs) or 'none'}")
    print(f"wrote {out_json}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
