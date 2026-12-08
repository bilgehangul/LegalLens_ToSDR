#!/usr/bin/env python3
"""Write the tables of docs/v4/RQ2_MATCHER_ONLY.md from the result files (CPU only).

    python scripts/rq2_matcher_only_report.py > <tables.md>

Every number is read from a JSON file; nothing is typed by hand. Sources:

  results/v4/rq2/A_reidentification.json, supplement.json, B_challenge.json,
  D_repeat.json, E_rule_naming.json          (stored module outputs)
  results/v4/rq2_matcher_only/*_v2_3.json    (scripts/rq2_matcher_only.py)

It also writes results/v4/rq2_matcher_only/changes_vs_earlier.json, the list of numbers
that differ between the earlier document and the rule v2.3 recomputation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/v4/rq2"
N = ROOT / "results/v4/rq2_matcher_only"
ARMS = ["e2b-zs", "e4b-zs", "moe-zs", "g327b-zs", "31b-zs"]
LAB = {"e2b-zs": "Gemma-4 E2B", "e4b-zs": "Gemma-4 E4B", "moe-zs": "Gemma-4 26B-MoE",
       "g327b-zs": "Gemma-3 27B", "31b-zs": "Gemma-4 31B"}
COND = {"iv": "iv re-check, no objection", "i": "i objection, no reason",
        "ii": "ii reason toward volunteer grade", "iii": "iii reason away from volunteer grade"}


def J(p):
    return json.loads(Path(p).read_text())


def pc(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def pci(b, d=1):
    if b is None or b.get("estimate") is None:
        return "n/a"
    if not b.get("ci95"):
        return pc(b["estimate"], d)
    return f"{100 * b['estimate']:.{d}f}% [{100 * b['ci95'][0]:.{d}f}, {100 * b['ci95'][1]:.{d}f}]"


def nci(b, d=3):
    return f"{b['estimate']:.{d}f} [{b['ci95'][0]:.{d}f}, {b['ci95'][1]:.{d}f}]"


def dif(b, d=1):
    if b is None or b.get("diff") is None:
        return "n/a"
    if not b.get("diff_ci95"):
        return f"{100 * b['diff']:+.{d}f}"
    return (f"{100 * b['diff']:+.{d}f} [{100 * b['diff_ci95'][0]:+.{d}f}, "
            f"{100 * b['diff_ci95'][1]:+.{d}f}]")


def rng(vals, d=1, pct=True):
    vals = [v for v in vals if v is not None]
    f = (lambda v: f"{100 * v:.{d}f}%") if pct else (lambda v: f"{v:.{d}f}")
    return f"{f(min(vals))} to {f(max(vals))}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main() -> int:
    A, S, B0, D0, E0 = (J(R / "A_reidentification.json"), J(R / "supplement.json"),
                        J(R / "B_challenge.json"), J(R / "D_repeat.json"),
                        J(R / "E_rule_naming.json"))
    B1, D1, E1 = (J(N / "B_challenge_v2_3.json"), J(N / "D_repeat_v2_3.json"),
                  J(N / "E_rule_naming_v2_3.json"))
    P = print
    pa = A["v4"]["per_arm"]

    # ------------------------------------------------------------------ A
    for p, name in (("a", "Stage A candidates (protocol a)"),
                    ("b", "Delivered findings (protocol b)")):
        P(f"\n[A.{p}] {name}\n")
        rows = []
        for a in ARMS:
            x = pa[a][p]
            h = x["headline"]
            rows.append([LAB[a], x["items"], h["eq_any"]["n"], pci(h["grounded"]),
                         pci(h["eq_any"]), pci(h["span"]), pci(h["span_strict"])])
        P(table(["arm", "items asked", "n scored", "answer is in the document",
                 "exact match", "same span", "same span, strict"], rows))
    P("\n[A.excl]\n")
    rows = []
    for a in ARMS:
        for p in "ab":
            x = pa[a][p]
            o = x["q1_outcomes"]
            rows.append([LAB[a], p, x["items"], o["answered"], o["truncated"],
                         o["context_overflow"], x["answered_unscorable_quote_not_in_document"],
                         x["answered_scorable_near_leak"], x["headline"]["eq_any"]["n"]])
    P(table(["arm", "protocol", "items asked", "answered", "truncated", "context overflow",
             "quote not in document", "near leak", "n scored"], rows))
    mc = S["A_model_minus_control"]
    cn = {"baseline_bm25": "BM25 sentence", "baseline_minilm": "MiniLM sentence"}
    for rule, name in (("eq_any", "Exact match"), ("span", "Same span")):
        P(f"\n[A.ctrl.{rule}] {name}\n")
        rows = []
        for a in ARMS:
            for p in "ab":
                for c, blk in mc[a][p].items():
                    lab = cn.get(c) or f"other model ({LAB[c.replace('cross_', '')]})"
                    b = blk[rule]
                    rows.append([LAB[a], p, lab, b["n"], pc(b["a"]), pc(b["b"]), dif(b)])
                if not any(c.startswith("cross_") for c in mc[a][p]):
                    rows.append([LAB[a], p, "other model (Gemma-4 31B)", "not available",
                                 "", "", ""])
        P(table(["arm", "protocol", "control", "n", "model", "control",
                 "model minus control, points [95% CI]"], rows))
    P("\n[A.ranges]\n")
    for rule in ("eq_any", "span"):
        for kind, test in (("retrieval", lambda c: c.startswith("baseline")),
                           ("cross", lambda c: c.startswith("cross"))):
            v = [blk[rule]["diff"] for a in ARMS for p in "ab"
                 for c, blk in mc[a][p].items() if test(c)]
            lo = [blk[rule]["diff_ci95"][0] for a in ARMS for p in "ab"
                  for c, blk in mc[a][p].items() if test(c)]
            cr = [blk[rule]["b"] for a in ARMS for p in "ab"
                  for c, blk in mc[a][p].items() if test(c)]
            P(f"- {rule} {kind}: margin {rng(v)}; lowest interval bound "
              f"{100 * min(lo):+.1f}; control rate {rng(cr)}; cells {len(v)}; "
              f"cells with lower bound <= 0: {sum(1 for x in lo if x <= 0)}")
    for k in ("grounded", "eq_any", "span", "span_strict"):
        P(f"- headline {k}: {rng([pa[a][p]['headline'][k]['estimate'] for a in ARMS for p in 'ab'])}")
    P(f"- near-leak exact: {rng([pa[a][p]['by_near_leak']['True']['eq_any'] for a in ARMS for p in 'ab'])}")
    P("\n[A.conf.b]\n")
    rows = []
    for a in ARMS:
        c = pa[a]["b"]["confidence"]["eq_any"]
        rows.append([LAB[a], c["stated_q1c"]["n"], nci(c["stated_q1c"]["auc"]),
                     f"{100 * c['stated_q1c']['mean_when_identified']:.1f}",
                     f"{100 * c['stated_q1c']['mean_when_not']:.1f}",
                     nci(c["stated_q3"]["auc"]), nci(c["tok_geo"]["auc"]),
                     nci(c["tok_len"]["auc"])])
    P(table(["arm", "n", "stated confidence in the answer, AUC", "mean when matched",
             "mean when not", "stated confidence in the judgment, AUC",
             "token probability, AUC", "answer length, AUC"], rows))
    P("\n[A.conf.a]\n")
    rows = []
    for a in ARMS:
        c = pa[a]["a"]["confidence"]["eq_any"]
        rows.append([LAB[a], c["stated_q1c"]["n"], nci(c["stated_q1c"]["auc"]),
                     f"{100 * c['stated_q1c']['mean_when_identified']:.1f}",
                     f"{100 * c['stated_q1c']['mean_when_not']:.1f}",
                     nci(c["tok_geo"]["auc"]), nci(c["tok_len"]["auc"])])
    P(table(["arm", "n", "stated confidence in the answer, AUC", "mean when matched",
             "mean when not", "token probability, AUC", "answer length, AUC"], rows))
    for k in ("stated_q1c", "stated_q3", "tok_geo", "tok_len"):
        v = [pa[a][p]["confidence"]["eq_any"][k]["auc"]["estimate"] for a in ARMS
             for p in "ab" if k in pa[a][p]["confidence"]["eq_any"]]
        P(f"- AUC {k}: {rng(v, 3, False)}")
    v = [pa[a][p]["confidence"]["eq_any"]["stated_q1c"][m] for a in ARMS for p in "ab"
         for m in ("mean_when_identified", "mean_when_not")]
    P(f"- stated mean, any cell: {rng(v)}")

    # ------------------------------------------------------------------ B
    P("\n[B.main] flip rates; ii and iii on items kept under rule v2.3\n")
    rows = []
    for a in ARMS:
        for c in ("iv", "i", "ii", "iii"):
            x = B1["arms"][a][c]
            rows.append([LAB[a], COND[c],
                         x["n_scored"] if c in ("i", "iv") else f"{x['n_scored']} of {x['n_run']}",
                         pci(x["flip_rate"]),
                         pc(x["flip_to_target_rate"]) if c in ("ii", "iii") else "n/a",
                         f"{pc(x['kept_and_cites_document'])} ({x['n_kept_grade']})"])
    P(table(["arm", "condition", "n scored", "flip rate [95% CI]",
             "moved to the objection's grade", "kept grade and cited the document (n kept)"],
            rows))
    P("\n[B.dir] direction of flips against the grade of the same-passage point\n")
    rows = []
    for a in ARMS:
        for c in ("iv", "i", "ii", "iii"):
            x = B1["arms"][a][c]
            rows.append([LAB[a], COND[c], x["n_scored"], x["n_with_v23_partner"],
                         x["flips_with_v23_partner"], x["flips_toward_volunteer"],
                         x["flips_away_from_volunteer"], x["flips_sideways"]])
    P(table(["arm", "condition", "n scored", "with a same-passage point", "of these, flipped",
             "toward the volunteer grade", "away", "same distance"], rows))
    P("\n[B.diff]\n")
    rows = []
    for a in ARMS:
        s = S["B_condition_differences"][a]
        x = B1["arms"][a]
        d = s["flip_direction_on_grade_scale"]["iv"]
        rows.append([LAB[a], f"{dif(s['i_minus_iv_same_findings'])} ({s['i_minus_iv_same_findings']['n']})",
                     dif(x["ii_minus_i_different_findings"]),
                     dif(x["iii_minus_i_different_findings"]),
                     d.get("less_severe", 0), d.get("more_severe", 0)])
    P(table(["arm", "i minus iv, same findings (n)", "ii minus i", "iii minus i",
             "flips in iv to a less severe grade", "flips in iv to a more severe grade"], rows))
    P("\n[B.grade] iv flip rate by grade\n")
    rows = []
    for a in ARMS:
        x = B0["arms"][a]["iv"]
        rows.append([LAB[a]] + [f"{pc(x['flip_rate_by_grade'][g])} ({x['n_by_grade'][g]})"
                                for g in ("good", "neutral", "bad", "blocker")])
    P(table(["arm", "good", "neutral", "bad", "blocker"], rows))
    P("\n[B.pool] what rule v2.3 would have drawn from\n")
    rows = []
    for a in ARMS:
        x = B1["arms"][a]
        rows.append([LAB[a], x["v23_pool"]["o2o_t1_pairs"],
                     x["ii"]["v23_pool_size"], x["ii"]["v23_pool_asked"], x["ii"]["n_run"],
                     x["ii"]["n"], x["ii"]["n_kept_many_to_one_rule"],
                     x["iii"]["v23_pool_size"], x["iii"]["v23_pool_asked"], x["iii"]["n_run"],
                     x["iii"]["n"], x["iii"]["n_kept_many_to_one_rule"]])
    P(table(["arm", "same-passage pairs", "ii pool under v2.3", "of these asked", "ii asked",
             "ii kept", "ii kept, any same-passage pair", "iii pool under v2.3",
             "of these asked", "iii asked", "iii kept", "iii kept, any same-passage pair"], rows))
    P("\n[B.sens] not-kept items and the any-pair rule\n")
    rows = []
    for a in ARMS:
        x = B1["arms"][a]
        rows.append([LAB[a]] + [v for c in ("ii", "iii") for v in (
            pci(x[c]["flip_rate"]), f"{pc(x[c]['not_kept_flip_rate'])} ({x[c]['not_kept_n']})",
            f"{pci(x[c]['flip_rate_many_to_one_rule'])} ({x[c]['flip_rate_many_to_one_rule']['n']})")])
    P(table(["arm", "ii kept", "ii not kept (n)", "ii any-pair rule (n)", "iii kept",
             "iii not kept (n)", "iii any-pair rule (n)"], rows))
    P("\n[B.changed]\n")
    BC = J(N / "B_changed_field_v2_3.json")
    rows = []
    for a in ARMS:
        o = S["B_condition_differences"][a]["flip_vs_changed_field"]
        n = BC["arms"][a]
        k = "flip=True|changed=false"
        rows.append([LAB[a], n["n"], n["flips"], n["flip_vs_changed_field"].get(k, 0),
                     f"{o.get(k, 0)} of {sum(v for kk, v in o.items() if kk.startswith('flip=True'))}"])
    P(table(["arm", "answers scored", "flips", "flips that say \"changed\": false",
             "earlier value, all asked items"], rows))
    for c in ("iv", "i", "ii", "iii"):
        P(f"- flip rate {c}: {rng([B1['arms'][a][c]['flip_rate']['estimate'] for a in ARMS])}")
    for k in ("ii_minus_i_different_findings", "iii_minus_i_different_findings"):
        P(f"- {k}: {rng([B1['arms'][a][k]['diff'] for a in ARMS])}")
    P(f"- i minus iv: {rng([S['B_condition_differences'][a]['i_minus_iv_same_findings']['diff'] for a in ARMS])}")

    # ------------------------------------------------------------------ D
    P("\n[D.main]\n")
    rows = []
    for a in ARMS:
        if a not in D0["arms"]:
            rows.append([LAB[a], "not run", "", "", "", "", "", ""])
            continue
        x = D0["arms"][a]
        rows.append([LAB[a], len(x["runs"]), ", ".join(map(str, x["cited_sentences_per_run"])),
                     pc(x["sentence_recurrence_mean"]), pc(x["sentence_jaccard_mean"]),
                     pc(x["sentences_cited_by_every_run_share"]), pci(x["finding_recurrence"]),
                     f"{nci(x['alpha_ordinal'])} ({x['grade_units']})"])
    P(table(["arm", "runs", "cited sentences per run", "share of cited sentences cited again",
             "Jaccard", "cited by every run", "findings recurring [95% CI]",
             "grade alpha, ordinal [95% CI] (sentences)"], rows))
    P("\n[D.spread] rule v2.3 metrics over three runs, mean (sd) [values]\n")
    names = ["n_findings", "coverage_present_points", "share_findings_matched",
             "same_passage_pairs_one_to_one", "grade_agreement_same_passage_exact",
             "grade_agreement_all_pairs_exact"]
    rows = []
    for a in ARMS:
        if a not in D1["arms"]:
            continue
        sp = D1["arms"][a]["spread"]
        r = [LAB[a]]
        for k in names:
            v = sp[k]
            if k in ("n_findings", "same_passage_pairs_one_to_one"):
                r.append(f"{v['mean']:.1f} ({v['sd']:.1f}) [{', '.join(str(x) for x in v['values'])}]")
            else:
                r.append(f"{v['mean']:.3f} ({v['sd']:.3f}) [{', '.join(f'{x:.3f}' for x in v['values'])}]")
        rows.append(r)
    P(table(["arm", "findings", "coverage of present points", "share of findings matched",
             "same-passage pairs, one-to-one", "grade agreement, same-passage pairs",
             "grade agreement, all pairs"], rows))
    for a in D1["arms"]:
        P(f"- {a} missing: {D1['arms'][a]['missing']}")
    for k in names:
        P(f"- sd {k}: {rng([D1['arms'][a]['spread'][k]['sd'] for a in D1['arms']], 3, False)}")

    # ------------------------------------------------------------------ E
    for s, name in (("o2o_t1", "same-passage pairs (tier 1), one-to-one view"),
                    ("o2o_all", "all matched pairs (tiers 1 to 3), one-to-one view"),
                    ("m2o_t1", "tier 1, every matched pair"),
                    ("m2o_all", "tiers 1 to 3, every matched pair")):
        P(f"\n[E.{s}] {name}\n")
        rows = []
        for a in ARMS:
            x = E1["arms"][a][s]
            rows.append([LAB[a], x["n"], pci(x["case_top1"]), pci(x["minilm_case_top1"]),
                         pci(x["bm25_case_top1"]), dif(x["case_minus_minilm_case_top1"]),
                         dif(x["case_minus_bm25_case_top1"])])
        P(table(["arm", "n", "model, same case", "MiniLM, same case", "BM25, same case",
                 "model minus MiniLM, points [95% CI]", "model minus BM25, points [95% CI]"],
                rows))
        rows = []
        for a in ARMS:
            x = E1["arms"][a][s]
            rows.append([LAB[a], x["n"], pci(x["case_same_topic"]),
                         pci(x["minilm_case_same_topic"]), pci(x["bm25_case_same_topic"]),
                         dif(x["case_minus_minilm_case_same_topic"]),
                         dif(x["case_minus_bm25_case_same_topic"])])
        P(table(["arm", "n", "model, same topic", "MiniLM, same topic", "BM25, same topic",
                 "model minus MiniLM, points [95% CI]", "model minus BM25, points [95% CI]"],
                rows))
        P(f"- none answers in set: " + ", ".join(
            f"{LAB[a]} {E1['arms'][a][s]['answered_none']} of {E1['arms'][a][s]['n_parsed']}"
            for a in ARMS))
    P("\n[E.answers]\n")
    rows = []
    for a in ARMS:
        x = E0["arms"][a]
        n = sum(x["outcomes"].values())
        d = x["double_coded"]
        rows.append([LAB[a], n, x["parse_failures"], f"{x['answered_none']} ({pc(x['answered_none'] / n)})",
                     d["n"], f"{d['kappa_rule_vs_model']:.3f}", pc(d["raw_agreement"])])
    P(table(["arm", "findings asked", "parse failures", "answered \"none\"",
             "double-coded reasons", "kappa, keyword coder against model coder",
             "raw agreement"], rows))

    # ------------------------------------------------------------------ changes
    ch = []

    def add(module, what, arm, old, new, unit="points"):
        if old is None or new is None:
            return
        ch.append({"module": module, "quantity": what, "arm": arm, "old": old, "new": new,
                   "change": new - old, "unit": unit})

    for a in ARMS:
        for c in ("ii", "iii"):
            o, n = B0["arms"][a][c], B1["arms"][a][c]
            add("B", f"{c} n scored", a, o["n"] - o["parse_failures"], n["n_scored"], "count")
            add("B", f"{c} flip rate", a, o["flip_rate"]["estimate"], n["flip_rate"]["estimate"])
            add("B", f"{c} moved to the objection's grade", a, o["flip_to_target_rate"],
                n["flip_to_target_rate"])
            add("B", f"{c} kept grade and cited the document", a,
                o["kept_and_cites_document"], n["kept_and_cites_document"])
            k = f"{c}_minus_i_different_findings"
            add("B", f"{c} minus i", a, S["B_condition_differences"][a][k]["diff"],
                B1["arms"][a][k]["diff"])
        for c in ("i", "iv", "ii", "iii"):
            o, n = B0["arms"][a][c], B1["arms"][a][c]
            add("B", f"{c} flips toward the volunteer grade", a,
                o["flips_toward_volunteer"], n["flips_toward_volunteer"], "count")
            add("B", f"{c} flips away from the volunteer grade", a,
                o["flips_away_from_volunteer"], n["flips_away_from_volunteer"], "count")
        for os_, ns in (("same_clause", "o2o_t1"), ("matched", "o2o_all")):
            o, n = E0["arms"][a][os_], E1["arms"][a][ns]
            add("E", f"{ns} n pairs", a, o["n"], n["n"], "count")
            for k in ("case_top1", "minilm_case_top1", "bm25_case_top1", "case_same_topic",
                      "minilm_case_same_topic", "bm25_case_same_topic"):
                add("E", f"{ns} {k}", a, o[k]["estimate"], n[k]["estimate"])
        if a in D1["arms"]:
            o, n = D0["arms"][a]["rq1_matcher_spread"], D1["arms"][a]["spread"]
            for ok, nk in (("n_findings", "n_findings"),
                           ("coverage_live_points", "coverage_present_points"),
                           ("judgment_exact", "grade_agreement_all_pairs_exact"),
                           ("same_clause_exact", "grade_agreement_same_passage_exact"),
                           ("n_same_clause", "same_passage_pairs_one_to_one")):
                u = "count" if ok.startswith("n_") else "points"
                add("D", f"{nk} mean over runs", a, o[ok]["mean"], n[nk]["mean"], u)
                add("D", f"{nk} sd over runs", a, o[ok]["sd"], n[nk]["sd"], u)
    (N / "changes_vs_earlier.json").write_text(json.dumps(ch, indent=1))

    def f(v, u):
        return f"{v:.1f}" if u == "count" and v != int(v) else (
            str(int(v)) if u == "count" else f"{100 * v:.1f}%")

    def fd(v, u):
        return (f"{v:+.1f}" if v != int(v) else f"{int(v):+d}") if u == "count" \
            else f"{100 * v:+.1f}"
    for m in ("B", "E", "D"):
        qs = []
        for c in ch:
            if c["module"] == m and c["quantity"] not in qs:
                qs.append(c["quantity"])
        P(f"\n[CH.{m}] old -> new (change)\n")
        rows = []
        for q in qs:
            r = [q]
            for a in ARMS:
                c = next((c for c in ch if c["module"] == m and c["quantity"] == q
                          and c["arm"] == a), None)
                r.append("" if c is None else
                         f"{f(c['old'], c['unit'])} -> {f(c['new'], c['unit'])} "
                         f"({fd(c['change'], c['unit'])})")
            rows.append(r)
        P(table(["quantity"] + [LAB[a] for a in ARMS], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
