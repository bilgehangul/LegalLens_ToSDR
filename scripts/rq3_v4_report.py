#!/usr/bin/env python3
"""Write docs/v4/RQ3_V4_REPORT.md: every v3 RQ3 number beside its v4 counterpart (CPU).

    python scripts/rq3_v4_report.py

v3 values are read from the stored v3 files named in `rq3_v4.v3_reference` (read-only).
v4 values are read from `results/v4/rq3_v4/*.json`; a value that does not exist yet is
printed as "pending". The v3-data-under-v4-protocol column comes from
`results/v4/rq3_v4/v3_reanalysis.json` (rq3_v4_v3_reanalysis.py) and from
`results/v4/rq3_v4/v3_rerun/s5_*.json` when present. Re-running this script overwrites
only the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402

P = "pending"


def _load(p) -> dict | None:
    p = Path(p)
    if not p.is_absolute():
        p = C.REPO / p
    return json.loads(p.read_text()) if p.exists() else None


def f3(x) -> str:
    if x is None:
        return P
    if isinstance(x, str):
        return x
    return f"{x:.3f}"


def pct(x) -> str:
    return P if x is None else f"{100 * x:.1f}%"


def g(d, *path):
    for k in path:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def v3_patch_slices(path) -> dict | None:
    d = _load(path)
    if d is None:
        return None
    pi = d["per_item"]
    out = {}
    for name, rows in (("bad", [r for r in pi if r["base"] == "bad"]),
                       ("other", [r for r in pi if r["base"] != "bad"])):
        out[name] = {"n": len(rows)}
        for k in ("unpatched", "patch_L16", "patch_L31", "patch_L40", "patch_L53",
                  "mismatched_L40"):
            out[name][k] = sum(r[k] == r["base"] for r in rows) / len(rows) if rows else None
    return out


def build(cfg: dict) -> str:
    ref = cfg["v3_reference"]
    res = C.REPO / cfg["outputs"]["results_dir"]
    v3 = _load(ref["judgment_selection"])
    ms = _load(ref["spine_matcher_summary"])
    re3 = _load(res / "v3_reanalysis.json")
    re3_src = "v3_reanalysis.json"
    if re3 is None:
        re3 = _load(res / "v3_reanalysis_quick.json")
        re3_src = "v3_reanalysis_quick.json (2 repeats, 20 permutations, 200 bootstrap draws, PCA 64)"
    s1 = _load(res / "s1_zero_shot.json")
    s2 = _load(res / "s2_zero_shot.json")
    s3 = _load(res / "s3_zero_shot.json")
    L = [str(x) for x in cfg["layers"]["reported"]]
    lines = ["# RQ3 v4 report (skeleton, filled by scripts/rq3_v4_report.py)", "",
             "Every v3 number is read from a stored v3 file named under the table. The "
             "middle column applies the v4 analysis to the stored v3 activations, so it "
             "shows what the protocol change alone does. A v4 value reads \"pending\" until "
             "the v4 runs, the capture, and the analysis exist.", "",
             f"The middle column is read from `results/v4/rq3_v4/{re3_src}`.", ""]

    # ---- S1 ------------------------------------------------------------------------
    j3 = g(v3, "judgment")
    jr = g(re3, "judgment_v3_rows")
    j4 = g(s1, "s1", "adverse_vs_not")
    lines += ["## S1. Judgment probe (ToS;DR adverse versus not, same-clause pairs)", "",
              "| quantity | v3 as reported | v3 data, v4 protocol | v4 |", "|---|---:|---:|---:|",
              f"| rows | {g(j3, 'n')} | {g(jr, 'n')} (from {g(jr, 'n_unique_findings')} findings) "
              f"| {g(j4, 'n') or P} |",
              f"| same-clause pairs under the current matcher | {g(ms, 'n_same_clause')} | "
              f"{g(ms, 'n_same_clause')} | {g(s1, 's1', 'n_pairs_in_items') or P} |",
              f"| services | 18 | {g(jr, 'n_services')} | {g(j4, 'n_services') or P} |"]
    for l in L:
        lines.append(f"| probe AUC, layer {l} | {f3(g(j3, 'layers', l, 'probe'))} | "
                     f"{f3(g(jr, 'layers', l, 'auc'))} | {f3(g(j4, 'layers', l, 'auc'))} |")
    lines += [f"| emitted grade (one-hot) | {f3(g(j3, 'emitted'))} | "
              f"{f3(g(jr, 'baselines', 'emitted_grade_onehot'))} | "
              f"{f3(g(j4, 'baselines', 'emitted_finding_grade', 'auc'))} |",
              f"| emitted P(bad or blocker) at the grade slot | not run | not available | "
              f"{f3(g(j4, 'baselines', 'emitted_p_adverse', 'auc'))} |",
              f"| bag-of-words on the quote | not run | "
              f"{f3(g(jr, 'baselines', 'bag_of_words'))} | "
              f"{f3(g(j4, 'baselines', 'bag_of_words', 'auc'))} |",
              f"| sentence embedding of the quote (MiniLM) | not run | "
              f"{f3(g(jr, 'baselines', 'sentence_embedding'))} | "
              f"{f3(g(j4, 'baselines', 'sentence_embedding', 'auc'))} |",
              f"| shuffled labels, layer 31 | {f3(g(j3, 'layers', '31', 'shuffled'))} (one "
              f"global draw) | {f3(g(jr, 'layers', '31', 'perm_within_service', 'mean'))} "
              f"(within-service mean; p95 "
              f"{f3(g(jr, 'layers', '31', 'perm_within_service', 'p95'))}) | "
              f"{f3(g(j4, 'layers', '31', 'perm_within_service', 'mean'))} |"]
    for b in ("bag_of_words", "sentence_embedding", "emitted_grade_onehot"):
        ci = g(jr, "bootstrap", "diff_ci", f"L31-{b}")
        ci4 = g(j4, "bootstrap", "diff_ci", f"L31-{b if b != 'emitted_grade_onehot' else 'emitted_finding_grade'}")
        lines.append(f"| layer 31 minus {b}, 95% service bootstrap | not run | "
                     + (f"[{f3(ci['lo'])}, {f3(ci['hi'])}]" if ci and ci.get('lo') is not None
                        else P) + " | "
                     + (f"[{f3(ci4['lo'])}, {f3(ci4['hi'])}]" if ci4 and ci4.get('lo') is not None
                        else P) + " |")
    lines += ["", f"v3 sources: `{ref['judgment_selection']}` (field `judgment`), "
              f"`{ref['spine_matcher_summary']}` (field `n_same_clause`). v4 verdict at the "
              f"primary layer: {g(j4, 'verdict_primary_layer') or P}.", ""]

    # ---- S2 ------------------------------------------------------------------------
    lines += ["## S2. More pairs from Stage A candidates", "",
              "| quantity | v3 | v4 quote-anchored | v4 inherited |", "|---|---:|---:|---:|"]
    qa, inh = g(s2, "s2", "quote_anchored"), g(s2, "s2", "inherited")
    lines += [f"| rows (deduplicated) | not run | {g(qa, 'adverse_vs_not', 'n') or P} | "
              f"{g(inh, 'adverse_vs_not', 'n') or P} |",
              f"| grade counts | not run | {g(qa, 'polarity_counts') or P} | "
              f"{g(inh, 'polarity_counts') or P} |",
              f"| probe AUC, primary layer | not run | "
              f"{f3(g(qa, 'adverse_vs_not', 'layers', str(cfg['layers']['primary']), 'auc'))} | "
              f"{f3(g(inh, 'adverse_vs_not', 'layers', str(cfg['layers']['primary']), 'auc'))} |",
              f"| bag-of-words | not run | "
              f"{f3(g(qa, 'adverse_vs_not', 'baselines', 'bag_of_words', 'auc'))} | "
              f"{f3(g(inh, 'adverse_vs_not', 'baselines', 'bag_of_words', 'auc'))} |", ""]

    # ---- S3 ------------------------------------------------------------------------
    sel3 = g(v3, "selection")
    sr = g(re3, "selection_v3_rows")
    best3 = max((g(sel3, "layers") or {"": {"probe": None}}).items(),
                key=lambda kv: kv[1]["probe"] or 0)
    lines += ["## S3. Selection probe", "",
              "| quantity | v3 as reported | v3 data, v4 protocol | v4 |", "|---|---:|---:|---:|",
              f"| post-consolidation, best probe | {f3(best3[1]['probe'])} (layer {best3[0]}) | "
              f"{f3(g(sr, 'layers', '40', 'auc'))} (layer 40) | "
              f"{f3(g(s3, 's3', 'post_consolidation_v3_replica', 'best_layer', 'auc'))} |",
              f"| post-consolidation, category baseline | {f3(g(sel3, 'category'))} | "
              f"{f3(g(sr, 'baselines', 'category'))} | "
              f"{f3(g(s3, 's3', 'post_consolidation_v3_replica', 'baselines', 'category', 'auc'))} |",
              f"| post-consolidation, length baseline | {f3(g(sel3, 'length'))} | "
              f"{f3(g(sr, 'baselines', 'length'))} | "
              f"{f3(g(s3, 's3', 'post_consolidation_v3_replica', 'baselines', 'length', 'auc'))} |",
              f"| Stage A candidates, probe at layer 31 | not run | not available | "
              f"{f3(g(s3, 's3', 'stage_a_candidates_anchored', 'layers', '31', 'auc'))} |",
              f"| Stage A sentences quoted versus not, layer 31 | 0.804 (v2, chunk-grouped; "
              f"`interp/span_acts/span_probe_results.json`) | not available | "
              f"{f3(g(s3, 's3', 'sentences_quoted_vs_not', 'layers', '31', 'auc'))} |", ""]

    # ---- S4 ------------------------------------------------------------------------
    lines += ["## S4. Activation patching (share of items where the base grade returns)", ""]
    for arm in ("ft_tosdr", "ft_aug"):
        v = v3_patch_slices(ref[f"patch_{arm}"])
        p4 = _load(Path(cfg["outputs"]["acts_dir"]) / f"patch_{arm}" / "patch_report.json")
        lines += [f"### {arm}", "", "| slice, condition | v3 | v4 |", "|---|---:|---:|"]
        for sl, sl4 in (("bad", "base_bad"), ("other", "base_not_bad")):
            n4 = g(p4, "summary", "slices", sl4, "n")
            lines.append(f"| {sl} slice, n | {g(v, sl, 'n')} | {n4 or P} |")
            lines.append(f"| {sl}, unpatched | {pct(g(v, sl, 'unpatched'))} | "
                         f"{pct(g(p4, 'summary', 'slices', sl4, 'unpatched_returns_base', 'share'))} |")
            for l in L:
                lines.append(f"| {sl}, own donor at layer {l} | {pct(g(v, sl, f'patch_L{l}'))} | "
                             f"{pct(g(p4, 'summary', 'slices', sl4, 'layers', l, 'own', 'returns_base'))} |")
            lines.append(f"| {sl}, mismatched donor at layer 40 | "
                         f"{pct(g(v, sl, 'mismatched_L40'))} (next chunk) | discordant "
                         f"{pct(g(p4, 'summary', 'slices', sl4, 'layers', '40', 'discordant', 'returns_base'))}, "
                         f"concordant "
                         f"{pct(g(p4, 'summary', 'slices', sl4, 'layers', '40', 'concordant', 'returns_base'))} |")
        lines += ["", f"v3 source: `{ref[f'patch_{arm}']}` (field `per_item`).", ""]

    # ---- S5 ------------------------------------------------------------------------
    ia = _load(ref["intra_arm"])
    lines += ["## S5. Within-run grade contradictions (coarse rule, pair rate)", "",
              "| arm | v3 as reported (Stage B, content-word rule) | v3 data, Stage A, v4 rule "
              "| v3 data, Stage B, v4 rule | v4 Stage A | v4 Stage B |",
              "|---|---:|---:|---:|---:|---:|"]
    names = {"zero_shot": ("zero-shot", "zs"), "ft_tosdr": ("fine-tuned (ToS;DR)", "ft-tosdr"),
             "ft_aug": ("fine-tuned (augmented)", "ft-aug")}
    for arm, (lab, tag) in names.items():
        v3a = next((a for a in (ia or {}).get("arms", []) if a["arm"] == lab), None)
        rr = _load(res / "v3_rerun" / f"s5_v3_{tag}.json")
        r4 = _load(res / f"s5_{arm}.json")
        lines.append(
            f"| {arm} | {pct(g(v3a, 'conflict_rate'))} ({g(v3a, 'graded_differently')}/"
            f"{g(v3a, 'same_sentence_pairs')}) | {pct(g(rr, 'stage_a', 'coarse', 'pair_rate'))} | "
            f"{pct(g(rr, 'stage_b', 'coarse', 'pair_rate'))} "
            f"({g(rr, 'stage_b', 'coarse', 'pairs_differ')}/{g(rr, 'stage_b', 'coarse', 'pairs')}) | "
            f"{pct(g(r4, 'stage_a', 'coarse', 'pair_rate'))} | "
            f"{pct(g(r4, 'stage_b', 'coarse', 'pair_rate'))} |")
    lines += ["", f"v3 source: `{ref['intra_arm']}` (field `arms[].conflict_rate`).", ""]

    # ---- SAE -----------------------------------------------------------------------
    sv3 = _load(ref["sae_token"]) if ref.get("sae_token") else None
    sf = _load(res / "sae_fidelity.json")
    sa = _load(res / "sae_zero_shot.json")
    lines += ["## SAE part (Gemma Scope, 65k, L0 medium)", "",
              "| quantity | v3 | v4 |", "|---|---:|---:|"]
    for L in ("16", "31", "40", "53"):
        lines.append(f"| loss recovered on document tokens, layer {L} | not run | "
                     f"{f3(g(sf, 'summary', L, 'loss_recovered_doc_median'))} |")
    for L in ("31", "40"):
        r = g(sv3, "results", L)
        lines.append(f"| explained variance, layer {L} (v3: {g(sv3, 'm4', L, 'n_tokens')} tokens) | "
                     f"{f3(g(sv3, 'm4', L, 'explained_variance'))} | "
                     f"{f3(g(sf, 'summary', L, 'ev_by_position', '0-1024'))} (first 1,024 tokens) |")
        lines.append(f"| best single feature, layer {L}, v3 quoted vs passed (in-sample) | "
                     f"{f3(g(r, 'best_single_feature_auc'))} | held-out top-1 adverse "
                     f"{f3(g(sa, 'layers', L, 's2_anchored_adverse', 'k', '1', 'auc_top'))} |")
        lines.append(f"| transfer ratio to ordinary English, layer {L}, top vs matched random | "
                     f"{f3(g(r, 'transfer_ratio_top'))} vs {f3(g(r, 'transfer_ratio_control'))} | not rerun |")
    lines += ["", f"v3 source: `{ref.get('sae_token')}`.", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    out = Path(args.out or C.REPO / cfg["outputs"]["report"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(cfg))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
