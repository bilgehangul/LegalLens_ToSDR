#!/usr/bin/env python3
"""RQ3 v4 supplement (CPU): intervals and text-only controls that the per-analysis
summaries of `rq3_v4_analyses.py` do not compute. Written 2026-11-14 for
`docs/v4/RQ3_V4_RESULTS.md`. It changes no design value and reads only files the designed
steps wrote.

    python scripts/rq3_v4_supplement.py [--only F,G,H,J,I,check]

Writes `results/v4/rq3_v4/supplement_<part>.json`.

    check  the grade-slot log-odds of the causal steps against the capture's readout on
           the same candidates, split by prompts fed in one pass and in pieces
    F      per edit, mean change in log-odds with a service-bootstrap interval, and the
           direction-minus-random difference
    G      per variant, layer and k, the top-feature edit against the random-feature
           edits with a service-bootstrap interval
    H      service-bootstrap intervals of the trace rates
    J      the J rule with text-only selection scores (bag of words, sentence embedding,
           length and position) in the same folds, the grade probe at missed points with
           a bag-of-words control, and the G features at missed sentences
    I      patching: own minus concordant and own minus discordant, with intervals
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402

NB = 2000


def boot_mean(vals, groups, n=NB, seed=0):
    """Mean with a service-cluster bootstrap 95% interval."""
    vals, groups = np.asarray(vals, dtype=float), np.asarray(groups)
    ok = np.isfinite(vals)
    vals, groups = vals[ok], groups[ok]
    if not len(vals):
        return {"n": 0, "mean": None, "ci95": None}
    by = collections.defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    svc = sorted(by)
    sums = np.array([np.sum(by[s]) for s in svc])
    cnts = np.array([len(by[s]) for s in svc])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(svc), size=(n, len(svc)))
    b = sums[idx].sum(1) / np.maximum(cnts[idx].sum(1), 1)
    return {"n": int(len(vals)), "n_services": len(svc), "mean": float(vals.mean()),
            "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def boot_diff_rates(a_vals, a_groups, b_vals, b_groups, n=NB, seed=0):
    """Difference of two means (a minus b), services resampled jointly."""
    A, B = collections.defaultdict(list), collections.defaultdict(list)
    for v, g in zip(a_vals, a_groups):
        A[g].append(float(v))
    for v, g in zip(b_vals, b_groups):
        B[g].append(float(v))
    svc = sorted(set(A) | set(B))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.choice(len(svc), size=len(svc), replace=True)
        aa = [x for i in pick for x in A.get(svc[i], [])]
        bb = [x for i in pick for x in B.get(svc[i], [])]
        if aa and bb:
            out.append(np.mean(aa) - np.mean(bb))
    return {"a_mean": float(np.mean(list(a_vals))), "b_mean": float(np.mean(list(b_vals))),
            "n_a": len(list(a_vals)), "n_b": len(list(b_vals)),
            "diff": float(np.mean(list(a_vals)) - np.mean(list(b_vals))),
            "ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


def boot_auc(y, s, groups, n=NB, seed=0):
    y, s, groups = np.asarray(y), np.asarray(s, dtype=float), np.asarray(groups)
    ok = np.isfinite(s)
    y, s, groups = y[ok], s[ok], groups[ok]
    if len(np.unique(y)) < 2:
        return {"n": int(len(y)), "auc": None}
    svc = sorted(set(groups))
    ix = {g: np.where(groups == g)[0] for g in svc}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.choice(len(svc), size=len(svc), replace=True)
        ii = np.concatenate([ix[svc[i]] for i in pick])
        if len(np.unique(y[ii])) == 2:
            out.append(C.auc(y[ii], s[ii]))
    return {"n": int(len(y)), "positives": int(y.sum()), "auc": float(C.auc(y, s)),
            "ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


def sign_flip_p(d, n=5000, seed=0):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], size=(n, len(d))) @ d / len(d)
    return float((1 + np.sum(np.abs(flips) >= abs(d.mean()))) / (1 + n))


# ---------------------------------------------------------------------------------------

def part_check(cfg, acts, res):
    jm = {r["candidate_id"]: r for r in C.read_jsonl(acts / "zero_shot/acts/candj_meta.jsonl")}
    cands = {r["candidate_id"]: r for r in C.read_jsonl(acts / "zero_shot/items/candidates.jsonl")}
    plan = json.loads((acts / "zero_shot/acts/capture_plan.json").read_text()) \
        if (acts / "zero_shot/acts/capture_plan.json").exists() else {}
    from transformers import AutoTokenizer  # noqa: F401  (token counts come from raw rows)
    raws = {r["chunk_id"]: r for r in C.read_jsonl(Path(cfg["runs"]["zero_shot"]) / "raw_responses.jsonl")}

    def lo(p):
        return float(np.log(max(p["bad"] + p["blocker"], 1e-12))
                     - np.log(max(p["good"] + p["neutral"], 1e-12)))
    out = {"note": "absolute difference between a causal step's unedited grade-slot log-odds "
                   "and the capture's log-odds for the same candidate; prompts above 12,000 "
                   "tokens were fed in pieces of 4,096 in the causal steps and in one pass in "
                   "the capture", "plan_seen": bool(plan)}
    for name, f in (("F", "causal/F_causal_items.jsonl"), ("G_main", "causal/G-attrib_main.jsonl"),
                    ("G_seed0_262k", "causal/G-attrib_seed0_262k.jsonl"),
                    ("G_seed1_262k", "causal/G-attrib_seed1_262k.jsonl")):
        p = acts / f
        if not p.exists():
            continue
        d = {"one_pass": [], "in_pieces": []}
        gr = {"one_pass": [], "in_pieces": []}
        for r in C.read_jsonl(p):
            c = cands[r["candidate_id"]]
            if r["candidate_id"] not in jm or "base_log_odds" not in r:
                continue
            ntok = int(raws[c["chunk_id"]]["input_tokens"])
            k = "in_pieces" if ntok > 12000 else "one_pass"
            d[k].append(abs(r["base_log_odds"] - lo(jm[r["candidate_id"]]["probs"])))
            gr[k].append(r["base_grade"] == jm[r["candidate_id"]]["pred"])
        out[name] = {k: {"n": len(v), "median_abs_diff": float(np.median(v)) if v else None,
                         "max_abs_diff": float(np.max(v)) if v else None,
                         "same_argmax_grade": float(np.mean(gr[k])) if v else None}
                     for k, v in d.items()}
    C.write_json(res / "supplement_check.json", out)
    return out


def part_f(cfg, acts, res):
    p = acts / "causal/F_causal_items.jsonl"
    rows = C.read_jsonl(p)
    g = np.array([r["service"] for r in rows])
    names = sorted({k for r in rows for k in r["edits"]})
    out = {"n_items": len(rows), "n_services": len(set(g)),
           "base_grade_counts": C.class_counts(r["base_grade"] for r in rows),
           "base_log_odds": boot_mean([r["base_log_odds"] for r in rows], g), "edits": {},
           "direction_vs_random": {}}
    for n in names:
        rr = [r for r in rows if n in r["edits"]]
        gg = [r["service"] for r in rr]
        d = [r["edits"][n]["log_odds"] - r["base_log_odds"] for r in rr]
        out["edits"][n] = {"delta_log_odds": boot_mean(d, gg),
                           "abs_delta_log_odds": boot_mean(np.abs(d), gg),
                           "grade_changed": boot_mean([r["edits"][n]["grade"] != r["base_grade"]
                                                       for r in rr], gg)}
    for n in names:
        if "rand" in n:
            continue
        if n.startswith("slot_"):
            L_, kind = n.split("_", 2)[1], n.split("_", 2)[2]
            rk = [m for m in names if m.startswith(f"slot_{L_}_rand") and m.endswith(kind)]
            if kind == "add_neg":       # random directions were added with +2 sd only
                rk = [m for m in names if m.startswith(f"slot_{L_}_rand") and m.endswith("add_pos")]
        elif n.startswith("quote_erase"):
            rk = [m for m in names if m.startswith("quote_rand_erase")]
        else:
            rk = []
        if not rk:
            continue
        rr = [r for r in rows if n in r["edits"] and all(m in r["edits"] for m in rk)]
        d = np.array([abs(r["edits"][n]["log_odds"] - r["base_log_odds"])
                      - np.mean([abs(r["edits"][m]["log_odds"] - r["base_log_odds"]) for m in rk])
                      for r in rr])
        sd = np.array([(r["edits"][n]["log_odds"] - r["base_log_odds"]) for r in rr])
        out["direction_vs_random"][n] = {
            "abs_effect_minus_random": boot_mean(d, [r["service"] for r in rr]),
            "p_sign_flip": sign_flip_p(d),
            "signed_effect": boot_mean(sd, [r["service"] for r in rr]),
            "random_controls": rk}
    # quote-site: direction erase against the same erase at an unrelated sentence
    rr = [r for r in rows if "quote_erase_L31" in r["edits"]
          and "unrelated_sentence_erase_L31" in r["edits"]]
    if rr:
        d = np.array([abs(r["edits"]["quote_erase_L31"]["log_odds"] - r["base_log_odds"])
                      - abs(r["edits"]["unrelated_sentence_erase_L31"]["log_odds"] - r["base_log_odds"])
                      for r in rr])
        out["quote_erase_minus_unrelated_sentence_erase"] = {
            "abs_effect_difference": boot_mean(d, [r["service"] for r in rr]),
            "p_sign_flip": sign_flip_p(d)}
    C.write_json(res / "supplement_F.json", out)
    return out


def part_g(cfg, acts, res):
    out = {}
    for v in cfg["analyses"]["G"]["variants"]:
        p = acts / f"causal/G-edit_{v}.jsonl"
        if not p.exists():
            out[v] = "not run"
            continue
        rows = C.read_jsonl(p)
        att = C.read_jsonl(acts / f"causal/G-attrib_{v}.jsonl")
        sel = json.loads((res / f"G_selection_{v}.json").read_text())
        vv = {"n_items": len(rows), "n_services": len({r["service"] for r in rows}), "layers": {},
              "error_term_share": sel["error_term_share_of_attribution"]}
        # attribution completeness: features + error against nothing (descriptive)
        for L in sorted({L for r in rows for L in r["layers"]}, key=int):
            lay = {}
            es = [abs(r["layers"][L]["error_attr"]) / (abs(r["layers"][L]["error_attr"])
                                                       + abs(r["layers"][L]["total_attr"]) + 1e-9)
                  for r in att if L in r["layers"]]
            lay["error_term_share"] = boot_mean(es, [r["service"] for r in att if L in r["layers"]])
            lay["n_active_features_mean"] = float(np.mean([r["layers"][L]["n_active"] for r in att
                                                           if L in r["layers"]]))
            folds = sel["selected"][L]
            tops = [set(f[:8]) for f in folds.values()]
            lay["top8_shared_by_all_folds"] = len(set.intersection(*tops)) if tops else None
            lay["top8_union_over_folds"] = len(set.union(*tops)) if tops else None
            for k in cfg["analyses"]["G"]["k"]:
                k = str(k)
                rr = [r for r in rows if k in r["layers"].get(L, {})]
                if not rr:
                    continue
                gg = [r["service"] for r in rr]
                names = sorted({n for r in rr for n in r["layers"][L][k]})
                kk = {}
                for n in [m for m in names if "_top" in m]:
                    rand = ([m for m in names if m.startswith("ablate_random_")] if n == "ablate_top"
                            else [m for m in names if m.startswith("steer_random_")
                                  and m.endswith("_" + n.split("steer_top_")[1])])
                    d = np.array([r["layers"][L][k][n]["log_odds"] - r["base_log_odds"] for r in rr])
                    rd = np.array([[r["layers"][L][k][m]["log_odds"] - r["base_log_odds"]
                                    for m in rand] for r in rr])
                    diff_abs = np.abs(d) - np.abs(rd).mean(1)
                    kk[n] = {"top_delta_log_odds": boot_mean(d, gg),
                             "random_delta_log_odds": boot_mean(rd.mean(1), gg),
                             "top_abs_delta": boot_mean(np.abs(d), gg),
                             "random_abs_delta": boot_mean(np.abs(rd).mean(1), gg),
                             "abs_top_minus_abs_random": boot_mean(diff_abs, gg),
                             "p_sign_flip_abs": sign_flip_p(diff_abs),
                             "signed_top_minus_random": boot_mean(d - rd.mean(1), gg),
                             "p_sign_flip_signed": sign_flip_p(d - rd.mean(1)),
                             "grade_changed_top": float(np.mean(
                                 [r["layers"][L][k][n]["grade"] != r["base_grade"] for r in rr])),
                             "grade_changed_random": float(np.mean(
                                 [r["layers"][L][k][m]["grade"] != r["base_grade"]
                                  for r in rr for m in rand]))}
                lay[f"k{k}"] = kk
            vv["layers"][L] = lay
        out[v] = vv
    # seed check: overlap cannot be measured by index (different dictionaries), so the
    # comparison is the edit effect itself; this block just collects it side by side
    C.write_json(res / "supplement_G.json", out)
    return out


def part_h(cfg, acts, res):
    import rq3_v4_probes as Pr
    rows = C.read_jsonl(acts / "causal/H_trace_items.jsonl")
    items = acts / "zero_shot/items"
    cands = {r["candidate_id"]: r for r in C.read_jsonl(items / "candidates.jsonl")}
    sents = {r["sentence_id"]: r for r in C.read_jsonl(items / "sentences.jsonl")}
    texts = [cands[r["candidate_id"]].get("title") or "" for r in rows]
    stexts = sorted({s for r in rows for s in r["sentence_ids"]})
    E = Pr.embed_texts(texts + [sents[s]["text"] for s in stexts],
                       cfg["baselines"]["embedder"], res / "embedding_cache")
    Et, Es = E[:len(texts)], {s: E[len(texts) + i] for i, s in enumerate(stexts)}
    per = collections.defaultdict(list)
    grp = collections.defaultdict(list)
    n_no_cited = 0
    for r, et in zip(rows, Et):
        sid = r["sentence_ids"]
        sc = np.asarray(r["sentence_scores"])
        cited = {s for s in sid if r["candidate_id"] in sents[s]["candidate_ids"]}
        if not cited or not len(sc):
            n_no_cited += 1
            continue
        n = len(sid)
        order = [sid[i] for i in np.argsort(-np.abs(sc))]
        sim = np.array([Es[s] @ et for s in sid])
        simo = [sid[i] for i in np.argsort(-sim)]
        nw = np.array([max(1, sents[s]["n_words"]) for s in sid])
        order_len = [sid[i] for i in np.argsort(-np.abs(sc) / nw)]
        rank = 1 + min(order.index(s) for s in cited)
        vals = {"attr_top1_is_cited": order[0] in cited,
                "attr_top3_has_cited": bool(set(order[:3]) & cited),
                "attr_per_word_top1_is_cited": order_len[0] in cited,
                "attr_per_word_top3_has_cited": bool(set(order_len[:3]) & cited),
                "similar_top1_is_cited": simo[0] in cited,
                "similar_top3_has_cited": bool(set(simo[:3]) & cited),
                "random_top1_expected": len(cited) / n,
                "random_top3_expected": 1 - np.prod([(n - len(cited) - i) / (n - i)
                                                     for i in range(min(3, n))]),
                "cited_rank_percentile": rank / n,
                "n_sentences": n}
        for k, v in vals.items():
            per[k].append(float(v))
            grp[k].append(r["service"])
        if "occlusion" in r and "top" in r["occlusion"] and \
                "random_similar_length" in r["occlusion"]:
            b = r["occlusion"]["base_log_odds"]
            t = abs(r["occlusion"]["top"]["log_odds"] - b)
            q = abs(r["occlusion"]["random_similar_length"]["log_odds"] - b)
            for k, v in (("occl_top_abs_delta", t), ("occl_random_abs_delta", q),
                         ("occl_top_minus_random", t - q),
                         ("occl_top_is_cited", float(r["occlusion"]["top"]["sentence_id"] in cited))):
                per[k].append(v)
                grp[k].append(r["service"])
    out = {"n_items": len(rows), "n_no_cited_sentence": n_no_cited,
           "n_scored": len(per["attr_top1_is_cited"])}
    for k in per:
        out[k] = boot_mean(per[k], grp[k])
    out["attr_top1_minus_similar_top1"] = boot_mean(
        np.array(per["attr_top1_is_cited"]) - np.array(per["similar_top1_is_cited"]),
        grp["attr_top1_is_cited"])
    out["attr_top1_minus_random"] = boot_mean(
        np.array(per["attr_top1_is_cited"]) - np.array(per["random_top1_expected"]),
        grp["attr_top1_is_cited"])
    if per.get("occl_top_minus_random"):
        out["occlusion_p_sign_flip"] = sign_flip_p(per["occl_top_minus_random"])
        out["occl_top_abs_delta_median"] = float(np.median(per["occl_top_abs_delta"]))
        out["occl_random_abs_delta_median"] = float(np.median(per["occl_random_abs_delta"]))
    C.write_json(res / "supplement_H.json", out)
    return out


def part_j(cfg, acts, res):
    import rq3_v4_probes as Pr
    from rq3_v4_probes import Acts, _dedupe
    base = acts / "zero_shot"
    pts = C.read_jsonl(base / "items/points.jsonl")
    S = Acts(base / "acts", "sent", "sentence_id")
    A = Acts(base / "acts", "cand", "candidate_id")
    sents = [r for r in C.read_jsonl(base / "items/sentences.jsonl") if S.has(r["sentence_id"])]
    L = int(cfg["layers"]["primary"])
    keys = [r["sentence_id"] for r in sents]
    y = np.array([int(r["sel_class"] != "not_quoted") for r in sents])
    g = np.array([r["service"] for r in sents])
    spec = C.ProbeSpec(pca=cfg["probe"]["pca"], C_grid=tuple(cfg["probe"]["C_grid"]),
                       inner_folds=cfg["probe"]["inner_folds"])
    small = C.ProbeSpec(pca=None, C_grid=(1.0,))
    fold = C.grouped_folds(g, cfg["probe"]["n_folds"], cfg["probe"]["seed"])
    texts = [r["text"] for r in sents]
    scores = {}
    scores["hidden_state_L31"] = C.oof_scores_cached(C.FoldCache(S.get(L, keys), fold, spec), y, g, spec)
    scores["bag_of_words"] = C.oof_scores_text(texts, y, g, fold, spec,
                                               ngram=tuple(cfg["baselines"]["bow_ngram"]),
                                               min_df=cfg["baselines"]["bow_min_df"],
                                               seed=cfg["probe"]["seed"])
    E = Pr.embed_texts(texts, cfg["baselines"]["embedder"], res / "embedding_cache")
    scores["sentence_embedding"] = C.oof_scores_cached(C.FoldCache(E, fold, spec), y, g, spec)
    LP = np.array([[r["n_words"], r["rel_position"]] for r in sents], dtype=float)
    scores["length_plus_position"] = C.oof_scores_cached(C.FoldCache(LP, fold, small), y, g, small)

    idx = {k: i for i, k in enumerate(keys)}
    point_sids, grp_of = set(), {}
    groups = collections.defaultdict(list)
    for p in pts:
        if not p.get("located") or not p.get("sentence_ids"):
            continue
        ii = [idx[s] for s in p["sentence_ids"] if s in idx]
        if not ii:
            continue
        point_sids.update(p["sentence_ids"])
        gname = ("point_matched" if p["matched_by_matcher"] else
                 "point_missed_quoted_at_stage_a" if p.get("quoted_stage_a") else
                 "point_missed_not_quoted")
        groups[gname].append((p, ii))
    unrep = [i for i, r in enumerate(sents) if r["sel_class"] == "not_quoted"
             and r["sentence_id"] not in point_sids]
    rep = [i for i, r in enumerate(sents) if r["sel_class"] != "not_quoted"]
    out = {"layer": L, "n_sentences": len(sents),
           "matched_group_definition": {
               "matcher_v2_3": "matcher rule v2.3 matches a finding to the point"}.get(
               (cfg.get("pairing") or {}).get("source"), "the matcher pairs a finding with the point"),
           "counts": {k: len(v) for k, v in groups.items()},
           "n_random_unreported_sentences": len(unrep), "n_reported_sentences": len(rep),
           "selection_auc_quoted_vs_not": {}, "rule": {}, "point_vs_random_unreported_auc": {}}
    pct = cfg["analyses"]["J"]["reported_percentile"]
    for name, sc in scores.items():
        out["selection_auc_quoted_vs_not"][name] = C.fold_mean_auc(y, sc, fold)[0]
        thr = {int(f): (float(np.nanpercentile(sc[(fold == f) & (y == 1)], pct))
                        if ((fold == f) & (y == 1)).any() else np.inf) for f in np.unique(fold)}
        noticed = np.array([sc[i] >= thr[int(fold[i])] for i in range(len(keys))])
        blk = {"noticed_rate_reported": float(noticed[rep].mean()),
               "noticed_rate_random_unreported": boot_mean(noticed[unrep], g[unrep])}
        for gname, lst in groups.items():
            v = [bool(any(noticed[i] for i in ii)) for _, ii in lst]
            sv = [p["service"] for p, _ in lst]
            blk[gname] = boot_mean(v, sv)
            blk[gname + "_minus_random_unreported"] = boot_diff_rates(v, sv, noticed[unrep], g[unrep])
        out["rule"][name] = blk
        miss = groups.get("point_missed_not_quoted", [])
        if miss:
            ms = [float(np.nanmax(sc[ii])) for _, ii in miss]
            yy = np.r_[np.ones(len(ms)), np.zeros(len(unrep))].astype(int)
            ss = np.r_[ms, sc[unrep]]
            gg = np.r_[[p["service"] for p, _ in miss], g[unrep]]
            out["point_vs_random_unreported_auc"][name] = boot_auc(yy, ss, gg)
    miss = groups.get("point_missed_not_quoted", [])
    if miss:
        # paired AUC differences (missed, not quoted points against random unreported sentences)
        gm = np.array([p["service"] for p, _ in miss])
        yy = np.r_[np.ones(len(miss)), np.zeros(len(unrep))].astype(int)
        gg = np.r_[gm, g[unrep]]
        sc_of = {n: np.r_[[float(np.nanmax(sc[ii])) for _, ii in miss], sc[unrep]]
                 for n, sc in scores.items()}
        svc = sorted(set(gg))
        ixs = {s: np.where(gg == s)[0] for s in svc}
        rng = np.random.default_rng(3)
        dd = collections.defaultdict(list)
        for _ in range(500):
            pick = rng.choice(svc, size=len(svc), replace=True)
            ii = np.concatenate([ixs[s] for s in pick])
            if len(np.unique(yy[ii])) < 2:
                continue
            ah = C.auc(yy[ii], sc_of["hidden_state_L31"][ii])
            for n in sc_of:
                if n != "hidden_state_L31":
                    dd[n].append(ah - C.auc(yy[ii], sc_of[n][ii]))
        out["point_vs_random_unreported_auc_hidden_minus"] = {
            n: {"diff": float(C.auc(yy, sc_of["hidden_state_L31"]) - C.auc(yy, sc_of[n])),
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "n_bootstrap": len(v)} for n, v in dd.items()}
        # sensitivity: points located on exactly one sentence (no maximum over sentences)
        one = [(p, ii) for p, ii in miss if len(ii) == 1]
        out["n_missed_points_on_one_sentence"] = len(one)
        if one:
            y1 = np.r_[np.ones(len(one)), np.zeros(len(unrep))].astype(int)
            g1 = np.r_[[p["service"] for p, _ in one], g[unrep]]
            out["point_vs_random_unreported_auc_one_sentence_points"] = {
                n: boot_auc(y1, np.r_[[float(sc[ii[0]]) for _, ii in one], sc[unrep]], g1, n=500)
                for n, sc in scores.items()}
    # paired: hidden-state noticed minus bag-of-words noticed on the missed points

    def noticed_of(name):
        sc = scores[name]
        thr = {int(f): float(np.nanpercentile(sc[(fold == f) & (y == 1)], pct)) for f in np.unique(fold)}
        return np.array([sc[i] >= thr[int(fold[i])] for i in range(len(keys))])
    nh, nb = noticed_of("hidden_state_L31"), noticed_of("bag_of_words")
    if miss:
        d = [float(any(nh[i] for i in ii)) - float(any(nb[i] for i in ii)) for _, ii in miss]
        out["missed_noticed_hidden_minus_bag_of_words"] = boot_mean(d, [p["service"] for p, _ in miss])
        # excess over random unreported: hidden minus bag-of-words (difference of differences)
        rng = np.random.default_rng(0)
        svc = sorted(set(g))
        mi = collections.defaultdict(list)
        for p, ii in miss:
            mi[p["service"]].append(ii)
        ui = collections.defaultdict(list)
        for i in unrep:
            ui[g[i]].append(i)
        dd = []
        for _ in range(NB):
            pick = rng.choice(svc, size=len(svc), replace=True)
            mm = [ii for s in pick for ii in mi.get(s, [])]
            uu = [i for s in pick for i in ui.get(s, [])]
            if not mm or not uu:
                continue
            eh = np.mean([any(nh[i] for i in ii) for ii in mm]) - nh[uu].mean()
            eb = np.mean([any(nb[i] for i in ii) for ii in mm]) - nb[uu].mean()
            dd.append(eh - eb)
        out["excess_over_random_hidden_minus_bag_of_words_ci95"] = [
            float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]

    # grade probe at point sentences: trained on quote-anchored candidates of other folds
    cands = _dedupe([r for r in C.read_jsonl(base / "items/candidates.jsonl")
                     if r.get("quote_anchored") and A.has(r["candidate_id"])])
    Xc = A.get(L, [r["candidate_id"] for r in cands])
    yc = np.array([C.is_adverse(r["quote_anchored"]["polarity"]) for r in cands])
    gc = np.array([r["service"] for r in cands])
    sfold = {s: f for s, f in zip(g, fold)}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = S.get(L, keys)
    adv_h, adv_b = np.full(len(sents), np.nan), np.full(len(sents), np.nan)
    for f in np.unique(fold):
        tr = np.array([sfold.get(s, -1) != f for s in gc])
        te = fold == f
        if len(np.unique(yc[tr])) < 2 or not te.any():
            continue
        sc_ = StandardScaler().fit(Xc[tr])
        m = LogisticRegression(C=0.01, max_iter=2000).fit(sc_.transform(Xc[tr]), yc[tr])
        adv_h[te] = m.decision_function(sc_.transform(X[te]))
        tv = TfidfVectorizer(ngram_range=tuple(cfg["baselines"]["bow_ngram"]),
                             min_df=cfg["baselines"]["bow_min_df"], sublinear_tf=True)
        Tt = tv.fit_transform([cands[i]["quote"] for i in np.where(tr)[0]])
        mb = LogisticRegression(C=1.0, max_iter=2000).fit(Tt, yc[tr])
        adv_b[te] = mb.decision_function(tv.transform([texts[i] for i in np.where(te)[0]]))
    out["grade_probe_at_point_sentences"] = {
        "note": "AUC of the adverse score at the point's sentence against the point's "
                "ToS;DR grade (bad or blocker against good or neutral); the probe and the "
                "bag-of-words control are trained on quote-anchored candidate quotes of the "
                "other folds' services", "n_training_candidates": len(cands)}
    for gname, lst in groups.items():
        yy = np.array([C.is_adverse(p["polarity"]) for p, _ in lst])
        sv = np.array([p["service"] for p, _ in lst])
        hs = np.array([np.nanmax(adv_h[ii]) if np.isfinite(adv_h[ii]).any() else np.nan for _, ii in lst])
        bs = np.array([np.nanmax(adv_b[ii]) if np.isfinite(adv_b[ii]).any() else np.nan for _, ii in lst])
        blk = {"hidden_state_L31": boot_auc(yy, hs, sv), "bag_of_words": boot_auc(yy, bs, sv)}
        ok = np.isfinite(hs) & np.isfinite(bs)
        if ok.sum() and len(np.unique(yy[ok])) == 2:
            rng = np.random.default_rng(1)
            svc = sorted(set(sv[ok]))
            ixs = {s: np.where(ok & (sv == s))[0] for s in svc}
            dd = []
            for _ in range(NB):
                pick = rng.choice(svc, size=len(svc), replace=True)
                ii = np.concatenate([ixs[s] for s in pick])
                if len(np.unique(yy[ii])) == 2:
                    dd.append(C.auc(yy[ii], hs[ii]) - C.auc(yy[ii], bs[ii]))
            blk["hidden_minus_bag_of_words_ci95"] = [float(np.percentile(dd, 2.5)),
                                                     float(np.percentile(dd, 97.5))]
        out["grade_probe_at_point_sentences"][gname] = blk

    # G features at the sentences (main 65k SAE, max-pooled codes)
    selp = res / "G_selection_main.json"
    codes = acts / "sae/zero_shot"
    if selp.exists() and (codes / "codes_meta.jsonl").exists():
        import scipy.sparse as sp
        sel = json.loads(selp.read_text())
        meta = C.read_jsonl(codes / "codes_meta.jsonl")
        row_of = {m["id"]: i for i, m in enumerate(meta) if m["unit"] == "sent"}
        gfeat = {}
        for Ls, folds in sel["selected"].items():
            M = sp.load_npz(codes / f"codes_max_layer{Ls}.npz").tocsr()
            blk = {}
            for k in (8, 32):
                def n_active(i_sent):
                    svc_ = g[i_sent]
                    f = sel["service_fold"].get(svc_)
                    if f is None or keys[i_sent] not in row_of:
                        return np.nan
                    feats = folds[str(f)][:k]
                    return float((M[row_of[keys[i_sent]], feats].toarray() > 0).sum())
                rng = np.random.default_rng(0)
                un_s = rng.choice(unrep, size=min(3000, len(unrep)), replace=False)
                vu = np.array([n_active(i) for i in un_s])
                rp_s = rng.choice(rep, size=min(3000, len(rep)), replace=False)
                vr = np.array([n_active(i) for i in rp_s])
                b2 = {"random_unreported": boot_mean(vu, g[un_s]), "reported": boot_mean(vr, g[rp_s])}
                for gname, lst in groups.items():
                    v = np.array([np.nanmax([n_active(i) for i in ii]) for _, ii in lst])
                    sv = np.array([p["service"] for p, _ in lst])
                    ok = np.isfinite(v)
                    b2[gname] = boot_mean(v[ok], sv[ok])
                    oku = np.isfinite(vu)
                    b2[gname + "_minus_random_unreported"] = boot_diff_rates(
                        v[ok], sv[ok], vu[oku], g[un_s][oku])
                blk[f"k{k}_mean_number_of_selected_features_active"] = b2
            gfeat[Ls] = blk
        out["g_features_at_sentences"] = {
            "note": "features selected by grade-slot attribution on training services "
                    "(G_selection_main.json); each sentence uses the list of the fold that "
                    "holds its service out; a point with several sentences takes the maximum",
            "layers": gfeat}
    C.write_json(res / "supplement_J.json", out)
    return out


def part_i(cfg, acts, res):
    import rq3_v4_patch as Pm
    out = {}
    layers = Pm.patch_layers(cfg)
    for tag in ("patch_ft_tosdr", "patch_ft_aug", "patch_ft_tosdr_bare", "patch_ft_aug_bare"):
        p = acts / tag / "patch_items.jsonl"
        if not p.exists():
            out[tag] = "not run"
            continue
        rows = C.read_jsonl(p)
        rep = json.loads((acts / tag / "patch_report.json").read_text())
        blk = {"format": rep["format"], "gates": rep["gates"], "n_items": len(rows),
               "identity_exact": rep["summary"]["identity_exact"],
               "base_grade_counts": C.class_counts(r["base"] for r in rows),
               "unpatched_grade_counts": C.class_counts(r["unpatched"] for r in rows),
               "n_without_discordant_donor": sum(1 for r in rows if not r["donors"]["discordant"]),
               "n_without_concordant_donor": sum(1 for r in rows if not r["donors"]["concordant"]),
               "slices": {}}
        for sl, keep in (("base_bad", lambda r: r["base"] == "bad"),
                         ("base_not_bad", lambda r: r["base"] != "bad")):
            rs = [r for r in rows if keep(r)]
            gg = [r["service"] for r in rs]
            s = {"n": len(rs), "n_services": len(set(gg)),
                 "unpatched_returns_base": boot_mean([r["unpatched"] == r["base"] for r in rs], gg),
                 "base_log_odds": boot_mean([r["base_log_odds"] for r in rs], gg),
                 "unpatched_log_odds": boot_mean([r["unpatched_log_odds"] for r in rs], gg),
                 "layers": {}}
            for L in layers:
                Ls = str(L)
                d = {}
                for cond in ("own", "discordant", "concordant"):
                    ok = [r for r in rs if r["cond"][Ls].get(cond) is not None]
                    if not ok:
                        continue
                    k = sum(r["cond"][Ls][cond] == r["base"] for r in ok)
                    d[cond] = {"n": len(ok), "returns_base": k / len(ok),
                               "wilson95": list(Pm.wilson(k, len(ok))),
                               "log_odds": boot_mean([r["log_odds"][Ls][cond] for r in ok],
                                                     [r["service"] for r in ok])}
                    if cond != "own":
                        d[cond]["adopts_donor_grade"] = float(np.mean(
                            [r["cond"][Ls][cond] == r["donor_base"][cond] for r in ok]))
                for other in ("discordant", "concordant"):
                    ok = [r for r in rs if r["cond"][Ls].get(other) is not None]
                    if not ok:
                        continue
                    b = sum((r["cond"][Ls]["own"] == r["base"]) and (r["cond"][Ls][other] != r["base"]) for r in ok)
                    c = sum((r["cond"][Ls]["own"] != r["base"]) and (r["cond"][Ls][other] == r["base"]) for r in ok)
                    # distance of the patched log-odds from the base model's own log-odds
                    dist = [abs(r["log_odds"][Ls][other] - r["base_log_odds"])
                            - abs(r["log_odds"][Ls]["own"] - r["base_log_odds"]) for r in ok]
                    d[f"own_vs_{other}"] = {
                        "own_only": b, f"{other}_only": c, "mcnemar_p": Pm.mcnemar_exact(b, c),
                        "returns_base_difference": boot_mean(
                            [float(r["cond"][Ls]["own"] == r["base"]) - float(r["cond"][Ls][other] == r["base"])
                             for r in ok], [r["service"] for r in ok]),
                        "extra_distance_from_base_log_odds": boot_mean(dist, [r["service"] for r in ok])}
                # concordant donors whose exact base grade equals the item's (good with
                # good, neutral with neutral): removes the good/neutral mix inside "not bad"
                ok = [r for r in rs if r["cond"][Ls].get("concordant") is not None
                      and r["donor_base"]["concordant"] == r["base"]]
                if ok:
                    b = sum((r["cond"][Ls]["own"] == r["base"]) and (r["cond"][Ls]["concordant"] != r["base"]) for r in ok)
                    c = sum((r["cond"][Ls]["own"] != r["base"]) and (r["cond"][Ls]["concordant"] == r["base"]) for r in ok)
                    d["own_vs_concordant_same_exact_grade"] = {
                        "n": len(ok),
                        "own_returns_base": float(np.mean([r["cond"][Ls]["own"] == r["base"] for r in ok])),
                        "concordant_returns_base": float(np.mean([r["cond"][Ls]["concordant"] == r["base"] for r in ok])),
                        "own_only": b, "concordant_only": c, "mcnemar_p": Pm.mcnemar_exact(b, c),
                        "returns_base_difference": boot_mean(
                            [float(r["cond"][Ls]["own"] == r["base"]) - float(r["cond"][Ls]["concordant"] == r["base"])
                             for r in ok], [r["service"] for r in ok])}
                s["layers"][Ls] = d
            blk["slices"][sl] = s
        out[tag] = blk
    # difference of means on the same candidate spans: adapter effect apart from format
    from rq3_v4_probes import Acts
    D = np.load(acts / "F_directions.npz") if (acts / "F_directions.npz").exists() else None
    cands = {r["candidate_id"]: r for r in C.read_jsonl(acts / "zero_shot/items/candidates.jsonl")}
    pairs = {"ft_tosdr_bare_vs_base_bare (adapter effect, same tokens)": ("zero_shot__base_bare", "zero_shot__ft_tosdr"),
             "ft_aug_bare_vs_base_bare (adapter effect, same tokens)": ("zero_shot__base_bare", "zero_shot__ft_aug"),
             "base_bare_vs_base_chat (format effect, same weights)": ("zero_shot", "zero_shot__base_bare"),
             "ft_tosdr_bare_vs_base_chat (as designed, both differ)": ("zero_shot", "zero_shot__ft_tosdr"),
             "ft_aug_bare_vs_base_chat (as designed, both differ)": ("zero_shot", "zero_shot__ft_aug")}
    dm = {}
    for name, (b, f) in pairs.items():
        pb, pf = acts / b / "acts", acts / f / "acts"
        if not ((pb / "cand_meta.jsonl").exists() and (pf / "cand_meta.jsonl").exists()):
            dm[name] = "not run"
            continue
        Ab, Af = Acts(pb, "cand", "candidate_id"), Acts(pf, "cand", "candidate_id")
        keys = [k for k in Ab.index if k in Af.index]
        g = np.array([cands[k]["service"] for k in keys])
        blk = {"n_spans": len(keys)}
        for L in cfg["layers"]["reported"]:
            Xb, Xf = Ab.get(L, keys), Af.get(L, keys)
            d = Xf.mean(0) - Xb.mean(0)
            cos = (Xb * Xf).sum(1) / (np.linalg.norm(Xb, axis=1) * np.linalg.norm(Xf, axis=1) + 1e-9)
            rel = np.linalg.norm(Xf - Xb, axis=1) / (np.linalg.norm(Xb, axis=1) + 1e-9)
            row = {"per_item_cosine": boot_mean(cos, g),
                   "per_item_relative_change_norm": boot_mean(rel, g),
                   "norm_mean_difference_over_mean_norm": float(
                       np.linalg.norm(d) / np.linalg.norm(Xb, axis=1).mean())}
            if D is not None and f"u_L{L}_f0" in D.files:
                u, sd = D[f"u_L{L}_f0"], float(D[f"sd_L{L}_f0"])
                row["cosine_of_mean_difference_with_F_direction"] = float(d @ u / (np.linalg.norm(d) + 1e-9))
                row["projection_shift_on_F_direction_in_sd"] = boot_mean(((Xf - Xb) @ u) / sd, g)
                rng = np.random.default_rng(0)
                rc = []
                for _ in range(200):
                    v = rng.normal(size=len(u))
                    rc.append(abs(d @ (v / np.linalg.norm(v))) / (np.linalg.norm(d) + 1e-9))
                row["abs_cosine_with_random_direction_p95"] = float(np.percentile(rc, 95))
            blk[str(L)] = row
        dm[name] = blk
    out["difference_of_means"] = dm
    C.write_json(res / "supplement_I.json", out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--only", default="check,F,G,H,J,I")
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    acts = Path(cfg["outputs"]["acts_dir"])
    res = C.REPO / cfg["outputs"]["results_dir"]
    fns = {"check": part_check, "F": part_f, "G": part_g, "H": part_h, "J": part_j, "I": part_i}
    for k in args.only.split(","):
        fns[k](cfg, acts, res)
        print(f"wrote {res / f'supplement_{k}.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
