#!/usr/bin/env python3
"""RQ3 v4 S1, S2, S3: probes on stored activations, with baselines and controls (CPU).

    python scripts/rq3_v4_probes.py --arm zero_shot [--only s1,s2,s3] [--quick]

Reads `<acts_dir>/<arm>/items/` (rq3_v4_items.py) and `<acts_dir>/<arm>/acts/`
(rq3_v4_capture.py). Writes `results/v4/rq3_v4/{s1,s2,s3}_<arm>.json`.

Every contrast is evaluated the same way.

* Folds. Five-fold CV with whole services in a fold, repeated with five random group
  orders; the AUC is the mean over folds holding both classes, and the smallest number of
  such folds is reported.
* Classifier. Inside each training fold, standardise, PCA to 64 components, standardise
  again, and an L2 logistic regression whose C is chosen by an inner service-grouped CV.
  The text baselines use the same logistic regression and the same folds.
* Controls. A within-service label permutation (each service keeps its label rate) with
  200 draws, the same draws at every layer, so each layer gets a permutation p-value and
  the sweep gets a max-over-layers p-value. A global permutation is kept for comparison
  with v3's single shuffled draw.
* Uncertainty. A service-cluster bootstrap of every AUC and of every probe-minus-baseline
  difference, on the first repeat's out-of-fold scores.
* Decision rule, fixed before v4 data. The hidden-state probe "beats" a baseline only if
  the 95% bootstrap interval of the difference at the primary layer (31) lies above zero.
  Other layers are descriptive and carry the max-over-layers correction.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------

class Acts:
    """Lazy per-layer arrays for one unit ('cand', 'sent', 'candj'), indexed by item id."""

    def __init__(self, d: Path, unit: str, key: str):
        self.d, self.unit = d, unit
        meta = C.read_jsonl(d / f"{unit}_meta.jsonl")
        self.meta = meta
        self.index = {m[key]: i for i, m in enumerate(meta)}
        self.layers = sorted(int(p.stem.split("layer")[1]) for p in d.glob(f"{unit}_layer*.npy"))
        self._cache: dict[int, np.ndarray] = {}

    def has(self, k) -> bool:
        return k in self.index

    def get(self, L: int, keys: list) -> np.ndarray:
        if L not in self._cache:
            self._cache[L] = np.load(self.d / f"{self.unit}_layer{L}.npy", mmap_mode="r")
        idx = [self.index[k] for k in keys]
        return np.asarray(self._cache[L][idx], dtype=np.float32)


def embed_texts(texts: list[str], model_path: str, cache_dir: Path) -> np.ndarray:
    """MiniLM sentence embeddings, cached on disk by the hash of the text list."""
    h = C.sha256("\x1e".join(texts) + model_path)[:16]
    p = cache_dir / f"emb_{h}.npy"
    if p.exists():
        return np.load(p)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_path, device="cpu")
    E = np.asarray(m.encode(texts, batch_size=64, normalize_embeddings=True,
                            show_progress_bar=False), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(p, E)
    return E


# ---------------------------------------------------------------------------------------
# One contrast
# ---------------------------------------------------------------------------------------

def contrast(name: str, y: np.ndarray, groups: np.ndarray, layer_X: dict[int, callable],
             baselines: dict[str, tuple[str, object]], P: dict, primary: int,
             perm_layers: list[int] | None = None, log=print) -> dict:
    """Probe every layer and every baseline on one labelled population.

    `layer_X[L]()` returns the (n, d) matrix for layer L. `baselines` maps a name to
    (kind, data) with kind 'dense' (matrix, same probe pipeline), 'small' (low-dimensional
    matrix, no PCA, fixed C=1), 'text' (bag of words) or 'score' (a score used as is).
    """
    t0 = time.time()
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    res = {"name": name, "n": int(len(y)), "n_services": int(len(np.unique(groups))),
           "class_counts": {"1": int(y.sum()), "0": int((1 - y).sum())},
           "layers": {}, "baselines": {}, "fitted": False}
    if min(y.sum(), (1 - y).sum()) < P["min_per_class"]:
        res["skipped"] = f"fewer than {P['min_per_class']} rows in a class"
        log(f"[{name}] skipped: {res['class_counts']}")
        return res
    spec = C.ProbeSpec(pca=P["pca"], C_grid=tuple(P["C_grid"]), inner_folds=P["inner_folds"])
    small = C.ProbeSpec(pca=None, C_grid=(1.0,))
    seeds = [P["seed"] + r for r in range(P["n_repeats"])]
    fold0 = C.grouped_folds(groups, P["n_folds"], seeds[0])
    scores: dict[str, np.ndarray] = {}

    for b, (kind, data) in baselines.items():
        if kind == "score":
            s = np.asarray(data, dtype=float)
            vals = [C.fold_mean_auc(y, s, C.grouped_folds(groups, P["n_folds"], sd))[0]
                    for sd in seeds]
            res["baselines"][b] = {"auc": float(np.nanmean(vals)), "kind": kind}
            scores[b] = s
        elif kind == "text":
            vals, first = [], None
            for i, sd in enumerate(seeds):
                f = C.grouped_folds(groups, P["n_folds"], sd)
                s = C.oof_scores_text(list(data), y, groups, f, spec, ngram=P["bow_ngram"],
                                      min_df=P["bow_min_df"], seed=sd)
                vals.append(C.fold_mean_auc(y, s, f)[0])
                first = s if i == 0 else first
            res["baselines"][b] = {"auc": float(np.nanmean(vals)), "kind": kind}
            scores[b] = first
        else:
            r, _ = C.evaluate_matrix(np.asarray(data, dtype=np.float32), y, groups,
                                     spec if kind == "dense" else small, P["n_folds"], seeds)
            res["baselines"][b] = {"auc": r.auc, "kind": kind,
                                   "folds_used_min": r.n_folds_used}
            scores[b] = r.scores

    perm_layers = list(layer_X) if perm_layers is None else perm_layers
    rng = np.random.default_rng(P["seed"] + 991)
    perms_w = [C.permute_within(y, groups, rng) for _ in range(P["n_permutations"])]
    perms_g = [rng.permutation(y) for _ in range(max(20, P["n_permutations"] // 4))]
    null_w = {}
    for L, getX in layer_X.items():
        X = getX()
        r, caches = C.evaluate_matrix(X, y, groups, spec, P["n_folds"], seeds)
        d = {"auc": r.auc, "folds_used_min": r.n_folds_used}
        if L in perm_layers:
            c = caches[0]
            fx = getattr(c, "chosen_C", None)
            nw = np.array([C.fold_mean_auc(yp, C.oof_scores_cached(c, yp, groups, spec,
                                                                   fixed_C=fx), c.fold)[0]
                           for yp in perms_w])
            ng = np.array([C.fold_mean_auc(yp, C.oof_scores_cached(c, yp, groups, spec,
                                                                   fixed_C=fx), c.fold)[0]
                           for yp in perms_g])
            null_w[L] = nw
            d["perm_within_service"] = {"mean": float(np.nanmean(nw)),
                                        "p95": float(np.nanpercentile(nw, 95)),
                                        "p": C.perm_p(r.auc, nw), "n": len(nw)}
            d["perm_global"] = {"mean": float(np.nanmean(ng)),
                                "min": float(np.nanmin(ng)), "max": float(np.nanmax(ng)),
                                "n": len(ng)}
        if L == primary and P.get("pca_sensitivity"):
            d["pca_sensitivity"] = {}
            for w in P["pca_sensitivity"]:
                sp = C.ProbeSpec(pca=(int(w) or None), C_grid=spec.C_grid,
                                 inner_folds=spec.inner_folds)
                d["pca_sensitivity"][str(w)] = C.evaluate_matrix(
                    X, y, groups, sp, P["n_folds"], seeds[:1])[0].auc
        res["layers"][str(L)] = d
        scores[f"L{L}"] = r.scores
    if null_w:
        M = np.vstack([null_w[L] for L in null_w]).T          # (n_perm, n_layers)
        mx = np.nanmax(M, axis=1)
        for L in null_w:
            res["layers"][str(L)]["p_max_over_layers"] = C.perm_p(
                res["layers"][str(L)]["auc"], mx)
    best = max(res["layers"], key=lambda k: res["layers"][k]["auc"])
    res["best_layer"] = {"layer": int(best), "auc": res["layers"][best]["auc"],
                         "note": "descriptive; the confirmatory layer is the primary"}
    res["primary_layer"] = primary
    pairs = [(f"L{primary}", b) for b in res["baselines"]] if f"L{primary}" in scores else []
    pairs += [(f"L{best}", b) for b in res["baselines"] if int(best) != primary]
    boot = C.bootstrap_services(y, groups, fold0, scores, P["n_bootstrap"], P["seed"] + 5,
                                pairs=pairs)
    res["bootstrap"] = boot
    verdict = {}
    for b in res["baselines"]:
        k = f"L{primary}-{b}"
        if k in boot["diff_ci"] and boot["diff_ci"][k]["lo"] is not None:
            lo, hi = boot["diff_ci"][k]["lo"], boot["diff_ci"][k]["hi"]
            verdict[b] = ("probe beats baseline" if lo > 0 else
                          "baseline beats probe" if hi < 0 else
                          "not distinguishable")
    res["verdict_primary_layer"] = verdict
    res["fitted"] = True
    res["seconds"] = round(time.time() - t0, 1)
    log(f"[{name}] n={res['n']} pos={int(y.sum())} "
        f"L{primary}={res['layers'].get(str(primary), {}).get('auc', float('nan')):.3f} "
        f"best=L{best}:{res['best_layer']['auc']:.3f} "
        + " ".join(f"{b}={v['auc']:.3f}" for b, v in res["baselines"].items())
        + f" ({res['seconds']}s)")
    return res


# ---------------------------------------------------------------------------------------
# S1, S2, S3
# ---------------------------------------------------------------------------------------

def _dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if r["dedupe_key"] in seen:
            continue
        seen.add(r["dedupe_key"])
        out.append(r)
    return out


def run_all(items_dir: Path, acts_dir: Path, cfg: dict, only: set[str], quick: bool,
            emb_dir: Path, log=print) -> dict:
    P = {**cfg["probe"], "bow_ngram": tuple(cfg["baselines"]["bow_ngram"]),
         "bow_min_df": cfg["baselines"]["bow_min_df"]}
    if quick:
        P.update(n_repeats=2, n_permutations=20, n_bootstrap=200)
    primary = int(cfg["layers"]["primary"])
    reported = [int(x) for x in cfg["layers"]["reported"]]
    emb = cfg["baselines"]["embedder"]
    cand_rows = C.read_jsonl(items_dir / "candidates.jsonl")
    cmap = {r["candidate_id"]: r for r in cand_rows}
    A = Acts(acts_dir, "cand", "candidate_id")
    J = Acts(acts_dir, "candj", "candidate_id") if (acts_dir / "candj_meta.jsonl").exists() \
        else None
    jmeta = {m["candidate_id"]: m for m in (J.meta if J else [])}
    out: dict = {"items_dir": str(items_dir), "acts_dir": str(acts_dir),
                 "layers_available": A.layers, "primary_layer": primary,
                 "protocol": {k: P[k] for k in ("n_folds", "n_repeats", "pca", "C_grid",
                                                "inner_folds", "n_permutations",
                                                "n_bootstrap", "min_per_class")}}

    def layer_getters(unit: Acts, keys):
        return {L: (lambda L=L: unit.get(L, keys)) for L in unit.layers}

    def text_baselines(texts):
        E = embed_texts(list(texts), emb, emb_dir)
        nw = np.array([len(t.split()) for t in texts], dtype=float)[:, None]
        return {"bag_of_words": ("text", list(texts)),
                "sentence_embedding": ("dense", E),
                "length": ("small", nw)}

    def p_adverse(keys):
        return np.array([(jmeta[k]["probs"]["bad"] + jmeta[k]["probs"]["blocker"])
                         if k in jmeta else np.nan for k in keys])

    # ---- S1 ---------------------------------------------------------------------------
    if "s1" in only:
        rows = [r for r in C.read_jsonl(items_dir / "s1_pairs.jsonl")
                if A.has(r["candidate_id"]) and r["polarity"]]
        keys = [r["candidate_id"] for r in rows]
        y = np.array([C.is_adverse(r["polarity"]) for r in rows])
        g = np.array([r["service"] for r in rows])
        bl = text_baselines([r["quote"] for r in rows])
        bl["emitted_finding_grade"] = ("small", C.onehot([r["finding_judgment"] or "none"
                                                          for r in rows]))
        bl["emitted_candidate_grade"] = ("small", C.onehot([r["candidate_judgment"] or "none"
                                                            for r in rows]))
        if J is not None and all(k in jmeta for k in keys):
            bl["emitted_p_adverse"] = ("score", p_adverse(keys))
        src = (cfg.get("pairing") or {}).get("source", "matcher")
        s1 = {"population": ("matched pairs of matcher rule v2.3 (many-to-one view), live "
                             "points, shown quote located" if src == "matcher_v2_3" else
                             "same-clause matched pairs of the current matcher, live points"),
              "n_pairs_in_items": len(C.read_jsonl(items_dir / "s1_pairs.jsonl")),
              "n_distinct_candidates": len(set(keys)),
              "polarity_counts": C.class_counts(r["polarity"] for r in rows),
              "adverse_vs_not": contrast("S1 judgment", y, g, layer_getters(A, keys), bl,
                                         P, primary, log=log)}
        if src == "matcher_v2_3":
            # Sensitivity 1: the design's same-clause rule (overlap >= 0.5) inside the
            # matched pairs. Sensitivity 2: one row per distinct quote, kept
            # only when every point paired with that quote has the same adverse label.
            sub = [i for i, r in enumerate(rows) if r.get("same_clause")]
            ks = [keys[i] for i in sub]
            bls = text_baselines([rows[i]["quote"] for i in sub])
            if J is not None and all(k in jmeta for k in ks):
                bls["emitted_p_adverse"] = ("score", p_adverse(ks))
            s1["same_clause_subset"] = contrast(
                "S1 judgment, same-clause subset", y[sub], g[sub], layer_getters(A, ks),
                bls, P, primary, perm_layers=reported, log=log)
            lab = collections.defaultdict(set)
            for i, k in enumerate(keys):
                lab[k].add(int(y[i]))
            first = {}
            for i, k in enumerate(keys):
                if len(lab[k]) == 1 and k not in first:
                    first[k] = i
            sub = sorted(first.values())
            ks = [keys[i] for i in sub]
            bls = text_baselines([rows[i]["quote"] for i in sub])
            if J is not None and all(k in jmeta for k in ks):
                bls["emitted_p_adverse"] = ("score", p_adverse(ks))
            s1["distinct_quote_subset"] = contrast(
                "S1 judgment, one row per distinct quote", y[sub], g[sub],
                layer_getters(A, ks), bls, P, primary, perm_layers=reported, log=log)
            s1["distinct_quote_subset"]["n_quotes_with_conflicting_labels_dropped"] = int(
                sum(1 for v in lab.values() if len(v) > 1))
        if J is not None and all(k in jmeta for k in keys):
            s1["judgment_position_readout"] = contrast(
                "S1 judgment, pre-grade position", y, g, layer_getters(J, keys),
                {}, P, primary, perm_layers=reported, log=log)
        out["s1"] = s1

    # ---- S2 ---------------------------------------------------------------------------
    if "s2" in only:
        s2 = {}
        for variant in ("quote_anchored", "inherited"):
            rows = _dedupe([r for r in cand_rows if r.get(variant) and A.has(r["candidate_id"])
                            and r[variant]["polarity"]])
            keys = [r["candidate_id"] for r in rows]
            pol = [r[variant]["polarity"] for r in rows]
            y = np.array([C.is_adverse(p) for p in pol])
            g = np.array([r["service"] for r in rows])
            bl = text_baselines([r["quote"] for r in rows])
            bl["emitted_candidate_grade"] = ("small", C.onehot([r["judgment"] or "none"
                                                                for r in rows]))
            if J is not None and all(k in jmeta for k in keys):
                bl["emitted_p_adverse"] = ("score", p_adverse(keys))
            block = {"polarity_counts": C.class_counts(pol),
                     "adverse_vs_not": contrast(f"S2 {variant}", y, g,
                                                layer_getters(A, keys), bl, P, primary,
                                                perm_layers=reported, log=log),
                     "four_way_one_vs_rest": {}}
            for cls in C.GRADES:
                yc = np.array([int(p == cls) for p in pol])
                block["four_way_one_vs_rest"][cls] = contrast(
                    f"S2 {variant} {cls}-vs-rest", yc, g,
                    {primary: (lambda keys=keys: A.get(primary, keys))},
                    {"bag_of_words": bl["bag_of_words"]}, P, primary, perm_layers=[],
                    log=log)
            s2[variant] = block
        out["s2"] = s2

    # ---- S3 ---------------------------------------------------------------------------
    if only & {"s3", "s3cand", "s3sent"}:
        do_c = bool(only & {"s3", "s3cand"})
        do_s = bool(only & {"s3", "s3sent"})
        s3 = {}
        rows = _dedupe([r for r in cand_rows if A.has(r["candidate_id"])])
        keys = [r["candidate_id"] for r in rows]
        g = np.array([r["service"] for r in rows])
        bl = text_baselines([r["quote"] for r in rows])
        bl["category"] = ("small", C.onehot([str(r.get("category")) for r in rows]))
        if do_c:
          s3["stage_a_candidates_anchored"] = contrast(
            "S3 Stage A candidate matched (quote-anchored)",
            np.array([int(bool(r["quote_anchored"])) for r in rows]), g,
            layer_getters(A, keys), bl, P, primary, perm_layers=reported, log=log)
        rows_f = [r for r in rows if r["in_findings"]]
        keys_f = [r["candidate_id"] for r in rows_f]
        bl_f = text_baselines([r["quote"] for r in rows_f])
        bl_f["category"] = ("small", C.onehot([str(r.get("category")) for r in rows_f]))
        if do_c:
          s3["post_consolidation_v3_replica"] = contrast(
            "S3 post-consolidation finding matched (v3 replica)",
            np.array([int(r["finding_matched"]) for r in rows_f]),
            np.array([r["service"] for r in rows_f]), layer_getters(A, keys_f), bl_f, P,
            primary, perm_layers=reported, log=log)
        if do_s and (acts_dir / "sent_meta.jsonl").exists():
            S = Acts(acts_dir, "sent", "sentence_id")
            # Sentence contrasts (about 12,000 rows) are fitted at the reported layers
            # only and with `s3.sentence_repeats` fold repeats: the full sweep with five
            # repeats did not finish in 12 hours (job 3728892).
            S.layers = [L for L in S.layers if L in reported]
            P = {**P, "n_repeats": int(cfg["s3"].get("sentence_repeats", P["n_repeats"]))}
            sents = [r for r in C.read_jsonl(items_dir / "sentences.jsonl")
                     if S.has(r["sentence_id"])]
            for label, pos, neg in (("quoted_vs_not", {"matched", "quoted_unmatched"},
                                     {"not_quoted"}),
                                    ("matched_vs_not_quoted", {"matched"}, {"not_quoted"}),
                                    ("matched_vs_quoted_unmatched", {"matched"},
                                     {"quoted_unmatched"})):
                rs = [r for r in sents if r["sel_class"] in pos | neg]
                ks = [r["sentence_id"] for r in rs]
                b = text_baselines([r["text"] for r in rs])
                b["position"] = ("small", np.array([[r["rel_position"]] for r in rs]))
                b["length_plus_position"] = ("small", np.array(
                    [[r["n_words"], r["rel_position"]] for r in rs], dtype=float))
                if label == "matched_vs_quoted_unmatched":
                    b["category"] = ("small", C.onehot([str(r.get("category")) for r in rs]))
                s3[f"sentences_{label}"] = contrast(
                    f"S3 sentences {label}",
                    np.array([int(r["sel_class"] in pos) for r in rs]),
                    np.array([r["service"] for r in rs]), layer_getters(S, ks), b, P,
                    primary, perm_layers=[primary], log=log)
            s3["sentence_class_counts"] = C.class_counts(r["sel_class"] for r in sents)
        out["s3" if only & {"s3"} else ("s3cand" if do_c else "s3sent")] = s3
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--arm", default="zero_shot")
    ap.add_argument("--items", default=None)
    ap.add_argument("--acts", default=None)
    ap.add_argument("--only", default="s1,s2,s3")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    base = Path(cfg["outputs"]["acts_dir"]) / args.arm
    items = Path(args.items or base / "items")
    acts = Path(args.acts or base / "acts")
    outd = Path(args.out_dir or C.REPO / cfg["outputs"]["results_dir"])
    if not (acts / "cand_meta.jsonl").exists():
        raise SystemExit(f"no activations at {acts}; run rq3_v4_capture.py --execute first")
    res = run_all(items, acts, cfg, set(args.only.split(",")), args.quick,
                  outd / "embedding_cache")
    for k in ("s1", "s2", "s3", "s3cand", "s3sent"):
        if k in res:
            C.write_json(outd / f"{k}_{args.arm}.json",
                         {"protocol": res["protocol"], "primary_layer": res["primary_layer"],
                          "layers_available": res["layers_available"],
                          "items_dir": res["items_dir"], "acts_dir": res["acts_dir"],
                          k: res[k]})
            print(f"wrote {outd / f'{k}_{args.arm}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
