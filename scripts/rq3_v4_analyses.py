#!/usr/bin/env python3
"""RQ3 v4 CPU analyses, one switch per analysis, each with its own results file and section.

    python scripts/rq3_v4_analyses.py gate0          # fidelity summary (needs sae fidelity runs)
    python scripts/rq3_v4_analyses.py F-directions   # directions for the F causal step
    python scripts/rq3_v4_analyses.py F              # probes, selectivity, MDL, causal summary, S5
    python scripts/rq3_v4_analyses.py G-select --variant main
    python scripts/rq3_v4_analyses.py G
    python scripts/rq3_v4_analyses.py H [--rq2-answers <jsonl>]
    python scripts/rq3_v4_analyses.py I
    python scripts/rq3_v4_analyses.py J

Results go to `results/v4/rq3_v4/{gate0_fidelity,F_probes,G_sae_features,H_trace,
I_finetune,J_seen_not_reported}.json`. Each step also rewrites the block between
`<!-- results:start -->` and `<!-- results:end -->` in its section file under
`docs/v4/rq3/`, so the design text above the block is never touched. Inputs that do not
exist yet are reported as "pending".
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

SECTIONS = {"gate0": "0_fidelity.md", "F": "F_probes.md", "G": "G_sae_features.md",
            "H": "H_trace.md", "I": "I_finetune.md", "J": "J_seen_not_reported.md"}
RESULTS = {"gate0": "gate0_fidelity.json", "F": "F_probes.json", "G": "G_sae_features.json",
           "H": "H_trace.json", "I": "I_finetune.json", "J": "J_seen_not_reported.json"}


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------

def write_section(key: str, lines: list[str], root: Path | None = None) -> Path:
    """Rewrite only the results block of a section file. RQ3_V4_DOCS_ROOT redirects the
    docs root (the tests use it so they never touch the repository's sections)."""
    import os
    root = Path(root or os.environ.get("RQ3_V4_DOCS_ROOT") or C.REPO)
    p = root / "docs/v4/rq3" / SECTIONS[key]
    text = p.read_text() if p.exists() else f"# {key}\n\n<!-- results:start -->\n<!-- results:end -->\n"
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    if a not in text or b not in text:
        text = text.rstrip("\n") + f"\n\n{a}\n{b}\n"
    head, rest = text.split(a, 1)
    _, tail = rest.split(b, 1)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(head + a + "\n" + "\n".join(lines) + "\n" + b + tail)
    return p


def sign_flip_p(d: np.ndarray, n: int = 5000, seed: int = 0) -> float:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan")
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], size=(n, len(d))) @ d / len(d)
    return float((1 + np.sum(np.abs(flips) >= abs(d.mean()))) / (1 + n))


def control_task_labels(texts: list[str], p: float, seed: int = 0) -> np.ndarray:
    """Hewitt and Liang control task: a random label per distinct (normalised) quote text,
    so a probe that memorises surface identity can learn it but nothing else can."""
    out = []
    for t in texts:
        h = int(C.sha256(f"{seed}|" + C.norm_with_map(t)[0])[:8], 16) / 0xFFFFFFFF
        out.append(int(h < p))
    return np.array(out)


def mdl_online(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0,
               fractions=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0), pca: int = 64) -> dict:
    """Online code length (Voita and Titov) in bits, with services kept whole in a block.

    Services are ordered at random; the first block is sent with the uniform code; each
    later block is sent with a probe trained on all earlier blocks."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    svc = list(dict.fromkeys(groups.tolist()))
    rng.shuffle(svc)
    order = np.concatenate([np.where(groups == s)[0] for s in svc])
    n = len(order)
    cuts = sorted({max(1, int(round(f * n))) for f in fractions})
    bits = cuts[0] * 1.0                                 # uniform code, 1 bit per label
    for a, b in zip(cuts[:-1], cuts[1:]):
        tr, te = order[:a], order[a:b]
        if len(np.unique(y[tr])) < 2:
            bits += len(te)
            continue
        Xtr, Xte = X[tr], X[te]
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        k = min(pca, Xtr.shape[0] - 1, Xtr.shape[1])
        if k >= 2 and Xtr.shape[1] > k:
            pc = PCA(n_components=k, random_state=seed).fit(Xtr)
            Xtr, Xte = pc.transform(Xtr), pc.transform(Xte)
        m = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, y[tr])
        p = np.clip(m.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
        bits += float(-(y[te] * np.log2(p) + (1 - y[te]) * np.log2(1 - p)).sum())
    return {"online_codelength_bits": bits, "uniform_bits": float(n),
            "compression": float(n / bits) if bits else None}


def load_cfg(path):
    return C.load_config(path)["rq3_v4"]


# ---------------------------------------------------------------------------------------
# gate 0
# ---------------------------------------------------------------------------------------

def gate0(cfg) -> dict:
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    bar = cfg["analyses"]["gate0"]
    out = {"pass_bar": bar, "weights": {}, "layers": {}}
    for tag in ("base", "ft_tosdr", "ft_aug"):
        f = res_dir / f"sae_fidelity_{tag}.json"
        out["weights"][tag] = json.loads(f.read_text()) if f.exists() else "pending"
    def verdicts(field: str) -> dict:
        passed = {}
        for L in cfg["sae"]["layers"]:
            ok = True
            for tag, d in out["weights"].items():
                if d == "pending":
                    ok = None
                    continue
                s = d["summary"].get(str(L), {})
                lr = s.get(field, {}).get(bar["position_bucket"])
                if lr is None or lr < bar["min_loss_recovered"]:
                    ok = False if ok is not None else None
            passed[str(L)] = ok
        return passed
    passed = verdicts("loss_recovered_by_position")
    passed_bos = verdicts("loss_recovered_bos_kept_by_position")
    out["layers_passing"] = passed
    out["layers_passing_bos_kept"] = passed_bos
    lines = ["## Results", "", f"Pass bar (project choice): loss recovered at least "
             f"{bar['min_loss_recovered']} on document tokens in bucket "
             f"`{bar['position_bucket']}`, under the base weights and each adapter.", "",
             "| layer | passes, splice at every position (as designed) | passes, BOS positions kept |",
             "|---|---|---|"]
    lines += [f"| {L} | {'pending' if v is None else v} | "
              f"{'pending' if passed_bos[L] is None else passed_bos[L]} |"
              for L, v in passed.items()]
    lines += ["", "Median loss recovered on document tokens by position bucket "
              "(all positions spliced / BOS kept), and on answer tokens.", "",
              "| weights | layer | 0-1024 | 1024-4096 | 4096-8192 | 8192-end | answer | documents per bucket |",
              "|---|---|---|---|---|---|---|---|"]

    def fm(x):
        return "n/a" if x is None else f"{x:.3f}"
    for tag, d in out["weights"].items():
        if d == "pending":
            continue
        for L in cfg["sae"]["layers"]:
            s = d["summary"].get(str(L), {})
            a_, b_ = s.get("loss_recovered_by_position", {}), s.get("loss_recovered_bos_kept_by_position", {})
            cells = [f"{fm(a_.get(k))} / {fm(b_.get(k))}" for k in ("0-1024", "1024-4096", "4096-8192", "8192-end")]
            lines.append(f"| {tag} | {L} | " + " | ".join(cells) + f" | {fm(s.get('loss_recovered_answer_median'))} / "
                         f"{fm(s.get('loss_recovered_answer_bos_kept_median'))} | "
                         f"{s.get('n_documents_by_position')} |")
    C.write_json(res_dir / RESULTS["gate0"], out)
    write_section("gate0", lines)
    return out


# ---------------------------------------------------------------------------------------
# F
# ---------------------------------------------------------------------------------------

def f_rows(cfg):
    acts = Path(cfg["outputs"]["acts_dir"]) / "zero_shot"
    from rq3_v4_probes import Acts, _dedupe
    A = Acts(acts / "acts", "cand", "candidate_id")
    cands = C.read_jsonl(acts / "items" / "candidates.jsonl")
    rows = _dedupe([r for r in cands if r.get("quote_anchored") and A.has(r["candidate_id"])
                    and r["quote_anchored"]["polarity"]])
    return A, rows


def f_directions(cfg) -> Path:
    """Class-mean-difference direction per layer and outer fold, training services only."""
    A, rows = f_rows(cfg)
    y = np.array([C.is_adverse(r["quote_anchored"]["polarity"]) for r in rows])
    g = np.array([r["service"] for r in rows])
    fold = C.grouped_folds(g, cfg["probe"]["n_folds"], cfg["probe"]["seed"])
    blob = {"layers": np.array(cfg["layers"]["reported"]),
            "service_fold": json.dumps({s: int(f) for s, f in zip(g, fold)})}
    for L in cfg["layers"]["reported"]:
        X = A.get(L, [r["candidate_id"] for r in rows])
        for f in np.unique(fold):
            tr = fold != f
            u = X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0)
            u = u / (np.linalg.norm(u) + 1e-9)
            proj = X[tr] @ u
            blob[f"u_L{L}_f{f}"] = u.astype(np.float32)
            blob[f"mu_L{L}_f{f}"] = np.float32(proj.mean())
            blob[f"sd_L{L}_f{f}"] = np.float32(proj.std())
    out = Path(cfg["outputs"]["acts_dir"]) / "F_directions.npz"
    np.savez(out, **blob)
    return out


def analysis_f(cfg, quick=False) -> dict:
    import rq3_v4_probes as Pr
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    base = Path(cfg["outputs"]["acts_dir"]) / "zero_shot"
    out: dict = {}
    if (base / "acts" / "cand_meta.jsonl").exists():
        have = {k: res_dir / f"{k}_zero_shot.json" for k in ("s1", "s2", "s3", "s3cand", "s3sent")}
        have = {k: p_ for k, p_ in have.items() if p_.exists()}
        if "s1" in have and "s2" in have and not quick:
            # written by `rq3_v4_probes.py --arm zero_shot` on the same items and activations
            out["probes"] = {k: json.loads(p_.read_text())[k] for k, p_ in have.items()}
            out["probes_source"] = {k: str(p_) for k, p_ in have.items()}
        else:
            out["probes"] = Pr.run_all(base / "items", base / "acts", cfg, {"s1", "s2", "s3"},
                                       quick, res_dir / "embedding_cache")
        A, rows = f_rows(cfg)
        L = int(cfg["layers"]["primary"])
        keys = [r["candidate_id"] for r in rows]
        y = np.array([C.is_adverse(r["quote_anchored"]["polarity"]) for r in rows])
        g = np.array([r["service"] for r in rows])
        X = A.get(L, keys)
        spec = C.ProbeSpec(pca=cfg["probe"]["pca"], C_grid=tuple(cfg["probe"]["C_grid"]),
                           inner_folds=cfg["probe"]["inner_folds"])
        real = C.evaluate_matrix(X, y, g, spec, cfg["probe"]["n_folds"], [0])[0].auc
        yc = control_task_labels([r["quote"] for r in rows], float(y.mean()))
        ctl = C.evaluate_matrix(X, yc, g, spec, cfg["probe"]["n_folds"], [0])[0].auc
        out["selectivity_primary_layer"] = {"task_auc": real, "control_task_auc": ctl,
                                            "selectivity": real - ctl,
                                            "control": "random label per distinct quote text"}
        out["mdl_primary_layer"] = mdl_online(X, y, g)
    else:
        out["probes"] = "pending"
    p = Path(cfg["outputs"]["acts_dir"]) / "causal" / "F_causal_items.jsonl"
    if p.exists():
        rows = C.read_jsonl(p)
        names = sorted({k for r in rows for k in r["edits"]})
        summ = {}
        for n in names:
            d = np.array([r["edits"][n]["log_odds"] - r["base_log_odds"] for r in rows
                          if n in r["edits"]])
            summ[n] = {"n": len(d), "mean_delta_log_odds": float(d.mean()),
                       "grade_changed": float(np.mean([r["edits"][n]["grade"] != r["base_grade"]
                                                       for r in rows if n in r["edits"]]))}
        tests = {}
        for n in names:
            if "rand" in n or not n.startswith("slot_"):
                continue
            L_, kind = n.split("_", 2)[1], n.split("_", 2)[2]
            rk = [m for m in names if m.startswith(f"slot_{L_}_rand") and m.endswith(kind)]
            if not rk:
                continue
            d = np.array([abs(r["edits"][n]["log_odds"] - r["base_log_odds"])
                          - np.mean([abs(r["edits"][m]["log_odds"] - r["base_log_odds"])
                                     for m in rk]) for r in rows])
            tests[n] = {"mean_abs_effect_minus_random": float(d.mean()), "p": sign_flip_p(d)}
        out["causal"] = {"edits": summ, "direction_vs_random": tests}
    else:
        out["causal"] = "pending"
    s5 = {a: (json.loads((res_dir / f"s5_{a}.json").read_text())
              if (res_dir / f"s5_{a}.json").exists() else "pending")
          for a in ("zero_shot", "ft_tosdr", "ft_aug")}
    out["s5_files"] = {a: ("present" if v != "pending" else "pending") for a, v in s5.items()}
    C.write_json(res_dir / RESULTS["F"], out)
    j = out["probes"]["s1"]["adverse_vs_not"] if isinstance(out["probes"], dict) and \
        "s1" in out["probes"] else None
    lines = ["## Results", "",
             f"S1 primary-layer verdicts: {j['verdict_primary_layer'] if j else 'pending'}.",
             f"Selectivity at layer {cfg['layers']['primary']}: "
             f"{out.get('selectivity_primary_layer', 'pending')}.",
             f"MDL at layer {cfg['layers']['primary']}: {out.get('mdl_primary_layer', 'pending')}.",
             f"Causal edits: {'pending' if out['causal'] == 'pending' else json.dumps(out['causal']['direction_vs_random'])}.",
             f"S5 files: {out['s5_files']}."]
    write_section("F", lines)
    return out


# ---------------------------------------------------------------------------------------
# G
# ---------------------------------------------------------------------------------------

def g_select(cfg, variant: str) -> dict:
    acts = Path(cfg["outputs"]["acts_dir"])
    rows = C.read_jsonl(acts / "causal" / f"G-attrib_{variant}.jsonl")
    if not rows:
        raise SystemExit("no G-attrib rows; run rq3_v4_causal.py G-attrib --execute first")
    svc = np.array([r["service"] for r in rows])
    fold = C.grouped_folds(svc, cfg["probe"]["n_folds"], cfg["probe"]["seed"])
    kmax = max(cfg["analyses"]["G"]["k"])
    sel = {}
    err_share = {}
    for L in cfg["sae"]["layers"]:
        sel[str(L)] = {}
        es = []
        for f in np.unique(fold):
            tot = collections.defaultdict(float)
            n = 0
            for r, ff in zip(rows, fold):
                if ff == f or str(L) not in r["layers"]:
                    continue
                n += 1
                for j, a in zip(r["layers"][str(L)]["features"], r["layers"][str(L)]["attr"]):
                    tot[j] += abs(a)       # mean |attribution|, as G_sae_features.md states
            ranked = sorted(tot, key=lambda j: -abs(tot[j]) / max(n, 1))[:kmax]
            sel[str(L)][str(int(f))] = [int(j) for j in ranked]
        for r in rows:
            d = r["layers"].get(str(L))
            if d:
                es.append(abs(d["error_attr"]) / (abs(d["error_attr"]) + abs(d["total_attr"]) + 1e-9))
        err_share[str(L)] = float(np.mean(es)) if es else None
    out = {"variant": variant, "service_fold": {s: int(f) for s, f in zip(svc, fold)},
           "selected": sel, "error_term_share_of_attribution": err_share,
           "selection_rule": "largest mean |attribution| over training-service items"}
    C.write_json(C.REPO / cfg["outputs"]["results_dir"] / f"G_selection_{variant}.json", out)
    return out


def summarize_g_edits(rows: list[dict], ks) -> dict:
    out = {}
    layers = sorted({L for r in rows for L in r["layers"]})
    for L in layers:
        out[L] = {}
        for k in ks:
            k = str(k)
            rr = [r for r in rows if k in r["layers"].get(L, {})]
            if not rr:
                continue
            names = sorted({n for r in rr for n in r["layers"][L][k]})
            res = {}
            for n in [m for m in names if "_top" in m]:
                rand = ([m for m in names if m.startswith("ablate_random_")] if n == "ablate_top"
                        else [m for m in names if m.startswith("steer_random_")
                              and m.endswith("_" + n.split("steer_top_")[1])])
                d = np.array([r["layers"][L][k][n]["log_odds"] - r["base_log_odds"] for r in rr])
                rd = np.array([np.mean([r["layers"][L][k][m]["log_odds"] - r["base_log_odds"]
                                        for m in rand]) if rand else 0.0 for r in rr])
                res[n] = {"n": len(rr), "mean_delta_log_odds": float(d.mean()),
                          "mean_delta_random": float(rd.mean()),
                          "p_top_vs_random": sign_flip_p(np.abs(d) - np.abs(rd)),
                          "grade_changed": float(np.mean([r["layers"][L][k][n]["grade"]
                                                          != r["base_grade"] for r in rr]))}
            out[L][k] = res
    return out


def analysis_g(cfg) -> dict:
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    acts = Path(cfg["outputs"]["acts_dir"])
    out = {"note": "SAE features are reported as a description of what drives the grade on "
                   "these items, not as a better classifier than the dense probe."}
    for v in cfg["analyses"]["G"]["variants"]:
        p = acts / "causal" / f"G-edit_{v}.jsonl"
        sel = res_dir / f"G_selection_{v}.json"
        out[v] = {"selection": json.loads(sel.read_text()) if sel.exists() else "pending",
                  "edits": summarize_g_edits(C.read_jsonl(p), cfg["analyses"]["G"]["k"])
                  if p.exists() else "pending"}
    # top-activating sentences from our own documents (main SAE, codes step)
    codes = acts / "sae" / "zero_shot"
    if (codes / "codes_meta.jsonl").exists() and isinstance(out["main"]["selection"], dict):
        import scipy.sparse as sp
        meta = C.read_jsonl(codes / "codes_meta.jsonl")
        sents = {r["sentence_id"]: r["text"] for r in
                 C.read_jsonl(acts / "zero_shot" / "items" / "sentences.jsonl")}
        tops = {}
        for L, folds in out["main"]["selection"]["selected"].items():
            M = sp.load_npz(codes / f"codes_max_layer{L}.npz").tocsc()
            feats = sorted({f for v in folds.values() for f in v})[:32]
            srow = [i for i, m in enumerate(meta) if m["unit"] == "sent"]
            tops[L] = {}
            for f in feats:
                col = np.asarray(M[srow, f].todense()).ravel()
                order = np.argsort(-col)[:5]
                tops[L][str(f)] = [sents.get(meta[srow[i]]["id"], "")[:200] for i in order
                                   if col[i] > 0]
        out["top_activating_sentences"] = tops
    for name in ("sae_zero_shot.json",):
        if (res_dir / name).exists():
            out["univariate_selection_secondary"] = json.loads((res_dir / name).read_text())
    C.write_json(res_dir / RESULTS["G"], out)
    lines = ["## Results", ""]
    for v in cfg["analyses"]["G"]["variants"]:
        e = out[v]["edits"]
        lines.append(f"- {v}: " + ("pending" if e == "pending" else json.dumps(e)[:2000]))
    write_section("G", lines)
    return out


# ---------------------------------------------------------------------------------------
# H
# ---------------------------------------------------------------------------------------

def analysis_h(cfg, rq2_answers: str | None = None) -> dict:
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    acts = Path(cfg["outputs"]["acts_dir"])
    p = acts / "causal" / "H_trace_items.jsonl"
    if not p.exists():
        out = {"status": "pending"}
        C.write_json(res_dir / RESULTS["H"], out)
        write_section("H", ["## Results", "", "pending"])
        return out
    rows = C.read_jsonl(p)
    items = acts / "zero_shot" / "items"
    cands = {r["candidate_id"]: r for r in C.read_jsonl(items / "candidates.jsonl")}
    sents = {r["sentence_id"]: r for r in C.read_jsonl(items / "sentences.jsonl")}
    named = {}
    if rq2_answers and Path(rq2_answers).exists():
        for r in C.read_jsonl(rq2_answers):
            if r.get("candidate_id") and r.get("named_sentence"):
                named[r["candidate_id"]] = r["named_sentence"]
    import rq3_v4_probes as Pr
    texts = [cands[r["candidate_id"]].get("title") or "" for r in rows]
    stexts = sorted({s for r in rows for s in r["sentence_ids"]})
    E = Pr.embed_texts(texts + [sents[s]["text"] for s in stexts],
                       cfg["baselines"]["embedder"], res_dir / "embedding_cache")
    Et, Es = E[:len(texts)], {s: E[len(texts) + i] for i, s in enumerate(stexts)}
    rng = np.random.default_rng(0)
    agg = collections.defaultdict(list)
    for r, et in zip(rows, Et):
        sid = r["sentence_ids"]
        sc = np.asarray(r["sentence_scores"])
        cited = {s for s in sid if r["candidate_id"] in sents[s]["candidate_ids"]}
        if not cited or not len(sc):
            agg["no_cited_sentence"].append(1)
            continue
        order = [sid[i] for i in np.argsort(-np.abs(sc))]
        sim = np.array([Es[s] @ et for s in sid])
        sim_top = sid[int(np.argmax(sim))]
        n = len(sid)
        agg["attr_top1_is_cited"].append(order[0] in cited)
        agg["attr_top3_has_cited"].append(bool(set(order[:3]) & cited))
        agg["similar_top1_is_cited"].append(sim_top in cited)
        agg["random_top1_is_cited_expected"].append(len(cited) / n)
        agg["random_top3_has_cited_expected"].append(1 - np.prod([(n - len(cited) - i) / (n - i)
                                                                  for i in range(min(3, n))]))
        agg["attr_top1_equals_similar_top1"].append(order[0] == sim_top)
        if r["candidate_id"] in named:
            agg["attr_top1_is_named_rq2"].append(
                C.norm_with_map(named[r["candidate_id"]])[0] in C.norm_with_map(sents[order[0]]["text"])[0])
        if "occlusion" in r and "top" in r["occlusion"]:
            b = r["occlusion"]["base_log_odds"]
            agg["occl_top_abs_delta"].append(abs(r["occlusion"]["top"]["log_odds"] - b))
            if "random_similar_length" in r["occlusion"]:
                agg["occl_random_abs_delta"].append(
                    abs(r["occlusion"]["random_similar_length"]["log_odds"] - b))
    out = {k: (float(np.mean(v)) if k != "no_cited_sentence" else int(sum(v)))
           for k, v in agg.items()}
    out["n_items"] = len(rows)
    if agg.get("occl_top_abs_delta") and agg.get("occl_random_abs_delta"):
        m = min(len(agg["occl_top_abs_delta"]), len(agg["occl_random_abs_delta"]))
        d = np.array(agg["occl_top_abs_delta"][:m]) - np.array(agg["occl_random_abs_delta"][:m])
        out["occlusion_top_minus_random_p"] = sign_flip_p(d)
    C.write_json(res_dir / RESULTS["H"], out)
    write_section("H", ["## Results", "", "```json", json.dumps(out, indent=1), "```"])
    return out


# ---------------------------------------------------------------------------------------
# I
# ---------------------------------------------------------------------------------------

def analysis_i(cfg) -> dict:
    import rq3_v4_patch as Pm
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    acts = Path(cfg["outputs"]["acts_dir"])
    out = {"metric": "log P(bad or blocker) - log P(good or neutral) at the grade slot, "
                     "fixed before the runs"}
    for arm in ("ft_tosdr", "ft_aug"):
        p = acts / f"patch_{arm}" / "patch_items.jsonl"
        out[f"patch_{arm}"] = (Pm.summarize(C.read_jsonl(p), Pm.patch_layers(cfg))
                               if p.exists() else "pending")
        # difference of means on identical text
        b, f = acts / "zero_shot" / "acts", acts / f"zero_shot__{arm}" / "acts"
        if (b / "cand_meta.jsonl").exists() and (f / "cand_meta.jsonl").exists():
            from rq3_v4_probes import Acts
            Ab, Af = Acts(b, "cand", "candidate_id"), Acts(f, "cand", "candidate_id")
            keys = [k for k in Ab.index if k in Af.index]
            dm = {}
            D = np.load(acts / "F_directions.npz") if (acts / "F_directions.npz").exists() else None
            for L in sorted(set(Ab.layers) & set(Af.layers)):
                Xb, Xf = Ab.get(L, keys), Af.get(L, keys)
                d = Xf.mean(0) - Xb.mean(0)
                row = {"norm_diff": float(np.linalg.norm(d)),
                       "norm_base_mean": float(np.linalg.norm(Xb.mean(0))),
                       "mean_item_cosine": float(np.mean(
                           (Xb * Xf).sum(1) / (np.linalg.norm(Xb, axis=1)
                                               * np.linalg.norm(Xf, axis=1) + 1e-9)))}
                if D is not None and f"u_L{L}_f0" in D.files:
                    u = D[f"u_L{L}_f0"]
                    row["cosine_diff_with_F_direction"] = float(d @ u / (np.linalg.norm(d) + 1e-9))
                    row["projection_shift_on_F_direction"] = float((Xf @ u).mean() - (Xb @ u).mean())
                dm[str(L)] = row
            out[f"diff_of_means_{arm}"] = dm
        else:
            out[f"diff_of_means_{arm}"] = "pending"
    sa = res_dir / "sae_zero_shot.json"
    out["feature_shift"] = ({L: {k: v for k, v in d.items() if k.startswith("shift_")}
                             for L, d in json.loads(sa.read_text())["layers"].items()}
                            if sa.exists() else "pending")
    C.write_json(res_dir / RESULTS["I"], out)
    write_section("I", ["## Results", "", "```json", json.dumps(
        {k: (v if isinstance(v, str) else "see results file") for k, v in out.items()},
        indent=1), "```"])
    return out


# ---------------------------------------------------------------------------------------
# J
# ---------------------------------------------------------------------------------------

def analysis_j(cfg) -> dict:
    res_dir = C.REPO / cfg["outputs"]["results_dir"]
    base = Path(cfg["outputs"]["acts_dir"]) / "zero_shot"
    pts = C.read_jsonl(base / "items" / "points.jsonl")
    if not (base / "acts" / "sent_meta.jsonl").exists() or not pts:
        out = {"status": "pending"}
        C.write_json(res_dir / RESULTS["J"], out)
        write_section("J", ["## Results", "", "pending"])
        return out
    from rq3_v4_probes import Acts
    S = Acts(base / "acts", "sent", "sentence_id")
    A = Acts(base / "acts", "cand", "candidate_id")
    sents = [r for r in C.read_jsonl(base / "items" / "sentences.jsonl") if S.has(r["sentence_id"])]
    L = int(cfg["layers"]["primary"])
    keys = [r["sentence_id"] for r in sents]
    X = S.get(L, keys)
    y = np.array([int(r["sel_class"] != "not_quoted") for r in sents])
    g = np.array([r["service"] for r in sents])
    spec = C.ProbeSpec(pca=cfg["probe"]["pca"], C_grid=tuple(cfg["probe"]["C_grid"]),
                       inner_folds=cfg["probe"]["inner_folds"])
    fold = C.grouped_folds(g, cfg["probe"]["n_folds"], cfg["probe"]["seed"])
    cache = C.FoldCache(X, fold, spec)
    sel_score = C.oof_scores_cached(cache, y, g, spec)
    # grade probe: trained on candidate quote spans of other folds, applied to sentences
    from rq3_v4_probes import _dedupe
    cands = _dedupe([r for r in C.read_jsonl(base / "items" / "candidates.jsonl")
                     if r.get("quote_anchored") and A.has(r["candidate_id"])])
    adv_score = np.full(len(sents), np.nan)
    if cands:
        Xc = A.get(L, [r["candidate_id"] for r in cands])
        yc = np.array([C.is_adverse(r["quote_anchored"]["polarity"]) for r in cands])
        gc = np.array([r["service"] for r in cands])
        sfold = {s: f for s, f in zip(g, fold)}
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        for f in np.unique(fold):
            tr = np.array([sfold.get(s, -1) != f for s in gc])
            te = fold == f
            if len(np.unique(yc[tr])) < 2 or not te.any():
                continue
            sc = StandardScaler().fit(Xc[tr])
            m = LogisticRegression(C=0.01, max_iter=2000).fit(sc.transform(Xc[tr]), yc[tr])
            adv_score[te] = m.decision_function(sc.transform(X[te]))
    idx = {k: i for i, k in enumerate(keys)}
    # threshold fixed in advance: the 20th percentile of reported sentences' scores per fold
    thr = {}
    for f in np.unique(fold):
        q = sel_score[(fold == f) & (y == 1)]
        thr[int(f)] = float(np.nanpercentile(q, cfg["analyses"]["J"]["reported_percentile"])) \
            if len(q) else np.inf
    noticed = np.array([sel_score[i] >= thr[int(fold[i])] for i in range(len(keys))])
    groups = collections.defaultdict(list)
    point_sids = set()
    for p in pts:
        if not p.get("located") or not p.get("sentence_ids"):
            continue
        ii = [idx[s] for s in p["sentence_ids"] if s in idx]
        if not ii:
            continue
        point_sids.update(p["sentence_ids"])
        if p["matched_by_matcher"]:
            grp = "point_matched"
        elif p.get("quoted_stage_a"):
            grp = "point_missed_quoted_at_stage_a"
        else:
            grp = "point_missed_not_quoted"
        groups[grp].append({"point_id": p["point_id"], "service": p["service"],
                            "polarity": p["polarity"],
                            "noticed": bool(any(noticed[i] for i in ii)),
                            "sel_score": float(np.nanmax(sel_score[ii])),
                            "adv_score": float(np.nanmax(adv_score[ii]))
                            if np.isfinite(adv_score[ii]).any() else None})
    rng = np.random.default_rng(0)
    unrep = [i for i, r in enumerate(sents) if r["sel_class"] == "not_quoted"
             and r["sentence_id"] not in point_sids]
    rep = [i for i, r in enumerate(sents) if r["sel_class"] != "not_quoted"]
    out = {"layer": L, "threshold_rule": f"{cfg['analyses']['J']['reported_percentile']}th "
           "percentile of out-of-fold selection scores of reported sentences, per fold",
           "noticed_rate": {k: float(np.mean([r["noticed"] for r in v])) for k, v in groups.items()},
           "counts": {k: len(v) for k, v in groups.items()},
           "noticed_rate_random_unreported": float(noticed[unrep].mean()) if unrep else None,
           "noticed_rate_reported": float(noticed[rep].mean()) if rep else None}
    miss = groups.get("point_missed_not_quoted", [])
    if miss and unrep:
        boots = []
        svcs = sorted({m["service"] for m in miss})
        for _ in range(cfg["probe"]["n_bootstrap"]):
            pick = rng.choice(svcs, size=len(svcs), replace=True)
            mm = [m["noticed"] for s in pick for m in miss if m["service"] == s]
            uu = [noticed[i] for s in pick for i in unrep if sents[i]["service"] == s]
            if mm and uu:
                boots.append(np.mean(mm) - np.mean(uu))
        out["missed_minus_random_unreported_ci95"] = [float(np.percentile(boots, 2.5)),
                                                     float(np.percentile(boots, 97.5))] if boots else None
    out["points"] = groups
    C.write_json(res_dir / RESULTS["J"], out)
    write_section("J", ["## Results", "", "```json", json.dumps(
        {k: v for k, v in out.items() if k != "points"}, indent=1), "```"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("gate0", "F-directions", "F", "G-select", "G", "H", "I", "J"))
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--variant", default="main")
    ap.add_argument("--rq2-answers", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    fn = {"gate0": lambda: gate0(cfg), "F-directions": lambda: f_directions(cfg),
          "F": lambda: analysis_f(cfg, args.quick),
          "G-select": lambda: g_select(cfg, args.variant), "G": lambda: analysis_g(cfg),
          "H": lambda: analysis_h(cfg, args.rq2_answers), "I": lambda: analysis_i(cfg),
          "J": lambda: analysis_j(cfg)}[args.step]
    r = fn()
    print(f"{args.step} done" + (f": {r}" if isinstance(r, Path) else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
