#!/usr/bin/env python3
"""Rule v2.3 applied to the findings of two runs: finding against finding.

    python scripts/matcher_v2_cross.py run      # every listed pair; loads the encoder and the NLI model
    python scripts/matcher_v2_cross.py report   # no model; prints the headline table from the stored JSON

The matcher of the paper (matcher_v2_lib.decide_variant with the variant and the cutoff stored in
configs/v4/matcher_v2_3_rule.json) compares a finding with a ToS;DR point. Here the point is
replaced by a finding of another run on the same service. Run A plays the finding and run B plays
the point. Nothing is recalibrated and no label is used.

## Pairs that are scored (configs/v4/runs_v4.json)

    zero-shot   every pair among the nine zero-shot arms (36 pairs)
    approach    within each of the five local models, zero-shot against RAG, FT-ToS;DR, FT-aug, FT-aux (20)
    repeat      the three runs of each of the four repeated zero-shot arms against each other (12).
                Not asked for in the task. It is the reference for how far two runs of one model agree.

## Adaptations, each forced by the missing point

 1. Statement. The point's statement was the NLI hypothesis. Here the hypothesis is the other
    finding's title.
 2. Claim text. The point's claim was its statement and its ToS;DR case title. Here both sides use
    the finding's claim, its title and explanation (matcher_v2_lib.f_claim).
 3. Quote. The point's quote was located in every document of the service. Here both sides are
    located as findings are: in the finding's own document first, in the other documents only if
    that fails (matcher_v2_lib.locate_all), using every quote the finding carries.
 4. Entailment direction. With a point, entailment ran one way (finding title or finding quote
    entails the point statement). Two findings have no fixed direction, so entailment holds if it
    holds either way: A's title or quote entails B's title, or B's title or quote entails A's
    title. The one-way flags are stored (`entail_a_to_b`, `entail_b_to_a`).
 5. Where entailment is computed. Rule v2.3 reads entailment only on the claim route, which also
    needs similarity and closest partners. Entailment is therefore computed only for pairs that
    are closest partners and pass similarity. The match decision and the tier are the same as if it
    were computed everywhere. Two reason codes lose detail: T1_CONTAINED_PASSAGE_CONFIRMED means
    here "contained and similar" or "contained, closest, similar, and entailed", and
    N_ENTAILED_ONLY cannot occur.
 6. Cutoff. The similarity cutoff is the fixed one (0.6865). It was set on finding-against-point
    pairs. Finding-against-finding texts are longer on both sides, so the pass rate of unrelated
    pairs is measured again here and reported per pair (`null`), not assumed.
 7. Unrelated pairs. With points, "unrelated" meant another service and a ToS;DR case absent from
    the finding's service. Findings have no case, so here it means another service only.
 8. Closest partners. Within the service, B's finding is the most similar B finding of A's
    finding and the reverse, by criterion 2. Unchanged in kind.
 9. Present points. Every finding of both runs counts. There is no staleness filter, because
    both sides were written from the same documents.
10. Views. A finding of A can match several findings of B and the reverse. The shares count a
    finding once if it has at least one match. Grade agreement is given on all matched pairs and
    on the greedy one-to-one subset (matcher_v2_lib.one_to_one).
11. Service swap. A's findings of each service are scored against B's findings of the next
    service (alphabetical, cyclic). No passage can be shared, so only the claim route can fire.

Outputs: results/v4/matcher_only/cross_model.json, cross_model.csv, cross_model_pairs.csv.gz
(every matched pair with its criteria). Per-run locations and embeddings are cached under
DATA_ROOT/matcher_v2_work/cross_cache/.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import matcher_v2_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "configs/v4/runs_v4.json"
RULE_FILE = REPO / "configs/v4/matcher_v2_3_rule.json"
CALIBRATION = REPO / "configs/v4/matcher_v2_calibration.json"
SERVICES_JSON = Path("data/evaluation_set/services.json")
OUT = REPO / "results/v4/matcher_only"
CACHE = Path("DATA_ROOT/matcher_v2_work/cross_cache")
GRADES = ("good", "neutral", "bad", "blocker")          # ascending severity
ADVERSE = ("bad", "blocker")
LOCAL = ("e2b", "e4b", "moe", "g327b", "31b")


# --------------------------------------------------------------------------------------
# Which pairs
# --------------------------------------------------------------------------------------
def load_registry(path: Path = REGISTRY) -> tuple[dict[str, dict], list[tuple[str, str, str]]]:
    """(runs by key, [(set, key A, key B)]). The key of a first run is its arm; a repeat is `<arm>#rep<k>`."""
    reg = json.loads(Path(path).read_text())
    runs = {a["arm"]: {**a, "key": a["arm"]} for a in reg["arms"]}
    for r in reg["repeats"]:
        k = f"{r['arm']}#rep{r['rep']}"
        runs[k] = {**runs[r["arm"]], "key": k, "run_dir": r["run_dir"], "rep": r["rep"]}
    zs = [a["arm"] for a in reg["arms"] if a["approach"] == "zero-shot"]
    pairs = [("zero-shot", a, b) for a, b in itertools.combinations(zs, 2)]
    by = {(a["model_key"], a["approach"]): a["arm"] for a in reg["arms"]}
    for m in LOCAL:
        for ap in ("RAG", "FT-ToS;DR", "FT-aug", "FT-aux"):
            pairs.append(("approach", by[(m, "zero-shot")], by[(m, ap)]))
    rep_arms = sorted({r["arm"] for r in reg["repeats"]}, key=zs.index)
    for arm in rep_arms:
        ks = [arm] + [f"{arm}#rep{r['rep']}" for r in reg["repeats"] if r["arm"] == arm]
        pairs += [("repeat", a, b) for a, b in itertools.combinations(ks, 2)]
    return runs, pairs


def listed_services() -> list[str]:
    return sorted({L.norm_service(s) for s in json.loads(SERVICES_JSON.read_text())["services"]})


def load_located(run_dir: Path, services: list[str], docs_cache: dict | None = None) -> list[dict]:
    """Findings of the listed services with their located spans (adaptation 3)."""
    import match_findings_to_gt_v2 as M
    F = [f for f in L.load_findings(Path(run_dir)) if f["service"] in set(services)]
    root = str(M.scraped_root(Path(run_dir)))
    docs_cache = {} if docs_cache is None else docs_cache
    if root not in docs_cache:
        docs_cache[root] = L.load_documents(Path(root), set(services))
    L.locate_all(F, [], docs_cache[root])
    return F


# --------------------------------------------------------------------------------------
# The rule on two sets of findings
# --------------------------------------------------------------------------------------
def by_service(F: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = collections.defaultdict(list)
    for i, f in enumerate(F):
        out[f["service"]].append(i)
    return out


def candidates(FA: list[dict], FB: list[dict], EA: np.ndarray | None, EB: np.ndarray | None,
               cut: float, swap: bool = False) -> list[dict]:
    """Every pair of one service (or of a service and the next one, if `swap`) that could match.

    A pair is kept if its quotes pass the contained-passage criterion, or if the two are closest
    partners and pass similarity. Every other pair is a non-match under rule v2.3 whatever its
    entailment label is. Without embeddings only position is looked at.
    """
    a_by, b_by = by_service(FA), by_service(FB)
    svcs = sorted(set(a_by) | set(b_by))
    out = []
    for k, svc in enumerate(svcs):
        ia = a_by.get(svc, [])
        ib = b_by.get(svcs[(k + 1) % len(svcs)] if swap else svc, [])
        if not ia or not ib:
            continue
        if EA is not None:
            S = EA[ia] @ EB[ib].T
            bp, bf = S.argmax(axis=1), S.argmax(axis=0)
        for a, i in enumerate(ia):
            fa = FA[i]
            for b, j in enumerate(ib):
                fb = FB[j]
                so = L.span_overlap(fa["spans"], fb["spans"]) if not swap else None
                contained = bool(so and so["overlap_frac"] >= L.MIN_SPAN_OVERLAP
                                 and so["overlap_chars"] >= L.MIN_OVERLAP_CHARS)
                if EA is not None:
                    sim = float(S[a, b])
                    a_best, b_best = bool(bp[a] == b), bool(bf[b] == a)
                else:
                    sim, a_best, b_best = float("nan"), False, False
                p_sim = sim >= cut
                if not (contained or (a_best and b_best and p_sim)):
                    continue
                out.append({
                    "service": fa["service"], "b_service": fb["service"], "_i": i, "_j": j,
                    "a_finding_id": fa["finding_id"], "b_finding_id": fb["finding_id"],
                    "contained": contained,
                    "same": bool(contained and so["overlap_frac_longer"] >= L.MIN_SPAN_OVERLAP),
                    "overlap_chars": so["overlap_chars"] if so else 0,
                    "overlap_frac": round(so["overlap_frac"], 4) if so else 0.0,
                    "overlap_frac_longer": round(so["overlap_frac_longer"], 4) if so else 0.0,
                    "same_document": bool(so and so["same_doc"]),
                    "located": bool(fa["spans"]) and bool(fb["spans"]),
                    "similarity": round(sim, 4) if sim == sim else None,
                    "pass_similarity": bool(p_sim), "a_best": a_best, "b_best": b_best,
                    "closest": a_best and b_best,
                })
    return out


def nli_pairs(c: dict, FA: list[dict], FB: list[dict]) -> list[tuple[str, str]]:
    """The four premise-hypothesis pairs of adaptation 4, in a fixed order."""
    a, b = FA[c["_i"]], FB[c["_j"]]
    return [(a["title"], b["title"]), (a["quote"] or a["title"], b["title"]),
            (b["title"], a["title"]), (b["quote"] or b["title"], a["title"])]


def decide(c: dict, variant: str) -> dict:
    """Rule v2.3 on one candidate. `entail_a_to_b` / `entail_b_to_a` default to False."""
    e_ab, e_ba = bool(c.get("entail_a_to_b")), bool(c.get("entail_b_to_a"))
    E = e_ab or e_ba
    match, tier, code = L.decide_variant(
        variant, same=c["same"], contained=c["contained"], S=c["pass_similarity"], E=E, mb=c["closest"],
        fb=c["a_best"], pb=c["b_best"], S999=False, same_doc=c["same_document"], located=c["located"])
    return {**c, "entail_a_to_b": e_ab, "entail_b_to_a": e_ba, "pass_entailment": E,
            "match": match, "tier": tier, "reason_code": code}


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Grade agreement of matched pairs. Pairs with a grade outside the four grades are dropped."""
    ok = [(x, y) for x, y in pairs if x in GRADES and y in GRADES]
    n = len(ok)
    if not n:
        return {"n": 0, "n_dropped_unparsed_grade": len(pairs), "exact": None, "adverse_vs_not": None,
                "kappa_four_grades": None, "kappa_adverse_vs_not": None}
    a, b = [x for x, _ in ok], [y for _, y in ok]
    ba, bb = [x in ADVERSE for x in a], [y in ADVERSE for y in b]
    return {"n": n, "n_dropped_unparsed_grade": len(pairs) - n,
            "exact": sum(x == y for x, y in ok) / n,
            "adverse_vs_not": sum(x == y for x, y in zip(ba, bb)) / n,
            "kappa_four_grades": L.kappa(a, b), "kappa_adverse_vs_not": L.kappa(ba, bb),
            "a_harsher": sum(GRADES.index(x) > GRADES.index(y) for x, y in ok) / n,
            "b_harsher": sum(GRADES.index(x) < GRADES.index(y) for x, y in ok) / n}


def summarise(FA: list[dict], FB: list[dict], recs: list[dict]) -> dict:
    ms = [r for r in recs if r["match"]]
    ga = {f["finding_id"]: f["grade"] for f in FA}
    gb = {f["finding_id"]: f["grade"] for f in FB}
    o2o = L.one_to_one([{**r, "finding_id": r["a_finding_id"], "point_id": r["b_finding_id"],
                         "n_evidence": int(r["contained"]) + int(r["pass_similarity"]) + int(r["pass_entailment"]),
                         "pass_same_passage": r["same"], "similarity": r["similarity"] or 0.0} for r in ms])
    a_m, b_m = {r["a_finding_id"] for r in ms}, {r["b_finding_id"] for r in ms}
    a_t1 = {r["a_finding_id"] for r in ms if r["tier"] == 1}
    b_t1 = {r["b_finding_id"] for r in ms if r["tier"] == 1}
    grades = lambda rs: [(ga[r["a_finding_id"]], gb[r["b_finding_id"]]) for r in rs]
    return {
        "n_findings_a": len(FA), "n_findings_b": len(FB),
        "findings_located_a": sum(bool(f["spans"]) for f in FA),
        "findings_located_b": sum(bool(f["spans"]) for f in FB),
        "n_matched_pairs": len(ms),
        "pairs_by_tier": dict(sorted(collections.Counter(str(r["tier"]) for r in ms).items())),
        "pairs_by_reason": dict(sorted(collections.Counter(r["reason_code"] for r in ms).items())),
        "a_findings_matched": len(a_m), "share_a_matched_in_b": len(a_m) / len(FA) if FA else None,
        "b_findings_matched": len(b_m), "share_b_matched_in_a": len(b_m) / len(FB) if FB else None,
        "share_a_matched_in_b_tier1": len(a_t1) / len(FA) if FA else None,
        "share_b_matched_in_a_tier1": len(b_t1) / len(FB) if FB else None,
        "grade_agreement_all_pairs": agreement(grades(ms)),
        "grade_agreement_tier1_pairs": agreement(grades([r for r in ms if r["tier"] == 1])),
        "grade_agreement_one_to_one": agreement(grades(o2o)),
        "n_one_to_one_pairs": len(o2o),
    }


def match_position_only(FA: list[dict], FB: list[dict], variant: str = "B") -> tuple[list[dict], dict]:
    """Tier 1 only, no model. Used by the tests and for checks on the login node."""
    recs = [decide(c, variant) for c in candidates(FA, FB, None, None, cut=2.0)]
    return recs, summarise(FA, FB, recs)


# --------------------------------------------------------------------------------------
# run: everything, in one process
# --------------------------------------------------------------------------------------
def cached_run(key: str, run: dict, services: list[str], docs_cache: dict) -> list[dict]:
    p = CACHE / f"{key.replace('#', '_')}.located.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    F = load_located(Path(run["run_dir"]), services, docs_cache)
    p.write_bytes(pickle.dumps(F))
    return F


def cmd_run(args) -> int:
    import pandas as pd
    import match_findings_to_gt_v2 as M
    t0 = time.time()
    rule = json.loads(RULE_FILE.read_text())
    cal = json.loads(CALIBRATION.read_text())
    variant, cut = rule["variant"], float(rule["similarity_cutoff"])
    runs, pairs = load_registry(Path(args.registry))
    if args.sets:
        pairs = [p for p in pairs if p[0] in args.sets.split(",")]
    services = listed_services()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for _, a, b in pairs for k in (a, b)})
    docs_cache: dict = {}
    F = {}
    for k in keys:
        F[k] = cached_run(k, runs[k], services, docs_cache)
        print(f"located {k}: {len(F[k])} findings, {sum(bool(f['spans']) for f in F[k])} located "
              f"({time.time() - t0:.0f}s)", flush=True)
    t_loc = time.time() - t0
    # criterion 2: one encode call for every run, cached per run
    E = {}
    todo = [k for k in keys if not (CACHE / f"{k.replace('#', '_')}.emb.npy").exists()]
    if todo:
        flat = [L.f_claim(f) for k in todo for f in F[k]]
        X = M.encode(cal["encoder"], flat)
        at = 0
        for k in todo:
            np.save(CACHE / f"{k.replace('#', '_')}.emb.npy", X[at:at + len(F[k])].astype(np.float32))
            at += len(F[k])
    for k in keys:
        E[k] = np.load(CACHE / f"{k.replace('#', '_')}.emb.npy")
        assert len(E[k]) == len(F[k]), k
    t_emb = time.time() - t0 - t_loc
    print(f"embedded {len(todo)} runs ({t_emb:.0f}s)", flush=True)

    work = []
    for kind, a, b in pairs:
        real = candidates(F[a], F[b], E[a], E[b], cut)
        swap = candidates(F[a], F[b], E[a], E[b], cut, swap=True)
        work.append((kind, a, b, real, swap))
        print(f"candidates {a} x {b}: {len(real)} real, {len(swap)} swap ({time.time() - t0:.0f}s)", flush=True)
    t_cand = time.time() - t0 - t_loc - t_emb
    need = [(c, a, b) for _, a, b, real, swap in work for c in real + swap if c["closest"] and c["pass_similarity"]]
    flat = [p for c, a, b in need for p in nli_pairs(c, F[a], F[b])]
    print(f"entailment for {len(need)} candidate pairs, {len(set(flat))} distinct text pairs", flush=True)
    pr = M.nli(flat)
    lab = [M.NLI_LABELS[k] == "entailment" for k in pr.argmax(axis=1)]
    for n, (c, _, _) in enumerate(need):
        c["entail_a_to_b"] = bool(lab[4 * n] or lab[4 * n + 1])
        c["entail_b_to_a"] = bool(lab[4 * n + 2] or lab[4 * n + 3])
    t_nli = time.time() - t0 - t_loc - t_emb - t_cand

    rows, all_matches = [], []
    for kind, a, b, real, swap in work:
        recs = [decide(c, variant) for c in real]
        s = summarise(F[a], F[b], recs)
        sw = [decide(c, variant) for c in swap]
        swm = [r for r in sw if r["match"]]
        sa = np.array([services.index(f["service"]) for f in F[a]])
        sb = np.array([services.index(f["service"]) for f in F[b]])
        other = sa[:, None] != sb[None, :]
        sims = (E[a] @ E[b].T)[other]
        s["null"] = {
            "what": "A's findings of each service against B's findings of the next service (alphabetical, cyclic). "
                    "No passage can be shared, so only the claim route can fire.",
            "swap_a_findings_matched": len({r["a_finding_id"] for r in swm}),
            "swap_share_a_matched": len({r["a_finding_id"] for r in swm}) / len(F[a]),
            "swap_b_findings_matched": len({r["b_finding_id"] for r in swm}),
            "swap_share_b_matched": len({r["b_finding_id"] for r in swm}) / len(F[b]),
            "swap_closest_and_similar_pairs": len(sw),
            "n_pairs_other_service": int(sims.size),
            "pass_similarity_other_service_pairs": float((sims >= cut).mean()),
            "own_p99_other_service_pairs": float(np.percentile(sims, 99)),
        }
        rm = [r for r in recs if r["match"]]
        s["claim_route_alone"] = {
            "what": "findings with a partner that passes the claim route (closest, similarity, entailment), "
                    "whatever the passage criterion says. Comparable with the swap shares.",
            "share_a": len({r["a_finding_id"] for r in recs if r["closest"] and r["pass_similarity"] and r["pass_entailment"]}) / len(F[a]),
            "share_b": len({r["b_finding_id"] for r in recs if r["closest"] and r["pass_similarity"] and r["pass_entailment"]}) / len(F[b]),
            "pairs_one_direction_only": sum(1 for r in rm if r["tier"] in (2, 3) and not (r["entail_a_to_b"] and r["entail_b_to_a"])),
            "pairs_tier23": sum(1 for r in rm if r["tier"] in (2, 3)),
        }
        rows.append({"set": kind, "a": a, "b": b, "a_model": runs[a]["model"], "a_approach": runs[a]["approach"],
                     "b_model": runs[b]["model"], "b_approach": runs[b]["approach"],
                     "a_run": Path(runs[a]["run_dir"]).name, "b_run": Path(runs[b]["run_dir"]).name, **s})
        ga = {f["finding_id"]: f for f in F[a]}
        gb = {f["finding_id"]: f for f in F[b]}
        for r in rm:
            all_matches.append({"set": kind, "a": a, "b": b,
                                **{k: v for k, v in r.items() if not k.startswith("_") and k != "match"},
                                "a_grade": ga[r["a_finding_id"]]["grade"], "b_grade": gb[r["b_finding_id"]]["grade"],
                                "a_title": ga[r["a_finding_id"]]["title"], "b_title": gb[r["b_finding_id"]]["title"]})
    wall = time.time() - t0
    res = {"_what": __doc__.split("## Adaptations")[0].strip(),
           "adaptations": __doc__.split("## Adaptations, each forced by the missing point")[1].split("Outputs:")[0].strip(),
           "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "rule_version": rule["rule_version"], "variant": variant, "similarity_cutoff": cut,
           "encoder": cal["encoder"], "nli_model": f"{M.NLI_REPO}@{M.NLI_REVISION}",
           "rule_file": str(RULE_FILE), "calibration_sha256": M.sha(CALIBRATION), "registry": str(args.registry),
           "n_services": len(services), "n_pairs": len(rows),
           "runtime_s": {"locate": round(t_loc), "embed": round(t_emb), "candidates": round(t_cand),
                         "entailment": round(t_nli), "total": round(wall)},
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "n_entailment_candidate_pairs": len(need),
           "pairs": rows}
    tag = "" if not args.sets else "_" + args.sets.replace(",", "_")
    (OUT / f"cross_model{tag}.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame([flat_row(r) for r in rows]).to_csv(OUT / f"cross_model{tag}.csv", index=False)
    pd.DataFrame(all_matches).to_csv(OUT / f"cross_model_pairs{tag}.csv.gz", index=False)
    print(f"wrote {OUT}/cross_model{tag}.json, .csv, and cross_model_pairs{tag}.csv.gz in {wall:.0f}s")
    return 0


def flat_row(r: dict) -> dict:
    g, t, o = r["grade_agreement_all_pairs"], r["grade_agreement_tier1_pairs"], r["grade_agreement_one_to_one"]
    return {"set": r["set"], "a": r["a"], "b": r["b"], "a_model": r["a_model"], "a_approach": r["a_approach"],
            "b_model": r["b_model"], "b_approach": r["b_approach"],
            "n_findings_a": r["n_findings_a"], "n_findings_b": r["n_findings_b"],
            "share_a_matched_in_b": r["share_a_matched_in_b"], "share_b_matched_in_a": r["share_b_matched_in_a"],
            "share_a_matched_in_b_tier1": r["share_a_matched_in_b_tier1"],
            "share_b_matched_in_a_tier1": r["share_b_matched_in_a_tier1"],
            "n_matched_pairs": r["n_matched_pairs"], "pairs_tier1": r["pairs_by_tier"].get("1", 0),
            "pairs_tier2": r["pairs_by_tier"].get("2", 0), "pairs_tier3": r["pairs_by_tier"].get("3", 0),
            "n_graded_pairs": g["n"], "exact": g["exact"], "adverse_vs_not": g["adverse_vs_not"],
            "kappa_four_grades": g["kappa_four_grades"], "kappa_adverse_vs_not": g["kappa_adverse_vs_not"],
            "a_harsher": g.get("a_harsher"), "b_harsher": g.get("b_harsher"),
            "tier1_n": t["n"], "tier1_exact": t["exact"], "tier1_adverse_vs_not": t["adverse_vs_not"],
            "one_to_one_n": o["n"], "one_to_one_exact": o["exact"], "one_to_one_adverse_vs_not": o["adverse_vs_not"],
            "one_to_one_kappa_four_grades": o["kappa_four_grades"],
            "swap_share_a_matched": r["null"]["swap_share_a_matched"],
            "swap_share_b_matched": r["null"]["swap_share_b_matched"],
            "pass_similarity_other_service_pairs": r["null"]["pass_similarity_other_service_pairs"],
            "claim_route_alone_share_a": r["claim_route_alone"]["share_a"],
            "claim_route_alone_share_b": r["claim_route_alone"]["share_b"]}


def cmd_report(args) -> int:
    res = json.loads((OUT / "cross_model.json").read_text())
    pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
    print("| Set | A | B | A in B | B in A | Pairs | Exact | Adverse vs not | Kappa (4) | Swap A | Swap B |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["pairs"]:
        g = r["grade_agreement_all_pairs"]
        k = "n/a" if g["kappa_four_grades"] is None else f"{g['kappa_four_grades']:.2f}"
        print(f"| {r['set']} | {r['a']} | {r['b']} | {pc(r['share_a_matched_in_b'])} | {pc(r['share_b_matched_in_a'])} | "
              f"{g['n']} | {pc(g['exact'])} | {pc(g['adverse_vs_not'])} | {k} | "
              f"{pc(r['null']['swap_share_a_matched'])} | {pc(r['null']['swap_share_b_matched'])} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--sets", default="", help="comma list of zero-shot, approach, repeat; default all")
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
