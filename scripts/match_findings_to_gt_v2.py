#!/usr/bin/env python3
"""Match findings to ToS;DR points with a fixed list of named criteria (matcher v2).

    python scripts/match_findings_to_gt_v2.py calibrate            # once, per evaluation set
    python scripts/match_findings_to_gt_v2.py match --run-dir <run>

Outputs go to `<run>/gt_match_v2/`. Nothing is written to `gt_match/`.

## What is looked at for every finding-point pair of one service

    1 same service     precondition; pairs across services are never considered
    2 same document    the finding's quote and the point's quote were located in one file
    3 passage          the located quote spans overlap: shared characters as a share of
                       the shorter quote ("contained") and of the longer quote ("same")
    4 similarity       cosine of the finding's claim (title and explanation) and the
                       point's claim (the volunteer's statement and the case title)
    5 entailment       label of a public NLI model for (finding title -> point statement)
                       and for (finding quote -> point statement)
    6 closest          within the service, each is the other's most similar partner by 4
    7 case rank        rank of the point's claim among all point claims of the evaluation
                       set, by similarity to the finding's claim (recorded only)
    8 grades           grade of each side (recorded only; never used to match)

## The decision (matcher_v2_lib.decide)

    same passage                              match, tier 1
    contained passage and (4 or 5)            match, tier 1
    4 and 5 and 6, no shared passage          match, tier 2 (same document) or tier 3
    otherwise                                 no match

Every cutoff is fixed before a run is scored:

    passage      at least 20 shared characters and at least half of the quote (a
                 definition: most of the quote lies inside the other)
    similarity   the 99th percentile of claim similarity over pairs that are
                 unrelated by construction (a finding of one service and a point of
                 another, whose case does not occur in the finding's service), pooled with
                 equal weight over the fourteen first runs. Computed once (`calibrate`),
                 stored in the calibration file, and used for every run.
    entailment   the NLI model's own argmax label is "entailment"
    closest      a rank, so it has no cutoff

No hand label and no per-run statistic enters the rule.

The model-free parts live in matcher_v2_lib.py. docs/v4/MATCHER_V2_DESIGN.md has the
reasoning and the label-free checks.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import matcher_v2_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
V4 = Path("data/evaluation_set")
CALIBRATION = REPO / "configs/v4/matcher_v2_calibration.json"
ENCODERS = {            # candidates for criterion 4; all already on disk
    "minilm": "SCRATCH/models/minilm-l6-v2",
    "mpnet": "SCRATCH/models/all-mpnet-base-v2",
    "bge-large": "SCRATCH/models/bge-large-en-v1.5",
    "e5-large": "SCRATCH/models/e5-large-v2",
}
NLI_MODEL = "SCRATCH/models/nli/nli-deberta-v3-base"
NLI_REPO = "cross-encoder/nli-deberta-v3-base"
NLI_REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
NLI_LABELS = ("contradiction", "entailment", "neutral")      # the model's config.json id2label
NULL_PERCENTILE = 99.0
NULL_CHECK_PER_FINDING = 5
NULL_SAMPLE_PER_RUN = 200_000
SEED = 20261113


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def encode(name: str, texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    path = ENCODERS.get(name, name)
    pre = "query: " if "e5" in Path(path).name.lower() else ""     # e5's symmetric setting
    m = SentenceTransformer(path, device="cpu")
    return m.encode([pre + t for t in texts], batch_size=64, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=False)


def nli(pairs: list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
    """Class probabilities, columns in NLI_LABELS order. Identical pairs are scored once."""
    if not pairs:
        return np.zeros((0, 3))
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    got = tuple(model.config.id2label[i].lower() for i in range(3))
    if got != NLI_LABELS:
        raise SystemExit(f"NLI label order {got} is not {NLI_LABELS}")
    uniq = sorted(set(pairs), key=lambda p: len(p[0]) + len(p[1]))     # length-sorted batches
    out: dict[tuple[str, str], np.ndarray] = {}
    with torch.inference_mode():
        for a in range(0, len(uniq), batch_size):
            b = uniq[a:a + batch_size]
            enc = tok([x[0] for x in b], [x[1] for x in b], padding=True, truncation="only_first",
                      max_length=256, return_tensors="pt")
            pr = torch.softmax(model(**enc).logits, dim=-1).numpy()
            for k, row in zip(b, pr):
                out[k] = row
            if (a // batch_size) % 50 == 0:
                print(f"  nli {a + len(b)}/{len(uniq)}", flush=True)
    return np.stack([out[p] for p in pairs])


def cross_service_mask(F: list[dict], P: list[dict]) -> np.ndarray:
    """Finding x point cells that are unrelated by construction: another service, and a
    case that does not occur among the points of the finding's own service."""
    cases_of = collections.defaultdict(set)
    for p in P:
        cases_of[p["service"]].add(str(p["case_id"]))
    return np.array([[p["service"] != f["service"] and str(p["case_id"]) not in cases_of[f["service"]]
                      for p in P] for f in F], dtype=bool)


def f_premise(f: dict) -> str:
    return " ".join(x for x in (f["title"], f["explanation"]) if x.strip())


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------
# calibrate: the one number that comes from data, computed without any run
# --------------------------------------------------------------------------------------
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_calibrate(args) -> int:
    services = set(L.norm_service(s) for s in json.loads(Path(args.services_json).read_text())["services"])
    pts = L.load_points(Path(args.split), Path(args.staleness), services)
    svc = np.array([p["service"] for p in pts])
    case = np.array([str(p["case_id"]) for p in pts])
    other_svc = svc[:, None] != svc[None, :]
    upper = np.triu(np.ones((len(pts), len(pts)), dtype=bool), 1)
    same_case = (case[:, None] == case[None, :]) & other_svc & upper
    diff_case = (case[:, None] != case[None, :]) & other_svc & upper
    res: dict = {"_what": "Fixed inputs of matcher v2. The encoder is chosen from the ToS;DR points alone. The similarity cutoff is computed once from unrelated cross-service pairs, pooled with equal weight over the fourteen first runs, and is then used for every run. No hand label and no per-run threshold is involved.",
                 "rule_version": L.RULE_VERSION,
                 "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                 "split": str(args.split), "split_sha256": sha(Path(args.split)),
                 "n_points": len(pts), "n_services": len(services),
                 "n_pairs_same_case_other_service": int(same_case.sum()),
                 "n_pairs_different_case_other_service": int(diff_case.sum()),
                 "encoders": {}}
    # Encoder choice. ToS;DR's own taxonomy says which points describe the same practice:
    # two points of one case in different services do, two points of different cases do
    # not. The encoder that best tells these apart on the points' quoted sentences is used.
    quotes = [p["text"] or p["quote"] for p in pts]
    states = [L.p_claim(p) for p in pts]
    for name in ENCODERS:
        q = encode(name, quotes)
        s = encode(name, states)
        sq, ss = q @ q.T, s @ s.T
        null = ss[diff_case]
        res["encoders"][name] = {
            "path": ENCODERS[name],
            "auc_same_case_vs_different_case_on_quotes": auc(sq[same_case], sq[diff_case]),
            "statement_null": {"n": int(null.size), "mean": float(null.mean()),
                               **{f"p{str(p).rstrip('0').rstrip('.')}": float(np.percentile(null, p))
                                  for p in (50.0, 90.0, 95.0, 99.0, 99.9)},
                               "max": float(null.max())}}
        print(name, json.dumps(res["encoders"][name]), flush=True)
    best = max(res["encoders"], key=lambda k: res["encoders"][k]["auc_same_case_vs_different_case_on_quotes"])
    res["encoder"] = best
    # The similarity cutoff. Pairs that are unrelated by construction, pooled over the
    # fourteen first runs with equal weight per run, so a run with many findings does not
    # set the cutoff. One number comes out and every run is scored with it.
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(ENCODERS[best], device="cpu")
    emb = lambda t: m.encode(t, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                             show_progress_bar=False)
    G = emb(states)
    rng = np.random.default_rng(SEED)
    per_run, pooled = {}, []
    for arm, group, rel in L.FIRST_RUNS:
        F = [f for f in L.load_findings(L.EXP_V4 / rel) if f["service"] in services]
        null = (emb([L.f_claim(f) for f in F]) @ G.T)[cross_service_mask(F, pts)]
        per_run[Path(rel).name] = {"arm": arm, "group": group, "n_findings": len(F), "n_pairs": int(null.size),
                                   "mean": float(null.mean()), "p95": float(np.percentile(null, 95)),
                                   "p99": float(np.percentile(null, 99)), "p99.9": float(np.percentile(null, 99.9))}
        pooled.append(rng.choice(null, size=NULL_SAMPLE_PER_RUN, replace=null.size < NULL_SAMPLE_PER_RUN))
        print(Path(rel).name, json.dumps(per_run[Path(rel).name]), flush=True)
    pooled = np.concatenate(pooled)
    res["null_percentile"] = NULL_PERCENTILE
    res["similarity_null"] = {
        "what": "cosine(finding title + explanation, point statement + case title) over pairs of different services whose case "
                "does not occur in the finding's service; equal-size sample per run",
        "sample_per_run": NULL_SAMPLE_PER_RUN, "seed": SEED, "n": int(pooled.size),
        "mean": float(pooled.mean()), "p50": float(np.percentile(pooled, 50)),
        "p95": float(np.percentile(pooled, 95)), "p99": float(np.percentile(pooled, 99)),
        "p99.9": float(np.percentile(pooled, 99.9)), "per_run": per_run}
    res["similarity_cutoff"] = float(np.percentile(pooled, NULL_PERCENTILE))
    res["nli_model"] = {"repo": NLI_REPO, "revision": NLI_REVISION, "path": NLI_MODEL,
                        "decision": "argmax label == entailment, for premise = finding title or premise = finding quote"}
    res["min_span_overlap"] = L.MIN_SPAN_OVERLAP
    res["min_overlap_chars"] = L.MIN_OVERLAP_CHARS
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"encoder {best}; similarity cutoff {res['similarity_cutoff']:.4f}; wrote {args.out}")
    return 0


# --------------------------------------------------------------------------------------
# match
# --------------------------------------------------------------------------------------
def scraped_root(run: Path) -> Path:
    m = re.search(r"^\s*scraped_docs_dir:\s*(\S+)", (run / "config.resolved.yaml").read_text(), re.M)
    if not m:
        raise SystemExit(f"no scraped_docs_dir in {run}/config.resolved.yaml")
    p = Path(m.group(1))
    return p if p.is_absolute() else REPO / p


def short(s: object, n: int = 420) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def span_str(sp: L.Span | None, docs: dict) -> str:
    """`doc_id:start-end` in the coordinates of the file on disk."""
    if sp is None:
        return ""
    m = docs[sp.doc_id]["map"]
    a = m[sp.start]
    b = m[min(sp.end, len(m)) - 1] + 1
    return f"{sp.doc_id}:{a}-{b}"


def build_records(F: list[dict], P: list[dict], docs: dict, cal: dict, args) -> tuple[list[dict], dict]:
    cut = float(cal["similarity_cutoff"])
    enc = cal["encoder"]
    # criterion 4 and 6: one encoder, the finding's title against every point statement
    E = encode(enc, [L.f_claim(f) for f in F] + [L.p_claim(p) for p in P])
    S = E[:len(F)] @ E[len(F):].T                                    # finding x point
    # criterion 7: rank of the point's claim among the distinct claims of the evaluation set
    claims = sorted({L.p_claim(p) for p in P})
    first = {c: next(j for j, p in enumerate(P) if L.p_claim(p) == c) for c in claims}
    U = S[:, [first[c] for c in claims]]
    c_of = [claims.index(L.p_claim(p)) for p in P]

    by_svc: dict[str, list[int]] = collections.defaultdict(list)
    for j, p in enumerate(P):
        by_svc[p["service"]].append(j)
    pair_ij = [(i, j) for i, f in enumerate(F) for j in by_svc.get(f["service"], [])]
    f_by_svc: dict[str, list[int]] = collections.defaultdict(list)
    for i, f in enumerate(F):
        f_by_svc[f["service"]].append(i)

    def mutual(fi: list[int], pj: list[int]) -> set[tuple[int, int]]:
        """Pairs that are each other's most similar partner inside one block."""
        if not fi or not pj:
            return set()
        B = S[np.ix_(fi, pj)]
        bp, bf = B.argmax(axis=1), B.argmax(axis=0)
        return {(fi[a], pj[int(bp[a])]) for a in range(len(fi)) if bf[bp[a]] == a}

    closest: set[tuple[int, int]] = set()
    for svc, pj in by_svc.items():
        closest |= mutual(f_by_svc.get(svc, []), pj)

    # label-free check: pairs that are unrelated by construction
    rng = np.random.default_rng(SEED)
    mask = cross_service_mask(F, P)
    null_ij = []
    for i in range(len(F)):
        cand = np.flatnonzero(mask[i])
        if len(cand):
            pick = rng.choice(cand, size=min(NULL_CHECK_PER_FINDING, len(cand)), replace=False)
            null_ij += [(i, int(j)) for j in sorted(pick)]

    every = pair_ij + null_ij
    pt = nli([(F[i]["title"], P[j]["summary"]) for i, j in every])     # the claim entails the statement
    pq = nli([(F[i]["quote"] or F[i]["title"], P[j]["summary"]) for i, j in every])
    lt = [NLI_LABELS[k] for k in pt.argmax(axis=1)]
    lq = [NLI_LABELS[k] for k in pq.argmax(axis=1)]

    recs = []
    for n, (i, j) in enumerate(pair_ij):
        f, p = F[i], P[j]
        so = L.span_overlap(f["spans"], p["spans"])
        sim = float(S[i, j])
        doc = so["f_span"].doc_id if so["f_span"] is not None else ""
        d = L.decide(overlap_frac=so["overlap_frac"], overlap_frac_longer=so["overlap_frac_longer"],
                     overlap_chars=so["overlap_chars"], same_doc=so["same_doc"], gap_chars=so["gap_chars"],
                     f_located=bool(f["spans"]), p_located=bool(p["spans"]),
                     sim=sim, sim_cutoff=cut, entail_title=lt[n] == "entailment",
                     entail_quote=lq[n] == "entailment", mutual_best=(i, j) in closest, doc=doc)
        recs.append({
            "service": f["service"], "finding_id": f["finding_id"], "point_id": p["point_id"],
            "decision": "match" if d["match"] else "no match", "tier": d["tier"],
            "reason_code": d["reason_code"], "reason": d["reason"],
            "passed": d["passed"], "failed": d["failed"], "n_evidence": d["n_evidence"],
            "same_document": so["same_doc"], "finding_located": bool(f["spans"]),
            "point_located": bool(p["spans"]),
            "overlap_chars": so["overlap_chars"], "overlap_frac": round(so["overlap_frac"], 4),
            "overlap_frac_longer": round(so["overlap_frac_longer"], 4), "gap_chars": so["gap_chars"],
            "pass_contained_passage": d["pass_contained_passage"], "pass_same_passage": d["pass_same_passage"],
            "similarity": round(sim, 4), "similarity_cutoff": round(cut, 4),
            "pass_similarity": d["pass_similarity"],
            "nli_title_label": lt[n], "nli_title_p_entailment": round(float(pt[n, 1]), 4),
            "nli_quote_label": lq[n], "nli_quote_p_entailment": round(float(pq[n, 1]), 4),
            "pass_entailment": d["pass_entailment"], "pass_closest": d["pass_closest"],
            "case_rank": int((U[i] > U[i, c_of[j]]).sum()) + 1,
            "finding_grade": f["grade"], "point_grade": p["grade"],
            "grades_equal": f["grade"] == p["grade"],
            "point_doc_verdict": p["doc_verdict"],
            "finding_span": span_str(so["f_span"], docs.get(f["service"], {})),
            "point_span": span_str(so["p_span"], docs.get(p["service"], {})),
        })
    k0 = len(pair_ij)
    ns = np.array([S[i, j] >= cut for i, j in null_ij], dtype=bool)
    ne = np.array([lt[k0 + n] == "entailment" or lq[k0 + n] == "entailment" for n in range(len(null_ij))], dtype=bool)
    nc = np.array([lt[k0 + n] == "contradiction" for n in range(len(null_ij))], dtype=bool)
    full_null = S[mask]
    null_check = {
        "what": "pairs unrelated by construction (another service; the point's case does not occur in the "
                "finding's service). The quotes cannot overlap.",
        "n_pairs": len(null_ij), "per_finding": NULL_CHECK_PER_FINDING, "seed": SEED,
        "pass_similarity": float(ns.mean()) if len(ns) else None,
        "pass_entailment": float(ne.mean()) if len(ne) else None,
        "pass_similarity_and_entailment": float((ns & ne).mean()) if len(ns) else None,
        "contradiction_label_rate_title": float(nc.mean()) if len(nc) else None,
        "pass_similarity_all_unrelated_pairs": float((full_null >= cut).mean()) if full_null.size else None,
        "n_all_unrelated_pairs": int(full_null.size),
        "own_p99_all_unrelated_pairs": float(np.percentile(full_null, 99)) if full_null.size else None,
    }
    # Service swap: the findings of each service are scored against the points of the next
    # service in alphabetical order, with the full rule. Nothing can share a passage, so
    # only the meaning route can fire. Services share practices, so these matches are not
    # all accidents; the share says how much a claim-level match owes to the document.
    svcs = sorted(by_svc)
    swap_cand, n_swap_pts, n_swap_pairs = [], 0, 0
    for k, svc in enumerate(svcs):
        fi = f_by_svc.get(svc, [])
        pj = by_svc[svcs[(k + 1) % len(svcs)]]
        if not fi:
            continue
        n_swap_pts += len(pj)
        n_swap_pairs += len(fi) * len(pj)
        swap_cand += [(i, j) for i, j in sorted(mutual(fi, pj)) if S[i, j] >= cut]
    st = nli([(F[i]["title"], P[j]["summary"]) for i, j in swap_cand])
    sq = nli([(F[i]["quote"] or F[i]["title"], P[j]["summary"]) for i, j in swap_cand])
    hit = [(i, j) for n, (i, j) in enumerate(swap_cand)
           if NLI_LABELS[st[n].argmax()] == "entailment" or NLI_LABELS[sq[n].argmax()] == "entailment"]
    null_check["service_swap"] = {
        "what": "findings of each service scored against the points of the next service (alphabetical, "
                "cyclic) with the full rule. No passage can be shared, so every match is claim-level only: "
                "it shows how often another service's findings state the same practice",
        "n_points": n_swap_pts, "n_pairs": n_swap_pairs,
        "closest_and_similar_pairs": len(swap_cand), "points_matched": len({j for _, j in hit}),
        "share_points_matched": len({j for _, j in hit}) / n_swap_pts if n_swap_pts else None,
        "examples": [{"finding": F[i]["title"], "finding_service": F[i]["service"],
                      "point": P[j]["summary"], "point_service": P[j]["service"],
                      "similarity": round(float(S[i, j]), 4)} for i, j in hit[:5]],
    }
    return recs, null_check


def agreement(pairs: list[dict]) -> dict:
    n = len(pairs)
    if not n:
        return {"n": 0, "exact": None, "coarse": None, "kappa_coarse": None}
    fg, pg = [r["finding_grade"] for r in pairs], [r["point_grade"] for r in pairs]
    cf, cp = [L.COARSE.get(x) for x in fg], [L.COARSE.get(x) for x in pg]
    return {"n": n, "exact": sum(a == b for a, b in zip(fg, pg)) / n,
            "coarse": sum(a == b for a, b in zip(cf, cp)) / n,
            "majority_baseline": max(collections.Counter(pg).values()) / n,
            "kappa_coarse": L.kappa(cf, cp)}


def summarise(run: Path, F, P, recs, null_check, cal, extra: dict) -> dict:
    matches = [r for r in recs if r["decision"] == "match"]
    o2o = L.one_to_one(matches)
    live = {p["point_id"] for p in P if p["doc_verdict"] not in L.UNCOMPARABLE}

    def view(ms: list[dict]) -> dict:
        pts = {r["point_id"] for r in ms}
        fs = {r["finding_id"] for r in ms}
        t1 = [r for r in ms if r["tier"] == 1 and r["point_id"] in live]
        return {"n_pairs": len(ms), "points_covered": len(pts),
                "coverage_all_points": len(pts) / len(P) if P else None,
                "points_covered_present": len(pts & live),
                "coverage_present_points": len(pts & live) / len(live) if live else None,
                "findings_matched": len(fs),
                "share_findings_matched": len(fs) / len(F) if F else None,
                "pairs_by_tier": dict(sorted(collections.Counter(str(r["tier"]) for r in ms).items())),
                "pairs_by_reason": dict(sorted(collections.Counter(r["reason_code"] for r in ms).items())),
                "points_by_best_tier": dict(sorted(collections.Counter(
                    str(min(r["tier"] for r in ms if r["point_id"] == q)) for q in pts).items())),
                "same_passage_pairs_present": len(t1),
                "grade_agreement_same_passage": agreement(t1),
                "grade_agreement_all": agreement([r for r in ms if r["point_id"] in live]),
                }

    cov_pts = collections.Counter(r["finding_id"] for r in matches)
    passage_any = {r["point_id"] for r in recs if r["pass_contained_passage"]}
    one_meaning = {r["point_id"] for r in recs if r["pass_similarity"] or r["pass_entailment"]}
    both_meaning = {r["point_id"] for r in recs if r["pass_similarity"] and r["pass_entailment"]}
    any2 = {r["point_id"] for r in matches}
    return {
        "run": run.name, "rule_version": L.RULE_VERSION,
        "calibration_file": str(extra["calibration"]), "calibration_sha256": sha(extra["calibration"]),
        "encoder": cal["encoder"], "similarity_cutoff": cal["similarity_cutoff"],
        "nli_model": f"{NLI_REPO}@{NLI_REVISION}",
        "min_span_overlap": L.MIN_SPAN_OVERLAP, "min_overlap_chars": L.MIN_OVERLAP_CHARS,
        **extra["fixed"],
        "n_findings": len(F), "n_points": len(P), "n_points_present": len(live),
        "n_pairs_considered": len(recs),
        "findings_located": sum(bool(f["spans"]) for f in F),
        "points_located": sum(bool(p["spans"]) for p in P),
        "points_with_quote": sum(p["has_quote"] for p in P),
        "many_to_one": view(matches), "one_to_one": view(o2o),
        "criteria_pass_counts_all_pairs": {
            k: sum(bool(r[k]) for r in recs) for k in ("same_document", "pass_contained_passage",
                                                       "pass_same_passage", "pass_similarity", "pass_entailment", "pass_closest")},
        "all_pairs_by_reason": dict(sorted(collections.Counter(r["reason_code"] for r in recs).items())),
        "max_points_matched_by_one_finding": max(cov_pts.values()) if cov_pts else 0,
        "findings_matching_more_than_3_points": sum(v > 3 for v in cov_pts.values()),
        "sensitivity": {
            "what": "present points covered under other rules, for reading only",
            "tier1_only": len({r["point_id"] for r in matches if r["tier"] == 1} & live),
            "same_passage_only": len({r["point_id"] for r in matches if r["pass_same_passage"]} & live),
            "contained_passage_alone_counts": len((any2 | passage_any) & live),
            "similarity_and_entailment_without_closest": len((any2 | both_meaning) & live),
            "one_meaning_check_alone_counts": len((any2 | one_meaning) & live),
            "all_three_required": len({r["point_id"] for r in matches if r["n_evidence"] == 3} & live),
        },
        "null_check": null_check,
    }


def write_service_pages(out: Path, F, P, recs, docs, rule_text: str = "") -> None:
    d = out / "by_service"
    d.mkdir(parents=True, exist_ok=True)
    by_p: dict[int, list[dict]] = collections.defaultdict(list)
    by_f: dict[str, list[dict]] = collections.defaultdict(list)
    for r in recs:
        by_p[r["point_id"]].append(r)
        by_f[r["finding_id"]].append(r)
    Fi = {f["finding_id"]: f for f in F}
    Pi = {p["point_id"]: p for p in P}

    def crit(r: dict) -> str:
        yn = lambda b: "pass" if b else "fail"
        return (f"same document: {'yes' if r['same_document'] else 'no'} | "
                f"passage: {r['overlap_chars']} chars, {round(100 * r['overlap_frac'])}% of shorter "
                f"(contained: {yn(r['pass_contained_passage'])}), {round(100 * r['overlap_frac_longer'])}% of longer "
                f"(same: {yn(r['pass_same_passage'])}) | "
                f"similarity: {r['similarity']:.2f} vs {r['similarity_cutoff']:.2f} ({yn(r['pass_similarity'])}) | "
                f"entailment: title {r['nli_title_label']}, quote {r['nli_quote_label']} ({yn(r['pass_entailment'])}) | "
                f"closest partners: {'yes' if r['pass_closest'] else 'no'} | "
                f"case rank: {r['case_rank']} | grades: finding {r['finding_grade']}, point {r['point_grade']}")

    def fblock(r: dict, lead: str) -> list[str]:
        f = Fi[r["finding_id"]]
        return [f"- {lead} `{f['finding_id']}` [{f['grade']}] **{short(f['title'], 300)}**",
                f"  - Finding quote ({f['doc_id']}): \"{short(f['quote'])}\"",
                f"  - Criteria: {crit(r)}",
                f"  - Decision: **{r['decision']}**, `{r['reason_code']}`. {r['reason']}"]

    for svc in sorted({p["service"] for p in P} | {f["service"] for f in F}):
        pts = [p for p in P if p["service"] == svc]
        fs = [f for f in F if f["service"] == svc]
        matched_p = [p for p in pts if any(r["decision"] == "match" for r in by_p[p["point_id"]])]
        unmatched_p = [p for p in pts if p not in matched_p]
        matched_f = {r["finding_id"] for p in pts for r in by_p[p["point_id"]] if r["decision"] == "match"}
        lines = [f"# {svc}", "",
                 f"Points: {len(pts)}. Findings: {len(fs)}. Points matched: {len(matched_p)}. "
                 f"Findings that match a point: {len(matched_f)}.", "",
                 "Each pair shows every criterion, whether it passed, the decision, and the reason. "
                 + (rule_text or RULE_TEXT), "",
                 "## 1. Points with their matched findings", ""]

        def phead(p: dict) -> list[str]:
            loc = "; ".join(sorted({s.doc_id for s in p["spans"]})) or "not located"
            return [f"### Point {p['point_id']} [{p['grade']}] {short(p['summary'], 300)}", "",
                    f"- ToS;DR case: {short(p['case_title'], 200)} (case {p['case_id']}). "
                    f"Quote in documents: {p['doc_verdict']}. Located in: {loc}.",
                    f"- Point quote: \"{short(p['quote'] or p['text'])}\"", ""]

        for p in matched_p:
            lines += phead(p)
            ms = sorted((r for r in by_p[p["point_id"]] if r["decision"] == "match"), key=L.rank_key)
            for k, r in enumerate(ms[:5]):
                lines += fblock(r, f"Matched finding {k + 1} of {len(ms)}:")
            if len(ms) > 5:
                lines.append(f"- {len(ms) - 5} more matched findings are in `matches.csv`.")
            lines.append("")
        lines += ["## 2. Points with no matched finding", ""]
        for p in unmatched_p:
            lines += phead(p)
            rs = sorted(by_p[p["point_id"]], key=L.rank_key)
            if not rs:
                lines += ["- No finding exists for this service.", ""]
                continue
            lines += fblock(rs[0], "Nearest finding:")
            lines += [f"  - Failed criteria: {rs[0]['failed'] or 'none'}.", ""]
        lines += ["## 3. Findings that match no point", ""]
        for f in fs:
            if f["finding_id"] in matched_f:
                continue
            rs = sorted(by_f[f["finding_id"]], key=L.rank_key)
            lines += [f"- `{f['finding_id']}` [{f['grade']}] **{short(f['title'], 300)}**",
                      f"  - Finding quote ({f['doc_id']}): \"{short(f['quote'], 300)}\""]
            if rs:
                r, p = rs[0], Pi[rs[0]["point_id"]]
                lines += [f"  - Nearest point {p['point_id']} [{p['grade']}]: {short(p['summary'], 200)}",
                          f"  - Criteria: {crit(r)}",
                          f"  - `{r['reason_code']}`. Failed criteria: {r['failed'] or 'none'}. {r['reason']}"]
            else:
                lines.append("  - This service has no points.")
        name = re.sub(r"[^a-z0-9]+", "_", svc).strip("_") + ".md"
        (d / name).write_text("\n".join(lines) + "\n")


RULE_TEXT = ("Rule: same passage; or contained passage with similarity or entailment; or similarity with "
             "entailment between closest partners.")


def write_outputs(out: Path, F, P, recs, summary: dict, docs, rule_text: str = RULE_TEXT) -> None:
    """Every per-run file. Shared by rule versions so the record format stays the same."""
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    Fi = {f["finding_id"]: f for f in F}
    Pi = {p["point_id"]: p for p in P}
    o2o = {(r["finding_id"], r["point_id"]) for r in L.one_to_one([r for r in recs if r["decision"] == "match"])}

    def full(r: dict) -> dict:
        f, p = Fi[r["finding_id"]], Pi[r["point_id"]]
        return {**{k: v for k, v in r.items() if not k.startswith("_")},
                "in_one_to_one": (r["finding_id"], r["point_id"]) in o2o,
                "finding_title": f["title"], "finding_quote": f["quote"], "finding_doc": f["doc_id"],
                "finding_n_quotes": len(f["quote_set"]),
                "point_statement": p["summary"], "point_case_id": p["case_id"],
                "point_case_title": p["case_title"], "point_quote": p["quote"] or p["text"]}

    pd.DataFrame(recs).to_csv(out / "pairs_all.csv.gz", index=False)
    pd.DataFrame([full(r) for r in recs if r["decision"] == "match"]).to_csv(out / "matches.csv", index=False)
    by_p: dict = collections.defaultdict(list)
    by_f: dict = collections.defaultdict(list)
    for r in recs:
        by_p[r["point_id"]].append(r)
        by_f[r["finding_id"]].append(r)
    up, uf = [], []
    for p in P:
        rs = sorted(by_p[p["point_id"]], key=L.rank_key)
        if any(r["decision"] == "match" for r in rs):
            continue
        base = {"service": p["service"], "point_id": p["point_id"], "point_grade": p["grade"],
                "point_statement": p["summary"], "point_case_id": p["case_id"],
                "point_quote": p["quote"] or p["text"], "point_doc_verdict": p["doc_verdict"],
                "point_located": bool(p["spans"])}
        up.append({**base, **({"nearest": "none", "reason_code": "N_NO_FINDINGS_IN_SERVICE",
                               "reason": "The arm produced no finding for this service."}
                              if not rs else {"nearest": "finding", **full(rs[0])})})
    for f in F:
        rs = sorted(by_f[f["finding_id"]], key=L.rank_key)
        if any(r["decision"] == "match" for r in rs):
            continue
        base = {"service": f["service"], "finding_id": f["finding_id"], "finding_grade": f["grade"],
                "finding_title": f["title"], "finding_quote": f["quote"], "finding_doc": f["doc_id"],
                "finding_located": bool(f["spans"])}
        uf.append({**base, **({"nearest": "none", "reason_code": "N_NO_POINTS_IN_SERVICE",
                               "reason": "The service has no points."}
                              if not rs else {"nearest": "point", **full(rs[0])})})
    pd.DataFrame(up).to_csv(out / "unmatched_points.csv", index=False)
    pd.DataFrame(uf).to_csv(out / "unmatched_findings.csv", index=False)
    summary["unmatched_points_by_nearest_reason"] = dict(sorted(collections.Counter(r["reason_code"] for r in up).items()))
    summary["unmatched_findings_by_nearest_reason"] = dict(sorted(collections.Counter(r["reason_code"] for r in uf).items()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    write_service_pages(out, F, P, recs, docs, rule_text)


def cmd_match(args) -> int:
    import pandas as pd
    run = Path(args.run_dir)
    out = Path(args.out or (run / "gt_match_v2"))
    if out.name == "gt_match":
        raise SystemExit("refusing to write into gt_match/")
    cal_path = Path(args.calibration)
    cal = json.loads(cal_path.read_text())
    if cal.get("rule_version") != L.RULE_VERSION:
        raise SystemExit(f"calibration is for rule {cal.get('rule_version')}, code is {L.RULE_VERSION}")
    F = L.load_findings(run)
    listed = sorted({L.norm_service(s) for s in json.loads(Path(args.services_json).read_text())["services"]})
    outside = sorted({f["service"] for f in F} - set(listed))
    if outside:
        print(f"WARNING: findings of services outside the list are ignored: {outside}")
        F = [f for f in F if f["service"] in set(listed)]
    P = L.load_points(Path(args.split), Path(args.staleness), set(listed))
    no_findings = sorted(set(listed) - {f["service"] for f in F})
    docs = L.load_documents(Path(args.scraped) if args.scraped else scraped_root(run), set(listed))
    L.locate_all(F, P, docs)
    print(f"{run.name}: {len(F)} findings, {len(P)} points, {len(listed)} services; "
          f"located {sum(bool(f['spans']) for f in F)} findings, {sum(bool(p['spans']) for p in P)} points",
          flush=True)
    recs, null_check = build_records(F, P, docs, cal, args)
    fixed = {"services_json": str(args.services_json), "n_services": len(listed),
             "services_without_findings": no_findings,
             "split": str(args.split), "staleness": str(args.staleness)}
    summary = summarise(run, F, P, recs, null_check, cal, {"calibration": cal_path, "fixed": fixed})

    write_outputs(out, F, P, recs, summary, docs)
    m, o = summary["many_to_one"], summary["one_to_one"]
    print(f"  points covered (present) {m['points_covered_present']}/{summary['n_points_present']} "
          f"= {m['coverage_present_points']:.1%}; findings matched many-to-one {m['share_findings_matched']:.1%}, "
          f"one-to-one {o['share_findings_matched']:.1%}; points matched under service swap {null_check['service_swap']['share_points_matched']:.2%}")
    print(f"  written to {out}/")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "match"):
        p = sub.add_parser(name)
        p.add_argument("--split", default=str(V4 / "test.parquet"))
        p.add_argument("--staleness", default=str(V4 / "gt_staleness.csv"))
        p.add_argument("--services-json", default=str(V4 / "services.json"))
        if name == "calibrate":
            p.add_argument("--out", default=str(CALIBRATION))
        else:
            p.add_argument("--run-dir", required=True)
            p.add_argument("--calibration", default=str(CALIBRATION))
            p.add_argument("--scraped", default=None, help="default: the run's scraped_docs_dir")
            p.add_argument("--out", default=None, help="default: <run>/gt_match_v2")
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return cmd_calibrate(args) if args.cmd == "calibrate" else cmd_match(args)


if __name__ == "__main__":
    raise SystemExit(main())
