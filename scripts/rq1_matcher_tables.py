#!/usr/bin/env python3
"""RQ1 tables from the rule-based matcher alone (rule v2.3).

    python scripts/rq1_matcher_tables.py

Reads, for every run in configs/v4/runs_v4.json, `<run>/gt_match_v2_3/{matches.csv,summary.json,
pairs_all.csv.gz}`, `<run>/findings.jsonl`, `<run>/stage_a_report.json`, and
`<run>/stage_b_report.json`. Loads no model and writes nothing into a run directory.

Writes to results/v4/matcher_only/:

    rq1_arms.json, rq1_arms.csv        one row per arm, every quantity with a 95% interval
    rq1_per_service_coverage.csv       coverage and matched share per arm and service
    rq1_repeats.json, rq1_repeats.csv  the three runs of the four repeated zero-shot arms
    rq1_paired.json, rq1_paired.csv    paired differences between arms
    rq1_null.csv                       label-free checks of the matcher per arm
    rq1_tables.md                      the same numbers as Markdown tables

## Quantities (standard terms only)

    coverage          present points matched by at least one finding / present points
                      (recall against the volunteer-curated record; 697 present points)
    matched share     findings that match at least one point / findings
    exact agreement   matched pairs with the same grade / matched pairs (four grades)
    adverse vs not    matched pairs where both grades are adverse (bad, blocker) or both are not
    Cohen's kappa     on the four grades, and on adverse versus not
    model harsher     matched pairs where the model's grade is more severe than the volunteer's,
                      in the order good < neutral < bad < blocker; model softer is the reverse
    F1                harmonic mean of coverage and matched share. Stored, not a headline.

Matched pairs are the many-to-one matches on present points, as in `summary.json` field
`many_to_one.grade_agreement_all`. A pair whose finding has no parsed grade is left out of the
grade quantities and counted in `pairs_without_parsed_grade`. Unmatched findings are counted and
not evaluated. Present points without a match are counted as missed.

## Intervals

Services are resampled with replacement (25 services, 2,000 draws, seed 20261114). Every
quantity is recomputed from the summed counts of the drawn services. The interval is the 2.5th
to 97.5th percentile. Paired differences use the same draws for both arms.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import matcher_v2_lib as L  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "configs/v4/runs_v4.json"
V4 = Path("data/evaluation_set")
OUT = REPO / "results/v4/matcher_only"
SUB = "gt_match_v2_3"
GRADES = ("good", "neutral", "bad", "blocker")       # ascending severity; rows volunteer, columns model
ADV = [2, 3]
N_BOOT, SEED = 2000, 20261114
FAIL_FLAG = 0.02
APPROACHES = ("zero-shot", "RAG", "FT-ToS;DR", "FT-aug", "FT-aux")
LOCAL = ("e2b", "e4b", "moe", "g327b", "31b")
CI_KEYS = ("coverage", "coverage_tier1", "matched_share", "f1", "exact", "adverse_vs_not", "kappa_four_grades",
           "kappa_adverse_vs_not", "model_harsher", "model_softer", "neutral_graded_adverse", "good_graded_adverse",
           "tier1_exact", "tier1_adverse_vs_not", "share_findings_adverse", "share_findings_neutral",
           "share_findings_good")
PAIR_KEYS = ("coverage", "matched_share", "exact", "adverse_vs_not", "kappa_four_grades")


# --------------------------------------------------------------------------------------
# Counts per service, and quantities from summed counts
# --------------------------------------------------------------------------------------
def services_and_points(split: Path = V4 / "test.parquet", staleness: Path = V4 / "gt_staleness.csv",
                        services_json: Path = V4 / "services.json") -> tuple[list[str], list[dict]]:
    services = sorted({L.norm_service(s) for s in json.loads(Path(services_json).read_text())["services"]})
    return services, L.load_points(Path(split), Path(staleness), set(services))


def run_counts(run_dir: Path, services: list[str], points: list[dict]) -> dict[str, np.ndarray]:
    """Counts per service (leading axis) from one run's v2.3 matches."""
    import pandas as pd
    si = {s: k for k, s in enumerate(services)}
    S = len(services)
    live = {p["point_id"] for p in points if p["doc_verdict"] not in L.UNCOMPARABLE}
    c = {"npres": np.zeros(S), "cov": np.zeros(S), "cov_t1": np.zeros(S), "nf": np.zeros(S), "mf": np.zeros(S),
         "conf": np.zeros((S, 4, 4)), "conf_t1": np.zeros((S, 4, 4)), "tiers": np.zeros((S, 3)),
         "fgr": np.zeros((S, 5)), "noparse": np.zeros(S), "npairs": np.zeros(S)}
    for p in points:
        if p["point_id"] in live:
            c["npres"][si[p["service"]]] += 1
    for f in L.load_findings(Path(run_dir)):
        if f["service"] not in si:
            continue
        k = si[f["service"]]
        c["nf"][k] += 1
        c["fgr"][k, GRADES.index(f["grade"]) if f["grade"] in GRADES else 4] += 1
    m = pd.read_csv(Path(run_dir) / SUB / "matches.csv")
    m["svc"] = m["service"].map(L.norm_service)
    for svc, g in m.groupby("svc"):
        k = si[svc]
        c["mf"][k] = g["finding_id"].nunique()
        gl = g[g["point_id"].isin(live)]
        c["cov"][k] = gl["point_id"].nunique()
        c["cov_t1"][k] = gl.loc[gl["tier"] == 1, "point_id"].nunique()
        c["npairs"][k] = len(gl)
        for pg, fg, tier in zip(gl["point_grade"], gl["finding_grade"], gl["tier"]):
            c["tiers"][k, int(tier) - 1] += 1
            if pg not in GRADES or fg not in GRADES:
                c["noparse"][k] += 1
                continue
            c["conf"][k, GRADES.index(pg), GRADES.index(fg)] += 1
            if int(tier) == 1:
                c["conf_t1"][k, GRADES.index(pg), GRADES.index(fg)] += 1
    return c


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _kappa(conf: np.ndarray) -> np.ndarray:
    n = conf.sum(axis=(-1, -2))
    po = _div(np.trace(conf, axis1=-2, axis2=-1), n)
    pe = _div((conf.sum(axis=-1) * conf.sum(axis=-2)).sum(axis=-1), n * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), np.nan)


def _binary(conf: np.ndarray) -> np.ndarray:
    """Collapse a 4x4 grade table to adverse versus not (index 1 is adverse)."""
    out = np.zeros(conf.shape[:-2] + (2, 2))
    for i in range(4):
        for j in range(4):
            out[..., int(i in ADV), int(j in ADV)] += conf[..., i, j]
    return out


def quantities(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every reported quantity from summed counts. Arrays may carry a leading draw axis."""
    conf, t1 = c["conf"], c["conf_t1"]
    n, n1 = conf.sum(axis=(-1, -2)), t1.sum(axis=(-1, -2))
    cov, share = _div(c["cov"], c["npres"]), _div(c["mf"], c["nf"])
    b, b1 = _binary(conf), _binary(t1)
    upper = np.triu(np.ones((4, 4)), 1)       # column (model) more severe than row (volunteer)
    nf = c["fgr"].sum(axis=-1)
    return {
        "coverage": cov, "coverage_tier1": _div(c["cov_t1"], c["npres"]), "matched_share": share,
        "f1": _div(2 * cov * share, cov + share),
        "exact": _div(np.trace(conf, axis1=-2, axis2=-1), n),
        "adverse_vs_not": _div(np.trace(b, axis1=-2, axis2=-1), n),
        "kappa_four_grades": _kappa(conf), "kappa_adverse_vs_not": _kappa(b),
        "model_harsher": _div((conf * upper).sum(axis=(-1, -2)), n),
        "model_softer": _div((conf * upper.T).sum(axis=(-1, -2)), n),
        "neutral_graded_adverse": _div(conf[..., 1, ADV].sum(axis=-1), conf[..., 1, :].sum(axis=-1)),
        "good_graded_adverse": _div(conf[..., 0, ADV].sum(axis=-1), conf[..., 0, :].sum(axis=-1)),
        "tier1_exact": _div(np.trace(t1, axis1=-2, axis2=-1), n1),
        "tier1_adverse_vs_not": _div(np.trace(b1, axis1=-2, axis2=-1), n1),
        "share_findings_adverse": _div(c["fgr"][..., ADV].sum(axis=-1), nf),
        "share_findings_neutral": _div(c["fgr"][..., 1], nf),
        "share_findings_good": _div(c["fgr"][..., 0], nf),
    }


def total(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.sum(axis=0) for k, v in c.items()}


def draws(n_services: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """How often each service is drawn, per draw: shape (n_boot, n_services)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_services, np.full(n_services, 1.0 / n_services), size=n_boot).astype(float)


def boot(c: dict[str, np.ndarray], W: np.ndarray) -> dict[str, np.ndarray]:
    return quantities({k: np.tensordot(W, v, axes=(1, 0)) for k, v in c.items()})


def interval(x: np.ndarray) -> list[float | None]:
    x = x[~np.isnan(x)]
    return [None, None] if not x.size else [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def _f(x) -> float | None:
    x = float(x)
    return None if x != x else x


# --------------------------------------------------------------------------------------
# One arm
# --------------------------------------------------------------------------------------
def health(run_dir: Path) -> dict:
    a = json.loads((run_dir / "stage_a_report.json").read_text())
    b = json.loads((run_dir / "stage_b_report.json").read_text())
    docs = int(a["documents"])
    return {"documents": docs, "documents_not_parsed": int(a["parse_failures"]),
            "share_documents_not_parsed": a["parse_failures"] / docs,
            "responses_cut_at_output_cap": int(a["truncated_responses"]),
            "share_responses_cut_at_output_cap": a["truncated_responses"] / docs,
            "output_cap": a.get("output_cap"), "partial_documents": a.get("partial_chunks"),
            "blocked_responses": a.get("blocked_responses"),
            "stage_b_calls": b["calls"]["calls"], "stage_b_calls_cut_at_output_cap": b["calls"].get("truncated"),
            "stage_b_passes_not_parsed": b.get("passes_that_did_not_parse"),
            "flag_more_than_2pct_documents_not_parsed": a["parse_failures"] / docs > FAIL_FLAG,
            "source": "stage_a_report.json (parse_failures, truncated_responses, documents), stage_b_report.json (calls)"}


def null_checks(run_dir: Path) -> dict:
    """Label-free checks stored by the matcher, and the claim route alone on the run's own pairs."""
    import pandas as pd
    s = json.loads((run_dir / SUB / "summary.json").read_text())
    nc = s["null_check"]
    sw = nc["service_swap"]
    pa = pd.read_csv(run_dir / SUB / "pairs_all.csv.gz",
                     usecols=["point_id", "pass_similarity", "pass_entailment", "pass_closest", "decision", "tier"])
    route = pa["pass_similarity"].astype(bool) & pa["pass_entailment"].astype(bool) & pa["pass_closest"].astype(bool)
    own = int(pa.loc[route, "point_id"].nunique())
    m = pa[pa["decision"] == "match"]
    best = m.groupby("point_id")["tier"].min()
    return {
        "swap_points_matched": sw["points_matched"], "swap_n_points": sw["n_points"],
        "swap_share_points_matched": sw["share_points_matched"],
        "swap_n_pairs": sw["n_pairs"],
        "swap_matched_pairs_per_scored_pair_upper": sw["points_matched"] / sw["n_pairs"],
        "unrelated_n_pairs": nc["n_pairs"],
        "unrelated_pass_similarity": nc["pass_similarity"], "unrelated_pass_entailment": nc["pass_entailment"],
        "unrelated_pass_similarity_and_entailment": nc["pass_similarity_and_entailment"],
        "own_service_claim_route_points": own, "own_service_claim_route_share_points": own / s["n_points"],
        "own_service_points_matched_by_claim_route_only": int((best > 1).sum()),
        "own_service_points_matched_tier1": int((best == 1).sum()),
        "n_points": s["n_points"],
        "source": f"{SUB}/summary.json null_check; {SUB}/pairs_all.csv.gz",
    }


def arm_record(run_dir: Path, services: list[str], points: list[dict], W: np.ndarray) -> tuple[dict, dict]:
    c = run_counts(run_dir, services, points)
    t = total(c)
    q = quantities(t)
    bq = boot(c, W)
    conf = t["conf"].astype(int)
    rec = {
        "run_dir": str(run_dir), "run": run_dir.name,
        "n_findings": int(t["nf"]), "n_points_present": int(t["npres"]),
        "points_matched": int(t["cov"]), "points_missed": int(t["npres"] - t["cov"]),
        "points_matched_tier1": int(t["cov_t1"]),
        "findings_matched": int(t["mf"]), "findings_unmatched_not_evaluated": int(t["nf"] - t["mf"]),
        "matched_pairs_present": int(t["npairs"]), "pairs_without_parsed_grade": int(t["noparse"]),
        "graded_pairs": int(conf.sum()), "graded_pairs_tier1": int(t["conf_t1"].sum()),
        "pairs_by_tier": {str(k + 1): int(v) for k, v in enumerate(t["tiers"])},
        "share_pairs_by_tier": {str(k + 1): _f(v / t["tiers"].sum()) if t["tiers"].sum() else None
                                for k, v in enumerate(t["tiers"])},
        "findings_by_grade": {g: int(t["fgr"][k]) for k, g in enumerate(GRADES + ("no parsed grade",))},
        "grade_table": {"rows": "volunteer grade", "columns": "model grade", "order": list(GRADES),
                        "counts": conf.tolist()},
        "volunteer_neutral_pairs": int(conf[1].sum()), "volunteer_good_pairs": int(conf[0].sum()),
        **{k: _f(q[k]) for k in CI_KEYS},
        "ci95": {k: interval(bq[k]) for k in CI_KEYS},
        "health": health(run_dir),
        "null": null_checks(run_dir),
    }
    return rec, c


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def pc(x, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def pci(a: dict, k: str) -> str:
    lo, hi = a["ci95"][k]
    return f"{pc(a[k])} [{100 * lo:.1f}, {100 * hi:.1f}]" if lo is not None else pc(a[k])


def kci(a: dict, k: str) -> str:
    lo, hi = a["ci95"][k]
    return f"{a[k]:.2f} [{lo:.2f}, {hi:.2f}]" if a[k] is not None else "n/a"


def main() -> int:
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(Path(args.registry).read_text())
    services, points = services_and_points()
    W = draws(len(services))
    arms, counts = [], {}
    for a in reg["arms"]:
        rec, c = arm_record(Path(a["run_dir"]), services, points, W)
        arms.append({**{k: a[k] for k in ("arm", "model_key", "model", "approach", "hosting")}, **rec})
        counts[a["arm"]] = c
        print(a["arm"], pc(rec["coverage"]), pc(rec["matched_share"]), pc(rec["exact"]), flush=True)
    by_arm = {a["arm"]: a for a in arms}
    meta = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "script": "scripts/rq1_matcher_tables.py", "registry": str(args.registry), "matcher_outputs": SUB,
            "rule_version": "v2.3", "n_services": len(services), "n_points": len(points),
            "n_points_present": int(sum(p["doc_verdict"] not in L.UNCOMPARABLE for p in points)),
            "n_boot": N_BOOT, "seed": SEED, "resampling_unit": "service", "grade_order": list(GRADES),
            "definitions": __doc__.split("## Quantities (standard terms only)")[1].strip()}
    (out / "rq1_arms.json").write_text(json.dumps({**meta, "arms": arms}, indent=1))

    flat = []
    for a in arms:
        r = {k: a[k] for k in ("arm", "model", "approach", "hosting", "run", "n_findings", "n_points_present",
                               "points_matched", "points_missed", "points_matched_tier1", "findings_matched",
                               "findings_unmatched_not_evaluated", "matched_pairs_present", "graded_pairs",
                               "pairs_without_parsed_grade", "graded_pairs_tier1", "volunteer_neutral_pairs",
                               "volunteer_good_pairs")}
        for k in CI_KEYS:
            r[k] = a[k]
            r[k + "_lo"], r[k + "_hi"] = a["ci95"][k]
        for t in "123":
            r[f"pairs_tier{t}"] = a["pairs_by_tier"][t]
            r[f"share_pairs_tier{t}"] = a["share_pairs_by_tier"][t]
        for i, vg in enumerate(GRADES):
            for j, mg in enumerate(GRADES):
                r[f"n_volunteer_{vg}_model_{mg}"] = a["grade_table"]["counts"][i][j]
        r.update({k: v for k, v in a["health"].items() if k != "source"})
        flat.append(r)
    pd.DataFrame(flat).to_csv(out / "rq1_arms.csv", index=False)
    pd.DataFrame([{"arm": a["arm"], "model": a["model"], "approach": a["approach"],
                   **{k: v for k, v in a["null"].items() if k != "source"}} for a in arms]).to_csv(out / "rq1_null.csv", index=False)

    rows = []
    for a in arms:
        c = counts[a["arm"]]
        for k, svc in enumerate(services):
            rows.append({"arm": a["arm"], "model": a["model"], "approach": a["approach"], "service": svc,
                         "points_present": int(c["npres"][k]), "points_matched": int(c["cov"][k]),
                         "coverage": _f(_div(c["cov"][k], c["npres"][k])),
                         "findings": int(c["nf"][k]), "findings_matched": int(c["mf"][k]),
                         "matched_share": _f(_div(c["mf"][k], c["nf"][k])),
                         "graded_pairs": int(c["conf"][k].sum()), "pairs_same_grade": int(np.trace(c["conf"][k]))})
    pd.DataFrame(rows).to_csv(out / "rq1_per_service_coverage.csv", index=False)

    # ---- B. repeat runs -------------------------------------------------------------------
    rep_keys = ("coverage", "matched_share", "exact", "adverse_vs_not", "n_findings")
    reps = []
    for arm in dict.fromkeys(r["arm"] for r in reg["repeats"]):
        runs = [(1, by_arm[arm]["run_dir"])] + [(r["rep"], r["run_dir"]) for r in reg["repeats"] if r["arm"] == arm]
        vals = []
        for rep, rd in runs:
            t = total(run_counts(Path(rd), services, points))
            q = quantities(t)
            vals.append({"rep": rep, "run": Path(rd).name, "n_findings": int(t["nf"]),
                         "graded_pairs": int(t["conf"].sum()),
                         **{k: _f(q[k]) for k in ("coverage", "matched_share", "exact", "adverse_vs_not")}})
        reps.append({"arm": arm, "model": by_arm[arm]["model"], "runs": vals,
                     **{k: {"min": min(v[k] for v in vals), "max": max(v[k] for v in vals),
                            "range": max(v[k] for v in vals) - min(v[k] for v in vals)} for k in rep_keys}})
    (out / "rq1_repeats.json").write_text(json.dumps({**meta, "repeats": reps}, indent=1))
    pd.DataFrame([{"arm": r["arm"], "model": r["model"], "quantity": k, **r[k],
                   **{f"run{v['rep']}": v[k] for v in r["runs"]}} for r in reps for k in rep_keys]
                 ).to_csv(out / "rq1_repeats.csv", index=False)

    # ---- C. paired differences ------------------------------------------------------------
    bq = {arm: boot(c, W) for arm, c in counts.items()}

    def paired(a: str, b: str, kind: str) -> dict:
        """b minus a, same draws."""
        r = {"comparison": kind, "a": a, "b": b, "a_model": by_arm[a]["model"], "a_approach": by_arm[a]["approach"],
             "b_model": by_arm[b]["model"], "b_approach": by_arm[b]["approach"]}
        for k in PAIR_KEYS:
            d = bq[b][k] - bq[a][k]
            lo, hi = interval(d)
            r[k] = {"a": by_arm[a][k], "b": by_arm[b][k], "diff_b_minus_a": by_arm[b][k] - by_arm[a][k],
                    "ci95": [lo, hi], "interval_excludes_zero": bool(lo is not None and (lo > 0 or hi < 0))}
        return r

    key = {(a["model_key"], a["approach"]): a["arm"] for a in arms}
    pairs = [paired(key[(m, "zero-shot")], key[(m, ap)], "approach vs zero-shot")
             for ap in APPROACHES[1:] for m in LOCAL]
    local = [a["arm"] for a in arms if a["hosting"] == "local"]
    hosted = [a["arm"] for a in arms if a["hosting"] == "hosted"]
    best = {k: max(local, key=lambda x: by_arm[x][k]) for k in PAIR_KEYS}
    best_zs = {k: max((x for x in local if by_arm[x]["approach"] == "zero-shot"), key=lambda x: by_arm[x][k])
               for k in PAIR_KEYS}
    for h in hosted:
        for x in local:
            pairs.append(paired(h, x, "local vs hosted"))
    (out / "rq1_paired.json").write_text(json.dumps({
        **meta, "direction": "difference is b minus a. For 'approach vs zero-shot', a is the zero-shot arm of the same "
                             "model. For 'local vs hosted', a is the hosted arm and b is a local arm.",
        "local_best_by_quantity": best, "local_best_zero_shot_by_quantity": best_zs,
        "local_best_note": "The best local arm is picked per quantity from the same numbers, after seeing them, "
                           "which favors the local side.",
        "pairs": pairs}, indent=1))
    pd.DataFrame([{**{k: v for k, v in p.items() if k not in PAIR_KEYS},
                   **{f"{k}_{x}": (p[k][x] if x != "ci95" else None) for k in PAIR_KEYS for x in ("a", "b", "diff_b_minus_a")},
                   **{f"{k}_lo": p[k]["ci95"][0] for k in PAIR_KEYS}, **{f"{k}_hi": p[k]["ci95"][1] for k in PAIR_KEYS},
                   **{f"{k}_excludes_zero": p[k]["interval_excludes_zero"] for k in PAIR_KEYS}} for p in pairs]
                 ).to_csv(out / "rq1_paired.csv", index=False)

    # ---- Markdown ------------------------------------------------------------------------
    T = ["<!-- written by scripts/rq1_matcher_tables.py; source results/v4/matcher_only/rq1_arms.json -->", "",
         "### Table 1. Coverage and matched share", "",
         "| Model | Approach | Findings | Points matched of 697 | Coverage [95%] | Coverage, tier 1 only | Points missed | "
         "Findings matched | Matched share [95%] | Findings not evaluated |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        T.append(f"| {a['model']} | {a['approach']} | {a['n_findings']} | {a['points_matched']} | {pci(a, 'coverage')} | "
                 f"{pc(a['coverage_tier1'])} | {a['points_missed']} | {a['findings_matched']} | {pci(a, 'matched_share')} | "
                 f"{a['findings_unmatched_not_evaluated']} |")
    T += ["", "### Table 2. Grades on matched pairs", "",
          "| Model | Approach | Pairs | Same grade [95%] | Adverse vs not [95%] | Kappa, four grades [95%] | Kappa, adverse vs not | "
          "Model harsher | Model softer | Volunteer-neutral graded adverse | Volunteer-good graded adverse | Same grade, tier 1 (pairs) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        T.append(f"| {a['model']} | {a['approach']} | {a['graded_pairs']} | {pci(a, 'exact')} | {pci(a, 'adverse_vs_not')} | "
                 f"{kci(a, 'kappa_four_grades')} | {a['kappa_adverse_vs_not']:.2f} | {pc(a['model_harsher'])} | {pc(a['model_softer'])} | "
                 f"{pci(a, 'neutral_graded_adverse')} of {a['volunteer_neutral_pairs']} | "
                 f"{pci(a, 'good_graded_adverse')} of {a['volunteer_good_pairs']} | "
                 f"{pc(a['tier1_exact'])} ({a['graded_pairs_tier1']}) |")
    T += ["", "### Table 3. Grades of all findings, matcher tiers, and run health", "",
          "| Model | Approach | Findings adverse | neutral | good | Pairs tier 1 | tier 2 | tier 3 | Documents not parsed of 73 | "
          "Responses cut at the output cap of 73 | Flag (more than 2% not parsed) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        h, s = a["health"], a["share_pairs_by_tier"]
        T.append(f"| {a['model']} | {a['approach']} | {pc(a['share_findings_adverse'])} | {pc(a['share_findings_neutral'])} | "
                 f"{pc(a['share_findings_good'])} | {pc(s['1'])} | {pc(s['2'])} | {pc(s['3'])} | {h['documents_not_parsed']} | "
                 f"{h['responses_cut_at_output_cap']} | {'FLAG' if h['flag_more_than_2pct_documents_not_parsed'] else ''} |")
    T += ["", "### Table 4. Grade tables (rows volunteer grade, columns model grade, order good, neutral, bad, blocker)", "",
          "| Model | Approach | good row | neutral row | bad row | blocker row |", "|---|---|---|---|---|---|"]
    for a in arms:
        T.append(f"| {a['model']} | {a['approach']} | " + " | ".join(" ".join(str(x) for x in row) for row in a["grade_table"]["counts"]) + " |")
    T += ["", "### Table 5. Run-to-run variation, three runs of four zero-shot arms", "",
          "| Model | Quantity | Run 1 | Run 2 | Run 3 | Min | Max | Range |", "|---|---|---|---|---|---|---|---|"]
    for r in reps:
        for k, name in (("coverage", "Coverage"), ("matched_share", "Matched share"), ("exact", "Same grade"),
                        ("adverse_vs_not", "Adverse vs not")):
            v = {x["rep"]: x[k] for x in r["runs"]}
            T.append(f"| {r['model']} | {name} | {pc(v[1])} | {pc(v[2])} | {pc(v[3])} | {pc(r[k]['min'])} | {pc(r[k]['max'])} | "
                     f"{100 * r[k]['range']:.1f} points |")
        v = {x["rep"]: x["n_findings"] for x in r["runs"]}
        T.append(f"| {r['model']} | Findings | {v[1]} | {v[2]} | {v[3]} | {r['n_findings']['min']} | {r['n_findings']['max']} | {r['n_findings']['range']} |")

    def dcell(p, k, kappa=False):
        d, (lo, hi) = p[k]["diff_b_minus_a"], p[k]["ci95"]
        s = (f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" if kappa else f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        return s + (" *" if p[k]["interval_excludes_zero"] else "")

    T += ["", "### Table 6. Paired differences against zero-shot, same model (points; * interval excludes zero)", "",
          "| Model | Approach | Coverage | Matched share | Same grade | Adverse vs not | Kappa, four grades |", "|---|---|---|---|---|---|---|"]
    for p in pairs:
        if p["comparison"] == "approach vs zero-shot":
            T.append(f"| {p['b_model']} | {p['b_approach']} | {dcell(p, 'coverage')} | {dcell(p, 'matched_share')} | {dcell(p, 'exact')} | "
                     f"{dcell(p, 'adverse_vs_not')} | {dcell(p, 'kappa_four_grades', True)} |")
    T += ["", "### Table 7. Best local arm against each hosted arm (local minus hosted, points; * interval excludes zero)", "",
          "The best local arm is picked per quantity from Tables 1 and 2, after seeing them, which favors the local side. "
          "The second line of each cell pair uses the best local zero-shot arm.", "",
          "| Hosted arm | Quantity | Best local arm | Local minus hosted | Best local zero-shot arm | Local minus hosted |", "|---|---|---|---|---|---|"]
    idx = {(p["a"], p["b"]): p for p in pairs if p["comparison"] == "local vs hosted"}
    for h in hosted:
        for k, name in (("coverage", "Coverage"), ("matched_share", "Matched share"), ("exact", "Same grade")):
            p1, p2 = idx[(h, best[k])], idx[(h, best_zs[k])]
            T.append(f"| {by_arm[h]['model']} | {name} | {p1['b_model']} {p1['b_approach']} | {dcell(p1, k)} | "
                     f"{p2['b_model']} {p2['b_approach']} | {dcell(p2, k)} |")
    T += ["", "### Table 8. Checks of the matcher that need no labels", "",
          "Swap: the findings of each service are scored against the points of the next service. Unrelated pairs: a finding and "
          "a point of another service whose ToS;DR case does not occur in the finding's service. Own service, claim route: "
          "points with a finding that passes the claim route in the real run, whatever the passage criterion says.", "",
          "| Model | Approach | Swap: points matched of 735 | Swap share | Unrelated pairs passing similarity and entailment | "
          "Own service, claim route: points of 735 | Points matched by tier 1 | Points matched by tiers 2 and 3 only |",
          "|---|---|---|---|---|---|---|---|"]
    for a in arms:
        n = a["null"]
        T.append(f"| {a['model']} | {a['approach']} | {n['swap_points_matched']} | {pc(n['swap_share_points_matched'])} | "
                 f"{pc(n['unrelated_pass_similarity_and_entailment'], 2)} of {n['unrelated_n_pairs']} | "
                 f"{n['own_service_claim_route_points']} ({pc(n['own_service_claim_route_share_points'])}) | "
                 f"{n['own_service_points_matched_tier1']} | {n['own_service_points_matched_by_claim_route_only']} |")
    (out / "rq1_tables.md").write_text("\n".join(T) + "\n")
    print(f"wrote {out}/rq1_arms.json, .csv, rq1_per_service_coverage.csv, rq1_repeats.*, rq1_paired.*, rq1_null.csv, rq1_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
