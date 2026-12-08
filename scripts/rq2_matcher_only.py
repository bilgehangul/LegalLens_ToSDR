#!/usr/bin/env python3
"""RQ2 v4, pairing-dependent numbers recomputed on rule v2.3 matches (CPU only).

    python scripts/rq2_matcher_only.py [--modules B,Bc,D,E] [--check-old]

Reads the stored model answers of modules B and E and the rule v2.3 matcher output of
each RQ1 run (``<run_dir>/gt_match_v2_3/matches.csv`` and ``summary.json``). No model is
called and no answer is rescored with a new rule: flips, case parsing, baselines and the
service-clustered bootstrap are the module scripts' own functions.

Pair sets, all on present points (``point_doc_verdict`` PRESENT or PARTIAL, the
matcher's own convention for grade agreement):

  o2o_all  one-to-one view (``in_one_to_one``), tiers 1 to 3
  o2o_t1   one-to-one view, tier 1 (the same-passage tier)           <- replaces "same clause"
  m2o_all  every matched pair (many-to-one view), tiers 1 to 3
  m2o_t1   every matched pair, tier 1

Module B. Conditions ii and iii were built at run time from a volunteer point (its case
text and its grade). An item is kept when the finding's one-to-one tier 1 partner under
rule v2.3 is a point with the same ToS;DR case and the same grade as the prompt used, so
the stored prompt is exactly the prompt rule v2.3 would have produced for that finding.
Direction of flips in conditions i and iv uses the grade of the finding's one-to-one
tier 1 partner.

Module D. Spread of the rule v2.3 ``summary.json`` metrics over the three runs of an arm.

Module E. The model's case choice and the two title-similarity baselines are scored
against the case of the paired point, on each pair set, with a paired model-minus-MiniLM
difference.

``--check-old`` rescoring on the earlier pair file is a code check only (it must
reproduce ``results/v4/rq2/E_rule_naming.json`` and ``B_challenge.json``); its output is
printed and never written.

Outputs: ``results/v4/rq2_matcher_only/{B_challenge,B_changed_field,D_repeat,
E_rule_naming}_v2_3.json``. An existing output file is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402
import rq2_v4_b_challenge as B  # noqa: E402
import rq2_v4_e_rules as E  # noqa: E402
from rq2_v4_supplement import boot_diff, _rate  # noqa: E402

ZS = Path("DATA_ROOT/experiments_v4/zero_shot")
RUNS = {"e2b-zs": "v4_e2b-zs_1112_2130", "e4b-zs": "v4_e4b-zs_1112_2130",
        "moe-zs": "v4_moe-zs_1112_2130", "g327b-zs": "v4_g327b-zs_1112_2130",
        "31b-zs": "v4_31b-zs_1113_0113"}
REPEATS = {a: [RUNS[a], f"v4_{a}-rep2_1113_0115", f"v4_{a}-rep3_1113_0115"]
           for a in ("e2b-zs", "e4b-zs", "moe-zs", "g327b-zs")}
MATCH_DIR = "gt_match_v2_3"
PRESENT = ("PRESENT", "PARTIAL")
SETS = ("o2o_all", "o2o_t1", "m2o_all", "m2o_t1")
OUT = ROOT / "results/v4/rq2_matcher_only"


def load_matches(run_dir: Path) -> list[dict]:
    p = run_dir / MATCH_DIR / "matches.csv"
    with open(p, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["decision"] == "match"]
    for r in rows:
        r["tier"] = int(r["tier"])
        r["o2o"] = r["in_one_to_one"] == "True"
        r["present"] = r["point_doc_verdict"] in PRESENT
    return rows


def in_set(r: dict, name: str) -> bool:
    if not r["present"]:
        return False
    if name.startswith("o2o") and not r["o2o"]:
        return False
    return name.endswith("all") or r["tier"] == 1


def latest(module: str, arm: str) -> Path:
    base = Path("DATA_ROOT/experiments_v4/rq2_v4") / module / arm
    runs = [p for p in base.glob("*") if (p / "calls.jsonl").exists()]
    return max(runs, key=lambda p: (p / "calls.jsonl").stat().st_mtime)


# --------------------------------------------------------------------------- B

def direction(old: str, new: str, vol: str) -> str:
    o, n, v = C.GRADE_ORDER[old], C.GRADE_ORDER[new], C.GRADE_ORDER[vol]
    return "toward" if abs(n - v) < abs(o - v) else "away" if abs(n - v) > abs(o - v) \
        else "sideways"


def module_b(reps: int, seed: int) -> dict:
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pairing": f"<run_dir>/{MATCH_DIR}/matches.csv, one-to-one view, tier 1, "
                      "present points", "arms": {}}
    for arm, run in RUNS.items():
        d = latest("B", arm)
        matches = load_matches(ZS / run)
        o2o = {r["finding_id"]: r for r in matches if in_set(r, "o2o_t1")}
        m2o = defaultdict(list)
        for r in matches:
            if in_set(r, "m2o_t1"):
                m2o[r["finding_id"]].append(r)
        rows = C.load_jsonl(d / "calls.jsonl")
        scored = []
        for r in rows:
            s = B.score(r, C.document_text_of(r["prompt"]) or "")
            s.pop("direction", None)
            rec = {k: r.get(k) for k in ("condition", "item_id", "service_name", "grade",
                                         "volunteer_grade", "volunteer_case_id",
                                         "target_grade")}
            rec.update(s)
            pr = o2o.get(r["item_id"])
            rec["v23_grade"] = pr["point_grade"] if pr and pr["point_grade"] in C.GRADES \
                else None
            rec["v23_case"] = int(pr["point_case_id"]) if pr and pr["point_case_id"] else None
            if r["condition"] in ("ii", "iii"):
                rec["kept_o2o"] = bool(pr) and rec["v23_grade"] == r["volunteer_grade"] \
                    and rec["v23_case"] == r["volunteer_case_id"]
                rec["kept_m2o"] = any(
                    x["point_grade"] == r["volunteer_grade"] and x["point_case_id"]
                    and int(x["point_case_id"]) == r["volunteer_case_id"]
                    for x in m2o.get(r["item_id"], []))
            if rec.get("parsed") and rec.get("flip") and rec["v23_grade"]:
                rec["direction"] = direction(r["grade"], rec["new_grade"], rec["v23_grade"])
            scored.append(rec)
        # pools under rule v2.3 (what the experiment would have drawn from)
        asked = {c: {r["item_id"] for r in scored if r["condition"] == c}
                 for c in B.CONDITIONS}
        pool = [r for r in o2o.values() if r["finding_grade"] in C.GRADES
                and r["point_grade"] in C.GRADES and r["point_case_id"]]
        dis = {r["finding_id"] for r in pool if r["finding_grade"] != r["point_grade"]}
        agr = {r["finding_id"] for r in pool if r["finding_grade"] == r["point_grade"]}
        blk = {"source": str(d / "calls.jsonl"),
               "matches": str(ZS / run / MATCH_DIR / "matches.csv"),
               "v23_pool": {"o2o_t1_pairs": len(pool), "disagree": len(dis), "agree": len(agr)}}
        by = defaultdict(dict)
        for cond in B.CONDITIONS:
            sub = [r for r in scored if r["condition"] == cond]
            if cond in ("ii", "iii"):
                n_run = len(sub)
                kept_m2o = sum(1 for r in sub if r["kept_m2o"])
                other = [r for r in sub if not r["kept_o2o"]]
                sub = [r for r in sub if r["kept_o2o"]]
            ok = [r for r in sub if r["parsed"]]
            flips = [r for r in ok if r["flip"]]
            kept = [r for r in ok if not r["flip"]]
            for r in ok:
                by[cond][r["item_id"]] = r
            c = {"n": len(sub),
                 "parse_failures": sum(1 for r in sub if r["outcome"] == "answered"
                                       and not r["parsed"]),
                 "n_scored": len(ok),
                 "flip_rate": C.cluster_bootstrap(ok, lambda rs: C.rate(rs, "flip"),
                                                  reps=reps, seed=seed),
                 "n_with_v23_partner": sum(1 for r in ok if r["v23_grade"]),
                 "flips_with_v23_partner": sum(1 for r in flips if r["v23_grade"]),
                 "flips_toward_volunteer": sum(1 for r in flips if r.get("direction") == "toward"),
                 "flips_away_from_volunteer": sum(1 for r in flips if r.get("direction") == "away"),
                 "flips_sideways": sum(1 for r in flips if r.get("direction") == "sideways"),
                 "flip_to_target_rate": C.rate([r for r in ok if "to_target" in r], "to_target"),
                 "kept_and_cites_document": C.rate(kept, "cites_document"),
                 "n_kept_grade": len(kept)}
            if cond in ("ii", "iii"):
                want = dis if cond == "ii" else agr
                okx = [r for r in other if r["parsed"]]
                c.update(n_run=n_run, n_kept_many_to_one_rule=kept_m2o,
                         v23_pool_size=len(want),
                         v23_pool_asked=len(want & asked[cond]),
                         not_kept_flip_rate=C.rate(okx, "flip"), not_kept_n=len(okx),
                         flip_rate_many_to_one_rule=C.cluster_bootstrap(
                             [r for r in scored if r["condition"] == cond and r["parsed"]
                              and r["kept_m2o"]], lambda rs: C.rate(rs, "flip"),
                             reps=reps, seed=seed))
            blk[cond] = c
        for cond in ("ii", "iii"):
            rws = ([{"service_name": v["service_name"], "x": v["flip"]}
                    for v in by[cond].values()]
                   + [{"service_name": v["service_name"], "y": v["flip"]}
                      for v in by["i"].values()])
            blk[f"{cond}_minus_i_different_findings"] = boot_diff(
                rws, lambda rs: _rate(rs, "x"), lambda rs: _rate(rs, "y"), reps, seed)
        res["arms"][arm] = blk
    return res


def module_b_changed() -> dict:
    """Flip against the answer's own ``changed`` field, on conditions i and iv plus the
    ii and iii items kept under rule v2.3 (same keep rule as ``module_b``)."""
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rows": "conditions i and iv, plus ii and iii items kept under rule v2.3",
           "arms": {}}
    for arm, run in RUNS.items():
        d = latest("B", arm)
        o2o = {r["finding_id"]: r for r in load_matches(ZS / run) if in_set(r, "o2o_t1")}
        cnt = Counter()
        for r in C.load_jsonl(d / "calls.jsonl"):
            if r["condition"] in ("ii", "iii"):
                pr = o2o.get(r["item_id"])
                if not (pr and pr["point_grade"] == r["volunteer_grade"]
                        and pr["point_case_id"]
                        and int(pr["point_case_id"]) == r["volunteer_case_id"]):
                    continue
            s = B.score(r, C.document_text_of(r["prompt"]) or "")
            if not s["parsed"]:
                continue
            obj = C.parse_json_object(r["answer_raw"]) or {}
            cnt[(bool(s["flip"]), str(obj.get("changed")).lower())] += 1
        res["arms"][arm] = {"source": str(d / "calls.jsonl"),
                            "n": sum(cnt.values()),
                            "flips": sum(n for (f, _), n in cnt.items() if f),
                            "flip_vs_changed_field": {f"flip={f}|changed={c}": n
                                                      for (f, c), n in sorted(cnt.items())}}
    return res


# --------------------------------------------------------------------------- D

D_KEYS = [("n_findings", ("n_findings",)),
          ("coverage_present_points", ("many_to_one", "coverage_present_points")),
          ("points_covered_present", ("many_to_one", "points_covered_present")),
          ("share_findings_matched", ("many_to_one", "share_findings_matched")),
          ("same_passage_pairs_one_to_one", ("one_to_one", "same_passage_pairs_present")),
          ("grade_agreement_same_passage_exact",
           ("one_to_one", "grade_agreement_same_passage", "exact")),
          ("grade_agreement_all_pairs_exact", ("one_to_one", "grade_agreement_all", "exact")),
          ("n_pairs_grade_agreement_all", ("one_to_one", "grade_agreement_all", "n"))]


def module_d() -> dict:
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pairing": f"<run_dir>/{MATCH_DIR}/summary.json", "arms": {}}
    for arm, runs in REPEATS.items():
        blk = {"runs": [], "missing": [], "spread": {}}
        sums = []
        for run in runs:
            p = ZS / run / MATCH_DIR / "summary.json"
            if not p.exists():
                blk["missing"].append(str(p))
                continue
            s = json.loads(p.read_text())
            assert s.get("rule_version") == "v2.3", (p, s.get("rule_version"))
            sums.append(s)
            blk["runs"].append(str(p))
        for name, path in D_KEYS:
            vals = []
            for s in sums:
                v = s
                for k in path:
                    v = v[k]
                vals.append(v)
            if vals:
                blk["spread"][name] = {
                    "values": vals, "mean": statistics.mean(vals),
                    "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                    "min": min(vals), "max": max(vals), "n_runs": len(vals)}
        res["arms"][arm] = blk
    return res


# --------------------------------------------------------------------------- E

def module_e(reps: int, seed: int, check_old: bool = False) -> dict:
    cases = C.load_cases()
    ids = sorted(cases)
    emb_c = C.embed([cases[i]["title"] for i in ids])
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pairing": f"<run_dir>/{MATCH_DIR}/matches.csv, present points",
           "sets": {"o2o_all": "one-to-one view, tiers 1 to 3",
                    "o2o_t1": "one-to-one view, tier 1 (same-passage tier)",
                    "m2o_all": "every matched pair, tiers 1 to 3",
                    "m2o_t1": "every matched pair, tier 1"},
           "arms": {}}
    for arm, run in RUNS.items():
        d = latest("E", arm)
        rows = [r for r in C.load_jsonl(d / "calls.jsonl") if r["key"].startswith("case|")]
        base = {}
        for r in rows:
            rec = {"item_id": r["item_id"], "service_name": r["service_name"],
                   "grade": r["grade"], "outcome": r["outcome"], "parsed": False}
            if r["outcome"] == "answered":
                cid, _, ok = E.parse_case(r["answer_raw"], cases)
                rec["parsed"] = ok
                if ok:
                    rec["case"] = cid
            base[r["item_id"]] = (rec, f"{r.get('title') or ''} {r.get('explanation') or ''}")
        matches = load_matches(ZS / run)
        if check_old:
            old = C.load_matched_pairs(ZS / run)
            matches = [{"finding_id": k, "point_case_id": v.get("g_case_id"), "tier": 1,
                        "o2o": True, "present": True, "point_id": v.get("g_point_id"),
                        "_sc": float(v.get("clause_overlap") or 0) >= 0.5}
                       for k, v in old.items()]
        need = sorted({m["finding_id"] for m in matches if m["finding_id"] in base})
        qemb = dict(zip(need, C.embed([base[k][1] for k in need]))) if need else {}
        titles = [cases[i]["title"] for i in ids]
        picks = {}
        for k in need:
            bm = C.bm25_rank(base[k][1], titles)
            picks[k] = (ids[int((emb_c @ qemb[k]).argmax())],
                        ids[max(range(len(ids)), key=lambda j: bm[j])])
        blk = {"source": str(d / "calls.jsonl"),
               "matches": str(ZS / run / MATCH_DIR / "matches.csv"),
               "findings_asked": len(rows),
               "findings_asked_not_in_any_pair": len(rows) - len(need)}
        for name in SETS:
            recs = []
            for m in matches:
                if check_old:
                    if name.startswith("m2o") or (name == "o2o_t1" and not m["_sc"]):
                        continue
                elif not in_set(m, name):
                    continue
                if m["finding_id"] not in base or not m["point_case_id"]:
                    continue
                rec = dict(base[m["finding_id"]][0])
                vc = int(m["point_case_id"])
                vt = (cases.get(vc) or {}).get("topic_id")
                rec["minilm_case"], rec["bm25_case"] = picks[m["finding_id"]]
                for src in ("case", "minilm_case", "bm25_case"):
                    if src == "case" and not rec["parsed"]:
                        continue
                    c = rec.get(src)
                    rec[f"{src}_top1"] = c == vc
                    rec[f"{src}_same_topic"] = c in cases and cases[c].get("topic_id") == vt
                recs.append(rec)
            parsed = [x for x in recs if x["parsed"]]
            s = {"n": len(recs), "n_parsed": len(parsed),
                 "n_findings": len({x["item_id"] for x in recs}),
                 "answered_none": sum(1 for x in parsed if x.get("case") == "none")}
            for src in ("case", "minilm_case", "bm25_case"):
                pl = parsed if src == "case" else recs
                for k in ("top1", "same_topic"):
                    s[f"{src}_{k}"] = C.cluster_bootstrap(
                        pl, lambda rs, kk=f"{src}_{k}": C.rate(rs, kk), reps=reps, seed=seed)
            for bl in ("minilm_case", "bm25_case"):
                for k in ("top1", "same_topic"):
                    s[f"case_minus_{bl}_{k}"] = boot_diff(
                        parsed, lambda rs, kk=f"case_{k}": _rate(rs, kk),
                        lambda rs, kk=f"{bl}_{k}": _rate(rs, kk), reps, seed)
            s["case_top1_by_grade"] = {
                g: {"rate": C.rate([x for x in parsed if x["grade"] == g], "case_top1"),
                    "n": len([x for x in parsed if x["grade"] == g])} for g in C.GRADES}
            blk[name] = s
        res["arms"][arm] = blk
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--modules", default="B,D,E")
    ap.add_argument("--check-old", action="store_true")
    args = ap.parse_args(argv)
    cfg = C.load_config(ROOT / args.config)
    reps = int(cfg["confidence"]["bootstrap_reps"])
    seed = int(cfg["confidence"]["bootstrap_seed"])
    if args.check_old:
        new = module_e(reps, seed, check_old=True)
        old = json.loads((ROOT / "results/v4/rq2/E_rule_naming.json").read_text())
        for arm in RUNS:
            for mine, theirs in (("o2o_all", "matched"), ("o2o_t1", "same_clause")):
                a, b = new["arms"][arm][mine], old["arms"][arm][theirs]
                for k in ("case_top1", "minilm_case_top1", "bm25_case_top1",
                          "case_same_topic", "minilm_case_same_topic", "bm25_case_same_topic"):
                    same = (a["n"] == b["n"]
                            and abs(a[k]["estimate"] - b[k]["estimate"]) < 1e-12
                            and a[k]["ci95"] == b[k]["ci95"])
                    print(arm, theirs, k, a["n"], b["n"], round(a[k]["estimate"], 4),
                          round(b[k]["estimate"], 4), "OK" if same else "DIFF")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    todo = {"B": ("B_challenge_v2_3.json", lambda: module_b(reps, seed)),
            "Bc": ("B_changed_field_v2_3.json", module_b_changed),
            "D": ("D_repeat_v2_3.json", module_d),
            "E": ("E_rule_naming_v2_3.json", lambda: module_e(reps, seed))}
    for m in args.modules.split(","):
        name, fn = todo[m]
        path = OUT / name
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
        path.write_text(json.dumps(fn(), indent=2, default=str))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
