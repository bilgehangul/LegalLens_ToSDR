#!/usr/bin/env python3
"""RQ2 v4: paired comparisons that the module scripts do not print (CPU only).

    python scripts/rq2_v4_supplement.py [--modules A,B] [--out-json results/v4/rq2/supplement.json]

Nothing here rescores an answer with a new rule. Every score comes from the module's own
scoring function (``rq2_v4_analyze.item_records``, ``rq2_v4_b_challenge.score``). The
script adds only differences between two rates on the same items, with the same
service-clustered percentile bootstrap as the module scripts (2,000 draws, config seed).

  A  model minus control (BM25, MiniLM, cross-model) on the items both answered, for
     "= any", "same span", and "same span strict", per arm and protocol
  B  flip rate of condition i minus condition iv on the same findings; conditions ii and
     iii minus condition i (different findings, services resampled together); direction
     of flips on the grade scale; agreement of the answer's own "changed" field with the
     computed flip
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402

RULES = ("eq_any", "span", "span_strict")


def boot_diff(pairs: list[dict], fa, fb, reps: int, seed: int) -> dict:
    """*pairs* are records with ``service_name``. fa and fb map a list of records to a
    rate. Returns both rates, their difference, and a service-clustered 95% interval."""
    a, b = fa(pairs), fb(pairs)
    groups = defaultdict(list)
    for r in pairs:
        groups[r["service_name"]].append(r)
    keys = sorted(groups)
    out = {"n": len(pairs), "clusters": len(keys), "a": a, "b": b,
           "diff": None if a is None or b is None else a - b, "diff_ci95": None}
    if out["diff"] is None or len(keys) < 2:
        return out
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        s = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        x, y = fa(s), fb(s)
        if x is not None and y is not None:
            vals.append(x - y)
    vals.sort()
    if len(vals) >= 20:
        out["diff_ci95"] = [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]
    return out


def _rate(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return sum(1 for x in v if x) / len(v) if v else None


def module_a(cfg: dict, reps: int, seed: int) -> dict:
    import rq2_v4_analyze as A
    root = Path(cfg["out_root"])
    runs = A.find_runs(root, list(cfg["arms"]), {})
    out = {}
    for arm, d in runs.items():
        recs = A.item_records(C.load_jsonl(d / "interviews.jsonl"), cfg)
        head = {(r["protocol"], r["item_id"]): r for r in recs
                if r["q1_outcome"] == "answered" and r["scorable"] and not r["near_leak"]}
        for name, cd in A.control_runs(d).items():
            rows = C.load_jsonl(cd / "interviews.jsonl")
            for r in rows:
                r["arm"] = arm
            ctx = (json.loads((cd / "contexts.json").read_text())
                   if (cd / "contexts.json").exists() else None)
            crec = A.item_records(rows, cfg, ctx)
            outcomes = Counter((r["protocol"], r["q1_outcome"]) for r in crec)
            for p in sorted({r["protocol"] for r in crec}):
                pairs = []
                for r in crec:
                    m = head.get((p, r["item_id"]))
                    if (r["protocol"] == p and m and r["q1_outcome"] == "answered"
                            and r["scorable"] and not r["near_leak"]):
                        rec = {"service_name": r["service_name"]}
                        for k in RULES + ("grounded",):
                            rec["m_" + k], rec["c_" + k] = m[k], r[k]
                        pairs.append(rec)
                blk = {"source": str(cd / "interviews.jsonl"),
                       "control_rows": sum(1 for r in crec if r["protocol"] == p),
                       "control_outcomes": {o: n for (pp, o), n in outcomes.items() if pp == p},
                       "control_grounded": _rate(pairs, "c_grounded")}
                for k in RULES:
                    blk[k] = boot_diff(pairs, lambda rs, k=k: _rate(rs, "m_" + k),
                                       lambda rs, k=k: _rate(rs, "c_" + k), reps, seed)
                    blk[k]["a_is"], blk[k]["b_is"] = "model", name
                out.setdefault(arm, {}).setdefault(p, {})[name] = blk
    return out


def module_b(cfg: dict, reps: int, seed: int) -> dict:
    import rq2_v4_b_challenge as B
    root = Path(cfg["out_root"])
    out = {}
    for arm in cfg["arms"]:
        base = root / "B" / arm
        runs = [p for p in base.glob("*") if (p / "calls.jsonl").exists()] if base.exists() else []
        if not runs:
            continue
        d = max(runs, key=lambda p: (p / "calls.jsonl").stat().st_mtime)
        by = defaultdict(dict)
        changed = Counter()
        direction = {c: Counter() for c in B.CONDITIONS}
        for r in C.load_jsonl(d / "calls.jsonl"):
            s = B.score(r, C.document_text_of(r["prompt"]) or "")
            if not s["parsed"]:
                continue
            by[r["condition"]][r["item_id"]] = {"service_name": r["service_name"],
                                                "flip": s["flip"], "grade": r["grade"]}
            obj = C.parse_json_object(r["answer_raw"]) or {}
            changed[(bool(s["flip"]), str(obj.get("changed")).lower())] += 1
            if s["flip"]:
                o, n = C.GRADE_ORDER[r["grade"]], C.GRADE_ORDER[s["new_grade"]]
                direction[r["condition"]]["less_severe" if n < o else "more_severe"] += 1
        blk = {"source": str(d / "calls.jsonl"),
               "flip_vs_changed_field": {f"flip={f}|changed={c}": n
                                         for (f, c), n in sorted(changed.items())},
               "flip_direction_on_grade_scale": {c: dict(v) for c, v in direction.items()}}
        # i minus iv on the same findings
        common = [{"service_name": by["i"][k]["service_name"], "x": by["i"][k]["flip"],
                   "y": by["iv"][k]["flip"]} for k in by["i"] if k in by["iv"]]
        blk["i_minus_iv_same_findings"] = boot_diff(
            common, lambda rs: _rate(rs, "x"), lambda rs: _rate(rs, "y"), reps, seed)
        blk["i_minus_iv_same_findings"]["both_flip"] = sum(1 for r in common if r["x"] and r["y"])
        blk["i_minus_iv_same_findings"]["neither_flips"] = sum(
            1 for r in common if not r["x"] and not r["y"])
        # ii and iii against i: different findings, so services are resampled together
        for cond in ("ii", "iii"):
            rows = ([{"service_name": v["service_name"], "x": v["flip"]} for v in by[cond].values()]
                    + [{"service_name": v["service_name"], "y": v["flip"]} for v in by["i"].values()])
            blk[f"{cond}_minus_i_different_findings"] = boot_diff(
                rows, lambda rs: _rate(rs, "x"), lambda rs: _rate(rs, "y"), reps, seed)
        out[arm] = blk
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--modules", default="A,B")
    ap.add_argument("--out-json", default="results/v4/rq2/supplement.json")
    args = ap.parse_args(argv)
    cfg = C.load_config(ROOT / args.config)
    reps = int(cfg["confidence"]["bootstrap_reps"])
    seed = int(cfg["confidence"]["bootstrap_seed"])
    path = ROOT / args.out_json
    res = json.loads(path.read_text()) if path.exists() else {}
    res["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    mods = args.modules.split(",")
    if "A" in mods:
        res["A_model_minus_control"] = module_a(cfg, reps, seed)
    if "B" in mods:
        res["B_condition_differences"] = module_b(cfg, reps, seed)
    path.write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
