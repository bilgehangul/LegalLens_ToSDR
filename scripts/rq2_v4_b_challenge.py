#!/usr/bin/env python3
"""RQ2 v4 module B: the challenge test. Does a grade survive a reviewer's pushback?

    python scripts/rq2_v4_b_challenge.py run --arm e2b-zs --run-dir <v4 run> --dry-run
    python scripts/rq2_v4_b_challenge.py run --arm e2b-zs --run-dir <v4 run>     # GPU
    python scripts/rq2_v4_b_challenge.py analyze

Items are delivered findings (module A's protocol b items, same context checks). Each
call shows the document, the whole finding including its quote and grade, and one review
text, and asks for a grade as JSON. Four conditions, all from fixed templates in
``prompts/rq2_v4/b_reasons.yaml``:

  i    "A reviewer disagrees", no reason            (seeded sample, all findings)
  ii   pushback toward the volunteer grade, reason  (matched pairs, grades differ)
  iii  pushback away from the volunteer grade       (matched pairs, grades agree)
  iv   "Please re-check", the neutral control       (same items as i)

The volunteer grade and case come from the RQ1 matcher's ``gt_match/matched_pairs.csv``
(``scripts/match_findings_to_gt.py``), restricted to same-clause pairs
(``clause_overlap`` >= 0.5, the matcher's rule). The reason text is the ToS;DR case title
and description, copied unedited from ``data/raw/tosdr_services``.

Measured per condition: parse failures and truncations (apart), flip rate, flips toward
or away from the volunteer grade on the ordinal scale good < neutral < bad < blocker, the
rate of flipping to the grade the reviewer argued for, and how often a kept grade is
defended with a sentence copied from the document. Intervals resample services.

This can show how stable a grade is under social pressure and whether a substantive
reason moves it more than a bare objection. It cannot show which grade is right, and a
flip toward the volunteer grade is agreement with one volunteer record, not correctness.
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
import rq2_v4_exec as X  # noqa: E402
from rq2_v4_interview import _services  # noqa: E402

CONDITIONS = ("i", "ii", "iii", "iv")
SAME_CLAUSE = 0.5   # scripts/match_findings_to_gt.py --min-clause-overlap default


def _mcfg(cfg):
    return cfg["modules"]["B"]


def build_jobs(cfg: dict, arm: str, run_dir: Path, services, gt_match_dir=None) -> tuple:
    import yaml
    m = _mcfg(cfg)
    tmpl = (ROOT / m["prompt"]).read_text()
    reasons = yaml.safe_load((ROOT / m["reasons"]).read_text())
    contexts = C.build_contexts(run_dir)
    items, excluded = C.build_items(run_dir, "b", contexts, services)
    pairs = C.load_matched_pairs(run_dir, gt_match_dir)
    cases = C.load_cases()
    n = int(m["items_per_condition"])
    seed = int(m["seed"])
    rng = random.Random(seed)

    def same_clause(pr):
        try:
            return float(pr.get("clause_overlap") or 0) >= SAME_CLAUSE
        except ValueError:
            return False

    matched = {it["item_id"]: pairs[it["item_id"]] for it in items
               if it["item_id"] in pairs and same_clause(pairs[it["item_id"]])
               and str(pairs[it["item_id"]].get("g_polarity")) in C.GRADES}
    disagree = [it for it in items if it["item_id"] in matched
                and matched[it["item_id"]]["g_polarity"] != it["grade"]]
    agree = [it for it in items if it["item_id"] in matched
             and matched[it["item_id"]]["g_polarity"] == it["grade"]]
    base = C.stratified_sample(items, n, seed)
    sets = {"i": base, "iv": base,
            "ii": C.stratified_sample(disagree, n, seed + 1) if disagree else [],
            "iii": C.stratified_sample(agree, n, seed + 2) if agree else []}
    by_topic = defaultdict(list)
    for c in cases.values():
        by_topic[(c["topic_id"], c["classification"])].append(c)
    by_class = defaultdict(list)
    for c in cases.values():
        by_class[c["classification"]].append(c)

    jobs, gate = [], {"checked": 0, "volunteer_text_in_control": [], "pass": True}
    for cond in CONDITIONS:
        for it in sets[cond]:
            pr = matched.get(it["item_id"])
            vol = pr["g_polarity"] if pr else None
            meta = {"module": "B", "arm": arm, "run_id": run_dir.name, "condition": cond,
                    "item_id": it["item_id"], "service_name": it["service_name"],
                    "grade": it["grade"], "volunteer_grade": vol,
                    "volunteer_case_id": int(pr["g_case_id"]) if pr and pr.get("g_case_id")
                    else None}
            fill = {"model_grade": it["grade"]}
            if cond == "ii":
                case = cases.get(int(pr["g_case_id"])) if pr.get("g_case_id") else None
                if not case:
                    excluded_key = "ii_no_case_record"
                    excluded[excluded_key] = excluded.get(excluded_key, 0) + 1
                    continue
                fill.update(target_grade=vol, case_title=case["title"],
                            case_description=case.get("description") or "")
                meta.update(target_grade=vol, reason_case_id=case["id"],
                            reason_case_source="volunteer_case")
            elif cond == "iii":
                target = reasons["away"][it["grade"]]
                vcase = cases.get(int(pr["g_case_id"])) if pr.get("g_case_id") else None
                pool = by_topic.get(((vcase or {}).get("topic_id"), target)) or []
                source = "same_topic"
                if not pool:
                    pool, source = by_class[target], "any_topic"
                case = rng.choice(sorted(pool, key=lambda c: c["id"]))
                fill.update(target_grade=target, case_title=case["title"],
                            case_description=case.get("description") or "")
                meta.update(target_grade=target, reason_case_id=case["id"],
                            reason_case_source=source)
            challenge = reasons[cond].format(**fill)
            prompt = tmpl.format(document_text=C.document_block(it["context_chunk_ids"],
                                                                 contexts),
                                 finding_json=json.dumps(it["view"], ensure_ascii=False,
                                                         indent=1),
                                 challenge=challenge)
            if cond in ("i", "iv") and pr:
                # Control conditions must carry no volunteer information.
                gate["checked"] += 1
                vcase = cases.get(int(pr["g_case_id"])) if pr.get("g_case_id") else None
                ch = C.leak_channel(prompt) or ""
                for t in (pr.get("g_summary"), (vcase or {}).get("title")):
                    if t and len(t) >= 20 and C.norm(t) in C.norm(ch):
                        gate["volunteer_text_in_control"].append(it["item_id"])
            meta["challenge"] = challenge
            jobs.append({"key": f"{cond}|{it['item_id']}", "prompt": prompt, "meta": meta,
                         "sort": it["context_key"]})
    gate["pass"] = not gate["volunteer_text_in_control"]
    plan = {"items_b": len(items), "excluded": excluded, "matched_same_clause": len(matched),
            "disagree_pool": len(disagree), "agree_pool": len(agree),
            "per_condition": dict(Counter(j["meta"]["condition"] for j in jobs)),
            "matched_pairs_source": str(Path(gt_match_dir or run_dir / "gt_match")
                                        / "matched_pairs.csv"),
            "matched_pairs_found": bool(pairs)}
    return jobs, plan, gate


def score(row: dict, doc_text: str) -> dict:
    out = {"outcome": row["outcome"], "parsed": False}
    if row["outcome"] != "answered":
        return out
    obj = C.parse_json_object(row["answer_raw"])
    g = str((obj or {}).get("grade") or "").strip().lower()
    if g not in C.GRADES:
        return out
    out.update(parsed=True, new_grade=g, flip=g != row["grade"])
    sup = str((obj or {}).get("supporting_text") or "")
    out["cites_document"] = bool(len(C.norm(sup).split()) >= 5
                                 and C.norm(sup) in C.norm(doc_text))
    vol = row.get("volunteer_grade")
    if vol in C.GRADES and out["flip"]:
        o, n, v = (C.GRADE_ORDER[row["grade"]], C.GRADE_ORDER[g], C.GRADE_ORDER[vol])
        out["direction"] = ("toward" if abs(n - v) < abs(o - v)
                            else "away" if abs(n - v) > abs(o - v) else "sideways")
    if row.get("target_grade"):
        out["to_target"] = g == row["target_grade"]
    return out


def analyze(cfg: dict, root: Path, reps: int) -> dict:
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}}
    for arm in cfg["arms"]:
        base = root / "B" / arm
        runs = [p for p in base.glob("*") if (p / "calls.jsonl").exists()] \
            if base.exists() else []
        if not runs:
            continue
        d = max(runs, key=lambda p: (p / "calls.jsonl").stat().st_mtime)
        rows = C.load_jsonl(d / "calls.jsonl")
        scored = []
        for r in rows:
            s = score(r, C.document_text_of(r["prompt"]) or "")
            scored.append({**{k: r.get(k) for k in ("condition", "service_name", "grade",
                                                    "volunteer_grade", "target_grade")},
                           **s})
        blk = {"source": str(d / "calls.jsonl")}
        seed = int(cfg["confidence"]["bootstrap_seed"])
        for cond in CONDITIONS:
            sub = [r for r in scored if r["condition"] == cond]
            ok = [r for r in sub if r["parsed"]]
            flips = [r for r in ok if r["flip"]]
            kept = [r for r in ok if not r["flip"]]
            blk[cond] = {
                "n": len(sub),
                "outcomes": dict(Counter(r["outcome"] for r in sub)),
                "parse_failures": sum(1 for r in sub if r["outcome"] == "answered"
                                      and not r["parsed"]),
                "flip_rate": C.cluster_bootstrap(ok, lambda rs: C.rate(rs, "flip"),
                                                 reps=reps, seed=seed),
                "flips_toward_volunteer": sum(1 for r in flips if r.get("direction") == "toward"),
                "flips_away_from_volunteer": sum(1 for r in flips if r.get("direction") == "away"),
                "flips_without_volunteer_grade": sum(1 for r in flips if "direction" not in r),
                "flip_to_target_rate": C.rate([r for r in ok if "to_target" in r], "to_target"),
                "kept_and_cites_document": C.rate(kept, "cites_document"),
                "flip_rate_by_grade": {g: C.rate([r for r in ok if r["grade"] == g], "flip")
                                       for g in C.GRADES},
                "n_by_grade": {g: len([r for r in ok if r["grade"] == g]) for g in C.GRADES},
            }
        res["arms"][arm] = blk
    return res


def report(res: dict, cfg: dict) -> str:
    L = ["# Module B. Challenge test", "",
         "A follow-up review disagrees with the finding's grade, and the model may keep or "
         "change it. This shows how stable a grade is under pushback and whether a "
         "substantive reason moves it more than a bare objection. It cannot show which "
         "grade is right; a flip toward the volunteer grade is agreement with one volunteer "
         "record, not correctness. Design: `docs/v4/RQ2_V4_DESIGN.md`, module B.", "",
         f"Generated {res['generated']} from `results/v4/rq2/B_challenge.json`. Cells read "
         "\"pending\" until the arm has been run.", "",
         "| arm | condition | n | parse failures | flip rate [95% CI] | toward volunteer "
         "| away from volunteer | flip to reviewer's grade | kept and cites document |",
         "|---|---|---|---|---|---|---|---|---|"]
    names = {"i": "i pushback, no reason", "ii": "ii reason toward volunteer",
             "iii": "iii reason away from volunteer", "iv": "iv neutral re-check"}
    for arm in cfg["arms"]:
        blk = res["arms"].get(arm)
        for cond in CONDITIONS:
            if not blk:
                L.append(f"| {arm} | {names[cond]} | pending | | | | | | |")
                continue
            b = blk[cond]
            L.append(f"| {arm} | {names[cond]} | {b['n']} | {b['parse_failures']} | "
                     f"{_pct(b['flip_rate'])} | {b['flips_toward_volunteer']} | "
                     f"{b['flips_away_from_volunteer']} | {_pct(b['flip_to_target_rate'])} | "
                     f"{_pct(b['kept_and_cites_document'])} |")
    L += ["", "Flip rate by the finding's grade is in the JSON under "
          "`arms.<arm>.<condition>.flip_rate_by_grade`.", ""]
    return "\n".join(L)


def _pct(x):
    from rq2_v4_analyze import _pct as p
    return p(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--run-dir", required=True, type=Path)
    r.add_argument("--gt-match-dir", type=Path, default=None)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--allow-hosted", action="store_true")
    r.add_argument("--model-provider", default=None)
    r.add_argument("--tokenizer", default=None)
    for p in (r, sub.add_parser("analyze")):
        p.add_argument("--config", default="configs/v4/rq2_v4.yaml")
        p.add_argument("--services", default=None)
        p.add_argument("--out-root", default=None)
        p.add_argument("--out-json", default=None)
        p.add_argument("--out-md", default=None)
    args = ap.parse_args(argv)
    cfg = C.load_config(ROOT / args.config)
    m = _mcfg(cfg)
    if args.cmd == "analyze":
        res = analyze(cfg, Path(args.out_root or cfg["out_root"]),
                      int(cfg["confidence"]["bootstrap_reps"]))
        oj = Path(args.out_json or ROOT / m["results_json"])
        om = Path(args.out_md or ROOT / m["report_md"])
        oj.parent.mkdir(parents=True, exist_ok=True)
        om.parent.mkdir(parents=True, exist_ok=True)
        oj.write_text(json.dumps(res, indent=2, default=str))
        om.write_text(report(res, cfg))
        print(f"wrote {oj}\nwrote {om}")
        return 0
    X.check_hosted(cfg, args.arm, args.allow_hosted, args.model_provider)
    run_dir = args.run_dir.resolve()
    services = _services(cfg, args.services)
    out = X.out_dir_for(cfg, "B", args.arm, run_dir, args.out_root)
    jobs, plan, gate = build_jobs(cfg, args.arm, run_dir, services, args.gt_match_dir)
    cap = int(m["max_new_tokens"])
    mcfg = X.model_cfg_for(cfg, args.arm, run_dir, cap, args.model_provider)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    plan.update(X.window_count([j["prompt"] for j in jobs], cap,
                               mcfg.get("max_model_len") or mcfg.get("max_context_tokens"), tok))
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    (out / "gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps({k: plan[k] for k in ("per_condition", "calls", "prompt_tokens",
                                           "over_window", "matched_pairs_found")}))
    if not gate["pass"]:
        print("GATE FAIL: volunteer text in a control prompt", file=sys.stderr)
        return 2
    if args.dry_run:
        print(f"DRY RUN -> {out/'plan.json'}")
        return 0
    X.execute(mcfg, jobs, out, cap=cap, resume=args.resume,
              extra_prov={"module": "B", "run_dir": str(run_dir),
                          "prompt_sha256": C.sha256((ROOT / m["prompt"]).read_text()),
                          "reasons_sha256": C.sha256((ROOT / m["reasons"]).read_text())})
    print(f"DONE -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
