#!/usr/bin/env python3
"""RQ2 v4 module E: rule naming. Can the model name the ToS;DR case its finding falls
under, and what kind of reason does it give for its grade?

    python scripts/rq2_v4_e_rules.py run --arm e2b-zs --run-dir <v4 run> --dry-run
    python scripts/rq2_v4_e_rules.py run --arm e2b-zs --run-dir <v4 run>          # GPU
    python scripts/rq2_v4_e_rules.py analyze

Every delivered finding (grades good, neutral, bad, blocker) is shown with the numbered
list of the 241 ToS;DR cases referenced in ``data/raw/tosdr_services`` (titles only; the
case classification is not shown, so the list does not hand the model a grade). The model
answers with a case number or "none" and one sentence on why it chose the grade. When the
list does not fit the context budget, the 30 cases most similar to the finding (MiniLM)
are shown instead and the row says so.

Case choice is scored on the RQ1 matcher's pairs (``gt_match/matched_pairs.csv``), all
pairs and same-clause pairs (``clause_overlap`` >= 0.5) separately: top-1 (same case id
as the volunteer point) and same topic (the chosen case has the volunteer case's ToS;DR
topic). Two retrieval baselines pick the case whose title is most similar to the
finding's title and explanation (MiniLM, BM25). This is a legal-knowledge score of the
model against the volunteers' filing, not a test of whether the grade is right.

Reasons are coded into ten fixed types (``REASON_TYPES``) by a keyword coder. A seeded
sample of 100 answered reasons is also coded by the same local model with the stored
prompt ``prompts/rq2_v4/e_reason_code.txt``, in a second round, and Cohen's kappa
between the two coders is reported.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402
import rq2_v4_exec as X  # noqa: E402
from rq2_v4_interview import _services  # noqa: E402

# Fixed before any run. First match wins, in this order.
REASON_TYPES = [
    ("user_protection", r"\b(protect|benefit|in (the )?user'?s? favou?r|gives? (the )?users? "
                        r"(control|the (right|option|ability))|limits? (the |what the )?"
                        r"company|transparen|does not sell|will not sell|notif)"),
    ("ordinary_practice", r"\b(common|standard|typical|ordinary|expected|usual|routine|"
                          r"informative|industry practice|neutral)"),
    ("content_license", r"\b(licen[cs]e|ownership|intellectual property|user content|"
                        r"uploaded content|royalty)"),
    ("tracking", r"\b(track|cookie|pixel|beacon|fingerprint|across (other )?(web)?sites)"),
    ("data_shared_sold", r"\b(shar(e|es|ed|ing)|sell|sold|sale|third[- ]part|disclos|"
                         r"collect|personal (data|information))"),
    ("liability_limit", r"\b(liabilit|liable|warrant|as is|damages|indemnif)"),
    ("unilateral_change", r"\b(change|modif|amend|update)\w*\b.*\b(terms|price|service|"
                          r"without (notice|consent))|\bunilateral"),
    ("termination", r"\b(terminat|suspend|suspension|delete (the |your )?account|ban)"),
    ("right_lost", r"\b(waive|arbitration|class action|right to|cannot|can't|unable|"
                   r"lose|loses|giv(e|es|ing) up|no recourse|refund)"),
]
REASON_LABELS = [t for t, _ in REASON_TYPES] + ["other"]


def code_reason(text: str) -> str:
    t = (text or "").lower()
    for label, pat in REASON_TYPES:
        if re.search(pat, t):
            return label
    return "other"


def _m(cfg):
    return cfg["modules"]["E"]


def case_list_text(cases: dict, ids=None) -> str:
    ids = sorted(cases) if ids is None else ids
    return "\n".join(f"{i}. {cases[i]['title']}" for i in ids)


def finding_query(view: dict) -> str:
    return f"{view.get('title') or ''} {view.get('explanation') or ''}"


def build_jobs(cfg: dict, arm: str, run_dir: Path, services, cap: int) -> tuple:
    m = _m(cfg)
    tmpl = (ROOT / m["prompt"]).read_text()
    contexts = C.build_contexts(run_dir)
    items, excluded = C.build_items(run_dir, "b", contexts, services)
    cases = C.load_cases()
    full = case_list_text(cases)
    full_tokens = C.est_tokens(full)
    jobs, n_retrieved = [], 0
    emb_cases = None
    for it in items:
        fj = json.dumps(it["view"], ensure_ascii=False, indent=1)
        prompt = tmpl.format(finding_json=fj, case_list=full, judgment=it["grade"])
        mode = "full"
        if C.est_tokens(prompt) + cap > int(m["case_list_max_tokens"]):
            if emb_cases is None:
                ids = sorted(cases)
                emb_cases = (ids, C.embed([cases[i]["title"] for i in ids]))
            q = C.embed([finding_query(it["view"])])[0]
            order = sorted(range(len(emb_cases[0])),
                           key=lambda k: -float(emb_cases[1][k] @ q))[: int(m["retrieve_k"])]
            prompt = tmpl.format(finding_json=fj, judgment=it["grade"],
                                 case_list=case_list_text(cases,
                                                          sorted(emb_cases[0][k] for k in order)))
            mode, n_retrieved = f"top{m['retrieve_k']}", n_retrieved + 1
        jobs.append({"key": f"case|{it['item_id']}", "prompt": prompt, "sort": "",
                     "meta": {"module": "E", "arm": arm, "run_id": run_dir.name,
                              "item_id": it["item_id"], "service_name": it["service_name"],
                              "grade": it["grade"], "title": it["view"].get("title"),
                              "explanation": it["view"].get("explanation"),
                              "case_list": mode}})
    gate = {"case_list_sha256": C.sha256(full), "full_list_prompts": 0,
            "full_list_block_mismatch": 0}
    for j in jobs:
        if j["meta"]["case_list"] == "full":
            gate["full_list_prompts"] += 1
            if "TOS;DR CASES:\n" + full + "\n\nQUESTION" not in j["prompt"]:
                gate["full_list_block_mismatch"] += 1
    gate["pass"] = gate["full_list_block_mismatch"] == 0
    plan = {"items": len(items), "excluded": excluded, "cases": len(cases),
            "case_list_tokens_est": full_tokens, "prompts_with_retrieved_list": n_retrieved}
    return jobs, plan, gate


def parse_case(text: str, cases: dict):
    obj = C.parse_json_object(text)
    if obj is None:
        return None, None, False
    raw = str(obj.get("case_id", "")).strip().strip('"').lower()
    reason = str(obj.get("grade_reason") or "").strip()
    if raw in ("none", ""):
        return "none", reason, True
    m = re.match(r"\d+", raw)
    if not m or int(m.group(0)) not in cases:
        return None, reason, False
    return int(m.group(0)), reason, True


def analyze(cfg: dict, root: Path, reps: int) -> dict:
    m = _m(cfg)
    cases = C.load_cases()
    ids = sorted(cases)
    seed = int(cfg["confidence"]["bootstrap_seed"])
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "reason_types": REASON_LABELS, "arms": {}}
    for arm in cfg["arms"]:
        base = root / "E" / arm
        runs = [p for p in base.glob("*") if (p / "calls.jsonl").exists()] \
            if base.exists() else []
        if not runs:
            continue
        d = max(runs, key=lambda p: (p / "calls.jsonl").stat().st_mtime)
        prov = json.loads((d / "provenance.json").read_text())
        run_dir = Path(prov["run_dir"])
        pairs = C.load_matched_pairs(run_dir, prov.get("gt_match_dir"))
        rows = C.load_jsonl(d / "calls.jsonl")
        case_rows = [r for r in rows if r["key"].startswith("case|")]
        code_rows = {r["item_id"]: r for r in rows if r["key"].startswith("code|")}
        emb_c = C.embed([cases[i]["title"] for i in ids])
        recs = []
        for r in case_rows:
            rec = {k: r.get(k) for k in ("item_id", "service_name", "grade", "case_list")}
            rec["outcome"] = r["outcome"]
            if r["outcome"] == "answered":
                cid, reason, ok = parse_case(r["answer_raw"], cases)
                rec["parsed"] = ok
                if ok:
                    rec.update(case=cid, reason=reason, reason_type=code_reason(reason))
                    if r["item_id"] in code_rows and code_rows[r["item_id"]]["outcome"] == "answered":
                        lab = code_rows[r["item_id"]]["answer_raw"].strip().split()[0:1]
                        lab = lab[0].strip(".,'\"").lower() if lab else ""
                        rec["model_reason_type"] = lab if lab in REASON_LABELS else "unparsed"
            pr = pairs.get(r["item_id"])
            if pr and pr.get("g_case_id"):
                vc = int(pr["g_case_id"])
                rec["volunteer_case"] = vc
                rec["same_clause"] = float(pr.get("clause_overlap") or 0) >= 0.5
                q = C.embed([f"{r.get('title') or ''} {r.get('explanation') or ''}"])[0]
                rec["minilm_case"] = ids[int((emb_c @ q).argmax())]
                bm = C.bm25_rank(f"{r.get('title') or ''} {r.get('explanation') or ''}",
                                 [cases[i]["title"] for i in ids])
                rec["bm25_case"] = ids[max(range(len(ids)), key=lambda k: bm[k])]
                vt = (cases.get(vc) or {}).get("topic_id")
                for src in ("case", "minilm_case", "bm25_case"):
                    c = rec.get(src)
                    if src == "case" and not rec.get("parsed"):
                        continue
                    rec[f"{src}_top1"] = c == vc
                    rec[f"{src}_same_topic"] = (c in cases and cases[c].get("topic_id") == vt)
            recs.append(rec)
        blk = {"source": str(d / "calls.jsonl"),
               "outcomes": dict(Counter(x["outcome"] for x in recs)),
               "parse_failures": sum(1 for x in recs if x["outcome"] == "answered"
                                     and not x.get("parsed")),
               "answered_none": sum(1 for x in recs if x.get("case") == "none"),
               "retrieved_list_rows": sum(1 for x in recs if x["case_list"] != "full")}
        for subset, cond in (("matched", lambda x: "volunteer_case" in x),
                             ("same_clause", lambda x: x.get("same_clause"))):
            sub = [x for x in recs if cond(x)]
            parsed = [x for x in sub if x.get("parsed")]
            blk[subset] = {"n": len(sub), "n_parsed": len(parsed)}
            for src in ("case", "minilm_case", "bm25_case"):
                pool = parsed if src == "case" else sub
                for k in ("top1", "same_topic"):
                    blk[subset][f"{src}_{k}"] = C.cluster_bootstrap(
                        pool, lambda rs, kk=f"{src}_{k}": C.rate(rs, kk), reps=reps, seed=seed)
            blk[subset]["case_top1_by_grade"] = {
                g: C.rate([x for x in parsed if x["grade"] == g], "case_top1") for g in C.GRADES}
        typed = [x for x in recs if x.get("reason_type")]
        blk["reason_types_by_grade"] = {g: dict(Counter(x["reason_type"] for x in typed
                                                        if x["grade"] == g)) for g in C.GRADES}
        dbl = [x for x in typed if x.get("model_reason_type")]
        blk["double_coded"] = {"n": len(dbl),
                               "kappa_rule_vs_model": C.cohen_kappa(
                                   [x["reason_type"] for x in dbl],
                                   [x["model_reason_type"] for x in dbl]),
                               "raw_agreement": (sum(x["reason_type"] == x["model_reason_type"]
                                                     for x in dbl) / len(dbl)) if dbl else None}
        res["arms"][arm] = blk
    return res


def report(res: dict, cfg: dict) -> str:
    from rq2_v4_analyze import _num, _pct
    L = ["# Module E. Rule naming", "",
         "The model names the ToS;DR case its finding falls under and gives one sentence "
         "for its grade. Case choice is scored against the volunteer's case on matched "
         "pairs, beside two retrieval baselines, as a legal-knowledge score. It does not "
         "show that the grade is right or that the stated reason caused the grade. Design: "
         "`docs/v4/RQ2_V4_DESIGN.md`, module E.", "",
         f"Generated {res['generated']} from `results/v4/rq2/E_rule_naming.json`.", "",
         "| arm | pairs | n | model top-1 | model same topic | MiniLM top-1 | MiniLM same topic "
         "| BM25 top-1 | BM25 same topic |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in cfg["arms"]:
        a = res["arms"].get(arm)
        for subset in ("matched", "same_clause"):
            if not a:
                L.append(f"| {arm} | {subset} | pending | | | | | | |")
                continue
            b = a[subset]
            L.append(f"| {arm} | {subset} | {b['n']} | {_pct(b['case_top1'])} | "
                     f"{_pct(b['case_same_topic'])} | {_pct(b['minilm_case_top1'])} | "
                     f"{_pct(b['minilm_case_same_topic'])} | {_pct(b['bm25_case_top1'])} | "
                     f"{_pct(b['bm25_case_same_topic'])} |")
    L += ["", "## Reason types and coder agreement", "",
          "| arm | double-coded n | kappa, keyword coder vs model coder | raw agreement |",
          "|---|---|---|---|"]
    for arm in cfg["arms"]:
        a = res["arms"].get(arm)
        if not a:
            L.append(f"| {arm} | pending | | |")
            continue
        dc = a["double_coded"]
        L.append(f"| {arm} | {dc['n']} | {_num(dc['kappa_rule_vs_model'])} | "
                 f"{_pct(dc['raw_agreement'])} |")
    L += ["", "Reason types by grade are in the JSON under "
          "`arms.<arm>.reason_types_by_grade`.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--run-dir", required=True, type=Path)
    r.add_argument("--gt-match-dir", default=None)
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
    m = _m(cfg)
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
    out = X.out_dir_for(cfg, "E", args.arm, run_dir, args.out_root)
    cap = int(m["max_new_tokens"])
    jobs, plan, gate = build_jobs(cfg, args.arm, run_dir, services, cap)
    mcfg = X.model_cfg_for(cfg, args.arm, run_dir, cap, args.model_provider)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    window = mcfg.get("max_model_len") or mcfg.get("max_context_tokens")
    plan.update(X.window_count([j["prompt"] for j in jobs], cap, window, tok))
    plan["round2_coder_calls_max"] = int(m["double_code_items"])
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    (out / "gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps({k: plan[k] for k in ("items", "calls", "prompt_tokens",
                                           "case_list_tokens_est", "over_window",
                                           "prompts_with_retrieved_list")}))
    if not gate["pass"]:
        print("GATE FAIL: case list block differs from the fixed list", file=sys.stderr)
        return 2
    if args.dry_run:
        print(f"DRY RUN -> {out/'plan.json'}")
        return 0
    prov = {"module": "E", "run_dir": str(run_dir), "gt_match_dir": args.gt_match_dir,
            "prompt_sha256": C.sha256((ROOT / m["prompt"]).read_text()),
            "coder_prompt_sha256": C.sha256((ROOT / m["coder_prompt"]).read_text()),
            "case_list_sha256": gate["case_list_sha256"]}
    done = X.execute(mcfg, jobs, out, cap=cap, resume=args.resume, extra_prov=prov)
    # Round 2: the model codes a seeded sample of its own reasons with the stored prompt.
    cases = C.load_cases()
    answered = sorted(k for k, r in done.items() if k.startswith("case|")
                      and r["outcome"] == "answered"
                      and parse_case(r["answer_raw"], cases)[2])
    rng = random.Random(int(m["seed"]))
    pick = rng.sample(answered, min(int(m["double_code_items"]), len(answered)))
    ctmpl = (ROOT / m["coder_prompt"]).read_text()
    code_jobs = []
    for k in pick:
        r = done[k]
        reason = parse_case(r["answer_raw"], cases)[1] or ""
        code_jobs.append({"key": f"code|{r['item_id']}", "prompt": ctmpl.format(reason=reason),
                          "sort": "", "meta": {"module": "E", "arm": args.arm,
                                               "item_id": r["item_id"], "reason": reason}})
    X.execute(mcfg, code_jobs, out, cap=16, resume=True, extra_prov=prov)
    print(f"DONE -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
