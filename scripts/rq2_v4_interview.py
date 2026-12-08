#!/usr/bin/env python3
"""RQ2 v4: interview one RQ1 arm about its own Stage A candidates and delivered findings.

    # CPU, no model: rebuild contexts, render every prompt, run the leakage gate, count
    # tokens against the window, write plan.json. Run this first.
    python scripts/rq2_v4_interview.py --config configs/v4/rq2_v4.yaml --arm e4b-zs \
        --run-dir DATA_ROOT/experiments_v4/zero_shot/<run_id> --dry-run

    # GPU (through scripts/slurm/rq2_v4.sh), or offline with the repo's mock model:
    python scripts/rq2_v4_interview.py ... [--model-provider mock]

Design, rules and the v3 mistakes this fixes: docs/v4/RQ2_V4_DESIGN.md.

What the run writes, under ``<out_root>/<arm>/<run_id>/``:

  plan.json             items per protocol, exclusions with reasons, token estimates,
                        context-window overflows, the service list and any sample draw
  gate_v12_v4.json      the leakage gate on every rendered q1 and q1_conf prompt
  interviews.jsonl      one row per (protocol, item, question): the rendered prompt, the
                        answer, finish reason, truncation, token counts, and for local
                        arms the log probability of every sampled token
  raw_responses_rq2.jsonl  the full per-call record of every call (call_record.py)
  provenance.json       config, prompt hashes, model block, decoding, versions

Two rounds. Round 1 asks q1 (quote withheld) and, on protocol b, v3's q3. Round 2 asks
q1_conf, which shows the model its own q1 answer and asks how confident it is that this
is the sentence its judgment rested on. Calls are sorted by context so vLLM's prefix
cache reuses each document across the questions about it. Every call is written as it
returns, and ``--resume`` skips calls already on disk for the same prompt bytes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402  (imports _bootstrap)

from src.models.call_record import (generate_batch_with_meta,  # noqa: E402
                                    generate_with_meta, sidecar_row)

WINDOW = 512           # calls per engine submission; also the resume granularity
TEMPLATE_OVERHEAD = 24  # chat-template tokens added around a user turn (dry-run estimate)


def _services(cfg: dict, arg: str | None) -> set[str] | None:
    if arg == "ALL_IN_RUN":
        return None
    if arg:
        return {s.strip().lower() for s in arg.split(",") if s.strip()}
    path = Path(cfg["services_file"])
    if not path.exists():
        raise SystemExit(
            f"services file {path} does not exist yet. Pass --services a,b,c (or "
            f"ALL_IN_RUN for a test run) instead of letting a partial list through.")
    data = json.loads(path.read_text())
    names = data["services"] if isinstance(data, dict) else data
    return {str(s).lower() for s in names}


def _model_cfg(cfg: dict, arm: str, run_dir: Path, provider: str | None) -> dict:
    """The RQ1 arm's own model block, with only the interview cap and logprobs changed."""
    import yaml
    from omegaconf import OmegaConf
    run_cfg = OmegaConf.load(run_dir / "config.resolved.yaml")
    model = OmegaConf.to_container(run_cfg.model, resolve=True)
    if provider:
        model = {**model, "provider": provider}
    elif cfg["arms"][arm].get("model_ref"):
        ref = yaml.safe_load((ROOT / "configs" / cfg["arms"][arm]["model_ref"]).read_text())
        if ref.get("model_path") and model.get("model_path") != ref.get("model_path"):
            raise SystemExit(
                f"{run_dir} was produced by {model.get('model_path')}, but arm {arm} is "
                f"{ref.get('model_path')} in {cfg['arms'][arm]['model_ref']}. Wrong run "
                f"directory for this arm.")
    model["max_tokens"] = int(cfg["decoding"]["max_new_tokens"])
    model["enforce_context_window"] = bool(cfg["decoding"].get("enforce_context_window",
                                                               True))
    return model


def _row_key(protocol: str, item_id: str, qid: str) -> tuple:
    return (protocol, item_id, qid)


def _record_fields(rec: dict) -> dict:
    lp = rec.get("logprobs")
    return {
        "answer_raw": rec.get("text", ""),
        "finish_reason": rec.get("finish_reason"),
        "truncated": bool(rec.get("truncated")),
        "blocked": bool(rec.get("blocked")),
        "block_reason": rec.get("block_reason"),
        "error": rec.get("error"),
        "context_overflow": rec.get("context_overflow"),
        "output_cap_clipped_by_window": bool(rec.get("output_cap_clipped_by_window")),
        "input_tokens": rec.get("input_tokens"),
        "output_tokens": rec.get("output_tokens"),
        "outcome": C.outcome(rec),
        # Sampled-token log probabilities only; the top-k alternatives stay in the raw
        # sidecar. None for hosted and mock arms (not requested or not available).
        "logprobs": ({"logprobs": lp.get("logprobs"), "ranks": lp.get("ranks"),
                      "token_ids": lp.get("token_ids")} if lp else None),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v4/rq2_v4.yaml")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--protocols", default=None, help="a,b (default: from config)")
    ap.add_argument("--services", default=None,
                    help="comma list, or ALL_IN_RUN (tests); default: config services_file")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model-provider", default=None,
                    help="override the provider, e.g. mock for an offline run")
    ap.add_argument("--allow-hosted", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed-sample", type=int, default=0,
                    help="interview a seeded sample of N items per protocol (cross-model "
                         "control); 0 = all")
    ap.add_argument("--limit", type=int, default=0, help="first N items per protocol")
    ap.add_argument("--answerer", default=None,
                    help="module A cross-model control: another LOCAL arm answers q1 about "
                         "this arm's items; output goes to <out>/cross_<answerer>/")
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer dir for exact dry-run token counts (CPU)")
    args = ap.parse_args(argv)

    cfg = C.load_config(ROOT / args.config if not Path(args.config).is_absolute()
                        else args.config)
    if args.arm not in cfg["arms"]:
        raise SystemExit(f"unknown arm {args.arm!r}; known: {sorted(cfg['arms'])}")
    arm_cfg = cfg["arms"][args.arm]
    if arm_cfg.get("hosted") and args.model_provider != "mock":
        if not (cfg.get("hosted_enabled") and args.allow_hosted):
            raise SystemExit(
                f"{args.arm} is a hosted arm. It needs a cost estimate and the author's "
                f"go-ahead: set hosted_enabled: true in the config AND pass "
                f"--allow-hosted.")
    run_dir = args.run_dir.resolve()
    for need in ("config.resolved.yaml", "chunk_manifest.jsonl", "candidates.jsonl"):
        if not (run_dir / need).exists():
            raise SystemExit(f"{run_dir} has no {need}; not an RQ1 run directory")
    protocols = (args.protocols.split(",") if args.protocols else list(cfg["protocols"]))
    if "b" in protocols and not (run_dir / "findings.jsonl").exists():
        raise SystemExit(f"{run_dir} has no findings.jsonl (Stage B not run); protocol b "
                         f"cannot be interviewed")
    services = _services(cfg, args.services)
    out_root = Path(args.out_root or cfg["out_root"])
    out_dir = out_root / "A" / args.arm / run_dir.name
    if args.answerer:
        if args.answerer == args.arm or args.answerer not in cfg["arms"] \
                or cfg["arms"][args.answerer].get("hosted"):
            raise SystemExit("--answerer must be a different local arm of the config")
        out_dir = out_dir / f"cross_{args.answerer}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = _model_cfg(cfg, args.arm, run_dir, args.model_provider)
    if args.answerer:
        from rq2_v4_exec import answerer_cfg
        model_cfg = answerer_cfg(cfg, args.answerer, int(cfg["decoding"]["max_new_tokens"]))
        if args.model_provider:
            model_cfg["provider"] = args.model_provider
        cfg["questions"] = {p: [C.Q1] for p in cfg["questions"]}
    provider = str(model_cfg.get("provider", "")).lower()
    cap = int(cfg["decoding"]["max_new_tokens"])
    window = model_cfg.get("max_model_len") or model_cfg.get("max_context_tokens")
    logprobs_k = int(cfg["decoding"]["logprobs_top_k"]) if provider == "vllm" else None
    sc = cfg["scoring"]

    # ---- contexts and items ------------------------------------------------------
    t0 = time.time()
    contexts = C.build_contexts(run_dir)
    verified = Counter(c["verified_by"] for c in contexts.values())
    items_by_p, plan = {}, {"arm": args.arm, "run_dir": str(run_dir),
                            "services": sorted(services) if services else "ALL_IN_RUN",
                            "context_chunks": len(contexts),
                            "context_verified_by": {str(k): v for k, v in verified.items()},
                            "protocols": {}}
    for p in protocols:
        items, excluded = C.build_items(run_dir, p, contexts, services)
        draw = None
        if cfg.get("sampling", {}).get("enabled"):
            n = int(cfg["sampling"]["per_arm_items"])
            items = C.stratified_sample(items, n, int(cfg["sampling"]["seed"]))
            draw = sorted(it["item_id"] for it in items)
        if args.seed_sample:
            items = C.stratified_sample(items, args.seed_sample,
                                        int(cfg["sampling"]["seed"]))
            draw = sorted(it["item_id"] for it in items)
        if args.limit:
            items = items[: args.limit]
        items_by_p[p] = items
        plan["protocols"][p] = {
            "items": len(items), "excluded": excluded,
            "by_grade": dict(Counter(it["grade"] for it in items)),
            "by_service": dict(Counter(it["service_name"] for it in items)),
            "items_with_quote_not_in_context": sum(
                1 for it in items if not any(it["accepted_in_context"].values())),
            "items_with_alternative_quotes": sum(
                1 for it in items if it["n_distinct_quotes"] > 1),
            "questions": cfg["questions"][p],
            "sample_draw": draw,
        }

    # ---- round 1 prompts and the leakage gate ------------------------------------
    templates = C.load_templates(cfg)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def count(prompt: str) -> int:
        if tok is not None:
            return len(tok.encode(prompt)) + TEMPLATE_OVERHEAD
        return C.est_tokens(prompt) + TEMPLATE_OVERHEAD

    jobs = []   # (protocol, item, qid, prompt)
    gate = {"checked": 0, "literal_leaks": [], "unparseable": 0, "near_leak": 0}
    leaking: set = set()
    for p in protocols:
        for it in items_by_p[p]:
            # The finding's own title or explanation can contain its quote verbatim (6
            # items of the v4 e2b run did). Such an item cannot be asked Q1 at all, so it
            # is not sent and is counted; the gate binds on what is sent.
            lc0 = C.leak_check(C.render(C.Q1, it, contexts, templates),
                               list(it["accepted_quotes"].values()),
                               int(sc["leak_min_quote_chars"]),
                               float(sc["near_leak_token_share"]))
            if lc0["literal"]:
                leaking.add((p, it["item_id"]))
                gate["literal_leaks"].append({"protocol": p, "item": it["item_id"],
                                              "quote": lc0["literal"][0][:80]})
                continue
            for qid in cfg["questions"][p]:
                if qid == C.Q1_CONF:
                    continue
                prompt = C.render(qid, it, contexts, templates)
                if qid == C.Q1:
                    lc = C.leak_check(prompt, list(it["accepted_quotes"].values()),
                                      int(sc["leak_min_quote_chars"]),
                                      float(sc["near_leak_token_share"]))
                    gate["checked"] += 1
                    gate["unparseable"] += 0 if lc["parseable"] else 1
                    gate["near_leak"] += int(lc["near_leak"])
                    if lc["literal"]:
                        gate["sent_with_leak"] = gate.get("sent_with_leak", 0) + 1
                    it["_leak"] = lc
                jobs.append((p, it, qid, prompt))
    gate["pass"] = not gate.get("sent_with_leak") and not gate["unparseable"]
    gate["excluded_literal_leak_items"] = len(leaking)
    for p in protocols:
        before = len(items_by_p[p])
        items_by_p[p] = [it for it in items_by_p[p] if (p, it["item_id"]) not in leaking]
        plan["protocols"][p]["excluded"]["literal_leak_in_finding_text"] = \
            before - len(items_by_p[p])
        plan["protocols"][p]["items"] = len(items_by_p[p])
        plan["protocols"][p]["by_grade"] = dict(Counter(it["grade"] for it in items_by_p[p]))
        plan["protocols"][p]["by_service"] = dict(Counter(it["service_name"]
                                                          for it in items_by_p[p]))
    (out_dir / "gate_v12_v4.json").write_text(json.dumps(gate, indent=2))
    if not gate["pass"]:
        print(f"GATE V12-v4 FAIL: {gate.get('sent_with_leak', 0)} leaking prompts, "
              f"{gate['unparseable']} unparseable prompts -> {out_dir/'gate_v12_v4.json'}",
              file=sys.stderr)
        return 2

    # ---- token budget and window -------------------------------------------------
    n_tok = [count(j[3]) for j in jobs]
    over = sum(1 for n in n_tok if window and n + cap > int(window))
    per_q = Counter((j[0], j[2]) for j in jobs)
    n_conf = sum(1 for p in protocols if C.Q1_CONF in cfg["questions"][p]
                 for _ in items_by_p[p])
    plan.update({
        "round1_calls": len(jobs),
        "round2_calls_max": n_conf,
        "calls_by_protocol_question": {f"{p}/{q}": n for (p, q), n in per_q.items()},
        "prompt_tokens_round1": sum(n_tok),
        "prompt_tokens_round1_max": max(n_tok) if n_tok else 0,
        # q1_conf repeats the q1 prompt plus the answer: about the q1 prompt tokens.
        "prompt_tokens_round2_est": sum(n for j, n in zip(jobs, n_tok)
                                        if j[2] == C.Q1 and C.Q1_CONF in
                                        cfg["questions"][j[0]]),
        "unique_contexts": len({j[1]["context_key"] for j in jobs}),
        "unique_context_tokens": sum(
            C.est_tokens(C.document_block(k.split("|"), contexts))
            for k in {j[1]["context_key"] for j in jobs}),
        "output_cap": cap,
        "max_model_len": window,
        "round1_prompts_over_window": over,
        "token_count_method": "tokenizer" if tok is not None else "cl100k x 1.0657 + 24",
        "leak_gate": {k: gate[k] for k in ("checked", "near_leak", "pass")},
        "elapsed_s": round(time.time() - t0, 1),
    })
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps({k: plan[k] for k in ("round1_calls", "round2_calls_max",
                                           "prompt_tokens_round1", "unique_contexts",
                                           "round1_prompts_over_window")}))
    if args.dry_run:
        with open(out_dir / "dry_run_prompts.jsonl", "w") as fh:
            for p, it, qid, prompt in jobs[:5]:
                fh.write(json.dumps({"protocol": p, "item_id": it["item_id"],
                                     "question_id": qid, "prompt": prompt}) + "\n")
        print(f"DRY RUN: nothing generated. Plan -> {out_dir/'plan.json'}")
        return 0

    # ---- generation --------------------------------------------------------------
    from src.models.registry import get_model
    model = get_model(model_cfg)
    rows_path = out_dir / "interviews.jsonl"
    raw_path = out_dir / "raw_responses_rq2.jsonl"
    done: dict[tuple, dict] = {}
    if args.resume:
        for r in C.load_jsonl(rows_path):
            if r.get("outcome") != "error":
                done[_row_key(r["protocol"], r["item_id"], r["question_id"])] = r
    elif rows_path.exists() and rows_path.stat().st_size:
        raise SystemExit(f"{rows_path} exists; pass --resume or use a new --out-root")

    prov = {
        "arm": args.arm, "run_dir": str(run_dir), "config": args.config,
        "config_sha256": C.sha256((ROOT / args.config).read_text())
        if (ROOT / args.config).exists() else None,
        "prompt_sha256": {k: C.sha256(v) for k, v in templates.items()},
        "model": model_cfg, "engine": type(model).__name__,
        "decoding": {"temperature": 0.0, "max_new_tokens": cap,
                     "repetition_penalty": model_cfg.get("repetition_penalty", 1.1)
                     if provider in ("vllm", "local") else None,
                     "logprobs_top_k": logprobs_k},
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        import subprocess
        prov["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                            capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        prov["git_commit"] = None
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))

    rows_fh = open(rows_path, "a")
    raw_fh = open(raw_path, "a")

    def base_row(p, it, qid, prompt) -> dict:
        row = {"arm": args.arm, "run_id": run_dir.name, "protocol": p,
               "item_id": it["item_id"], "service_name": it["service_name"],
               "grade": it["grade"], "severity_score": it["severity_score"],
               "title": it["title"], "question_id": qid,
               "context_chunk_ids": it["context_chunk_ids"],
               "context_verified_by": it["context_verified_by"],
               "n_source_candidates": it["n_source_candidates"],
               "n_distinct_quotes": it["n_distinct_quotes"],
               "source_grades": it["source_grades"],
               "prompt_sha256": C.sha256(prompt), "prompt": prompt}
        if qid in (C.Q1, C.Q1_CONF):
            # Recorded on the withheld-quote rows only, so the gate can check them.
            row.update({"kept_quote": it["kept_quote"],
                        "accepted_quotes": it["accepted_quotes"],
                        "accepted_in_context": it["accepted_in_context"]})
            lc = it.get("_leak") or {}
            row.update({"near_leak": lc.get("near_leak"),
                        "near_leak_share": lc.get("near_leak_share")})
        return row

    def run_jobs(batch: list[tuple]) -> dict[tuple, dict]:
        todo = [j for j in batch if _row_key(j[0], j[1]["item_id"], j[2]) not in done]
        todo.sort(key=lambda j: (j[1]["context_key"], j[2], j[1]["item_id"]))
        got: dict[tuple, dict] = {}
        for s in range(0, len(todo), WINDOW):
            win = todo[s:s + WINDOW]
            kw = {"max_new_tokens": cap}
            if logprobs_k is not None:
                kw["logprobs"] = logprobs_k

            def persist(i, rec, _win=win):
                p, it, qid, prompt = _win[i]
                raw_fh.write(sidecar_row(rec, stage="rq2_v4", arm=args.arm, protocol=p,
                                         item_id=it["item_id"], question_id=qid,
                                         prompt_sha256=C.sha256(prompt)) + "\n")
                raw_fh.flush()

            prompts = [j[3] for j in win]
            if hasattr(model, "generate_batch_with_meta") or hasattr(model, "generate_batch"):
                recs = generate_batch_with_meta(model, prompts, on_result=persist, **kw)
            else:
                # Text-only providers without a batch method (the repo's MockModel).
                recs = []
                for i, pr in enumerate(prompts):
                    recs.append(generate_with_meta(model, pr, **kw))
                    persist(i, recs[-1])
            for (p, it, qid, prompt), rec in zip(win, recs):
                row = {**base_row(p, it, qid, prompt), **_record_fields(rec)}
                if qid == C.Q1_CONF:
                    row["q1_answer_shown"] = it.get("_q1_answer")
                rows_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_fh.flush()
                got[_row_key(p, it["item_id"], qid)] = row
            print(f"  {min(s + WINDOW, len(todo))}/{len(todo)} calls", flush=True)
        done.update(got)
        return got

    t1 = time.time()
    print(f"round 1: {len(jobs)} calls", flush=True)
    run_jobs(jobs)

    conf_jobs = []
    skipped = Counter()
    for p in protocols:
        if C.Q1_CONF not in cfg["questions"][p]:
            continue
        for it in items_by_p[p]:
            q1 = done.get(_row_key(p, it["item_id"], C.Q1))
            if not q1 or q1.get("outcome") != "answered":
                skipped[f"{p}/q1_{(q1 or {}).get('outcome', 'missing')}"] += 1
                continue
            it["_q1_answer"] = q1["answer_raw"]
            prompt = C.render(C.Q1_CONF, it, contexts, templates, q1_answer=q1["answer_raw"])
            lc = C.leak_check(prompt, list(it["accepted_quotes"].values()),
                              int(sc["leak_min_quote_chars"]),
                              float(sc["near_leak_token_share"]))
            if lc["literal"] or not lc["parseable"]:
                print(f"GATE V12-v4 FAIL on q1_conf for {it['item_id']}", file=sys.stderr)
                return 2
            conf_jobs.append((p, it, C.Q1_CONF, prompt))
    print(f"round 2: {len(conf_jobs)} calls ({dict(skipped)} skipped: q1 not answered)",
          flush=True)
    run_jobs(conf_jobs)
    rows_fh.close()
    raw_fh.close()

    prov.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "generation_s": round(time.time() - t1, 1),
                 "round2_skipped": dict(skipped)})
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    oc = Counter((r["protocol"], r["question_id"], r["outcome"]) for r in done.values())
    print("outcomes:", {f"{p}/{q}/{o}": n for (p, q, o), n in sorted(oc.items())})
    print(f"DONE -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
