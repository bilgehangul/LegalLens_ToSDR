#!/usr/bin/env python3
"""RQ3 v4 S4: activation patching from the base spine into a fine-tuned spine. Dry run by default.

    python scripts/rq3_v4_patch.py --ft-arm ft_tosdr --format chat            # plan only
    python scripts/rq3_v4_patch.py --ft-arm ft_tosdr --format chat --execute
    python scripts/rq3_v4_patch.py --summarize <patch_items.jsonl>            # CPU tables

## What one item is

A Stage A candidate of the zero-shot spine run, with its document as the prompt and a
teacher-forced prefix that makes it the first object of the answer, ending at the opening
quote of the grade value (`rq3_v4_capture.judgment_prefix`). Both models read the
identical token sequence, so position -1 is the same token in both.

## What is patched

At one layer L, the fine-tuned model's residual at position -1 is replaced by a donor
vector. Conditions, all at every layer of the sweep:

    own          the base model's vector for this item (the experiment)
    identity     the fine-tuned model's own vector for this item (must change nothing)
    discordant   the base vector of an item from ANOTHER service whose base grade class
                 (bad versus not bad) differs from this item's (a mismatched donor that
                 carries the other answer)
    concordant   the base vector of an item from another service with the SAME base
                 grade class (a mismatched donor that carries the same answer)

v3 ran the mismatched donor at layer 40 only, and took the next chunk in file order as the
donor, which shared the base grade 67.6% of the time (computed in this session from
interp/patch_v3/patch_ft_tosdr.json). With a concordant donor a "return" of the base grade
says nothing about the item. Here the two donor kinds are separated.

## Efficiency, and why it is exact

The prompt is run once per document and model, the prefix minus its last token once per
item, and each condition is then a one-token forward from a restored KV cache. Patching
the last position cannot change any earlier position, so this is the same computation as
a full forward with the patch, at a small fraction of the cost. tests/test_rq3_v4.py
checks the equality on a small random Gemma-3 model.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3_v4_common as C  # noqa: E402
import rq3_v4_capture as K  # noqa: E402

LABELS = K.LABELS


def patch_layers(cfg: dict, n_layers: int = 62) -> list[int]:
    step = int(cfg["patch"]["layer_step"])
    s = set(range(0, n_layers, step)) | set(int(x) for x in cfg["layers"]["reported"])
    return sorted(x for x in s if 0 <= x < n_layers)


def select_items(cands: list[dict], n: int, per_service: int, seed: int,
                 oversample_non_bad: bool) -> list[dict]:
    """Stratified by service, seeded. v3 took the first 250 chunks in file order, which
    covered 9 of 20 services in alphabetical order (computed in this session)."""
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for c in cands:
        if c.get("span") and c.get("judgment") and c.get("title"):
            by[c["service"]].append(c)
    picked = []
    for s in sorted(by):
        rows = list(by[s])
        rng.shuffle(rows)
        if oversample_non_bad:
            rows.sort(key=lambda r: r["judgment"] == "bad")   # stable: non-bad first
        picked += rows[:per_service]
    rng.shuffle(picked)
    return picked[:n]


def log_odds_of(p) -> float:
    """Pre-registered outcome metric (analysis I): log P(bad or blocker) minus
    log P(good or neutral), from the four grade-token probabilities in LABELS order."""
    p = np.asarray(p, dtype=float)
    a, b = p[2] + p[3], p[0] + p[1]
    return float(np.log(max(a, 1e-12)) - np.log(max(b, 1e-12)))


def assign_donors(items: list[dict], base_grade: dict[str, str], seed: int) -> dict:
    """{item_id: {"discordant": id, "concordant": id}} from other services.

    Grade class is bad versus not bad, the split the slices use. An item with no eligible
    donor of a kind gets None for that kind and is counted.
    """
    rng = np.random.default_rng(seed)
    cls = {i["candidate_id"]: base_grade[i["candidate_id"]] == "bad" for i in items
           if i["candidate_id"] in base_grade}
    svc = {i["candidate_id"]: i["service"] for i in items}
    ids = sorted(cls)
    out = {}
    for i in ids:
        pool_d = [j for j in ids if svc[j] != svc[i] and cls[j] != cls[i]]
        pool_c = [j for j in ids if svc[j] != svc[i] and cls[j] == cls[i] and j != i]
        out[i] = {"discordant": (pool_d[int(rng.integers(len(pool_d)))] if pool_d else None),
                  "concordant": (pool_c[int(rng.integers(len(pool_c)))] if pool_c else None)}
    return out


# ---------------------------------------------------------------------------------------
# Summary (CPU; also used by the tests)
# ---------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on discordant counts b and c."""
    from scipy.stats import binomtest
    n = b + c
    return 1.0 if n == 0 else float(binomtest(b, n, 0.5).pvalue)


def summarize(rows: list[dict], layers: list[int]) -> dict:
    """Per slice and layer: share returning the base grade under each condition, the
    share adopting the donor's grade, identity exactness, and the paired test of own
    donor against the discordant donor."""
    out = {"n_items": len(rows), "slices": {}}
    slices = {"base_bad": [r for r in rows if r["base"] == "bad"],
              "base_not_bad": [r for r in rows if r["base"] != "bad"],
              "base_adverse": [r for r in rows if r["base"] in C.ADVERSE],
              "base_not_adverse": [r for r in rows if r["base"] not in C.ADVERSE]}
    out["identity_exact"] = all(r["cond"][str(L)]["identity"] == r["unpatched"]
                                for r in rows for L in layers
                                if "identity" in r["cond"][str(L)])
    for name, rs in slices.items():
        n = len(rs)
        sl = {"n": n, "n_services": len({r["service"] for r in rs}),
              "unpatched_returns_base": None, "layers": {}}
        if not n:
            out["slices"][name] = sl
            continue
        k = sum(r["unpatched"] == r["base"] for r in rs)
        sl["unpatched_returns_base"] = {"share": k / n, "ci95": wilson(k, n)}
        for L in layers:
            d = {}
            for cond in ("own", "identity", "discordant", "concordant"):
                ok = [r for r in rs if r["cond"][str(L)].get(cond) is not None]
                if not ok:
                    continue
                kb = sum(r["cond"][str(L)][cond] == r["base"] for r in ok)
                d[cond] = {"n": len(ok), "returns_base": kb / len(ok),
                           "ci95": wilson(kb, len(ok))}
                if cond in ("discordant", "concordant"):
                    kd = sum(r["cond"][str(L)][cond] == r["donor_base"][cond] for r in ok)
                    d[cond]["adopts_donor_grade"] = kd / len(ok)
            both = [r for r in rs if r["cond"][str(L)].get("discordant") is not None]
            b = sum((r["cond"][str(L)]["own"] == r["base"])
                    and (r["cond"][str(L)]["discordant"] != r["base"]) for r in both)
            c = sum((r["cond"][str(L)]["own"] != r["base"])
                    and (r["cond"][str(L)]["discordant"] == r["base"]) for r in both)
            d["own_vs_discordant_mcnemar"] = {"own_only": b, "discordant_only": c,
                                              "p": mcnemar_exact(b, c)}
            lo_rows = [r for r in rs if "log_odds" in r and str(L) in r["log_odds"]]
            if lo_rows:
                d["log_odds_shift_toward_base"] = {}
                for cond in ("own", "identity", "discordant", "concordant"):
                    vals = [(r["log_odds"][str(L)][cond] - r["unpatched_log_odds"])
                            * (1 if r["base_log_odds"] >= r["unpatched_log_odds"] else -1)
                            for r in lo_rows if cond in r["log_odds"][str(L)]]
                    if vals:
                        d["log_odds_shift_toward_base"][cond] = float(np.mean(vals))
            sl["layers"][str(L)] = d
        out["slices"][name] = sl
    return out


# ---------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--ft-arm", choices=("ft_tosdr", "ft_aug"))
    ap.add_argument("--format", choices=("chat", "bare"),
                    help="token format BOTH models read; required, recorded. 'chat' is how "
                         "the base spine was served, 'bare' how v3 adapters were served")
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=0, help="override patch.n_items")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--summarize", default=None, help="patch_items.jsonl to summarise (CPU)")
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    K.configure(cfg)
    pc = cfg["patch"]
    layers = patch_layers(cfg)

    if args.summarize:
        rows = C.read_jsonl(args.summarize)
        res = summarize(rows, layers)
        o = Path(args.summarize).with_name("patch_summary.json")
        C.write_json(o, res)
        print(f"wrote {o}")
        return 0

    if not args.ft_arm or not args.format:
        raise SystemExit("--ft-arm and --format are required")
    run = cfg["runs"].get("zero_shot")
    adapter = cfg["adapters"].get(args.ft_arm)
    missing = [k for k, v in (("runs.zero_shot", run), (f"adapters.{args.ft_arm}", adapter))
               if not v]
    items_dir = Path(args.items or Path(cfg["outputs"]["acts_dir"]) / "zero_shot" / "items")
    out = Path(args.out or Path(cfg["outputs"]["acts_dir"]) / f"patch_{args.ft_arm}")
    out.mkdir(parents=True, exist_ok=True)
    if missing:
        print(f"not runnable yet, unset in the config: {missing}")
        if args.execute:
            return 2
    cands = C.read_jsonl(items_dir / "candidates.jsonl")
    sel = select_items(cands, args.n or int(pc["n_items"]), int(pc["per_service_cap"]),
                       int(pc["seed"]), bool(pc["oversample_non_bad"]))
    plan = {"ft_arm": args.ft_arm, "adapter": adapter, "format": args.format,
            "base_run": run, "layers": layers, "conditions": ["own"] + list(pc["controls"]),
            "n_items": len(sel), "n_services": len({s["service"] for s in sel}),
            "run_grade_counts": C.class_counts(s["judgment"] for s in sel),
            "forwards_per_item": 2 + len(layers) * (1 + len(pc["controls"])),
            "n_documents": len({s["chunk_id"] for s in sel})}
    C.write_json(out / "patch_plan.json", plan)
    print(json.dumps(plan, indent=2))
    if not args.execute or missing:
        print("DRY RUN: nothing loaded.")
        return 0

    import torch
    from transformers import AutoTokenizer
    from rq3_v4_items import load_run_chunks
    os.chdir(C.REPO)
    run_dir = Path(run)
    tok = AutoTokenizer.from_pretrained(cfg["spine_model"])
    label_ids = K.label_token_ids(tok)
    runner = K.make_runner(cfg.get("run_config"))
    chunks = load_run_chunks(run_dir, cfg.get("run_config"))
    raws = K.raw_by_chunk(run_dir)
    by_doc = collections.defaultdict(list)
    for s in sel:
        by_doc[s["chunk_id"]].append(s)

    # token sequences, verified against the run's prompt hash
    seqs = {}
    for cid, its in by_doc.items():
        user = runner.format_prompt(chunks[cid], "")
        want = (raws.get(cid) or {}).get("prompt_sha256")
        if not want or C.sha256(user) != want:
            raise SystemExit(f"{cid}: rebuilt prompt does not match raw_responses.jsonl")
        served = K.serve_string(tok, user, args.format)
        p_ids = K.encode_served(tok, served).input_ids
        sfx = {}
        for it in its:
            pre, how = K.judgment_prefix((raws.get(cid) or {}).get("text"),
                                         it["title"], it.get("category"), it.get("topic"))
            sfx[it["candidate_id"]] = (tok(pre, add_special_tokens=False).input_ids, how)
        seqs[cid] = (p_ids, sfx)

    t0 = time.time()
    model, impl = K.load_model(cfg["spine_model"], adapter,
                               list(cfg["capture"]["attn_implementation"]))
    stack_n = len(K.decoder_layers(model))
    base_vec, base_grade, base_probs, masses = {}, {}, {}, []

    def prompt_pass(p_ids):
        _, cache = K.forward_prompt(model, torch.tensor([p_ids]), [], [],
                                    int(cfg["capture"].get("prefill_chunk") or 0))
        return cache, K.snapshot_cache(cache)

    # ---- pass 1: base (adapter disabled), cache the vector at position -1 ------------
    with model.disable_adapter():
        for cid, (p_ids, sfx) in seqs.items():
            cache, snap = prompt_pass(p_ids)
            for iid, (s_ids, _) in sfx.items():
                v, pr, m, _ = K.run_suffix(model, cache, snap, torch.tensor([s_ids]),
                                           layers, label_ids)
                base_vec[iid], base_probs[iid] = v, pr
                base_grade[iid] = LABELS[int(np.argmax(pr))]
                masses.append(m)
            del cache
            torch.cuda.empty_cache()
    t_base = time.time() - t0
    med = float(np.median(masses))
    agree = np.mean([base_grade[s["candidate_id"]] == s["judgment"] for s in sel])
    gates = {"base_label_mass_median": med, "base_grade_agreement_with_run": float(agree),
             "min_label_mass": cfg["capture"]["min_label_mass"],
             "min_grade_agreement": cfg["capture"]["min_grade_agreement"]}
    gates["passed"] = (med >= gates["min_label_mass"]
                       and agree >= gates["min_grade_agreement"])
    print("gates:", gates, flush=True)
    if not gates["passed"]:
        C.write_json(out / "patch_report.json", {**plan, "gates": gates, "verdict": "VOID"})
        print("ABORT: the base readout does not reproduce the run; nothing is reported.")
        return 3
    donors = assign_donors(sel, base_grade, int(pc["seed"]) + 1)

    # ---- pass 2: fine-tuned, patched ----------------------------------------------------
    rows = []
    svc = {s["candidate_id"]: s["service"] for s in sel}
    for cid, (p_ids, sfx) in seqs.items():
        cache, snap = prompt_pass(p_ids)
        for iid, (s_ids, how) in sfx.items():
            head, last = s_ids[:-1], s_ids[-1:]
            if head:
                K.run_suffix(model, cache, snap, torch.tensor([head]), [], label_ids)
            snap2 = K.snapshot_cache(cache)
            ftv, pr, _, _ = K.run_suffix(model, cache, snap2, torch.tensor([last]),
                                         layers, label_ids)
            row = {"candidate_id": iid, "service": svc[iid], "prefix_source": how,
                   "base": base_grade[iid], "unpatched": LABELS[int(np.argmax(pr))],
                   "base_log_odds": log_odds_of(base_probs[iid]),
                   "unpatched_log_odds": log_odds_of(pr),
                   "donors": donors[iid], "donor_base": {}, "cond": {}}
            for kind in ("discordant", "concordant"):
                d = donors[iid][kind]
                row["donor_base"][kind] = base_grade.get(d) if d else None
            for L in layers:
                res = {}
                vecs = {"own": base_vec[iid][L], "identity": ftv[L]}
                for kind in ("discordant", "concordant"):
                    if f"mismatched_{kind}" in pc["controls"] and donors[iid][kind]:
                        vecs[kind] = base_vec[donors[iid][kind]][L]
                lo = {}
                for cond, vec in vecs.items():
                    _, prp, _, _ = K.run_suffix(
                        model, cache, snap2, torch.tensor([last]), [], label_ids,
                        replace={L: (-1, torch.as_tensor(vec))})
                    res[cond] = LABELS[int(np.argmax(prp))]
                    lo[cond] = log_odds_of(prp)
                row["cond"][str(L)] = res
                row.setdefault("log_odds", {})[str(L)] = lo
            rows.append(row)
        del cache
        torch.cuda.empty_cache()
    C.write_jsonl(out / "patch_items.jsonl", rows)
    summ = summarize(rows, layers)
    import transformers
    report = {**plan, "gates": gates, "attn_implementation": impl,
              "decoder_layers": stack_n, "seconds_total": round(time.time() - t0, 1),
              "seconds_base_pass": round(t_base, 1),
              "versions": {"torch": torch.__version__,
                           "transformers": transformers.__version__},
              "summary": summ,
              "verdict": ("VOID: identity patch changed a prediction"
                          if not summ["identity_exact"] else "see summary")}
    C.write_json(out / "patch_report.json", report)
    print(f"wrote {out / 'patch_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
