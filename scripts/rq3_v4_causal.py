#!/usr/bin/env python3
"""RQ3 v4 GPU interventions for analyses F (probe direction), G (SAE attribution and edits)
and H (trace the grade to the text). Dry run by default; `--execute` loads the model.

    python scripts/rq3_v4_causal.py F --execute     # erase / add the probe direction
    python scripts/rq3_v4_causal.py G-attrib --execute [--sae-variant seed1_262k]
    python scripts/rq3_v4_causal.py G-edit --execute   [--sae-variant seed1_262k]
    python scripts/rq3_v4_causal.py H --execute     # KV-gradient trace and occlusion

Every outcome is read at the grade slot (rq3_v4_capture.judgment_prefix), and the outcome
metric is fixed in advance: the log-odds of (bad or blocker) against (good or neutral)
over the four grade-token logits, plus the argmax grade.

F  At layer L the class-mean-difference direction u (fitted on training services only,
   by `rq3_v4_analyses.py F-directions`) is erased by mean-centred projection, or added
   with +/- 2 standard deviations of the training projection. Two sites, the grade slot
   (a one-token pass from a restored cache) and the quote tokens (a full prompt pass with
   the edit). Controls: random unit directions with the same edit size, and the same edit
   at an unrelated sentence of the document.
G  Attribution patching at the grade slot: one backward pass through the last token gives
   g = d(log-odds)/dh at layer L, and feature j scores a_j * (w_dec[j] . g). The SAE error
   term e = h - decode(encode(h)) is kept as its own node (e . g). Selection on training
   services and held-out edits are split between `rq3_v4_analyses.py G-select` and
   `G-edit` here.
H  Gradient times input on the key-value cache: one backward pass from the grade slot into
   the cached keys and values of every prompt position (all layers that still hold that
   position) gives a score per token, summed per sentence. On a subsample, the top
   sentence and a random sentence of similar length are deleted and the prompt rerun.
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

LONG_PROMPT, PREFILL = 12000, 4096
ADV_IDX, NOT_IDX = (2, 3), (0, 1)          # positions in K.LABELS = good, neutral, bad, blocker


def log_odds(label_logits):
    """log P(bad or blocker) - log P(good or neutral) from the four grade-token logits."""
    import torch
    l = label_logits
    return torch.logsumexp(l[list(ADV_IDX)], 0) - torch.logsumexp(l[list(NOT_IDX)], 0)


def slot_forward(model, cache, snap, last_ids, label_ids, layer=None, replace_fn=None,
                 want_grad=False):
    """One pass of `last_ids` from a restored cache.

    With `replace_fn`, layer `layer`'s output at the last position is replaced by
    replace_fn(h). With `want_grad`, the last-position output of `layer` becomes a leaf
    and its gradient of the log-odds is returned. Returns (log_odds, grade_index, h, g).
    """
    import torch
    K.restore_cache(cache, snap)
    dev = next(model.parameters()).device
    box = {}
    handle = None
    stack = K.decoder_layers(model)
    h_last = stack[-1].register_forward_hook(
        lambda _m, _i, out: box.__setitem__("last", (out[0] if isinstance(out, tuple) else out)[0, -1]))
    if layer is not None:
        mod = K.decoder_layers(model)[layer]

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            v = h[:, -1, :]
            if replace_fn is not None:
                v = replace_fn(v[0])[None].to(h.dtype)
            if want_grad:
                v = v.detach().float().requires_grad_(True)
                box["leaf"] = v
                v2 = v.to(h.dtype)
            else:
                v2 = v
            box["h"] = v.detach()[0].float()
            h = torch.cat([h[:, :-1, :], v2[:, None, :]], 1)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        handle = mod.register_forward_hook(hook)
    try:
        ctx = torch.enable_grad() if want_grad else torch.no_grad()
        with ctx:
            o = model(input_ids=last_ids.to(dev), past_key_values=cache, use_cache=True,
                      logits_to_keep=1)
            lab = K.label_logits_f32(model, box["last"], label_ids)
            m = log_odds(lab)
            g = None
            if want_grad:
                m.backward()
                g = box["leaf"].grad[0].float().detach()
    finally:
        h_last.remove()
        if handle is not None:
            handle.remove()
    return float(m.detach()), int(lab.detach().argmax()), box.get("h"), g


def edit_direction(h, u, mode: str, mu: float = 0.0, size: float = 0.0):
    """erase: h - ((h . u) - mu) u ; add: h + size * u ; u is a unit vector."""
    if mode == "erase":
        return h - ((h @ u) - mu)[..., None] * u
    if mode == "add":
        return h + size * u
    raise ValueError(mode)


def prompt_edit_cache(model, ids, layer: int, positions, fn):
    """Prompt pass with layer `layer`'s output edited by fn(h) at `positions` (token
    indices), returning the resulting cache. Used to edit the quote tokens themselves."""
    import torch
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    pos = torch.as_tensor(sorted(set(positions)), dtype=torch.long, device=dev)
    mod = K.decoder_layers(model)[layer]

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[0, pos] = fn(h[0, pos].float()).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    cache = DynamicCache(config=model.config)
    hd = mod.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=ids.to(dev), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
    finally:
        hd.remove()
    return cache


def random_unit(d: int, rng, like=None):
    import torch
    v = torch.as_tensor(rng.normal(size=d), dtype=torch.float32)
    if like is not None:
        v = v.to(like.device)
    return v / v.norm()


def sae_attribution(sae, h, g, top: int = 200) -> dict:
    """Attribution of each SAE feature and of the error term to the log-odds."""
    import torch
    dt = sae.w_enc.dtype
    a = sae.encode(h[None].to(dt))[0]
    contrib = (a * (sae.w_dec @ g.to(dt))).float()
    err = h.float() - sae.decode(a[None])[0].float()
    nz = torch.nonzero(a > 0).flatten()
    order = nz[torch.argsort(-contrib[nz].abs())][:top]
    return {"features": order.cpu().tolist(), "attr": contrib[order].cpu().tolist(),
            "act": a[order].cpu().tolist(), "error_attr": float(err @ g.float()),
            "total_attr": float(contrib.sum()), "n_active": int(len(nz))}


def kv_trace(model, cache, snap, suffix_ids, label_ids, n_prompt: int) -> np.ndarray:
    """Gradient x input on every cached key and value, summed per prompt position."""
    import torch
    K.restore_cache(cache, snap)
    leaves = []
    for lay in cache.layers:
        k = lay.keys.detach().float().requires_grad_(True)
        v = lay.values.detach().float().requires_grad_(True)
        lay.keys, lay.values = k.to(lay.keys.dtype), v.to(lay.values.dtype)
        leaves.append((k, v, getattr(lay, "is_sliding", False)))
    dev = next(model.parameters()).device
    box = {}
    h_last = K.decoder_layers(model)[-1].register_forward_hook(
        lambda _m, _i, out: box.__setitem__("last", (out[0] if isinstance(out, tuple) else out)[0, -1]))
    try:
        with torch.enable_grad():
            model(input_ids=suffix_ids.to(dev), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
            m = log_odds(K.label_logits_f32(model, box["last"], label_ids))
            m.backward()
    finally:
        h_last.remove()
    score = np.zeros(n_prompt)
    for k, v, sliding in leaves:
        if k.grad is None:
            continue
        s = ((k.grad * k).sum((0, 1, 3)) + (v.grad * v).sum((0, 1, 3))).detach().cpu().numpy()
        n = s.shape[0]
        score[n_prompt - n:] += s[:n_prompt] if n <= n_prompt else s[-n_prompt:]
    K.restore_cache(cache, snap)
    return score


def sentence_scores(tok_scores: np.ndarray, sent_ranges: list) -> list[float]:
    return [float(sum(tok_scores[a:b].sum() for a, b in rr)) for rr in sent_ranges]


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def _setup(cfg, adapter_arm=None):
    import torch  # noqa: F401
    from transformers import AutoTokenizer
    from rq3_v4_items import load_run_chunks
    os.chdir(C.REPO)
    run_dir = Path(cfg["runs"]["zero_shot"])
    tok = AutoTokenizer.from_pretrained(cfg["spine_model"])
    runner = K.make_runner(cfg.get("run_config"))
    chunks = load_run_chunks(run_dir, cfg.get("run_config"))
    raws = K.raw_by_chunk(run_dir)
    adapter = cfg["adapters"].get(adapter_arm) if adapter_arm else None
    model, impl = K.load_model(cfg["spine_model"], adapter,
                               list(cfg["capture"]["attn_implementation"]))
    return tok, runner, chunks, raws, model, impl


def _items(cfg, n):
    import rq3_v4_patch as Pm
    cands = C.read_jsonl(Path(cfg["outputs"]["acts_dir"]) / "zero_shot" / "items" /
                         "candidates.jsonl")
    sel = Pm.select_items(cands, n, int(cfg["patch"]["per_service_cap"]),
                          int(cfg["patch"]["seed"]), True)
    by_doc = collections.defaultdict(list)
    for it in sel:
        by_doc[it["chunk_id"]].append(it)
    return sel, by_doc


def _slot(tok, runner, chunk, raw, it, fmt, model, label_ids, text_override=None):
    """Prompt cache plus the cache after the prefix head; returns what a slot edit needs."""
    import torch
    if text_override is not None:
        chunk = type(chunk)({"chunk_id": chunk.chunk_id, "text": text_override,
                             "service_name": chunk.service_name,
                             "document_type": chunk.document_type, "doc_id": chunk.doc_id,
                             "heading_path": chunk.heading_path})
    user = runner.format_prompt(chunk, "")
    if text_override is None and raw and raw.get("prompt_sha256") and \
            C.sha256(user) != raw["prompt_sha256"]:
        raise SystemExit(f"{chunk.chunk_id}: prompt hash mismatch")
    served = K.serve_string(tok, user, fmt)
    p_ids = K.encode_served(tok, served).input_ids
    pre, how = K.judgment_prefix((raw or {}).get("text"), it["title"], it.get("category"),
                                 it.get("topic"))
    s_ids = tok(pre, add_special_tokens=False).input_ids
    # A prompt above LONG_PROMPT tokens is fed through the cache in pieces. The single
    # 21k-token pass left under 1 GB free and failed beside the SAEs or a second cache.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    _, cache = K.forward_prompt(model, torch.tensor([p_ids]), [], [],
                                PREFILL if len(p_ids) > LONG_PROMPT else 0)
    snap = K.snapshot_cache(cache)
    if len(s_ids) > 1:
        K.run_suffix(model, cache, snap, torch.tensor([s_ids[:-1]]), [], label_ids)
    snap2 = K.snapshot_cache(cache)
    return cache, snap, snap2, torch.tensor([s_ids[-1:]]), torch.tensor([s_ids]), p_ids, \
        served, user, how


def _partial(outd, args, rows, every: int = 10) -> None:
    """Salvage file: the rows so far, rewritten every `every` items. A job that dies at
    item 250 of 300 would otherwise leave nothing."""
    if len(rows) % every == 0:
        C.write_jsonl(outd / f"{args.step}_{args.sae_variant}.partial.jsonl", rows)
        print(f"  {len(rows)} items", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("F", "G-attrib", "G-edit", "H"))
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--sae-variant", default="main", choices=("main", "seed1_262k", "seed0_262k"))
    ap.add_argument("--format", default="chat", choices=("chat", "bare"))
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    K.configure(cfg)
    A = cfg["analyses"]
    acts = Path(cfg["outputs"]["acts_dir"])
    outd = acts / "causal"
    outd.mkdir(parents=True, exist_ok=True)
    need = {"F": [acts / "F_directions.npz"], "G-attrib": [],
            "G-edit": [C.REPO / cfg["outputs"]["results_dir"] / f"G_selection_{args.sae_variant}.json"],
            "H": []}[args.step]
    plan = {"step": args.step, "sae_variant": args.sae_variant, "format": args.format,
            "inputs_missing": [str(p) for p in need if not p.exists()],
            "run": cfg["runs"].get("zero_shot")}
    print(json.dumps(plan, indent=2))
    if not args.execute or plan["inputs_missing"] or not plan["run"]:
        print("DRY RUN: nothing loaded.")
        return 0

    import torch
    tok, runner, chunks, raws, model, impl = _setup(cfg)
    label_ids = K.label_token_ids(tok)
    rng = np.random.default_rng(0)
    rows = []
    t0 = time.time()

    if args.step == "F":
        D = np.load(acts / "F_directions.npz")
        layers = [int(x) for x in D["layers"]]
        sel, by_doc = _items(cfg, int(A["F"]["n_items"]))
        fold_of = json.loads(str(D["service_fold"]))
        cmap = {r["candidate_id"]: r for r in sel}
        items_dir = acts / "zero_shot" / "items"
        sents = collections.defaultdict(list)
        for r in C.read_jsonl(items_dir / "sentences.jsonl"):
            sents[r["chunk_id"]].append(r)
        for cid, its in by_doc.items():
            for it in its:
                # A service with no quote-anchored row took no part in fitting any fold's
                # direction, so every fold's direction is held out for it; fold 0 is used.
                f = int(fold_of.get(it["service"], 0))
                cache, snap, snap2, last, full, p_ids, served, user, how = _slot(
                    tok, runner, chunks[cid], raws.get(cid), it, args.format, model, label_ids)
                lo0, gi0, _, _ = slot_forward(model, cache, snap2, last, label_ids)
                row = {"candidate_id": it["candidate_id"], "service": it["service"],
                       "base_log_odds": lo0, "base_grade": K.LABELS[gi0], "edits": {}}
                for L in layers:
                    u = torch.as_tensor(D[f"u_L{L}_f{f}"], device="cuda:0")
                    mu, sd = float(D[f"mu_L{L}_f{f}"]), float(D[f"sd_L{L}_f{f}"])
                    eds = {"erase": ("erase", u, mu, 0.0), "add_pos": ("add", u, 0.0, 2 * sd),
                           "add_neg": ("add", u, 0.0, -2 * sd)}
                    for r in range(int(A["F"]["n_random"])):
                        ur = random_unit(u.shape[0], rng, u)
                        eds[f"rand{r}_erase"] = ("erase", ur, 0.0, 0.0)
                        eds[f"rand{r}_add_pos"] = ("add", ur, 0.0, 2 * sd)
                    for name, (mode, uu, m_, s_) in eds.items():
                        lo, gi, _, _ = slot_forward(
                            model, cache, snap2, last, label_ids, layer=L,
                            replace_fn=lambda h, uu=uu, mode=mode, m_=m_, s_=s_:
                            edit_direction(h.float(), uu, mode, m_, s_))
                        row["edits"][f"slot_L{L}_{name}"] = {"log_odds": lo,
                                                             "grade": K.LABELS[gi]}
                # quote-token site, primary layer, on the first n_quote_items items
                if len(rows) < int(A["F"]["n_quote_items"]):
                    L = int(cfg["layers"]["primary"])
                    if f"u_L{L}_f{f}" in D.files:
                        p = K.plan_chunk(tok, runner, chunks[cid], raws.get(cid), args.format,
                                         [cmap[it["candidate_id"]]], sents[cid],
                                         int(cfg["capture"]["max_len"]))
                        q_pos = [t for _, rr in p["cand"] for a, b in rr for t in range(a, b)]
                        others = [rr for _, rr in p["sent"]]
                        u = torch.as_tensor(D[f"u_L{L}_f{f}"], device="cuda:0")
                        mu, sd = float(D[f"mu_L{L}_f{f}"]), float(D[f"sd_L{L}_f{f}"])
                        far = None
                        if others and q_pos:
                            cand_far = [rr for rr in others
                                        if rr and abs(rr[0][0] - q_pos[0]) > 2048]
                            if cand_far:
                                rr = cand_far[int(rng.integers(len(cand_far)))]
                                far = [t for a, b in rr for t in range(a, b)]
                        conds = {"quote_erase": (q_pos, "erase", u, mu, 0.0),
                                 "quote_add_pos": (q_pos, "add", u, 0.0, 2 * sd),
                                 "quote_rand_erase": (q_pos, "erase",
                                                      random_unit(u.shape[0], rng, u), 0.0, 0.0)}
                        if far:
                            conds["unrelated_sentence_erase"] = (far, "erase", u, mu, 0.0)
                        for name, (pp, mode, uu, m_, s_) in conds.items():
                            if not pp:
                                continue
                            c2 = prompt_edit_cache(
                                model, torch.tensor([p_ids]), L, pp,
                                lambda h, uu=uu, mode=mode, m_=m_, s_=s_:
                                edit_direction(h, uu, mode, m_, s_))
                            sn = K.snapshot_cache(c2)
                            lo, gi, _, _ = slot_forward(model, c2, sn, full, label_ids)
                            row["edits"][f"{name}_L{L}"] = {"log_odds": lo,
                                                            "grade": K.LABELS[gi]}
                            del c2
                rows.append(row)
                _partial(outd, args, rows)
                del cache
                cache = snap = snap2 = None
                torch.cuda.empty_cache()
        C.write_jsonl(outd / "F_causal_items.jsonl", rows)

    if args.step in ("G-attrib", "G-edit"):
        from sae_common import load_sae
        s = cfg["sae"]
        v = A["G"]["variants"][args.sae_variant]
        import torch as _t
        dt = getattr(_t, v.get("dtype", "float32"))
        # A 262k SAE is 11.3 GB in float32 per layer, so those variants run on fewer
        # layers and in bfloat16 to fit beside the 55 GB model on one 80 GB card.
        saes = {L: load_sae(L, s["root"], v["width"], v["l0"]).to("cuda:0", dt)
                for L in v.get("layers", s["layers"])}
        sel, by_doc = _items(cfg, int(A["G"]["n_items"]))
        if args.step == "G-edit":
            S = json.loads((C.REPO / cfg["outputs"]["results_dir"] /
                            f"G_selection_{args.sae_variant}.json").read_text())
        for cid, its in by_doc.items():
            for it in its:
                cache, snap, snap2, last, *_ = _slot(tok, runner, chunks[cid], raws.get(cid),
                                                     it, args.format, model, label_ids)
                row = {"candidate_id": it["candidate_id"], "service": it["service"],
                       "layers": {}}
                for L, sae in saes.items():
                    lo, gi, h, g = slot_forward(model, cache, snap2, last, label_ids,
                                                layer=L, want_grad=True)
                    row["base_log_odds"], row["base_grade"] = lo, K.LABELS[gi]
                    if args.step == "G-attrib":
                        row["layers"][str(L)] = sae_attribution(sae, h.to("cuda:0"), g)
                        continue
                    f = str(S["service_fold"][it["service"]])
                    res = {}
                    for k in A["G"]["k"]:
                        feats = S["selected"][str(L)][f][: int(k)]
                        if not feats:
                            continue
                        active = torch.nonzero(sae.encode(h[None].to("cuda:0"))[0] > 0).flatten()
                        import rq3_v4_sae as SA
                        conds = {"ablate_top": ("ablate", feats, 0.0)}
                        for a in A["G"]["steer_alpha"]:
                            conds[f"steer_top_{a}"] = ("steer", feats, float(a))
                        for r in range(int(A["G"]["n_random"])):
                            pool = active.cpu().numpy()
                            if len(pool) < len(feats):
                                pool = np.arange(sae.w_enc.shape[1])
                            rnd = rng.choice(pool, size=len(feats), replace=False).tolist()
                            conds[f"ablate_random_{r}"] = ("ablate", rnd, 0.0)
                            for a in A["G"]["steer_alpha"]:
                                conds[f"steer_random_{r}_{a}"] = ("steer", rnd, float(a))
                        out = {}
                        for name, (mode, ff, a) in conds.items():
                            ft = torch.as_tensor(ff, device="cuda:0")
                            lo2, gi2, _, _ = slot_forward(
                                model, cache, snap2, last, label_ids, layer=L,
                                replace_fn=lambda hh, ft=ft, mode=mode, a=a, sae=sae:
                                SA.edit_vector(sae, hh.float(), ft, mode, a))
                            out[name] = {"log_odds": lo2, "grade": K.LABELS[gi2]}
                        res[str(k)] = out
                    row["layers"][str(L)] = res
                rows.append(row)
                _partial(outd, args, rows)
                del cache
                cache = snap = snap2 = None
                torch.cuda.empty_cache()
        C.write_jsonl(outd / f"{args.step}_{args.sae_variant}.jsonl", rows)

    if args.step == "H":
        sel, by_doc = _items(cfg, int(A["H"]["n_items"]))
        items_dir = acts / "zero_shot" / "items"
        sby = collections.defaultdict(list)
        for r in C.read_jsonl(items_dir / "sentences.jsonl"):
            sby[r["chunk_id"]].append(r)
        n_occ = int(A["H"]["n_occlusion"])
        for cid, its in by_doc.items():
            for it in its:
                cache, snap, snap2, last, full, p_ids, served, user, how = _slot(
                    tok, runner, chunks[cid], raws.get(cid), it, args.format, model, label_ids)
                p = K.plan_chunk(tok, runner, chunks[cid], raws.get(cid), args.format, [],
                                 sby[cid], int(cfg["capture"]["max_len"]))
                tok_scores = kv_trace(model, cache, snap, full, label_ids, len(p_ids))
                sc = sentence_scores(tok_scores, [rr for _, rr in p["sent"]])
                row = {"candidate_id": it["candidate_id"], "service": it["service"],
                       "chunk_id": cid, "sentence_ids": [k for k, _ in p["sent"]],
                       "sentence_scores": sc, "prefix_source": how}
                if len(rows) < n_occ and sc:
                    lo0, *_ = slot_forward(model, cache, snap2, last, label_ids)
                    srows = {r["sentence_id"]: r for r in sby[cid]}
                    top = row["sentence_ids"][int(np.argmax(np.abs(sc)))]
                    tl = srows[top]["n_words"]
                    alts = [k for k in row["sentence_ids"] if k != top
                            and abs(srows[k]["n_words"] - tl) <= max(3, 0.3 * tl)]
                    rnd = alts[int(rng.integers(len(alts)))] if alts else None
                    row["occlusion"] = {"base_log_odds": lo0}
                    for name, sid in (("top", top), ("random_similar_length", rnd)):
                        if sid is None:
                            continue
                        a, b = srows[sid]["span"]
                        txt = chunks[cid].text[:a] + chunks[cid].text[b:]
                        c2, _, sn2, l2, *_ = _slot(tok, runner, chunks[cid], raws.get(cid), it,
                                                   args.format, model, label_ids,
                                                   text_override=txt)
                        lo, gi, _, _ = slot_forward(model, c2, sn2, l2, label_ids)
                        row["occlusion"][name] = {"sentence_id": sid, "log_odds": lo,
                                                  "grade": K.LABELS[gi]}
                        del c2
                rows.append(row)
                _partial(outd, args, rows)
                del cache
                cache = snap = snap2 = None
                torch.cuda.empty_cache()
        C.write_jsonl(outd / "H_trace_items.jsonl", rows)

    C.write_json(outd / f"{args.step}_{args.sae_variant}_report.json",
                 {**plan, "attn": impl, "n_rows": len(rows),
                  "seconds": round(time.time() - t0, 1)})
    print(f"wrote {outd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
