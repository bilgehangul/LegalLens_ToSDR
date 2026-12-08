#!/usr/bin/env python3
"""RQ3 v4 activation capture on the spine (HF transformers, one GPU). Dry run by default.

    python scripts/rq3_v4_capture.py --arm zero_shot                 # plan only, no model
    python scripts/rq3_v4_capture.py --arm zero_shot --execute       # load model, capture

Reads the item tables written by `rq3_v4_items.py` and, for every chunk (one chunk per
document in v4), runs ONE forward pass over the exact Stage A prompt the run sent. It
stores, at every sweep layer:

    cand   the residual stream mean-pooled over the tokens of each candidate's quote
    sent   the same over each sentence of the document (S3 within-document contrast)

and, if `capture.judgment_position` is on, for each candidate:

    candj  the residual at the last token before the grade value, after a teacher-forced
           prefix that makes the candidate the first object of the answer, plus the
           probability of each grade token there

## Which positions can see the model's own output

None of `cand` or `sent` can. They are read in a forward pass over the prompt alone,
before any generated token exists, and attention is causal, so the state at a quote token
depends only on the prompt up to that token. Two consequences are stated in the design
document. The state at a clause has not yet seen the grade definitions, which the v4
prompt places after the document. And on 5 of every 6 layers Gemma-3 attends only to the
previous 1,024 tokens (`sliding_window` 1024 in the model config).

`candj` does see model output, namely the candidate's own title, category, and topic, and
nothing else. It is reported as a separate readout and never as the S1 headline.

## Fidelity gates (all written to `capture_report.json`)

* Prompt identity. The rebuilt user prompt must hash to the `prompt_sha256` that Stage A
  wrote to raw_responses.jsonl for that chunk. A mismatch stops the run.
* Token count. The HF token count of the served string must equal the prompt token
  count vLLM recorded, when one was recorded.
* No truncation. A prompt longer than `capture.max_len` is refused and listed.
* Grade agreement. At `candj`, the argmax over the four grade tokens is compared with the
  grade the run actually wrote for that candidate.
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

LABELS = ("good", "neutral", "bad", "blocker")


# ---------------------------------------------------------------------------------------
# Layers and prompts (no torch needed)
# ---------------------------------------------------------------------------------------

def sweep_layers(cfg: dict, n_layers: int = 62) -> list[int]:
    lay = cfg["layers"]
    step = int(lay["sweep_step"])
    s = set(range(1, n_layers, step)) | set(int(x) for x in lay["reported"])
    return sorted(x for x in s if 0 <= x < n_layers)


def make_runner(run_config: str | None, template: str | None = None):
    """A StageARunner used only for `format_prompt`."""
    from omegaconf import OmegaConf
    sys.path.insert(0, str(C.REPO))
    import _bootstrap  # noqa: F401
    from src.pipelines.stage_a import StageARunner
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "rq3_v4_prompt"
    tmp.mkdir(parents=True, exist_ok=True)
    if template:
        cfg = OmegaConf.create({"prompt": {"path": template}})
    else:
        from src.utils.config import load_experiment_config
        os.chdir(C.REPO)
        cfg = load_experiment_config(run_config, cli_overrides=["model.provider=mock"])
    return StageARunner(cfg, tmp, "rq3_v4", arm="zero_shot")


def serve_string(tok, user: str, fmt: str) -> str:
    """The string the run sent to vLLM: chat template for base, bare for an adapter
    (src/models/vllm_local.py `_format_prompt`)."""
    if fmt == "bare":
        return user
    if fmt == "chat":
        return tok.apply_chat_template([{"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True)
    raise ValueError(f"format must be chat or bare, got {fmt!r}")


def encode_served(tok, served: str, **kw):
    """Tokenize the served string the way the run did.

    The chat template already begins with the BOS token, and on the v4 E2B run vLLM's
    recorded prompt count is exactly one less than a default HF tokenization of the
    templated string (73 of 73 documents, this session). So BOS is added only when the
    string does not already start with it.
    """
    bos = getattr(tok, "bos_token", None)
    if BOS_POLICY == "vllm_default":
        # The v4 Gemma-3 27B runs: vLLM tokenized the templated string with its default
        # add_special_tokens=True, so the served sequence starts with two BOS tokens. The
        # recorded prompt count equals this tokenization on 73 of 73 documents of the
        # zero-shot run and of both fine-tuned runs (2026-11-13), and is one more than
        # the single-BOS count.
        return tok(served, add_special_tokens=True, **kw)
    return tok(served, add_special_tokens=not (bos and served.startswith(bos)), **kw)


BOS_POLICY = "single"


def configure(cfg: dict) -> None:
    """Set module switches from the `rq3_v4` config block (called by every GPU script)."""
    global BOS_POLICY
    BOS_POLICY = str((cfg.get("capture") or {}).get("bos_policy", "single"))


def raw_by_chunk(run_dir: Path) -> dict[str, dict]:
    """Last successful raw_responses.jsonl row per chunk (Stage A)."""
    out: dict[str, dict] = {}
    for r in C.read_jsonl(run_dir / "raw_responses.jsonl"):
        if r.get("stage", "A") != "A" or r.get("error"):
            continue
        out[r["chunk_id"]] = r
    return out


# ---------------------------------------------------------------------------------------
# Teacher-forced prefix: the candidate as the first object of the answer
# ---------------------------------------------------------------------------------------

def judgment_prefix(raw_text: str | None, title: str, category: str | None,
                    topic: str | None) -> tuple[str, str]:
    """Text the model would have produced up to the opening quote of the grade value.

    With the run's raw response available, the response opening (anything before the
    first object, such as a code fence and `[`) is kept verbatim and followed by this
    candidate's own object, verbatim, up to `"judgment": "`. So the layout, key order and
    escaping are the model's own, and no earlier object (with its grade) is in context.
    Without a raw response (v3 runs), a v3-layout prefix is synthesised.
    Returns (prefix, source) with source "raw" or "synthetic".
    """
    if raw_text:
        dec = json.JSONDecoder()
        first = raw_text.find("{")
        k = 0
        while first >= 0:
            k = raw_text.find('"title"', k)
            if k < 0:
                break
            obj_start = raw_text.rfind("{", 0, k)
            colon = raw_text.find(":", k)
            start = colon + 1
            while start < len(raw_text) and raw_text[start].isspace():
                start += 1
            try:
                val, _ = dec.raw_decode(raw_text, start)
            except json.JSONDecodeError:
                k += 7
                continue
            if isinstance(val, str) and val.strip() == str(title).strip():
                j = raw_text.find('"judgment"', k)
                nxt = raw_text.find('"title"', k + 7)
                if j > 0 and (nxt < 0 or j < nxt):
                    q = raw_text.find('"', raw_text.find(":", j) + 1)
                    if q > 0:
                        return raw_text[:first] + raw_text[obj_start:q + 1], "raw"
            k += 7
    t = json.dumps(title or "", ensure_ascii=False)
    head = f'[\n  {{\n    "title": {t},\n'
    if category is not None:
        head += f'    "category": {json.dumps(category or "", ensure_ascii=False)},\n'
    head += f'    "topic": {json.dumps(topic or "", ensure_ascii=False)},\n    "judgment": "'
    return head, "synthetic"


# ---------------------------------------------------------------------------------------
# Torch helpers (imported lazily)
# ---------------------------------------------------------------------------------------

def decoder_layers(model):
    """The decoder ModuleList, found by size, as in scripts/patch_judgment.py."""
    import torch.nn as nn
    cfg = model.config
    want = getattr(cfg, "num_hidden_layers", None) or getattr(
        getattr(cfg, "text_config", None), "num_hidden_layers", None)
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) and (want is None or len(mod) == want):
            if best is None or len(name) < len(best[0]):
                best = (name, mod)
    if best is None:
        raise RuntimeError(f"no ModuleList of {want} decoder layers found")
    return best[1]


class Tap:
    """Forward hooks on chosen decoder layers.

    `on_output(layer, hidden)` is called with the layer's output hidden states
    (batch, seq, d). With `replace={layer: (pos, vector)}` the hook writes the vector into
    that position of the layer output before it flows on (activation patching). Layer L's
    output is `hidden_states[L + 1]` in HF's convention, the same object v3 indexed.
    """

    def __init__(self, model, layers, on_output=None, replace=None):
        self.model, self.layers = model, list(layers)
        self.on_output, self.replace = on_output, replace or {}
        self.handles = []

    def __enter__(self):
        stack = decoder_layers(self.model)
        for L in sorted(set(self.layers) | set(self.replace)):
            self.handles.append(stack[L].register_forward_hook(self._hook(L)))
        return self

    def _hook(self, L):
        def fn(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            if L in self.replace:
                pos, vec = self.replace[L]
                h[:, pos, :] = vec.to(h.dtype).to(h.device)
            if self.on_output is not None and L in self.layers:
                self.on_output(L, h)
            return out
        return fn

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def final_norm_and_head(model):
    """(final norm module, lm_head, softcap) of the text decoder, found from the layer stack."""
    stack = decoder_layers(model)
    parent = None
    for _n, mod in model.named_modules():
        if any(ch is stack for ch in mod.children()):
            parent = mod
            break
    if parent is None or not hasattr(parent, "norm"):
        raise RuntimeError("could not find the decoder's final norm")
    cfg = model.config
    cap = getattr(cfg, "final_logit_softcapping", None) or getattr(
        getattr(cfg, "text_config", None), "final_logit_softcapping", None)
    return parent.norm, model.get_output_embeddings(), cap


def label_logits_f32(model, last_hidden, label_ids):
    """The grade-token logits computed in float32 from the last decoder layer's output at
    one position. The model's own bf16 logits near 25 are rounded to steps of 0.125, so a
    log-odds read from them moves in steps of about 0.25; the float32 unembedding of the
    same bf16 hidden state removes that last rounding step."""
    import torch
    norm, head, cap = final_norm_and_head(model)
    x = norm(last_hidden.float()[None])[0].float()
    W = head.weight[torch.as_tensor(label_ids, device=head.weight.device)].float()
    lg = x @ W.T
    if getattr(head, "bias", None) is not None:
        lg = lg + head.bias[torch.as_tensor(label_ids, device=head.weight.device)].float()
    if cap:
        lg = torch.tanh(lg / cap) * cap
    return lg


def snapshot_cache(cache):
    """References to every cache layer's tensors. Updates use torch.cat and reassign, so
    the referenced tensors are never modified and restoring is free."""
    return [(lay.keys, lay.values, getattr(lay, "cumulative_length", None),
             getattr(lay, "is_initialized", True)) for lay in cache.layers]


def restore_cache(cache, snap):
    for lay, (k, v, c, i) in zip(cache.layers, snap):
        lay.keys, lay.values = k, v
        if c is not None:
            lay.cumulative_length = c
        lay.is_initialized = i


def pool_matrix(ranges: list[list[tuple[int, int]]], T: int, start: int = 0):
    """Row-normalised (n_items, T) matrix that averages each item's token ranges.
    `start` is the absolute position of column 0 (chunked prefill)."""
    import torch
    P = torch.zeros(len(ranges), T)
    for i, rr in enumerate(ranges):
        for a, b in rr:
            a, b = max(a - start, 0), min(b - start, T)
            if b > a:
                P[i, a:b] = 1.0
    return P


def forward_prompt(model, ids, layers, ranges, prefill_chunk: int = 0):
    """One pass over the prompt. Returns ({layer: (n_items, d) pooled}, cache).

    Pooling is done inside the hook, so no (T, d) tensor per layer is ever kept. With
    `prefill_chunk` > 0 the prompt is fed in pieces through the cache, which bounds the
    activation and mask memory of a 16k-token pass.
    """
    import torch
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    n = len(ranges)
    sums = {L: None for L in layers}
    counts = torch.tensor([sum(b - a for a, b in rr) for rr in ranges], dtype=torch.float32)
    cache = DynamicCache(config=model.config)
    T = ids.shape[1]
    step = prefill_chunk if prefill_chunk and prefill_chunk < T else T
    for s in range(0, T, step):
        piece = ids[:, s:s + step].to(dev)
        P = pool_matrix(ranges, piece.shape[1], start=s).to(dev)

        def on_out(L, h, P=P):
            v = (P.to(h.dtype) @ h[0]).float().cpu()
            sums[L] = v if sums[L] is None else sums[L] + v

        with torch.no_grad(), Tap(model, layers, on_output=on_out):
            model(input_ids=piece, past_key_values=cache, use_cache=True, logits_to_keep=1)
    den = counts.clamp(min=1)[:, None]
    pooled = {L: (sums[L] / den).numpy() if sums[L] is not None
              else np.zeros((n, 0)) for L in layers}
    return pooled, cache


def run_suffix(model, cache, snap, suffix_ids, layers, label_ids, replace=None):
    """Restore the prompt cache, run `suffix_ids`, and read the last position.

    Returns ({layer: (d,) residual at the last position}, label probabilities over
    `label_ids` renormalised, raw mass on the label tokens, and the full-vocab argmax).
    """
    import torch
    restore_cache(cache, snap)
    dev = next(model.parameters()).device
    got = {}

    n_last = len(decoder_layers(model)) - 1
    last = {}

    def on_out(L, h):
        if L in layers:
            got[L] = h[0, -1].float().cpu().clone()
        if L == n_last:
            last["h"] = h[0, -1]

    taps = sorted(set(layers) | {n_last})
    with torch.no_grad(), Tap(model, taps, on_output=on_out, replace=replace):
        o = model(input_ids=suffix_ids.to(dev), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
        logits = o.logits[0, -1].float()
        p = torch.softmax(logits, -1)
        mass = float(p[label_ids].sum())
        # label probabilities from the float32 unembedding (see label_logits_f32)
        lp = torch.softmax(label_logits_f32(model, last["h"], label_ids), -1)
    return ({L: v.numpy() for L, v in got.items()},
            (lp / lp.sum().clamp(min=1e-12)).cpu().numpy(), mass,
            int(logits.argmax()))


def label_token_ids(tok) -> list[int]:
    """First token of each grade string as it appears after the opening quote.
    Refuses if two grades share a first token, because the readout would then merge them."""
    ids = [tok(f'{g}"', add_special_tokens=False).input_ids[0] for g in LABELS]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"grade labels share a first token: {dict(zip(LABELS, ids))}")
    return ids


def load_model(path: str, adapter: str | None, attn: list[str]):
    import torch
    from transformers import AutoModelForCausalLM
    err = None
    for impl in attn:
        try:
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                     device_map="cuda:0",
                                                     attn_implementation=impl)
            break
        except Exception as e:                       # noqa: BLE001
            err = e
            m = None
    if m is None:
        raise SystemExit(f"could not load {path} with any of {attn}: {err}")
    if adapter:
        from peft import PeftModel
        # Not merged: vLLM served the adapters through its LoRA path (AUDIT item 19), and
        # an unmerged PEFT model computes the same function without bf16 merge rounding.
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    # No step trains anything. Without this, a backward pass (G attribution, H trace)
    # also allocates a gradient for every weight, about 55 GB, and runs out of memory.
    m.requires_grad_(False)
    return m, impl


# ---------------------------------------------------------------------------------------
# Planning (dry run) and execution
# ---------------------------------------------------------------------------------------

def plan_chunk(tok, runner, chunk, raw_row, fmt, cand_rows, sent_rows, max_len,
               verify=True) -> dict:
    """Everything needed to run one chunk, computed without a model."""
    user = runner.format_prompt(chunk, "")
    info = {"chunk_id": chunk.chunk_id, "ok": True, "reasons": []}
    if raw_row is not None and verify:
        want = raw_row.get("prompt_sha256")
        if want and C.sha256(user) != want:
            info["ok"] = False
            info["reasons"].append("prompt sha256 differs from raw_responses.jsonl")
    elif verify:
        info["reasons"].append("no raw_responses row: prompt identity not verified")
    served = serve_string(tok, user, fmt)
    enc = encode_served(tok, served, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    info["n_tokens"] = len(ids)
    rec_n = (raw_row or {}).get("input_tokens") or (raw_row or {}).get("prompt_tokens")
    info["recorded_prompt_tokens"] = rec_n
    if rec_n and int(rec_n) != len(ids):
        info["reasons"].append(f"token count {len(ids)} != recorded {rec_n}")
    if len(ids) > max_len:
        info["ok"] = False
        info["reasons"].append(f"prompt {len(ids)} tokens > max_len {max_len}")
    # The Gemma chat template trims the user message, so search for the trimmed text.
    u = user.strip()
    base = served.find(u)
    tpos = u.find(chunk.text) if chunk.text else -1
    if base < 0 or tpos < 0:
        info["ok"] = False
        info["reasons"].append("chunk text not found verbatim in the served prompt")
        return info
    shift = base + tpos

    def ranges_for(spans):
        rr = []
        for a, b in spans:
            t = C.char_span_to_tokens(offs, a + shift, b + shift)
            if t:
                rr.append(t)
        return rr

    info["ids"], info["user"], info["served"] = ids, user, served
    info["cand"] = [(r["candidate_id"], ranges_for(r.get("fragments") or [r["span"]]))
                    for r in cand_rows if r.get("span")]
    info["sent"] = [(r["sentence_id"], ranges_for([r["span"]])) for r in sent_rows]
    lost = [k for k, rr in info["cand"] + info["sent"] if not rr]
    info["n_unmapped"] = len(lost)
    info["cand"] = [(k, rr) for k, rr in info["cand"] if rr]
    info["sent"] = [(k, rr) for k, rr in info["sent"] if rr]
    return info


def memory_estimate_gb(n_tokens: int, n_layers: int = 62, d: int = 5376, kv_heads: int = 16,
                       head_dim: int = 128, sliding: int = 1024, global_every: int = 6,
                       inter: int = 21504) -> dict:
    """Analytic GPU memory for one bf16 forward of the spine at `n_tokens` (no grad)."""
    n_global = n_layers // global_every
    n_local = n_layers - n_global
    kv = 2 * kv_heads * head_dim * 2                                  # bytes per token per layer
    cache = (n_global * n_tokens + n_local * min(n_tokens, sliding)) * kv
    act = n_tokens * (d * 2 * 4 + inter * 2 * 3)                      # residual copies + MLP
    return {"weights_gb": 54.9, "kv_cache_gb": round(cache / 1e9, 2),
            "peak_activations_gb": round(act / 1e9, 2),
            "eager_attention_scores_gb_per_layer": round(32 * n_tokens ** 2 * 4 / 1e9, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--arm", default="zero_shot", help="run whose prompts are replayed")
    ap.add_argument("--adapter-arm", default=None,
                    help="capture with this arm's adapter (default: base weights)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--format", choices=("auto", "chat", "bare"), default="auto",
                    help="auto = what the run served: chat for base, bare for an adapter")
    ap.add_argument("--template", default=None, help="prompt file instead of the run config")
    ap.add_argument("--allow-unverified-prompt", action="store_true",
                    help="v3 runs have no raw_responses.jsonl; never use on v4")
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--execute", action="store_true", help="load the model and capture")
    args = ap.parse_args()

    cfg = C.load_config(args.config)["rq3_v4"]
    configure(cfg)
    cap = cfg["capture"]
    run = args.run_dir or cfg["runs"].get(args.arm)
    if not run:
        raise SystemExit(f"rq3_v4.runs.{args.arm} is not set")
    run_dir = Path(run)
    adapter = cfg["adapters"].get(args.adapter_arm) if args.adapter_arm else None
    if args.adapter_arm and not adapter:
        raise SystemExit(f"rq3_v4.adapters.{args.adapter_arm} is not set")
    fmt = args.format if args.format != "auto" else ("bare" if adapter else "chat")
    tag = args.arm + (f"__{args.adapter_arm}" if args.adapter_arm else "")
    items = Path(args.items or Path(cfg["outputs"]["acts_dir"]) / args.arm / "items")
    out = Path(args.out or Path(cfg["outputs"]["acts_dir"]) / tag / "acts")

    from rq3_v4_items import load_run_chunks
    from transformers import AutoTokenizer
    os.chdir(C.REPO)
    tok = AutoTokenizer.from_pretrained(cfg["spine_model"])
    runner = make_runner(cfg.get("run_config"), args.template)
    chunks = load_run_chunks(run_dir, cfg.get("run_config"))
    raws = raw_by_chunk(run_dir)
    cands = C.read_jsonl(items / "candidates.jsonl")
    sents = C.read_jsonl(items / "sentences.jsonl")
    cby, sby = collections.defaultdict(list), collections.defaultdict(list)
    for r in cands:
        cby[r["chunk_id"]].append(r)
    for r in sents:
        sby[r["chunk_id"]].append(r)
    layers = sweep_layers(cfg)
    order = sorted(set(cby) | set(sby))
    if args.limit_chunks:
        order = order[: args.limit_chunks]

    plans, refused = [], []
    for cid in order:
        if cid not in chunks:
            refused.append({"chunk_id": cid, "reasons": ["chunk text missing"]})
            continue
        p = plan_chunk(tok, runner, chunks[cid], raws.get(cid), fmt, cby[cid], sby[cid],
                       int(cap["max_len"]), verify=True)
        if not raws.get(cid) and not args.allow_unverified_prompt:
            p["ok"] = False
        (plans if p["ok"] else refused).append(p)
    ntok = [p["n_tokens"] for p in plans]
    report = {
        "arm": args.arm, "adapter_arm": args.adapter_arm, "adapter": adapter,
        "format": fmt, "run_dir": str(run_dir), "layers": layers,
        "n_chunks_planned": len(plans), "n_chunks_refused": len(refused),
        "refused": [{"chunk_id": r["chunk_id"], "reasons": r["reasons"]} for r in refused],
        "n_cand_spans": sum(len(p["cand"]) for p in plans),
        "n_sent_spans": sum(len(p["sent"]) for p in plans),
        "n_unmapped_spans": sum(p.get("n_unmapped", 0) for p in plans),
        "prompt_tokens": {"total": int(sum(ntok)), "max": int(max(ntok)) if ntok else 0,
                          "median": float(np.median(ntok)) if ntok else 0},
        "memory_at_max_prompt": memory_estimate_gb(max(ntok) if ntok else 0),
        "warnings": sorted({w for p in plans for w in p["reasons"]}),
    }
    out.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        report["mode"] = "dry-run"
        C.write_json(out / "capture_plan.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "refused"}, indent=2))
        print(f"DRY RUN: nothing loaded. Plan written to {out / 'capture_plan.json'}")
        return 0
    if refused and not args.allow_unverified_prompt:
        C.write_json(out / "capture_plan.json", report)
        raise SystemExit(f"{len(refused)} chunks refused; see {out / 'capture_plan.json'}")

    import torch
    t0 = time.time()
    model, impl = load_model(cfg["spine_model"], adapter, list(cap["attn_implementation"]))
    report["attn_implementation"] = impl
    report["load_seconds"] = round(time.time() - t0, 1)
    label_ids = label_token_ids(tok)
    cmap = {r["candidate_id"]: r for r in cands}
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    agree = collections.Counter()
    t1 = time.time()
    for n, p in enumerate(plans):
        sh = shards / f"{C.sha256(p['chunk_id'])[:16]}.npz"
        if sh.exists():
            continue
        ids = torch.tensor([p["ids"]])
        keys = [k for k, _ in p["cand"]] + [k for k, _ in p["sent"]]
        pooled, cache = forward_prompt(model, ids, layers,
                                       [rr for _, rr in p["cand"]] + [rr for _, rr in p["sent"]],
                                       int(cap.get("prefill_chunk") or 0))
        blob = {f"L{L}": pooled[L].astype(cap["store_dtype"]) for L in layers}
        jrows = []
        if cap.get("judgment_position") and p["cand"]:
            snap = snapshot_cache(cache)
            raw_text = (raws.get(p["chunk_id"]) or {}).get("text")
            jv = {L: [] for L in layers}
            for cid, _ in p["cand"]:
                c = cmap[cid]
                pre, how = judgment_prefix(raw_text, c.get("title") or "",
                                           c.get("category"), c.get("topic"))
                sfx = torch.tensor([tok(pre, add_special_tokens=False).input_ids])
                res, probs, mass, top = run_suffix(model, cache, snap, sfx, layers, label_ids)
                for L in layers:
                    jv[L].append(res[L])
                pred = LABELS[int(np.argmax(probs))]
                agree[(pred == c.get("judgment"))] += 1
                jrows.append({"candidate_id": cid, "prefix_source": how,
                              "probs": dict(zip(LABELS, map(float, probs))),
                              "label_mass": mass, "pred": pred,
                              "run_grade": c.get("judgment")})
            for L in layers:
                blob[f"J{L}"] = np.stack(jv[L]).astype(cap["store_dtype"])
        np.savez(sh, keys=np.array(keys), n_cand=len(p["cand"]),
                 jrows=json.dumps(jrows), **blob)
        del cache
        torch.cuda.empty_cache()
        if (n + 1) % 5 == 0:
            print(f"  {n + 1}/{len(plans)} chunks  {time.time() - t1:.0f}s", flush=True)
    report["capture_seconds"] = round(time.time() - t1, 1)
    merge_shards(out, plans, layers)
    jr = [json.loads(l) for l in (out / "candj_meta.jsonl").read_text().splitlines()] \
        if (out / "candj_meta.jsonl").exists() else []
    if jr:
        masses = [r["label_mass"] for r in jr]
        report["gate_label_mass_median"] = float(np.median(masses))
        report["gate_grade_agreement"] = float(np.mean([r["pred"] == r["run_grade"]
                                                        for r in jr]))
        report["gate_passed"] = (report["gate_label_mass_median"] >= cap["min_label_mass"]
                                 and report["gate_grade_agreement"]
                                 >= cap["min_grade_agreement"])
        report["prefix_sources"] = C.class_counts(r["prefix_source"] for r in jr)
    report["mode"] = "executed"
    import transformers
    report["versions"] = {"torch": torch.__version__,
                          "transformers": transformers.__version__}
    C.write_json(out / "capture_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "refused"}, indent=2))
    return 0


def merge_shards(out: Path, plans: list[dict], layers: list[int]) -> None:
    """Concatenate per-chunk shards into one array per unit and layer, plus metadata."""
    cand_keys, sent_keys, jmeta = [], [], []
    cand = {L: [] for L in layers}
    sent = {L: [] for L in layers}
    candj = {L: [] for L in layers}
    for p in plans:
        sh = out / "shards" / f"{C.sha256(p['chunk_id'])[:16]}.npz"
        if not sh.exists():
            continue
        z = np.load(sh, allow_pickle=False)
        keys = [str(k) for k in z["keys"]]
        nc = int(z["n_cand"])
        cand_keys += keys[:nc]
        sent_keys += keys[nc:]
        for L in layers:
            a = z[f"L{L}"]
            cand[L].append(a[:nc])
            sent[L].append(a[nc:])
            if f"J{L}" in z.files:
                candj[L].append(z[f"J{L}"])
        jmeta += json.loads(str(z["jrows"]))
    for L in layers:
        if cand[L]:
            np.save(out / f"cand_layer{L}.npy", np.concatenate(cand[L]))
            np.save(out / f"sent_layer{L}.npy", np.concatenate(sent[L]))
        if candj[L]:
            np.save(out / f"candj_layer{L}.npy", np.concatenate(candj[L]))
    C.write_jsonl(out / "cand_meta.jsonl", ({"candidate_id": k} for k in cand_keys))
    C.write_jsonl(out / "sent_meta.jsonl", ({"sentence_id": k} for k in sent_keys))
    if jmeta:
        C.write_jsonl(out / "candj_meta.jsonl", jmeta)


if __name__ == "__main__":
    raise SystemExit(main())
