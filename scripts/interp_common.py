"""Shared utilities for Stage-4/5 interpretability scripts (Gemma-4-31B).

Extracted from scripts/interp_deep.py so every new experiment uses one
verified implementation of module resolution, ablation hooks, the logit
lens, and run provenance.

Architecture facts encoded here (verified against
SCRATCH/models/gemma-4-31b-it/config.json, 2026-07-13):
  - text stack at model.language_model: 60 layers x 32 query heads,
    head_dim 256, hidden 5376, vocab 262144
  - GQA: 32 Q heads share 16 KV heads with K==V tied
    (`attention_k_eq_v: true`). Head ablation on the o_proj input blocks
    (per-Q-head 256-dim slices) is unaffected, but any future per-head
    K/V intervention hits *pairs* of query heads — do not assume 1:1.
  - tie_word_embeddings: true — there is no lm_head tensor; unembedding is
    embed_tokens.weight (used raw; the sqrt(d) embedding scale is applied
    on the input side only).
  - final_logit_softcapping: 30.0 (monotonic tanh cap — token ranks are
    unaffected; report ranks primarily).
  - layer_types: sliding_attention (window 1024) everywhere except full
    attention every 6th layer (5, 11, ..., 59).
  - the checkpoint is multimodal; a vision tower exists whose module names
    also end in `layers.N.self_attn.o_proj`. ALL module lookups here anchor
    on `language_model\\.` so vision modules can never match (fixes the
    inert-hook-count wart documented in the E2 research-log entry).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

N_LAYERS, N_HEADS, HEAD_DIM, HIDDEN = 60, 32, 256, 5376
LOGIT_SOFTCAP = 30.0
SLIDING_WINDOW = 1024
FULL_ATTN_LAYERS = tuple(range(5, N_LAYERS, 6))  # 5, 11, ..., 59

_LAYER_RE = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)$")
_OPROJ_RE = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.self_attn\.o_proj$")
_MLP_RE = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.mlp$")


def _match_modules(model, pattern):
    out = {}
    for name, mod in model.named_modules():
        m = pattern.search(name)
        if m:
            out[int(m.group(1))] = mod
    return out


def text_layer_modules(model) -> dict:
    """{layer_idx: decoder-layer module} for the text stack only."""
    mods = _match_modules(model, _LAYER_RE)
    assert len(mods) == N_LAYERS, (
        f"expected {N_LAYERS} text layers, matched {len(mods)} — "
        "module naming changed or wrong model")
    return mods


def text_oproj_modules(model) -> dict:
    mods = _match_modules(model, _OPROJ_RE)
    assert len(mods) == N_LAYERS, f"o_proj match count {len(mods)} != {N_LAYERS}"
    return mods


def text_mlp_modules(model) -> dict:
    mods = _match_modules(model, _MLP_RE)
    assert len(mods) == N_LAYERS, f"mlp match count {len(mods)} != {N_LAYERS}"
    return mods


def register_head_ablation(model, heads):
    """Zero the o_proj input block of each (layer, head). Returns handles.

    Same intervention as interp_deep.py, but anchored to the text stack —
    hook counts here equal the number of distinct layers touched.
    """
    from collections import defaultdict
    byl = defaultdict(list)
    for l, h in heads:
        byl[l].append(h)
    oproj = text_oproj_modules(model)
    handles = []
    for l, hs in byl.items():

        def pre(module, args_, hs=tuple(hs)):
            x = args_[0].clone()
            for h in hs:
                x[..., h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
            return (x,) + args_[1:]

        handles.append(oproj[l].register_forward_pre_hook(pre))
    return handles


def register_mlp_ablation(model, layers_):
    import torch
    mlps = text_mlp_modules(model)
    handles = []
    for l in layers_:

        def hook(module, args_, output):
            return torch.zeros_like(output)

        handles.append(mlps[l].register_forward_hook(hook))
    return handles


def lens_decode(hidden, model, topk: int | None = None):
    """Logit-lens decode of residual-stream states through the final norm
    and tied unembedding, with the 30.0 tanh softcap applied.

    hidden: [..., HIDDEN] tensor (any dtype/device matching the model).
    Returns softcapped logits [..., vocab].
    """
    import torch
    lm = model.model.language_model if hasattr(model, "model") else model.language_model
    normed = lm.norm(hidden)
    w = lm.embed_tokens.weight  # tied unembedding (no lm_head in checkpoint)
    logits = torch.matmul(normed, w.T.to(normed.dtype))
    logits = LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)
    if topk is not None:
        return logits.topk(topk, dim=-1)
    return logits


def get_language_model(model):
    """The Gemma4 text submodule regardless of wrapper nesting."""
    for attr_chain in (("model", "language_model"), ("language_model",)):
        obj = model
        ok = True
        for a in attr_chain:
            if hasattr(obj, a):
                obj = getattr(obj, a)
            else:
                ok = False
                break
        if ok:
            return obj
    raise AttributeError("could not locate language_model submodule")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def provenance(model_cfg: dict, **extra) -> dict:
    """Mandatory metadata block for every Stage-4/5 output file."""
    import torch
    import transformers
    return {
        "model": model_cfg.get("name", "local"),
        "model_path": model_cfg.get("model_path"),
        "precision": ("4bit-nf4" if model_cfg.get("quantization") == "4bit"
                      else "bf16"),
        "attn_implementation": model_cfg.get("attn_implementation", "sdpa"),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "git_commit": git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **extra,
    }


def load_jsonl(p) -> list:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def write_jsonl_line(fh, obj) -> None:
    """Incremental-write pattern from interp_deep: one flushed line per unit
    of work, so a timeout loses at most one record."""
    fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    fh.flush()


def self_test() -> None:
    """CPU-only sanity check against the checkpoint's safetensors index —
    verifies the anchored regexes match exactly 60 text modules and exclude
    the vision tower, without loading any weights."""
    idx = json.loads(Path(
        "SCRATCH/models/gemma-4-31b-it/model.safetensors.index.json"
    ).read_text())["weight_map"]
    # reconstruct module names: strip param suffix, and the vision tower's
    # extra `.linear` nesting (its o_proj is a wrapper around a Linear —
    # which is why the un-anchored regex in interp_deep.py matched it at
    # runtime and inflated E2's hook counts)
    names = {k.rsplit(".", 1)[0] for k in idx}
    names |= {n[:-len(".linear")] for n in names if n.endswith(".linear")}
    oproj = {n for n in names if _OPROJ_RE.search(n)}
    loose = {n for n in names if re.search(r"layers\.\d+\.self_attn\.o_proj$", n)}
    vision = loose - oproj
    layers_hit = {int(_OPROJ_RE.search(n).group(1)) for n in oproj}
    assert layers_hit == set(range(N_LAYERS)), sorted(layers_hit)
    assert all("vision" in n for n in vision), vision
    assert len(vision) > 0, "expected vision o_proj wrappers in checkpoint"
    print(f"self_test OK: {len(oproj)} text o_proj modules; "
          f"{len(vision)} vision o_proj wrappers exist and are excluded "
          f"by the anchor; full-attn layers "
          f"{FULL_ATTN_LAYERS[:3]}...{FULL_ATTN_LAYERS[-1]}")


if __name__ == "__main__":
    self_test()
