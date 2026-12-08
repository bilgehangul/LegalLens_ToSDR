#!/usr/bin/env python3
"""Gemma Scope 2 JumpReLU SAEs, applied to plain HuggingFace hidden states.

Deliberately has **no** `sae_lens` / `transformer_lens` / `nnsight` dependency. Each SAE
ships `hf_hook_point_in: "model.layers.N.output"` — an ordinary HF module path — so the
whole thing is a safetensors load plus three lines of algebra. Keeping it that way means
Stage 3 cannot break `legallens`, which the entire v2 campaign depends on, and which is the
same reason vLLM lives in its own env.

JumpReLU (Gemma Scope formulation):

    pre  = x @ w_enc + b_enc
    acts = pre * (pre > threshold)        # hard gate, not a soft ReLU
    xhat = acts @ w_dec + b_dec

## The indexing trap this module exists to prevent

`hf_hook_point_in = "model.layers.31.output"` is the output of **decoder layer 31**. With
`output_hidden_states=True`, HuggingFace returns `hidden_states[0] = embeddings`, so the
output of layer *N* is `hidden_states[N + 1]`. An off-by-one here does not raise — it
silently feeds the SAE activations from the wrong layer and produces plausible-looking
garbage. `hidden_state_index()` is the only place that arithmetic is written down, and
`verify_reconstruction` exists to catch it empirically: a wrong layer shows up immediately
as poor explained variance.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

DEFAULT_SAE_ROOT = Path("SCRATCH/gemma_scope2")


@dataclass
class JumpReLUSAE:
    w_enc: torch.Tensor       # [d_model, n_features]
    b_enc: torch.Tensor       # [n_features]
    threshold: torch.Tensor   # [n_features]
    w_dec: torch.Tensor       # [n_features, d_model]
    b_dec: torch.Tensor       # [d_model]
    layer: int
    width: int
    d_model: int
    l0_nominal: float
    path: str

    def to(self, device, dtype=torch.float32) -> "JumpReLUSAE":
        for f in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec"):
            setattr(self, f, getattr(self, f).to(device=device, dtype=dtype))
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[..., d_model] -> [..., n_features], post-JumpReLU (mostly zeros)."""
        pre = x.to(self.w_enc.dtype) @ self.w_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.w_dec + self.b_dec

    def hidden_state_index(self) -> int:
        """Index into `output_hidden_states` giving this SAE's input.

        hidden_states[0] is the embedding output, so decoder layer N is at N+1.
        """
        return self.layer + 1


def load_sae(layer: int, root: Path | str = DEFAULT_SAE_ROOT,
             width: str = "65k", l0: str = "medium") -> JumpReLUSAE:
    d = Path(root) / "resid_post" / f"layer_{layer}_width_{width}_l0_{l0}"
    cfg = json.loads((d / "config.json").read_text())

    hook = cfg.get("hf_hook_point_in", "")
    m = re.search(r"layers\.(\d+)\.", hook)
    if not m:
        raise ValueError(f"cannot parse layer from hook point {hook!r} in {d}")
    hooked = int(m.group(1))
    if hooked != layer:
        # the directory name and the config disagree -- trust neither, stop
        raise ValueError(f"{d}: directory says layer {layer}, config hook says {hooked}")
    if cfg.get("architecture") != "jump_relu":
        raise ValueError(f"{d}: expected jump_relu, got {cfg.get('architecture')!r}")

    t = load_file(d / "params.safetensors")
    sae = JumpReLUSAE(
        w_enc=t["w_enc"], b_enc=t["b_enc"], threshold=t["threshold"],
        w_dec=t["w_dec"], b_dec=t["b_dec"], layer=layer,
        width=int(cfg["width"]), d_model=int(t["b_dec"].shape[0]),
        l0_nominal=float(cfg.get("l0", float("nan"))), path=str(d),
    )
    if sae.w_enc.shape != (sae.d_model, sae.width):
        raise ValueError(f"{d}: w_enc {tuple(sae.w_enc.shape)} != ({sae.d_model}, {sae.width})")
    return sae


def available_layers(root: Path | str = DEFAULT_SAE_ROOT,
                     width: str = "65k", l0: str = "medium") -> list:
    p = Path(root) / "resid_post"
    if not p.is_dir():
        return []
    out = []
    for d in p.iterdir():
        m = re.match(rf"layer_(\d+)_width_{width}_l0_{l0}$", d.name)
        if m and (d / "params.safetensors").exists():
            out.append(int(m.group(1)))
    return sorted(out)


@torch.no_grad()
def reconstruction_stats(sae: JumpReLUSAE, x: torch.Tensor) -> dict:
    """Explained variance, L0 and cosine, for a batch of real activations.

    `x` is [n_tokens, d_model]. Explained variance is computed against the variance of the
    activations themselves (1 - MSE/Var), which is the standard SAE fidelity number; a value
    near or below zero means the SAE is not reconstructing this signal — most often because
    it was handed the wrong layer.
    """
    x = x.to(sae.w_enc.dtype)
    acts = sae.encode(x)
    xhat = sae.decode(acts)
    mse = torch.mean((x - xhat) ** 2)
    var = torch.mean((x - x.mean(0, keepdim=True)) ** 2)
    cos = torch.nn.functional.cosine_similarity(x, xhat, dim=-1).mean()
    return {
        "n_tokens": int(x.shape[0]),
        "explained_variance": float(1.0 - (mse / var).item()),
        "mse": float(mse.item()),
        "l0_mean": float((acts > 0).float().sum(-1).mean().item()),
        "l0_nominal": sae.l0_nominal,
        "cosine": float(cos.item()),
        "dead_frac": float(((acts > 0).any(0) == 0).float().mean().item()),
    }
