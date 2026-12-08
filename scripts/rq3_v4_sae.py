#!/usr/bin/env python3
"""RQ3 v4 SAE part: Gemma Scope SAEs on the spine, checked, held out, compared, and tested causally.

    python scripts/rq3_v4_sae.py fidelity  [--execute]      # (a) GPU, dry run by default
    python scripts/rq3_v4_sae.py codes     [--adapter-arm ft_tosdr] [--execute]   # GPU
    python scripts/rq3_v4_sae.py analyze   --arm zero_shot  # (b) and (c), CPU
    python scripts/rq3_v4_sae.py causal    [--execute]      # (d) GPU, dry run by default

The SAE algebra and the weight loader are `scripts/sae_common.py` (v3), reused unchanged:
JumpReLU, hooked at `model.layers.N.output`, which is `hidden_states[N + 1]`.

(a) fidelity. On whole v4 Stage A prompts, per-token explained variance by position bucket,
    and the next-token loss on the document tokens and on the model's own answer tokens
    when the layer output is replaced by the SAE reconstruction, against the clean loss
    and against a mean-ablated layer ("loss recovered"). v3 checked explained variance
    only, on 62 bare clauses of at most 1,024 tokens (scripts/verify_sae.py:85, :121).
(b) selection. Features are encoded per token and pooled per quote or sentence (max and
    mean). Inside each service-grouped training fold, features are ranked on the training
    rows only, the top k are fitted, and the held-out services are scored. Controls are k
    random features matched on training firing rate, and the same selection on
    within-service-permuted training labels. The dense probe and the text baselines are
    scored on the same folds by rq3_v4_probes.py.
(c) fine-tuning. The same items encoded under base and adapter weights on identical text;
    per feature, the paired shift with a sign-flip test, and the shift of the grade-selective
    features against a matched random set.
(d) causal. At the grade slot (rq3_v4_capture.judgment_prefix), the top features are
    ablated (their decoder contribution removed, the SAE error kept) or steered (decoder
    direction added), and the change in P(bad or blocker) and in the argmax grade is
    compared with the same edit on matched random features.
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


# ---------------------------------------------------------------------------------------
# Torch pieces (used on GPU, tested on CPU with a tiny model and a random SAE)
# ---------------------------------------------------------------------------------------

def encode_blocked(sae, x, block: int = 8192):
    """Yield (start, end, codes[T, block]) over the feature axis, so a 16k-token document
    never materialises a 16k x 65k matrix."""
    F = sae.w_enc.shape[1]
    x = x.to(sae.w_enc.dtype)
    for s in range(0, F, block):
        e = min(s + block, F)
        pre = x @ sae.w_enc[:, s:e] + sae.b_enc[s:e]
        yield s, e, pre * (pre > sae.threshold[s:e])


def pooled_codes(sae, h, ranges: list[list[tuple[int, int]]]):
    """Per item, the max and the mean of the per-token SAE code over its token ranges.

    Returns two scipy CSR matrices (n_items, F). Encoding is per token, as the SAE was
    trained; v3's first attempt encoded mean-pooled residuals, which its own gate showed
    to be off-distribution (scripts/sae_token_features.py:5-17).
    """
    import scipy.sparse as sp
    import torch
    n = len(ranges)
    idx = [torch.tensor(sorted({t for a, b in rr for t in range(a, b)}), dtype=torch.long)
           for rr in ranges]
    mx_rows, mn_rows = [[] for _ in range(n)], [[] for _ in range(n)]
    for s, e, A in encode_blocked(sae, h):
        for i, ix in enumerate(idx):
            if len(ix) == 0:
                continue
            a = A[ix.to(A.device)]
            mx, mn = a.max(0).values, a.mean(0)
            nz = torch.nonzero(mx > 0).flatten()
            if len(nz):
                mx_rows[i].append((nz.cpu().numpy() + s, mx[nz].float().cpu().numpy(),
                                   mn[nz].float().cpu().numpy()))
    F = sae.w_enc.shape[1]

    def build(which):
        rows, cols, vals = [], [], []
        for i, parts in enumerate(mx_rows):
            for c, vmax, vmean in parts:
                rows += [i] * len(c)
                cols += c.tolist()
                vals += (vmax if which == "max" else vmean).tolist()
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, F), dtype=np.float32)
    return build("max"), build("mean")


class Splice:
    """Forward hook that replaces a decoder layer's output with fn(h) at all positions."""

    def __init__(self, model, layer: int, fn):
        from rq3_v4_capture import decoder_layers
        self.mod = decoder_layers(model)[layer]
        self.fn = fn
        self.h = None

    def __enter__(self):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            new = self.fn(h)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        self.h = self.mod.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


def _final_norm_and_head(model):
    from rq3_v4_capture import final_norm_and_head
    return final_norm_and_head(model)


def sae_recon_sliced(sae, h, step: int = 2048):
    """SAE reconstruction of h (T, d) in position slices, plus the number of active
    features per position. A 21k-token document times 65k features does not fit at once."""
    import torch
    out = torch.empty_like(h, dtype=torch.float32)
    l0 = torch.empty(h.shape[0], device=h.device)
    for a in range(0, h.shape[0], step):
        c = sae.encode(h[a:a + step].float())
        l0[a:a + step] = (c > 0).float().sum(-1)
        out[a:a + step] = sae.decode(c).float()
        del c
    return out, l0


def fidelity_one(model, sae, layer: int, ids, masks: dict, buckets=(1024, 4096, 8192),
                 slice_len: int = 1024, keep_positions=None):
    """Explained variance by position bucket and next-token loss: clean, SAE-spliced,
    and mean-ablated, for each named boolean mask over targets 1..T-1 in `masks`.

    The loss is computed from the last decoder layer's output in position slices (final
    norm and unembedding applied here), because the full logit matrix of a 21k-token
    document over a 262k vocabulary takes about 11 GB in bf16. Two splices are run. The
    designed one replaces the layer output by the SAE reconstruction at every position.
    The second keeps the original output at `keep_positions` (the BOS tokens), where
    Gemma Scope SAEs were not trained and where no analysis here reads an SAE code.
    Returns {mask name: result dict}.
    """
    import torch
    import torch.nn.functional as Fn
    from rq3_v4_capture import Tap, decoder_layers
    dev = next(model.parameters()).device
    ids = ids.to(dev)
    tgt = ids[0, 1:]
    norm, head, softcap = _final_norm_and_head(model)
    n_last = len(decoder_layers(model)) - 1
    edges = [0, *buckets, 10 ** 9]
    keep = torch.as_tensor(sorted(keep_positions or []), dtype=torch.long, device=dev)

    def per_position_ce(splice_fn=None):
        """Next-token loss at every position 0..T-2 for one forward."""
        got = {}
        taps = sorted({layer, n_last})

        def on_out(L, hh):
            if L == n_last:
                got["last"] = hh[0]
            if L == layer and splice_fn is None:
                got["h"] = hh[0].float()
        with torch.no_grad():
            if splice_fn is None:
                with Tap(model, taps, on_output=on_out):
                    model(input_ids=ids, logits_to_keep=1)
            else:
                with Tap(model, [n_last], on_output=on_out), Splice(model, layer, splice_fn):
                    model(input_ids=ids, logits_to_keep=1)
            hl = got["last"]
            per = torch.zeros(hl.shape[0] - 1, device=dev)
            for a in range(0, hl.shape[0] - 1, slice_len):
                b = min(a + slice_len, hl.shape[0] - 1)
                lg = head(norm(hl[a:b])).float()
                if softcap:
                    lg = torch.tanh(lg / softcap) * softcap
                per[a:b] = Fn.cross_entropy(lg, tgt[a:b], reduction="none")
                del lg
        return per, got.get("h")

    def by_mask(per, m):
        out = {"all": float(per[m].mean()) if m.any() else float("nan")}
        for a, b in zip(edges[:-1], edges[1:]):
            mm = m.clone()
            mm[:a] = False
            mm[b:] = False
            if mm.any():
                out[f"{a}-{b if b < 10 ** 9 else 'end'}"] = float(per[mm].mean())
        return out

    per_c, h = per_position_ce()
    recon, l0v = sae_recon_sliced(sae, h)
    T = h.shape[0]
    ev = {}
    for a, b in zip(edges[:-1], edges[1:]):
        if a >= T:
            break
        x, xh = h[a:min(b, T)], recon[a:min(b, T)]
        if a == 0 and len(keep):
            sel = torch.ones(len(x), dtype=torch.bool, device=dev)
            sel[keep[keep < len(x)]] = False
            x, xh = x[sel], xh[sel]
        var = ((x - x.mean(0)) ** 2).mean()
        ev[f"{a}-{min(b, T)}"] = float(1 - ((x - xh) ** 2).mean() / var) if len(x) > 1 else None
    nonkeep = torch.ones(T, dtype=torch.bool, device=dev)
    nonkeep[keep] = False
    l0 = float(l0v[nonkeep].mean())
    mean_vec = h[nonkeep].mean(0)
    recon_keep = recon.clone()
    recon_keep[keep] = h[keep]
    mean_keep = mean_vec.expand_as(h).clone()
    mean_keep[keep] = h[keep]
    del h
    per_s, _ = per_position_ce(lambda hh: recon[None].to(hh.dtype))
    per_z, _ = per_position_ce(lambda hh: mean_vec.to(hh.dtype).expand_as(hh).clone())
    per_sk, _ = per_position_ce(lambda hh: recon_keep[None].to(hh.dtype))
    per_zk, _ = per_position_ce(lambda hh: mean_keep[None].to(hh.dtype))
    del recon, recon_keep, mean_keep

    def lr(z, s_, c):
        return (z - s_) / (z - c) if np.isfinite(z - c) and z != c else None

    res = {}
    for name, mask in masks.items():
        m = torch.as_tensor(mask, device=dev)
        cb, sb, zb = by_mask(per_c, m), by_mask(per_s, m), by_mask(per_z, m)
        skb, zkb = by_mask(per_sk, m), by_mask(per_zk, m)
        by_pos = {k: {"ce_clean": cb[k], "delta_loss_nats": sb[k] - cb[k],
                      "loss_recovered": lr(zb[k], sb[k], cb[k]),
                      "delta_loss_nats_bos_kept": skb[k] - cb[k],
                      "loss_recovered_bos_kept": lr(zkb[k], skb[k], cb[k]),
                      "n_positions": int((m & (torch.arange(len(m), device=dev) >= int(k.split("-")[0]))
                                          & (torch.arange(len(m), device=dev)
                                             < (10 ** 9 if k.endswith("end") else int(k.split("-")[1])))
                                          ).sum())}
                  for k in cb if k != "all"}
        c, s_, z = cb["all"], sb["all"], zb["all"]
        res[name] = {"layer": layer, "n_tokens": int(T), "ev_by_position": ev,
                     "ce_clean": c, "ce_sae": s_, "ce_mean_ablated": z,
                     "delta_loss_nats": s_ - c, "loss_recovered": lr(z, s_, c),
                     "ce_sae_bos_kept": skb["all"], "ce_mean_ablated_bos_kept": zkb["all"],
                     "delta_loss_nats_bos_kept": skb["all"] - c,
                     "loss_recovered_bos_kept": lr(zkb["all"], skb["all"], c),
                     "loss_by_position": by_pos, "l0_mean": l0}
    return res


def edit_vector(sae, h, feats, mode: str, alpha: float = 0.0):
    """Edited residual for one position.

    ablate  h - sum_j a_j(h) * w_dec[j]   (the SAE error term is kept)
    steer   h + alpha * |h| * mean_j(w_dec[j] / |w_dec[j]|)
    """
    import torch
    x = h.to(sae.w_enc.dtype)
    if mode == "ablate":
        pre = x @ sae.w_enc[:, feats] + sae.b_enc[feats]
        a = pre * (pre > sae.threshold[feats])
        return (x - a @ sae.w_dec[feats]).to(h.dtype)
    if mode == "steer":
        d = sae.w_dec[feats]
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        return (x + alpha * x.norm() * d.mean(0)).to(h.dtype)
    raise ValueError(mode)


# ---------------------------------------------------------------------------------------
# CPU analysis
# ---------------------------------------------------------------------------------------

def _auc_cols(X, y):
    """AUC of each column against y (ties handled by average ranks)."""
    from scipy.stats import rankdata
    X = np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    R = np.apply_along_axis(rankdata, 0, X)
    return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def select_features(Xtr, ytr, k: int, live_min: float = 0.01, shortlist: int = 512):
    """Top-k features by training AUC, signed so that higher means adverse; only features
    firing on at least `live_min` of training rows. Screened by firing-rate difference
    first so ranks are computed on a shortlist only."""
    Xb = (Xtr > 0).astype(np.float32)
    fire = np.asarray(Xb.mean(0)).ravel()
    live = np.where(fire >= live_min)[0]
    if not len(live):
        return np.array([], dtype=int), fire
    f1 = np.asarray(Xb[ytr == 1].mean(0)).ravel()[live]
    f0 = np.asarray(Xb[ytr == 0].mean(0)).ravel()[live]
    short = live[np.argsort(-np.abs(f1 - f0))[:shortlist]]
    a = _auc_cols(Xtr[:, short], ytr)
    order = np.argsort(-np.abs(a - 0.5))
    return short[order[:k]], fire


def matched_random(chosen, fire, k: int, rng, tol: float = 0.2):
    out, banned = [], set(np.asarray(chosen).tolist())
    for f in chosen[:k]:
        r = fire[f]
        pool = np.where((np.abs(fire - r) <= tol * max(r, 1e-6)) & (fire > 0))[0]
        pool = [p for p in pool if p not in banned and p not in out]
        out.append(int(rng.choice(pool)) if pool else int(rng.integers(len(fire))))
    return np.array(out, dtype=int)


def sae_cv(X, y, groups, ks=(1, 8, 32), n_folds=5, seed=0, n_perm=20) -> dict:
    """Held-out-service AUC of top-k SAE features selected on training services only,
    with matched-random and permuted-label selection controls, plus an L1 logistic
    regression over all live features."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import scipy.sparse as sp
    X = sp.csr_matrix(X)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    fold = C.grouped_folds(groups, n_folds, seed)
    rng = np.random.default_rng(seed)

    def fit_score(Xtr, ytr, Xte):
        Xtr, Xte = np.log1p(Xtr.toarray()), np.log1p(Xte.toarray())
        sc = StandardScaler().fit(Xtr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), ytr)
        return m.decision_function(sc.transform(Xte))

    out = {"n": int(len(y)), "positives": int(y.sum()), "k": {}, "selected_by_fold": {}}
    for k in ks:
        s_top, s_rand = np.full(len(y), np.nan), np.full(len(y), np.nan)
        perm_aucs = []
        for f in np.unique(fold):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            if len(np.unique(y[tr])) < 2:
                continue
            top, fire = select_features(X[tr], y[tr], k)
            if not len(top):
                continue
            out["selected_by_fold"].setdefault(str(k), {})[str(int(f))] = top.tolist()
            s_top[te] = fit_score(X[tr][:, top], y[tr], X[te][:, top])
            rnd = matched_random(top, fire, len(top), rng)
            s_rand[te] = fit_score(X[tr][:, rnd], y[tr], X[te][:, rnd])
        for i in range(n_perm):
            sp_ = np.full(len(y), np.nan)
            yp = C.permute_within(y, groups, rng)
            for f in np.unique(fold):
                tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
                if len(np.unique(yp[tr])) < 2:
                    continue
                top, _ = select_features(X[tr], yp[tr], k)
                if len(top):
                    sp_[te] = fit_score(X[tr][:, top], yp[tr], X[te][:, top])
            ok = ~np.isnan(sp_)
            perm_aucs.append(C.fold_mean_auc(yp[ok], sp_[ok], fold[ok])[0])
        a_top = C.fold_mean_auc(y, s_top, fold, np.where(~np.isnan(s_top))[0])
        a_rnd = C.fold_mean_auc(y, s_rand, fold, np.where(~np.isnan(s_rand))[0])
        pa = np.asarray(perm_aucs, dtype=float)
        out["k"][str(k)] = {"auc_top": a_top[0], "folds_used": a_top[1],
                            "auc_matched_random": a_rnd[0],
                            "auc_permuted_selection_mean": float(np.nanmean(pa)) if len(pa) else None,
                            "p_permuted_selection": C.perm_p(a_top[0], pa) if len(pa) else None}
    # L1 over all live features
    s_l1 = np.full(len(y), np.nan)
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        if len(np.unique(y[tr])) < 2:
            continue
        live = np.where(np.asarray((X[tr] > 0).mean(0)).ravel() >= 0.01)[0]
        if not len(live):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=2000)
            m.fit(np.log1p(X[tr][:, live].toarray()), y[tr])
        s_l1[te] = m.decision_function(np.log1p(X[te][:, live].toarray()))
    out["l1_all_live"] = C.fold_mean_auc(y, s_l1, fold, np.where(~np.isnan(s_l1))[0])[0]
    out["fold"] = fold.tolist()
    return out


def ft_shift(Xb, Xf, feats, n_flip: int = 2000, seed: int = 0, n_random_sets: int = 200) -> dict:
    """Paired change in pooled feature activation from base to fine-tuned on the same
    items. For each feature in `feats`, the mean shift and a sign-flip p-value; and the
    mean absolute shift of `feats` against random feature sets of the same size drawn
    from features live in either model."""
    import scipy.sparse as sp
    Xb, Xf = sp.csr_matrix(Xb), sp.csr_matrix(Xf)
    rng = np.random.default_rng(seed)
    D = (Xf - Xb).tocsc()
    res = {"per_feature": {}}
    for j in feats:
        d = np.asarray(D[:, j].todense()).ravel()
        obs = d.mean()
        flips = rng.choice([-1, 1], size=(n_flip, len(d))) @ d / len(d)
        res["per_feature"][str(int(j))] = {"mean_shift": float(obs),
                                           "p_sign_flip": float((1 + np.sum(np.abs(flips) >= abs(obs))) / (1 + n_flip))}
    either = ((Xb > 0).astype(np.float32) + (Xf > 0).astype(np.float32)) > 0
    live = np.where(np.asarray(either.astype(np.float32).mean(0)).ravel() > 0.01)[0]
    absmean = np.abs(np.asarray(D.mean(0)).ravel())
    obs = float(absmean[list(feats)].mean()) if len(feats) else float("nan")
    null = [absmean[rng.choice(live, size=len(feats), replace=False)].mean()
            for _ in range(n_random_sets)] if len(live) >= len(feats) and len(feats) else []
    res["mean_abs_shift_selected"] = obs
    res["mean_abs_shift_random_sets"] = float(np.mean(null)) if null else None
    res["p_selected_vs_random"] = C.perm_p(obs, np.asarray(null)) if null else None
    return res


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def sae_status(cfg: dict) -> dict:
    s = cfg["sae"]
    root = Path(s["root"])
    out = {"root": str(root), "layers": {}}
    for L in s["layers"]:
        d = root / "resid_post" / f"layer_{L}_width_{s['width']}_l0_{s['l0']}"
        p = d / "params.safetensors"
        out["layers"][str(L)] = {"present": p.exists(),
                                 "bytes": p.stat().st_size if p.exists() else None,
                                 "mtime": time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime))
                                 if p.exists() else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("status", "fidelity", "codes", "analyze", "causal"))
    ap.add_argument("--config", default=str(C.REPO / "configs/v4/rq3_v4.yaml"))
    ap.add_argument("--arm", default="zero_shot")
    ap.add_argument("--adapter-arm", default=None)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config(args.config)["rq3_v4"]
    s = cfg["sae"]
    st = sae_status(cfg)
    out_dir = Path(cfg["outputs"]["acts_dir"]) / "sae"
    res_dir = C.REPO / cfg["outputs"]["results_dir"]

    if args.step == "status":
        print(json.dumps(st, indent=2))
        return 0

    if args.step == "analyze":
        tag = args.arm
        base = out_dir / tag
        items = Path(cfg["outputs"]["acts_dir"]) / args.arm / "items"
        if not (base / "codes_meta.jsonl").exists():
            raise SystemExit(f"no SAE codes at {base}; run `codes --execute` first")
        import scipy.sparse as sp
        meta = C.read_jsonl(base / "codes_meta.jsonl")
        cand = {r["candidate_id"]: r for r in C.read_jsonl(items / "candidates.jsonl")}
        s1 = {r["candidate_id"]: r for r in C.read_jsonl(items / "s1_pairs.jsonl")}
        res = {"layers": {}}
        for L in s["layers"]:
            M = sp.load_npz(base / f"codes_max_layer{L}.npz")
            rows = [i for i, m in enumerate(meta) if m["unit"] == "cand"]
            ids = [meta[i]["id"] for i in rows]
            lay = {}
            # adverse vs not, S1 rows and S2 quote-anchored rows
            for name, sel in (
                    ("s1_adverse", [(i, s1[k]["polarity"]) for i, k in zip(rows, ids) if k in s1]),
                    ("s2_anchored_adverse", [(i, cand[k]["quote_anchored"]["polarity"])
                                             for i, k in zip(rows, ids)
                                             if cand.get(k, {}).get("quote_anchored")])):
                if len(sel) < 2 * cfg["probe"]["min_per_class"]:
                    lay[name] = {"skipped": "too few rows"}
                    continue
                ii = [i for i, _ in sel]
                y = np.array([C.is_adverse(p) for _, p in sel])
                g = np.array([meta[i]["service"] for i in ii])
                lay[name] = sae_cv(M[ii], y, g, tuple(s["k"]), cfg["probe"]["n_folds"],
                                   cfg["probe"]["seed"], s["n_perm"])
            srows = [i for i, m in enumerate(meta) if m["unit"] == "sent"
                     and m.get("sel_class") in ("matched", "quoted_unmatched", "not_quoted")]
            if srows:
                y = np.array([int(meta[i]["sel_class"] != "not_quoted") for i in srows])
                g = np.array([meta[i]["service"] for i in srows])
                lay["s3_reported_vs_skipped"] = sae_cv(M[srows], y, g, tuple(s["k"]),
                                                      cfg["probe"]["n_folds"],
                                                      cfg["probe"]["seed"], s["n_perm"])
            res["layers"][str(L)] = lay
            # (c) base versus fine-tuned on identical text
            for ft in ("ft_tosdr", "ft_aug"):
                p = out_dir / f"{tag}__{ft}" / f"codes_max_layer{L}.npz"
                if p.exists() and "s2_anchored_adverse" in lay and "k" in lay["s2_anchored_adverse"]:
                    Mf = sp.load_npz(p)
                    k = str(max(s["k"]))
                    folds = lay["s2_anchored_adverse"]["selected_by_fold"].get(k, {})
                    feats = sorted({f for v in folds.values() for f in v})
                    lay[f"shift_{ft}"] = ft_shift(M, Mf, feats)
        C.write_json(res_dir / f"sae_{tag}.json", {"sae_status": st, **res})
        print(f"wrote {res_dir / f'sae_{tag}.json'}")
        return 0

    plan = {"step": args.step, "sae_status": st, "layers": s["layers"],
            "n_documents_fidelity": s["fidelity_documents"]}
    missing = [L for L, v in st["layers"].items() if not v["present"]]
    print(json.dumps(plan, indent=2))
    if missing:
        print(f"SAE weights missing for layers {missing}; see RQ3_V4_DESIGN.md section 8")
    if not args.execute or missing or not cfg["runs"].get("zero_shot"):
        print("DRY RUN: nothing loaded.")
        return 0

    # ---------------- GPU steps ----------------
    import torch
    from transformers import AutoTokenizer
    import rq3_v4_capture as K
    K.configure(cfg)
    from rq3_v4_items import load_run_chunks
    from sae_common import load_sae
    os.chdir(C.REPO)
    run_dir = Path(cfg["runs"]["zero_shot"])
    tok = AutoTokenizer.from_pretrained(cfg["spine_model"])
    runner = K.make_runner(cfg.get("run_config"))
    chunks = load_run_chunks(run_dir, cfg.get("run_config"))
    raws = K.raw_by_chunk(run_dir)
    adapter = cfg["adapters"].get(args.adapter_arm) if args.adapter_arm else None
    fmt = "bare" if (adapter and s.get("adapter_format", "auto") == "auto") else "chat"
    if s.get("adapter_format") in ("chat", "bare") and adapter:
        fmt = s["adapter_format"]
    model, impl = K.load_model(cfg["spine_model"], adapter, list(cfg["capture"]["attn_implementation"]))
    # fidelity and codes keep the SAEs on the CPU and move one at a time to the GPU: with
    # all four there (11.3 GB), a 21k-token forward under an adapter runs out of memory.
    lazy = args.step in ("fidelity", "codes")
    saes = {L: load_sae(L, s["root"], s["width"], s["l0"]).to("cpu" if lazy else "cuda:0")
            for L in s["layers"]}

    if args.step == "fidelity":
        rng = np.random.default_rng(0)
        cids = sorted(c for c in raws if c in chunks)
        cids = [cids[i] for i in rng.permutation(len(cids))[: int(s["fidelity_documents"])]]
        rows = []
        for cid in cids:
            user = runner.format_prompt(chunks[cid], "")
            if C.sha256(user) != raws[cid].get("prompt_sha256"):
                raise SystemExit(f"{cid}: prompt hash mismatch")
            served = K.serve_string(tok, user, fmt)
            p_ids = K.encode_served(tok, served).input_ids
            a_ids = tok(raws[cid].get("text") or "", add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + a_ids])
            T = ids.shape[1]
            doc_mask = np.zeros(T - 1, bool)
            doc_mask[: len(p_ids) - 1] = True
            ans_mask = np.zeros(T - 1, bool)
            ans_mask[len(p_ids) - 1:] = True
            bos_id = tok.bos_token_id
            bos_pos = [i for i, x in enumerate(p_ids[:4]) if x == bos_id]
            for L, sae in saes.items():
                sae.to("cuda:0")
                rr = fidelity_one(model, sae, L, ids, {"doc": doc_mask, "answer": ans_mask},
                                  keep_positions=bos_pos)
                sae.to("cpu")
                torch.cuda.empty_cache()
                r_doc, r_ans = rr["doc"], rr["answer"]
                rows.append({"chunk_id": cid, "layer": L, "n_prompt_tokens": len(p_ids),
                             "n_answer_tokens": len(a_ids), "bos_positions": bos_pos,
                             "doc": r_doc, "answer": {
                    k: r_ans[k] for k in ("ce_clean", "ce_sae", "ce_mean_ablated",
                                          "delta_loss_nats", "loss_recovered",
                                          "delta_loss_nats_bos_kept",
                                          "loss_recovered_bos_kept")}})
                C.write_jsonl(out_dir / f"fidelity_{args.adapter_arm or 'base'}.partial.jsonl", rows)
            print(f"  fidelity {cid}: {len(p_ids)} prompt tokens", flush=True)
            torch.cuda.empty_cache()
        wtag = args.adapter_arm or "base"
        C.write_jsonl(out_dir / f"fidelity_{wtag}.jsonl", rows)
        summ = fidelity_summary(rows, list(saes))
        C.write_json(res_dir / f"sae_fidelity_{wtag}.json",
                     {"weights": wtag, "adapter": adapter, "documents": cids, "format": fmt,
                      "summary": summ, "attn": impl})
        print(json.dumps(summ, indent=2))
        return 0

    if args.step == "codes":
        import scipy.sparse as sp
        items = Path(cfg["outputs"]["acts_dir"]) / args.arm / "items"
        cands = C.read_jsonl(items / "candidates.jsonl")
        sents = C.read_jsonl(items / "sentences.jsonl")
        cby, sby = collections.defaultdict(list), collections.defaultdict(list)
        for r in cands:
            cby[r["chunk_id"]].append(r)
        for r in sents:
            sby[r["chunk_id"]].append(r)
        tag = args.arm + (f"__{args.adapter_arm}" if args.adapter_arm else "")
        dest = out_dir / tag
        dest.mkdir(parents=True, exist_ok=True)
        mx = {L: [] for L in saes}
        mn = {L: [] for L in saes}
        meta = []
        for cid in sorted(set(cby) | set(sby)):
            p = K.plan_chunk(tok, runner, chunks[cid], raws.get(cid), fmt, cby[cid], sby[cid],
                             int(cfg["capture"]["max_len"]))
            if not p["ok"]:
                raise SystemExit(f"{cid}: {p['reasons']}")
            ids = torch.tensor([p["ids"]])
            got = {}
            with torch.no_grad(), K.Tap(model, list(saes), on_output=lambda L, h: got.__setitem__(L, h[0])):
                model(input_ids=ids.to("cuda:0"), logits_to_keep=1)
            torch.cuda.empty_cache()
            ranges = [rr for _, rr in p["cand"]] + [rr for _, rr in p["sent"]]
            for L, sae in saes.items():
                sae.to("cuda:0")
                a, b = pooled_codes(sae, got[L].float(), ranges)
                sae.to("cpu")
                mx[L].append(a)
                mn[L].append(b)
            sel = {r["sentence_id"]: r["sel_class"] for r in sby[cid]}
            svc = C.norm_service(chunks[cid].service_name)
            meta += [{"unit": "cand", "id": k, "service": svc} for k, _ in p["cand"]]
            meta += [{"unit": "sent", "id": k, "service": svc, "sel_class": sel.get(k)}
                     for k, _ in p["sent"]]
            del got
            torch.cuda.empty_cache()
        for L in saes:
            sp.save_npz(dest / f"codes_max_layer{L}.npz", sp.vstack(mx[L]).tocsr())
            sp.save_npz(dest / f"codes_mean_layer{L}.npz", sp.vstack(mn[L]).tocsr())
        C.write_jsonl(dest / "codes_meta.jsonl", meta)
        C.write_json(dest / "codes_report.json", {"format": fmt, "adapter": adapter, "attn": impl,
                                                  "n_rows": len(meta)})
        print(f"wrote {dest}")
        return 0

    if args.step == "causal":
        # (d) needs the selected features from `analyze`, and the grade-slot items of S4.
        sel = C.read_jsonl(Path(cfg["outputs"]["acts_dir"]) / "zero_shot" / "items" / "candidates.jsonl")
        res_sae = json.loads((res_dir / "sae_zero_shot.json").read_text())
        label_ids = K.label_token_ids(tok)
        import rq3_v4_patch as Pm
        items = Pm.select_items(sel, int(s["causal_items"]), int(cfg["patch"]["per_service_cap"]),
                                int(cfg["patch"]["seed"]), True)
        by_doc = collections.defaultdict(list)
        for it in items:
            by_doc[it["chunk_id"]].append(it)
        rng = np.random.default_rng(1)
        rows = []
        for L, sae in saes.items():
            lay = res_sae["layers"].get(str(L), {}).get("s2_anchored_adverse", {})
            k = str(max(s["k"]))
            folds = lay.get("selected_by_fold", {}).get(k, {})
            feats = sorted({f for v in folds.values() for f in v})[: int(max(s["k"]))]
            if not feats:
                continue
            for cid, its in by_doc.items():
                user = runner.format_prompt(chunks[cid], "")
                served = K.serve_string(tok, user, fmt)
                _, cache = K.forward_prompt(model, torch.tensor([K.encode_served(tok, served).input_ids]), [], [])
                snap = K.snapshot_cache(cache)
                for it in its:
                    pre, how = K.judgment_prefix((raws.get(cid) or {}).get("text"), it["title"],
                                                 it.get("category"), it.get("topic"))
                    s_ids = tok(pre, add_special_tokens=False).input_ids
                    head, last = s_ids[:-1], s_ids[-1:]
                    if head:
                        K.run_suffix(model, cache, snap, torch.tensor([head]), [], label_ids)
                    snap2 = K.snapshot_cache(cache)
                    hv, p0, _, _ = K.run_suffix(model, cache, snap2, torch.tensor([last]), [L], label_ids)
                    h = torch.as_tensor(hv[L], device="cuda:0")
                    live = torch.nonzero(sae.encode(h) > 0).flatten().cpu().numpy()
                    row = {"candidate_id": it["candidate_id"], "layer": L, "prefix_source": how,
                           "p_adverse_clean": float(p0[2] + p0[3]),
                           "grade_clean": K.LABELS[int(np.argmax(p0))], "conds": {}}
                    conds = {"ablate_top": ("ablate", feats, 0.0)}
                    for a in s["steer_alpha"]:
                        conds[f"steer_top_{a}"] = ("steer", feats, float(a))
                    for r in range(int(s["n_random_sets"])):
                        rnd = rng.choice(live if len(live) >= len(feats) else np.arange(sae.w_enc.shape[1]),
                                         size=len(feats), replace=False).tolist()
                        conds[f"ablate_random_{r}"] = ("ablate", rnd, 0.0)
                        for a in s["steer_alpha"]:
                            conds[f"steer_random_{r}_{a}"] = ("steer", rnd, float(a))
                    for name, (mode, ff, a) in conds.items():
                        v = edit_vector(sae, h, torch.as_tensor(ff, device="cuda:0"), mode, a)
                        _, pp, _, _ = K.run_suffix(model, cache, snap2, torch.tensor([last]), [], label_ids,
                                                   replace={L: (-1, v)})
                        row["conds"][name] = {"p_adverse": float(pp[2] + pp[3]),
                                              "grade": K.LABELS[int(np.argmax(pp))]}
                    rows.append(row)
                del cache
                torch.cuda.empty_cache()
        C.write_jsonl(out_dir / "causal_items.jsonl", rows)
        C.write_json(res_dir / "sae_causal.json", summarize_causal(rows))
        print(f"wrote {res_dir / 'sae_causal.json'}")
        return 0
    return 0


def fidelity_summary(rows: list[dict], layers) -> dict:
    """Medians over documents per layer: loss recovered and delta loss (nats), overall
    and per position bucket, and explained variance per bucket."""
    def med(v):
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.median(v)) if v else None
    out = {}
    for L in layers:
        rr = [r for r in rows if r["layer"] == L]
        if not rr:
            continue
        buckets = sorted({b for r in rr for b in r["doc"].get("loss_by_position", {})},
                         key=lambda b: int(b.split("-")[0]))
        out[str(L)] = {
            "loss_recovered_doc_median": med([r["doc"]["loss_recovered"] for r in rr]),
            "loss_recovered_answer_median": med([r["answer"]["loss_recovered"] for r in rr]),
            "delta_loss_nats_doc_median": med([r["doc"].get("delta_loss_nats") for r in rr]),
            "loss_recovered_by_position": {b: med([r["doc"]["loss_by_position"].get(b, {}).get(
                "loss_recovered") for r in rr]) for b in buckets},
            "loss_recovered_bos_kept_by_position": {b: med([r["doc"]["loss_by_position"].get(
                b, {}).get("loss_recovered_bos_kept") for r in rr]) for b in buckets},
            "loss_recovered_bos_kept_by_position_min": {b: min(
                [x for x in (r["doc"]["loss_by_position"].get(b, {}).get(
                    "loss_recovered_bos_kept") for r in rr) if x is not None] or [None])
                for b in buckets},
            "delta_loss_nats_bos_kept_by_position": {b: med([r["doc"]["loss_by_position"].get(
                b, {}).get("delta_loss_nats_bos_kept") for r in rr]) for b in buckets},
            "n_documents_by_position": {b: sum(1 for r in rr if b in r["doc"]["loss_by_position"])
                                        for b in buckets},
            "loss_recovered_doc_bos_kept_median": med([r["doc"].get("loss_recovered_bos_kept")
                                                       for r in rr]),
            "loss_recovered_answer_bos_kept_median": med([r["answer"].get(
                "loss_recovered_bos_kept") for r in rr]),
            "delta_loss_nats_answer_median": med([r["answer"].get("delta_loss_nats") for r in rr]),
            "delta_loss_nats_answer_bos_kept_median": med([r["answer"].get(
                "delta_loss_nats_bos_kept") for r in rr]),
            "l0_mean_median": med([r["doc"].get("l0_mean") for r in rr]),
            "delta_loss_nats_by_position": {b: med([r["doc"]["loss_by_position"].get(b, {}).get(
                "delta_loss_nats") for r in rr]) for b in buckets},
            "ev_by_position": {b: med([r["doc"]["ev_by_position"].get(b) for r in rr])
                               for b in sorted({b for r in rr for b in r["doc"]["ev_by_position"]},
                                               key=lambda b: int(b.split("-")[0]))}}
    return out


def summarize_causal(rows: list[dict]) -> dict:
    """Per layer and edit: mean change in P(bad or blocker), the same for the random
    feature sets of that edit, a paired sign-flip test of top against random on items,
    and the share of items whose argmax grade changes."""
    out = {}
    rng = np.random.default_rng(0)
    for L in sorted({r["layer"] for r in rows}):
        rr = [r for r in rows if r["layer"] == L]
        names = sorted({n for r in rr for n in r["conds"]})
        lay = {}
        for n in [m for m in names if "_top" in m]:
            if n == "ablate_top":
                rand = [m for m in names if m.startswith("ablate_random_")]
            else:
                a = n.split("steer_top_")[1]
                rand = [m for m in names if m.startswith("steer_random_") and m.endswith("_" + a)]
            d = np.array([r["conds"][n]["p_adverse"] - r["p_adverse_clean"] for r in rr])
            rd = np.array([[r["conds"][m]["p_adverse"] - r["p_adverse_clean"] for m in rand]
                           for r in rr]) if rand else np.zeros((len(rr), 1))
            diff = d - rd.mean(1)
            flips = rng.choice([-1, 1], size=(2000, len(diff))) @ diff / max(len(diff), 1)
            lay[n] = {"n": len(rr), "n_random_sets": len(rand),
                      "mean_delta_p_adverse": float(d.mean()),
                      "mean_delta_random": float(rd.mean()),
                      "p_top_vs_random": float((1 + np.sum(np.abs(flips) >= abs(diff.mean())))
                                               / 2001),
                      "grade_changed_share": float(np.mean(
                          [r["conds"][n]["grade"] != r["grade_clean"] for r in rr])),
                      "grade_changed_share_random": float(np.mean(
                          [r["conds"][m]["grade"] != r["grade_clean"] for r in rr for m in rand]))
                      if rand else None}
        out[str(L)] = lay
    return out


if __name__ == "__main__":
    raise SystemExit(main())
