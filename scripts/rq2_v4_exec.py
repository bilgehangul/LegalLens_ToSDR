"""Shared model execution for the RQ2 v4 modules B, C and E (A has its own runner).

Every module builds a list of jobs, each ``{"key", "prompt", "meta", "sort"}``, and hands
it to :func:`execute`, which

* builds the model from the RQ1 run's own model block (``model_cfg_for``), with only the
  module's output cap, ``enforce_context_window`` and, for local arms, logprobs changed;
* sorts calls by ``sort`` (the document) so vLLM's prefix cache reuses each document;
* writes every call record to ``raw_responses_rq2.jsonl`` and one row per call, with its
  outcome (answered / empty / truncated / blocked / error / context_overflow), to
  ``calls.jsonl``, as each window returns;
* skips calls already on disk for the same key and prompt bytes on ``--resume``.

Hosted arms are refused unless the config's ``hosted_enabled`` and ``--allow-hosted``
both allow them, as in module A.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rq2_v4_common as C  # noqa: E402
from rq2_v4_interview import _record_fields  # noqa: E402

from src.models.call_record import (generate_batch_with_meta,  # noqa: E402
                                    generate_with_meta, sidecar_row)

WINDOW = 256


def check_hosted(cfg: dict, arm: str, allow_hosted: bool, provider: str | None) -> None:
    if cfg["arms"][arm].get("hosted") and provider != "mock":
        if not (cfg.get("hosted_enabled") and allow_hosted):
            raise SystemExit(f"{arm} is a hosted arm. It needs a cost estimate and the "
                             f"author's go-ahead: set hosted_enabled: true AND pass "
                             f"--allow-hosted.")


def model_cfg_for(cfg: dict, arm: str, run_dir: Path, cap: int,
                  provider: str | None = None) -> dict:
    """The RQ1 arm's model block from its own run, with the module's cap."""
    import yaml
    from omegaconf import OmegaConf
    run_cfg = OmegaConf.load(Path(run_dir) / "config.resolved.yaml")
    model = OmegaConf.to_container(run_cfg.model, resolve=True)
    if provider:
        model = {**model, "provider": provider}
    else:
        ref = cfg["arms"][arm].get("model_ref")
        if ref:
            want = yaml.safe_load((ROOT / "configs" / ref).read_text())
            if want.get("model_path") and model.get("model_path") != want.get("model_path"):
                raise SystemExit(f"{run_dir} was produced by {model.get('model_path')}, "
                                 f"not by arm {arm} ({want.get('model_path')})")
    model["max_tokens"] = int(cap)
    model["enforce_context_window"] = True
    return model


def answerer_cfg(cfg: dict, answerer: str, cap: int) -> dict:
    """Model block of a DIFFERENT local arm (module A cross-model control)."""
    import yaml
    ref = cfg["arms"][answerer]["model_ref"]
    model = yaml.safe_load((ROOT / "configs" / ref).read_text())
    model["max_tokens"] = int(cap)
    model["enforce_context_window"] = True
    return model


def out_dir_for(cfg: dict, module: str, arm: str, run_dir: Path, out_root=None) -> Path:
    d = Path(out_root or cfg["out_root"]) / module / arm / Path(run_dir).name
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def execute(model_cfg: dict, jobs: list[dict], out_dir: Path, *, cap: int,
            logprobs_k: int | None = None, top_positions: int | None = None,
            resume: bool = False, extra_prov: dict | None = None) -> dict[str, dict]:
    """Run every job once; return key -> written row."""
    from src.models.registry import get_model
    out_dir = Path(out_dir)
    rows_path, raw_path = out_dir / "calls.jsonl", out_dir / "raw_responses_rq2.jsonl"
    done: dict[str, dict] = {}
    if resume:
        for r in C.load_jsonl(rows_path):
            if r.get("outcome") != "error":
                done[r["key"]] = r
    elif rows_path.exists() and rows_path.stat().st_size:
        raise SystemExit(f"{rows_path} exists; pass --resume or use a new --out-root")
    provider = str(model_cfg.get("provider", "")).lower()
    model = get_model(model_cfg)
    prov = {"model": model_cfg, "engine": type(model).__name__, "git_commit": git_commit(),
            "decoding": {"temperature": 0.0, "max_new_tokens": cap,
                         "repetition_penalty": model_cfg.get("repetition_penalty", 1.1)
                         if provider in ("vllm", "local") else None,
                         "logprobs_top_k": logprobs_k, "logprob_top_positions": top_positions},
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra_prov or {})}
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    todo = sorted((j for j in jobs if j["key"] not in done),
                  key=lambda j: (j.get("sort", ""), j["key"]))
    kw = {"max_new_tokens": cap}
    if logprobs_k is not None and provider == "vllm":
        kw["logprobs"] = logprobs_k
        if top_positions is not None:
            kw["logprob_top_positions"] = top_positions
    with open(rows_path, "a") as rows_fh, open(raw_path, "a") as raw_fh:
        for s in range(0, len(todo), WINDOW):
            win = todo[s:s + WINDOW]

            def persist(i, rec, _win=win):
                raw_fh.write(sidecar_row(rec, stage="rq2_v4", key=_win[i]["key"],
                                         prompt_sha256=C.sha256(_win[i]["prompt"])) + "\n")
                raw_fh.flush()

            prompts = [j["prompt"] for j in win]
            if hasattr(model, "generate_batch_with_meta") or hasattr(model, "generate_batch"):
                recs = generate_batch_with_meta(model, prompts, on_result=persist, **kw)
            else:
                recs = []
                for i, pr in enumerate(prompts):
                    recs.append(generate_with_meta(model, pr, **kw))
                    persist(i, recs[-1])
            for j, rec in zip(win, recs):
                row = {"key": j["key"], **j["meta"], "prompt": j["prompt"],
                       "prompt_sha256": C.sha256(j["prompt"]), **_record_fields(rec)}
                if rec.get("logprobs") and rec["logprobs"].get("top"):
                    row["logprobs"]["top"] = rec["logprobs"]["top"]
                    row["logprobs"]["tokens"] = rec["logprobs"].get("tokens")
                rows_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_fh.flush()
                done[j["key"]] = row
            print(f"  {min(s + WINDOW, len(todo))}/{len(todo)} calls", flush=True)
    prov["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    return done


def window_count(prompts: list[str], cap: int, window, tokenizer=None) -> dict:
    """Dry-run token totals and the number of prompts that would not fit the window."""
    n = [(len(tokenizer.encode(p)) if tokenizer is not None else C.est_tokens(p)) + 24
         for p in prompts]
    return {"calls": len(n), "prompt_tokens": sum(n), "prompt_tokens_max": max(n) if n else 0,
            "over_window": sum(1 for x in n if window and x + cap > int(window)),
            "output_cap": cap, "max_model_len": window,
            "token_count_method": "tokenizer" if tokenizer is not None
            else "cl100k x 1.0657 + 24"}
