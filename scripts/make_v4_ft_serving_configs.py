#!/usr/bin/env python3
"""Generate the v4 vLLM serving configs for the 15 retrained LoRA adapters.

For each model and data arm this copies the v3 vLLM serving config of the same arm
(``configs/models/vllm_<model>_ft_<arm>.yaml``) and changes exactly two fields:
``adapter_path`` (the v4 adapter's ``checkpoints/final``) and ``name`` (``-v4ft-``).
Engine settings (tensor parallel size, max_model_len, batch window, lora_rank,
repetition penalty, min_new_tokens) stay the v3 values so the adapter is the only
thing that changed. ``max_tokens`` is copied too, but v4 runs replace it with
``generation.stage_a_max_tokens`` from the run config (CHANGELOG entry 11).

An adapter is used only when all of these hold (gate V6 plus the v4 prompt stamp):

  * exactly one completed run under experiments_v4/finetune/ whose
    provenance_v4.json names this arm's v4 config (``--adapter`` overrides the search);
  * its provenance records prompts/stage_a/v4_extract.txt with the sha256 of the file
    as it is now;
  * ``checkpoints/final/adapter_model.safetensors`` read directly: at least one
    ``lora_B`` tensor, every one on the language model and none on a vision or audio
    tower, max|lora_B| > 0, and the same lora_B tensor count as the v3 adapter of the
    same model and arm;
  * ``adapter_config.json`` has r, lora_alpha and target_modules equal to the v3
    adapter's, and r equals the serving config's ``lora_rank``.

An arm whose adapter does not exist yet is printed as PENDING and nothing is written
for it. Nothing is ever written outside configs/v4/models/.

Usage:
    python scripts/make_v4_ft_serving_configs.py            # write ready arms
    python scripts/make_v4_ft_serving_configs.py --check    # verify, write nothing
    python scripts/make_v4_ft_serving_configs.py --adapter e2b:tosdr_only=<run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
V3_MODELS = ROOT / "configs" / "models"
V4_MODELS = ROOT / "configs" / "v4" / "models"
V4_FT = Path("DATA_ROOT/experiments_v4/finetune")
V4_PROMPT = "prompts/stage_a/v4_extract.txt"

STEMS = {"e2b": "gemma4_2b", "e4b": "gemma4_4b", "moe": "gemma4_26bmoe",
         "31b": "gemma4_31b", "g327b": "gemma3_27b"}
ARMS = ("tosdr_only", "augmented", "aux_only")
V3_SERVING_ARM = {"tosdr_only": "tosdr_only", "augmented": "augmented",
                  "aux_only": "auxonly"}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def v4_config_rel(tag: str, arm: str) -> str:
    return f"configs/v4/finetune/lora_{STEMS[tag]}_{arm}_v4.yaml"


def find_adapter(tag: str, arm: str) -> tuple[Path | None, str]:
    want = v4_config_rel(tag, arm)
    hits = []
    for prov in sorted(V4_FT.glob("*/provenance_v4.json")):
        try:
            p = json.loads(prov.read_text())
        except ValueError:
            continue
        if p.get("config", {}).get("path") != want:
            continue
        run = prov.parent
        status = (run / "status.txt").read_text().strip() if (run / "status.txt").exists() else ""
        if status == "completed" and (run / "checkpoints/final").is_dir():
            hits.append(run)
    if not hits:
        return None, f"no completed run for {want}"
    if len(hits) > 1:
        return None, ("more than one completed run for " + want + ": " +
                      ", ".join(h.name for h in hits) + " (pass --adapter)")
    return hits[0], ""


def lora_b_stats(final: Path) -> dict:
    from safetensors import safe_open
    n = lm = tower = 0
    max_b = 0.0
    with safe_open(str(final / "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():  # noqa: SIM118
            if "lora_B" not in k:
                continue
            n += 1
            if "language_model" in k:
                lm += 1
            if any(t in k for t in ("vision_tower", "embed_vision", "audio_tower",
                                    "embed_audio")):
                tower += 1
            max_b = max(max_b, float(f.get_tensor(k).abs().max()))
    return {"lora_B": n, "language_model": lm, "tower": tower, "max_abs_B": max_b}


def gate_v6(run: Path, v3_cfg: dict) -> tuple[dict, list[str]]:
    errs = []
    final = run / "checkpoints" / "final"
    pfile = run / "provenance_v4.json"
    prov = json.loads(pfile.read_text()) if pfile.exists() else {}
    if not prov:
        errs.append(f"no provenance_v4.json in {run}")
    fp = prov.get("prompts", {}).get("findings", {})
    if fp.get("path") != V4_PROMPT or fp.get("sha256") != sha(ROOT / V4_PROMPT):
        errs.append(f"provenance findings prompt {fp} is not {V4_PROMPT} at its current "
                    f"sha256 {sha(ROOT / V4_PROMPT)}")
    s4 = lora_b_stats(final)
    v3_final = Path(v3_cfg["adapter_path"])
    s3 = lora_b_stats(v3_final)
    if s4["lora_B"] == 0 or s4["max_abs_B"] == 0.0:
        errs.append(f"no-op adapter: {s4}")
    if s4["language_model"] != s4["lora_B"] or s4["tower"]:
        errs.append(f"lora_B outside the language model: {s4}")
    if s4["lora_B"] != s3["lora_B"]:
        errs.append(f"lora_B count {s4['lora_B']} != v3 adapter's {s3['lora_B']}")
    a4 = json.loads((final / "adapter_config.json").read_text())
    a3 = json.loads((v3_final / "adapter_config.json").read_text())
    for k in ("r", "lora_alpha", "target_modules"):
        if a4.get(k) != a3.get(k):
            errs.append(f"adapter_config {k}: v4 {a4.get(k)!r} != v3 {a3.get(k)!r}")
    if int(a4.get("r", -1)) != int(v3_cfg.get("lora_rank", 16)):
        errs.append(f"adapter r {a4.get('r')} != serving lora_rank {v3_cfg.get('lora_rank')}")
    return {"v4": s4, "v3": s3, "prompt_sha256": fp.get("sha256")}, errs


def render(tag: str, arm: str, run: Path, v3_name: str, v3_cfg: dict, v6: dict) -> str:
    out = dict(v3_cfg)
    final = run / "checkpoints" / "final"
    out["adapter_path"] = str(final)
    out["name"] = v3_cfg["name"].replace("-v2ft-", "-v4ft-").replace("-ft-", "-v4ft-")
    if "-v4ft-" not in out["name"]:
        out["name"] = f"{STEMS[tag]}-v4ft-{arm}-vllm"
    s4 = v6["v4"]
    header = (
        f"# GENERATED by scripts/make_v4_ft_serving_configs.py from configs/models/"
        f"{v3_name} -- do not hand-edit.\n"
        f"# Differs from the v3 serving config only in adapter_path and name.\n"
        f"# v4 adapter run: {run.name}\n"
        f"# Trained on {V4_PROMPT} sha256 {v6['prompt_sha256']}.\n"
        f"# Gate V6 (read from checkpoints/final/adapter_model.safetensors): "
        f"{s4['lora_B']} lora_B tensors, all on language_model, max|B| = "
        f"{s4['max_abs_B']:.6g}; v3 twin has {v6['v3']['lora_B']}.\n"
        f"# max_tokens is replaced at run time by generation.stage_a_max_tokens.\n"
    )
    return header + yaml.safe_dump(out, sort_keys=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--adapter", action="append", default=[],
                    help="<tag>:<arm>=<run_dir> to pick a run explicitly")
    args = ap.parse_args()
    forced = {}
    for a in args.adapter:
        k, v = a.split("=", 1)
        forced[tuple(k.split(":"))] = Path(v)

    V4_MODELS.mkdir(parents=True, exist_ok=True)
    pending, failed, ready, stale = [], [], [], []
    for tag in STEMS:
        for arm in ARMS:
            v3_name = f"vllm_{STEMS[tag]}_ft_{V3_SERVING_ARM[arm]}.yaml"
            v3_cfg = yaml.safe_load((V3_MODELS / v3_name).read_text())
            run = forced.get((tag, arm))
            why = ""
            if run is None:
                run, why = find_adapter(tag, arm)
            if run is None:
                pending.append(f"{tag}:{arm} ({why})")
                continue
            v6, errs = gate_v6(run, v3_cfg)
            if errs:
                failed.append(f"{tag}:{arm} {run.name}: " + "; ".join(errs))
                continue
            dest = V4_MODELS / f"vllm_{STEMS[tag]}_ft_{arm}.yaml"
            text = render(tag, arm, run, v3_name, v3_cfg, v6)
            if args.check:
                if not dest.exists() or dest.read_text() != text:
                    stale.append(dest.name)
            else:
                dest.write_text(text)
                print(f"wrote {dest.relative_to(ROOT)}  (V6 PASS, {v6['v4']['lora_B']} "
                      f"lora_B, max|B| {v6['v4']['max_abs_B']:.4g})")
            ready.append(f"{tag}:{arm}")

    for p in pending:
        print(f"PENDING {p}")
    for f in failed:
        print(f"GATE V6 FAILED {f}", file=sys.stderr)
    for s in stale:
        print(f"STALE {s}", file=sys.stderr)
    print(f"{len(ready)} ready, {len(pending)} pending, {len(failed)} failed")
    return 1 if failed or stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
