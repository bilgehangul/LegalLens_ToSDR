"""What ran, exactly -- stamped at run start, not reconstructed afterwards.

v1's cross-experiment comparisons were unsound and the reason was not visible from the
outputs: some arms ran 4-bit and some bf16, and nothing on disk said which. The same is
true of the code and the prompts. A prompt file is edited between two runs and both
runs' directories still name it ``prompts/stage_a/v2_extract.txt``, so two arms that saw
different instructions look identical in the record.

The fix is to hash the inputs *while they are being used* and write the result beside the
outputs. Reconstructing later cannot work: by then the file has already changed, and the
hash you compute is the hash of the wrong thing. :func:`stamp` is therefore called at run
start, before generation, and its output is the authority. :func:`derive_late` exists
only for the runs that predate this module, and it says so in its own output rather than
producing something that looks equally trustworthy.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

# Imported rather than duplicated: a second literal 1.1 here would drift from the one
# the decoder actually uses, and a provenance record that disagrees with the run is
# worse than no record. local_models keeps transformers behind a lazy import, so this
# costs nothing at module load.
from src.models.local_models import DEFAULT_REPETITION_PENALTY

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*argv: str) -> str | None:
    try:
        out = subprocess.run(("git", "-C", str(ROOT), *argv),
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def precision_of(model_cfg: dict) -> str:
    """The one string that answers "what numeric format were the weights in".

    ``quantization`` absent means bf16 -- see ``local_models.py``, which sets
    ``dtype=torch.bfloat16`` on the else branch. Spelling that default out here rather
    than leaving the field blank is the point: a blank reads as "unknown", and v1's
    problem was precisely that a reader could not tell a bf16 run from a 4-bit one.
    """
    q = model_cfg.get("quantization")
    if not q:
        return "bf16"
    if str(q) == "4bit":
        return "nf4-4bit (compute bf16, double-quant)"
    return str(q)


# Providers whose calls go to a vendor API. Local decoding knobs (repetition penalty,
# weight precision, min_new_tokens) are never sent to them, so provenance records None
# ("not applicable") for those fields instead of the local defaults. v3's hosted
# provenance listed repetition_penalty 1.1 and bf16 for calls that sent neither
# (AUDIT Part 2, S6).
HOSTED_PROVIDERS = {"openai", "anthropic", "gemini", "xai", "gateway"}


def stamp(cfg, prompt_paths: dict[str, str], max_new_tokens: int | None = None,
          max_new_tokens_source: str | None = None) -> dict:
    """Provenance for a run about to start.

    *prompt_paths* maps a role ("stage_a", "consolidate", ...) to a repo-relative path.
    Each is hashed as it is on disk right now, which is what the run is about to read.

    *max_new_tokens* is the output cap the stage actually sends, when the caller knows
    it better than the model block does: Stage B sends ``consolidate.max_tokens`` (or
    ``generation.stage_b_max_tokens``), never the model block's ``max_tokens``, so
    recording the latter is how v3's provenance_stage_b.json came to say 2,048 or 4,096
    for calls capped at 8,192. Omitted, the model block's value is recorded as before.
    """
    from omegaconf import DictConfig, ListConfig, OmegaConf

    # Accept a plain dict as well as a DictConfig. Not defensive programming for its own
    # sake: stamp() is called at the *end* of Stage B, after every service is already
    # consolidated, so a TypeError here throws away a report that cost hours to produce
    # and exits the job non-zero. Job 9313408 did exactly that -- OmegaConf.select on a
    # plain dict raises "Input cfg is not an OmegaConf config object". The caller bug is
    # fixed, but the cost asymmetry of this particular call site argues for accepting
    # both shapes rather than trusting every future caller.
    if not isinstance(cfg, (DictConfig, ListConfig)):
        cfg = OmegaConf.create(cfg or {})

    # Select without a default: OmegaConf.to_container rejects anything that is not a
    # DictConfig, so a `default={}` sentinel would itself raise on a config with no
    # model block -- the exact case the default was meant to cover.
    selected = OmegaConf.select(cfg, "model")
    model_cfg = (OmegaConf.to_container(selected, resolve=True)
                 if isinstance(selected, DictConfig) else {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    prompts = {}
    for role, rel in prompt_paths.items():
        if not rel:
            continue
        p = ROOT / rel
        prompts[role] = {"path": rel, "sha256": _sha256(p),
                         "bytes": p.stat().st_size if p.exists() else None}

    dirty = _git("status", "--porcelain")
    hosted = str(model_cfg.get("provider", "")).lower() in HOSTED_PROVIDERS
    cap = (int(max_new_tokens) if max_new_tokens is not None
           else model_cfg.get("max_tokens"))
    return {
        "recorded_at_run_start": True,
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            # A dirty tree means the commit does not describe what ran. Recording the
            # file list is cheap and turns "which change was in flight?" from an
            # unanswerable question into a lookup.
            "dirty_files": sorted(l[3:] for l in (dirty or "").splitlines()) or None,
        },
        "model": {
            "name": str(model_cfg.get("name", "")),
            "provider": str(model_cfg.get("provider", "")),
            "path": str(model_cfg.get("model_path", "") or ""),
            "precision": None if hosted else precision_of(model_cfg),
            "attn_implementation": model_cfg.get("attn_implementation"),
            "batch_size": model_cfg.get("batch_size"),
            "max_input_tokens": model_cfg.get("max_input_tokens"),
            "max_new_tokens": cap,
            "max_new_tokens_source": max_new_tokens_source or "model.max_tokens",
            "max_model_len": model_cfg.get("max_model_len"),
            "enforce_context_window": bool(
                model_cfg.get("enforce_context_window", False)
                or OmegaConf.select(cfg, "generation.enforce_context_window",
                                    default=False)),
            # Both decoding knobs that can change the headline findings-per-chunk
            # number without changing the model. Recorded as the *effective* value,
            # falling back to the code default, so a run that omitted the key is not
            # indistinguishable from one that set it -- the point of recording them
            # is to make a later comparison across runs answerable from the reports.
            "repetition_penalty": None if hosted else float(
                model_cfg.get("repetition_penalty", DEFAULT_REPETITION_PENALTY)),
            "min_new_tokens": None if hosted else int(model_cfg.get("min_new_tokens", 0)),
            # Beside precision, and for the same reason. Greedy decoding does NOT
            # reproduce across tensor-parallel sizes: TP=1 against TP=4 on gemma-4-31b
            # agreed byte-for-byte on 9.5% of outputs, with aggregates within 0.8pp. So
            # two runs of one arm at different TP are comparable in the mean and not
            # bitwise, exactly the distinction `precision` exists to make visible. Only
            # meaningful for the vLLM engine; None on the HF path says "not applicable"
            # rather than "unknown", which is why it is not defaulted to 1.
            "tensor_parallel_size": (
                int(model_cfg["tensor_parallel_size"])
                if model_cfg.get("tensor_parallel_size") is not None else None),
        },
        "prompts": prompts,
    }


def derive_late(cfg, prompt_paths: dict[str, str], started_at: str | None = None) -> dict:
    """Best effort for a run that finished before :func:`stamp` existed.

    Everything here is measured *now*, so the prompt hashes are of today's files, which
    are not necessarily what the run saw. The flag says so, and every consumer is
    expected to surface it rather than quietly presenting these as the run's own record.

    *started_at* is a git-parseable timestamp for when the run began -- callers should
    pass the mtime of the first artefact the run wrote. Given it, the commit reported is
    the one that was HEAD at that moment rather than the one that happens to be HEAD
    now, and the number of commits since is stated.

    This is not a refinement, it is the difference between a right answer and a wrong
    one. The four v2 zero-shot arms began at 9957d62 and their report was built 25
    commits later, at 7494634, with four more landing while they were still running.
    Today's HEAD is a fourth value again. Every one of those numbers was presented in
    the workbook as "code version" under a caveat saying it holds "if nothing changed in
    between" -- and no reader had any way to learn that twenty-five things had. A
    reconstructed HEAD can still be wrong if the tree was dirty, so the drift count is
    reported next to it rather than in place of it.
    """
    out = stamp(cfg, prompt_paths)
    out["recorded_at_run_start"] = False

    at_start = _git("rev-list", "-1", f"--before={started_at}", "HEAD") if started_at \
        else None
    if at_start:
        now = out["git"].get("commit")
        since = _git("rev-list", "--count", f"{at_start}..HEAD") if now else None
        out["git"]["commit"] = at_start
        out["git"]["commit_reconstructed_from"] = started_at
        out["git"]["commit_when_report_built"] = now
        out["git"]["commits_since_run_started"] = int(since) if since else None
        out["caveat"] = (
            f"This run predates provenance stamping. The commit above was not recorded "
            f"by the run -- it is reconstructed as whatever was HEAD at {started_at}, "
            f"the run's earliest artefact. {since or '?'} commit(s) have landed since, "
            f"so the working tree today is not the tree that ran, and the prompt hashes "
            f"below are of today's files rather than the ones the run read. Treat the "
            f"commit as a reconstruction and the hashes as unverified.")
    else:
        out["caveat"] = (
            "This run predates provenance stamping, and no start time was available to "
            "reconstruct from. The commit and prompt hashes below were computed when "
            "the report was built, not when the run executed, so they describe the "
            "repository as it is now. They are only the run's provenance if nothing "
            "changed in between -- do not cite them as if the run recorded them.")
    return out
