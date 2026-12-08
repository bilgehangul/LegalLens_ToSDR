"""Training dispatch for lora and qlora modes.

All heavy ML dependencies (torch, transformers, peft, trl) are imported
lazily inside functions so the module can be imported and tested without
those packages installed.

Functions:
    train: Dispatch to the correct training mode and return saved model path.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.training.checkpoint import setup_checkpoint_resume
from src.training.data_prep import prepare_sft_data

logger = logging.getLogger(__name__)

_SUPPORTED_MODES = {"lora", "qlora"}
_MEMORY_ERROR_MARKERS = (
    "cuda out of memory",
    "out of memory",
    "cudaerrormemoryfailed",
    "memory allocation failed",
    "insufficient memory",
)


def _is_memory_error(exc: BaseException) -> bool:
    """Return True if *exc* looks like a GPU/CPU memory exhaustion error."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _MEMORY_ERROR_MARKERS)


def _write_metadata(
    run_dir: Path,
    requested: str,
    effective: str,
    fallback_triggered: bool,
    fallback_reason: str | None = None,
    fallback_retry_failed: bool = False,
    fallback_retry_error: str | None = None,
) -> None:
    meta: dict = {
        "requested_mode": requested,
        "effective_mode": effective,
        "fallback_triggered": fallback_triggered,
    }
    if fallback_reason is not None:
        meta["fallback_reason"] = fallback_reason
    if fallback_retry_failed:
        meta["fallback_retry_failed"] = True
    if fallback_retry_error is not None:
        meta["fallback_retry_error"] = fallback_retry_error
    (run_dir / "training_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def _max_length(cfg: DictConfig) -> int:
    """The sequence ceiling, from config, with no silent fallback.

    Read in two places -- the SFTConfig and the over-length filter -- so it has to be
    one function. Stage B taught this the expensive way: the budget moved and the
    truncation point did not, and the two numbers disagreed for a whole job.
    """
    n = int(OmegaConf.select(cfg, "training.max_seq_length", default=0))
    if n <= 0:
        raise ValueError(
            "training.max_seq_length must be set explicitly. TRL 1.5.1 defaults "
            "max_length to 1024, which truncates the completion -- the only part of "
            "the example that carries loss -- on essentially every example here.")
    return n


def _drop_overlong(dataset, tokenizer, max_length: int):
    """Remove examples that would be truncated, rather than letting them be cut.

    Truncation happens at the tail, which is the completion. A cut completion is a JSON
    array with no closing bracket, so a truncated example does not teach a shorter
    answer -- it teaches an unterminated one, on a task whose output has to parse. At
    the 2048 these configs used to carry, that was 84.6% of the tosdr_only arm.

    Dropping is the honest alternative and it is cheap at a correctly-set ceiling: 0 of
    966 tosdr_only examples and 2 of 2,898 augmented examples exceed 4096.
    """
    keep, dropped = [], 0
    for i, ex in enumerate(dataset):
        n = len(tokenizer(ex["prompt"] + ex["completion"],
                          add_special_tokens=True)["input_ids"])
        if n <= max_length:
            keep.append(i)
        else:
            dropped += 1

    if not keep:
        raise ValueError(
            f"every training example exceeds training.max_seq_length={max_length}; "
            "raise it rather than training on truncated completions")
    if dropped:
        logger.warning(
            "dropped %d of %d examples longer than max_seq_length=%d "
            "(a truncated completion is unterminated JSON, not a shorter answer)",
            dropped, len(dataset), max_length)
    else:
        logger.info("all %d examples fit max_seq_length=%d", len(dataset), max_length)
    return dataset.select(keep)


def build_training_kwargs(
    cfg: DictConfig,
    output_dir: Path | str,
    resume_from: Any = None,
    *,
    is_sft_config: bool = True,
) -> dict[str, Any]:
    """The kwargs for SFTConfig/TrainingArguments, for one training run.

    Public because the gate V5 preflight builds the same object on CPU and inspects the
    resulting loss mask. If the preflight assembled its own kwargs it would be checking a
    configuration that no run uses -- the failure mode from Stage B, where the token
    budget moved and the truncation point that enforced it did not.
    """
    grad_ckpt = bool(OmegaConf.select(cfg, "training.gradient_checkpointing", default=False))
    kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir),
        num_train_epochs=cfg.training.epochs,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=int(
            OmegaConf.select(cfg, "training.gradient_accumulation_steps", default=1)),
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=float(OmegaConf.select(cfg, "training.warmup_ratio", default=0.03)),
        optim=str(OmegaConf.select(cfg, "training.optim", default="adamw_8bit")),
        logging_steps=int(OmegaConf.select(cfg, "trainer.logging_steps", default=10)),
        report_to=str(OmegaConf.select(cfg, "trainer.report_to", default="none")),
        resume_from_checkpoint=resume_from,
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
    )

    # Checkpoint by epoch, not by step count. Every arm runs an effective batch of 32
    # (batch_size x gradient_accumulation_steps), which puts a tosdr_only arm at 93
    # optimizer steps and an augmented arm at 273 -- against save_steps of 200 and 500.
    # Seven of the eight arms would therefore never have written an intermediate
    # checkpoint and the eighth exactly one, so a job killed at the wall would lose every
    # hour it had run. It would also lose the loss curve: log_history is only persisted
    # next to a checkpoint, and the console shows nothing (48 steps into a 93-step arm
    # with logging_steps=10, not one loss line reached either stream), so an unsaved run
    # leaves no evidence of whether it was learning at all.
    #
    # Epoch strategy self-scales. Three equal epochs is already an invariant of this
    # campaign, so it yields three checkpoints per arm with no per-arm step arithmetic --
    # arithmetic that goes stale the moment a dataset changes size, which is exactly how
    # save_steps and the real step counts drifted apart here.
    save_strategy = str(OmegaConf.select(cfg, "training.save_strategy", default="epoch"))
    kwargs["save_strategy"] = save_strategy
    if save_strategy == "steps":
        kwargs["save_steps"] = cfg.training.save_steps

    ds_config = str(OmegaConf.select(cfg, "training.deepspeed_config", default=""))
    if ds_config:
        kwargs["deepspeed"] = ds_config
    max_steps = int(OmegaConf.select(cfg, "training.max_steps", default=-1))
    if max_steps > 0:
        kwargs["max_steps"] = max_steps
    if not is_sft_config:
        return kwargs

    # max_length defaults to 1024 in TRL 1.5.1. Measured on the real training files with
    # the Gemma tokenizer, that truncates 100% of the tosdr_only examples and removes the
    # *entire* completion from 957 of 966 -- a full training run that learns nothing, and
    # reports no error while doing it. Always set explicitly.
    kwargs["max_length"] = _max_length(cfg)

    # completion_only_loss needs prompt/completion columns, which data_prep emits. The
    # other two routes do not exist in TRL 1.5.1: DataCollatorForCompletionOnlyLM raises
    # on import, and passing formatting_func alongside this flag raises. Without it the
    # model is trained to reproduce the input document as well as the findings, which is
    # what v1 did.
    kwargs["completion_only_loss"] = True

    # v1 ran packing=True with no loss mask. TRL enables padding_free when packing and
    # packing_strategy in {"bfd","bfd_split"} (the default is "bfd"), which lets examples
    # attend across each other -- and Gemma-4 cannot use flash attention (head_dim 512
    # exceeds the 256 kernel cap), so this ran under sdpa where that contamination is
    # real. It also concatenates examples, which is incompatible with a per-example
    # completion mask.
    kwargs["packing"] = False

    # Deliberately NOT set: dataset_text_field. It selects the single-column path and
    # would override the prompt/completion pair the loss mask is computed from.
    return kwargs


def _run_mode(mode: str, cfg: DictConfig, run_dir: Path) -> Path:
    """Execute one lora/qlora training run and return the saved model path."""
    import torch  # noqa: F811 — lazy import
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTTrainer
    try:
        from trl import SFTConfig as _TrainingCls
    except ImportError:
        from transformers import TrainingArguments as _TrainingCls

    output_dir = run_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    offline = getattr(cfg, "offline", False)
    if offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model_kwargs: dict[str, Any] = {}
    tokenizer_kwargs: dict[str, Any] = {}
    if offline:
        model_kwargs["local_files_only"] = True
        tokenizer_kwargs["local_files_only"] = True

    resume_from = setup_checkpoint_resume(run_dir)
    model_name = cfg.training.model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)

    # Read here too because model loading branches on them, not only the training args.
    grad_ckpt = bool(OmegaConf.select(cfg, "training.gradient_checkpointing", default=False))
    ds_config = str(OmegaConf.select(cfg, "training.deepspeed_config", default=""))
    _sft_kwargs = build_training_kwargs(
        cfg, output_dir, resume_from, is_sft_config=_TrainingCls.__name__ == "SFTConfig")
    # training_args built later after ddp_find_unused_parameters is added

    import importlib.metadata
    try:
        _trl_version = tuple(
            int(x) for x in importlib.metadata.version("trl").split(".")[:2]
        )
    except importlib.metadata.PackageNotFoundError:
        _trl_version = (0, 0)
    _sft_tokenizer_key = "processing_class" if _trl_version >= (0, 8) else "tokenizer"

    _tm = cfg.training.target_modules
    # Allow regex pattern (string) or suffix list. Regex is needed when suffix-matching
    # would catch wrapper classes PEFT can't handle (e.g. Gemma 4 vision tower's
    # Gemma4ClippableLinear shares projection names with the language model's nn.Linear).
    _target_modules = str(_tm) if isinstance(_tm, str) else list(_tm)
    lora_config = LoraConfig(
        r=cfg.training.lora_r,
        lora_alpha=cfg.training.lora_alpha,
        target_modules=_target_modules,
        lora_dropout=cfg.training.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    if mode == "qlora":
        _dtype_str = str(OmegaConf.select(cfg, "qlora.compute_dtype", default="bfloat16"))
        _quant_type = str(OmegaConf.select(cfg, "qlora.quant_type", default="nf4"))
        _compute_dtype = getattr(torch, _dtype_str)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=_compute_dtype,
            bnb_4bit_quant_type=_quant_type,
            bnb_4bit_use_double_quant=True,  # nested quantization saves ~0.4GB
        )
        model_kwargs["quantization_config"] = bnb_config

    # Multi-GPU: each rank loads to its own GPU
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Use fastest available attention implementation
    use_flash = bool(OmegaConf.select(cfg, "training.flash_attention_2", default=False))
    if use_flash and _flash_attn_head_dim_too_large(model_name):
        use_flash = False
    try:
        import flash_attn  # noqa: F401
        model_kwargs["attn_implementation"] = "flash_attention_2" if use_flash else "sdpa"
    except ImportError:
        model_kwargs["attn_implementation"] = "sdpa"

    # DeepSpeed ZeRO-3 handles GPU placement itself — device_map and
    # quantization_config must not be set when deepspeed is active.
    using_deepspeed = bool(ds_config)

    if not using_deepspeed:
        # Explicit device placement for both LoRA and QLoRA — ensures model lands on
        # the correct GPU. Without this, BF16 LoRA may load to CPU on some torch versions.
        model_kwargs["device_map"] = {"": local_rank}

    # For QLoRA, let BitsAndBytesConfig control precision — passing torch_dtype
    # alongside load_in_4bit can cause some architectures (e.g. MoE) to bypass
    # quantization and load in BF16, filling the GPU before training starts.
    if mode == "qlora" and not using_deepspeed:
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, **model_kwargs
        )

    if mode == "qlora" and not using_deepspeed:
        from peft import prepare_model_for_kbit_training  # noqa: PLC0415
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=grad_ckpt
        )

    model = get_peft_model(model, lora_config)
    _assert_adapter_targets_language_model(model, _target_modules)

    # Needed for DDP with PEFT — avoids hanging on unused adapter params
    _sft_kwargs["ddp_find_unused_parameters"] = False

    dataset = prepare_sft_data(cfg)
    dataset = _drop_overlong(dataset, tokenizer, _max_length(cfg))
    training_args = _TrainingCls(**_sft_kwargs)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        **{_sft_tokenizer_key: tokenizer},
    )
    if _TrainingCls.__name__ != "SFTConfig":
        trainer_kwargs["max_seq_length"] = cfg.training.max_seq_length
    trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()

    # Only rank 0 saves — trainer.save_model handles DDP correctly
    save_path = output_dir / "final"
    trainer.save_model(str(save_path))
    if local_rank == 0:
        tokenizer.save_pretrained(str(save_path))
        _assert_adapter_is_not_a_noop(save_path)
    return save_path


class AdapterTargetError(RuntimeError):
    """Raised when a LoRA adapter is attached to the wrong modules, or is a no-op."""


_FLASH_ATTN_MAX_HEAD_DIM = 256


def _flash_attn_head_dim_too_large(model_name_or_path: str) -> bool:
    """Return True if any attention head in this checkpoint is wider than FlashAttention allows.

    FlashAttention 2's CUDA kernels hard-cap head dimension at 256
    (``TORCH_CHECK(head_size <= 256, "FlashAttention forward only supports head
    dimension at most 256")``).  Every Gemma-4 checkpoint declares
    ``text_config.global_head_dim: 512`` — the *global* (full-attention) layers use
    512-wide heads while the sliding-window layers use 256.  ``Gemma4Attention``
    picks between them at ``modeling_gemma4.py:1172``::

        self.head_dim = config.global_head_dim if not self.is_sliding and config.global_head_dim else config.head_dim

    so the model loads, the sliding-window layers run, and the job dies on the first
    global layer of the first forward pass.  Config inspection is free; a GPU
    allocation that dies two seconds into step 0 is not.

    Returns False (i.e. flash is fine) on any read/parse failure — this is an
    optimisation guard, not a correctness guard, and it must never block a run it
    cannot reason about.
    """
    cfg_path = Path(model_name_or_path) / "config.json"
    try:
        raw = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False

    sections = [raw, *(v for v in raw.values() if isinstance(v, dict))]
    for section in sections:
        for key in ("head_dim", "global_head_dim"):
            dim = section.get(key)
            if isinstance(dim, int) and dim > _FLASH_ATTN_MAX_HEAD_DIM:
                msg = (
                    f"Disabling flash_attention_2: {cfg_path} declares {key}={dim}, "
                    f"above FlashAttention's {_FLASH_ATTN_MAX_HEAD_DIM} limit. "
                    f"Falling back to sdpa."
                )
                logger.warning(msg)
                print(msg, flush=True)
                return True
    return False


def _assert_adapter_targets_language_model(model: Any, target_modules: Any) -> None:
    """Fail fast if LoRA attached to the vision/audio towers instead of the text stack.

    Gemma 4 checkpoints carry ``vision_tower`` and (on the ``e*`` variants) an
    ``audio_tower`` whose projection submodules share names with the language
    model's.  A suffix list such as ``["linear"]`` or ``["q_proj", ...]`` therefore
    matches them too — and in the June 2026 runs it matched *only* them, producing
    nine adapters with ``lora_B ≡ 0`` after 43 hours of wall clock.  Nothing in the
    logs said so.  This check costs milliseconds and says so immediately.
    """
    text, vision, audio, other = [], [], [], []
    for name, _ in model.named_parameters():
        if "lora_B" not in name:
            continue
        if "language_model" in name:
            text.append(name)
        elif "vision_tower" in name or "embed_vision" in name:
            vision.append(name)
        elif "audio_tower" in name or "embed_audio" in name:
            audio.append(name)
        else:
            other.append(name)

    audit = (
        f"LoRA target audit: {len(text)} language-model / {len(vision)} vision / "
        f"{len(audio)} audio / {len(other)} other lora_B tensors "
        f"(pattern={target_modules!r})"
    )
    logger.info(audit)
    # Also to stdout: this line is the whole point of the check, and the 2026-08-03
    # retrain showed it can vanish entirely when the job's logging is not configured
    # for INFO. A guard nobody can see is a guard nobody trusts.
    print(audit, flush=True)
    if text and (vision or audio):
        # Hitting the text stack *and* a tower is the case this check used to wave
        # through, because `text` was non-empty. It is not harmless: gemma-3-27b's
        # vision encoder also exposes q_proj/k_proj/v_proj, so the bare suffix list
        # those two arms carried would have adapted the vision encoder as well, making
        # them the only two of eight arms carrying vision LoRA -- a silent cross-arm
        # divergence of exactly the kind this pipeline exists to eliminate, and one
        # nothing downstream could have recovered from the adapter alone. Caught
        # before submission on 2026-08-08; both configs now use the anchored regex.
        raise AdapterTargetError(
            f"LoRA attached to {len(text)} language-model modules but also to "
            f"{len(vision)} vision and {len(audio)} audio modules using "
            f"target_modules={target_modules!r}. Adapting the towers is never intended "
            f"here and makes this arm incomparable to the others. Anchor the pattern to "
            f"the text stack: "
            r"'model\.language_model\.layers\.\d+\.(self_attn|mlp)\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'"
        )

    if text or (other and not vision and not audio):
        # `other` covers text-only checkpoints with no `language_model.` prefix.
        _warn_on_partial_language_model_coverage(model, target_modules, len(text))
        return
    raise AdapterTargetError(
        f"LoRA attached 0 modules inside the language model "
        f"(vision={len(vision)}, audio={len(audio)}, other={len(other)}) using "
        f"target_modules={target_modules!r}. This adapter would train the "
        f"multimodal towers and leave the text stack untouched. Use an anchored "
        f"regex, e.g. "
        r"'model\.language_model\.layers\.\d+\.(self_attn|mlp)\."
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'"
    )


_PROJ_RE = re.compile(
    r"language_model\.layers\.\d+\.(?:self_attn|mlp)\."
    r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


def _warn_on_partial_language_model_coverage(
    model: Any, target_modules: Any, n_text: int
) -> None:
    """Report how much of the text stack LoRA actually reached.

    The zero-module check above catches a target pattern that missed the language
    model entirely.  It does not catch one that hit only *part* of it — a pattern
    matching just ``q_proj``, say, attaches a plausible-looking few hundred
    tensors and trains for twenty hours as a far weaker adapter than intended,
    with nothing in the logs to distinguish it from a correct run.

    The expected count is **derived from this model**, never hardcoded.  Gemma-4
    variants shed projections for unrelated reasons and the numbers do not carry
    over: 31b sets ``attention_k_eq_v``, so its 10 full-attention layers use the
    key projection as the value projection and have no ``v_proj`` (60x7 - 10 =
    410); e4b instead has ``num_kv_shared_layers: 18``, and a KV-shared layer is
    built with neither ``k_proj`` nor ``v_proj`` (24x7 + 18x5 = 258).  Predicting
    294 for e4b by analogy with 31b was wrong on both counts.  Counting the
    modules the model actually instantiated is the only expectation that stays
    correct across variants — and note it must be the instantiated modules, not
    the tensors in the checkpoint: e4b *stores* k/v weights for all 42 layers but
    never builds those modules for layers 24-41.
    """
    candidates = [(n, m) for n, m in model.named_modules() if _PROJ_RE.search(n)]
    if not candidates:
        return  # non-Gemma layout; the caller's own audit line still stands.

    wrapped, missed_names = [], []
    for name, module in candidates:
        if any("lora_B" in p for p, _ in module.named_parameters()):
            wrapped.append(name)
        else:
            missed_names.append(name)
    covered = len(wrapped)
    pct = 100.0 * covered / len(candidates)
    summary = (
        f"LoRA coverage: {covered}/{len(candidates)} language-model projection "
        f"modules wrapped ({pct:.1f}%)"
    )
    logger.info(summary)
    print(summary, flush=True)

    if missed_names:
        missed = sorted({n.rsplit(".", 1)[-1] for n in missed_names})
        warning = (
            f"WARNING: {len(candidates) - covered} language-model projection "
            f"modules got no LoRA adapter (missed projections: {', '.join(missed)}) "
            f"using target_modules={target_modules!r}. Training will proceed, but "
            f"this adapter is weaker than a full-coverage one and is not comparable "
            f"to runs that had it. Confirm this is intended."
        )
        logger.warning(warning)
        print(warning, flush=True)

    # n_text counts lora_B *tensors*; with one per wrapped module the two agree.
    # A mismatch means the layout assumption here is stale, so say so rather than
    # silently reporting a coverage figure computed a different way.
    if n_text != covered:
        note = (
            f"note: lora_B tensor count ({n_text}) != wrapped module count "
            f"({covered}); coverage percentage may be approximate."
        )
        logger.warning(note)
        print(note, flush=True)


def _assert_adapter_is_not_a_noop(save_path: Path) -> None:
    """Verify the saved adapter actually changes the model.

    LoRA computes ``ΔW = (α/r)·B·A`` with ``B`` initialised to zero, so an adapter
    whose ``lora_B`` tensors are all exactly zero is a mathematical no-op no matter
    how long it trained.  Checked at save time so a dead adapter never reaches
    inference and gets reported as a fine-tuning result.
    """
    from safetensors import safe_open  # noqa: PLC0415

    weights = save_path / "adapter_model.safetensors"
    if not weights.exists():
        logger.warning("No adapter_model.safetensors at %s — skipping no-op check", weights)
        return

    max_b = 0.0
    n_b = 0
    with safe_open(str(weights), "pt") as f:
        for key in f.keys():  # noqa: SIM118 — safetensors handle, not a dict
            if "lora_B" in key:
                n_b += 1
                max_b = max(max_b, float(f.get_tensor(key).abs().max()))

    logger.info("Adapter no-op check: %d lora_B tensors, max|B| = %.6g", n_b, max_b)
    if n_b == 0 or max_b == 0.0:
        raise AdapterTargetError(
            f"Saved adapter at {save_path} is a no-op: {n_b} lora_B tensors, "
            f"max|B| = {max_b}. ΔW = (α/r)·B·A is identically zero, so this "
            f"checkpoint is indistinguishable from the base model. Training "
            f"reached the target modules but no gradient did."
        )


def train(cfg: DictConfig, run_dir: Path) -> Path:
    """Dispatch training based on ``cfg.training.mode``.

    Supported modes: ``lora``, ``qlora``.

    When ``cfg.training.auto_fallback_to_qlora`` is true and the requested
    mode is ``lora``, a memory error during training will trigger one retry
    with ``qlora``.  ``training_metadata.json`` is always written to
    *run_dir* recording the requested mode, effective mode, and whether a
    fallback occurred.

    Returns the path to the saved adapter directory.
    """
    requested_mode = cfg.training.mode
    if requested_mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unknown training mode: {requested_mode!r}. "
            f"Supported modes: {sorted(_SUPPORTED_MODES)}"
        )

    auto_fallback = bool(
        OmegaConf.select(cfg, "training.auto_fallback_to_qlora", default=False)
    )

    try:
        save_path = _run_mode(requested_mode, cfg, run_dir)
        _write_metadata(run_dir, requested_mode, requested_mode,
                        fallback_triggered=False, fallback_reason=None)
        return save_path

    except Exception as exc:
        if auto_fallback and requested_mode == "lora" and _is_memory_error(exc):
            reason = str(exc)
            logger.warning(
                "LoRA training failed with memory error (%s). "
                "auto_fallback_to_qlora=true — clearing cache and retrying with qlora.",
                reason,
            )
            try:
                import gc, torch
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass
            try:
                save_path = _run_mode("qlora", cfg, run_dir)
                _write_metadata(run_dir, requested_mode, "qlora",
                                fallback_triggered=True, fallback_reason=reason)
                return save_path
            except Exception as retry_exc:
                _write_metadata(
                    run_dir, requested_mode, "qlora",
                    fallback_triggered=True, fallback_reason=reason,
                    fallback_retry_failed=True, fallback_retry_error=str(retry_exc),
                )
                raise

        # Non-memory error, or fallback disabled, or already qlora — re-raise.
        _write_metadata(run_dir, requested_mode, requested_mode,
                        fallback_triggered=False, fallback_reason=None)
        raise
