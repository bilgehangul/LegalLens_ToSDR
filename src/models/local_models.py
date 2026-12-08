"""HuggingFace local model wrapper.

Conditionally imports ``transformers``. If not installed, raises
ImportError with a helpful message at instantiation time.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The FlashAttention-2 forward kernel refuses any head dimension above this.
_FLASH_ATTN_MAX_HEAD_DIM = 256

# Keys that carry a per-head dimension in a HF text config. Gemma 4 is the reason
# this is a set rather than just "head_dim": it declares head_dim=256, which is
# *at* the limit and looks fine, alongside global_head_dim=512 for its global
# attention layers, which is what actually trips the kernel.
_HEAD_DIM_KEYS = ("head_dim", "global_head_dim", "local_head_dim",
                  "cross_attention_head_dim")

# Greedy decoding with a mild repetition penalty. Inherited from v1 as a bare literal
# at three call sites with no justification recorded anywhere, which made it a silent
# confound: Stage A asks the model for a JSON *array* of findings, and a penalty
# discounts tokens it has already produced, so the structural scaffolding that repeats
# by design ('{"category":', '"judgment":', ...) is penalised more with each additional
# finding. If that pushed the model to close the array early, every findings-per-chunk
# number in this campaign would be partly a decoding artefact.
#
# Measured rather than assumed -- job 9313362, gemma-4-e4b, 40 chunks sampled every
# 35th row of the seed-42 manifest (40 distinct documents), served through the real
# LocalHFModel path so the chat template, suppress_tokens and post-think extraction all
# match production:
#
#     mean findings/chunk @1.1     6.74
#     mean findings/chunk @1.0     6.79
#     paired mean delta (1.0-1.1)  +0.05   sd 1.43, n=39  -> 95% CI [-0.40, +0.50]
#     direction                    9 chunks up, 13 down, 17 unchanged
#     parse failures               0 @1.1, 1 @1.0
#
# So the suppression effect is not merely non-significant, it is *bounded*: the data
# rule out a change larger than about half a finding per chunk (~7%) in either
# direction, and the sign is if anything against the hypothesis. The default stays 1.1
# -- changing it would invalidate the ~50 GPU-h of zero-shot arms already run, for an
# effect the measurement says is not there.
#
# It is a config key now, not a literal, so that the value each run used is recorded in
# run_report.json provenance instead of being recoverable only by reading the source at
# the right commit. That is the part that was actually wrong.
DEFAULT_REPETITION_PENALTY = 1.1


def _extract_post_think(tokenizer, output_tokens: list[int]) -> str:
    """Decode tokens after the last thinking block.

    Gemma 4 IT uses ``<|think|>`` (a special token) as both the open and close
    delimiter of its thinking block::

        <|think|>  ...thinking content...  <|think|>  ...actual response...  <turn|>

    We find the second occurrence and decode only what follows it.  If there
    is only one occurrence we take what follows that one.  If there are no
    thinking tokens we decode the entire sequence.
    """
    think_token_str = getattr(tokenizer, "think_token", None)
    think_id = None
    if think_token_str:
        think_id = tokenizer.convert_tokens_to_ids(think_token_str)
        if think_id == tokenizer.unk_token_id:
            think_id = None

    if think_id is not None and think_id in output_tokens:
        positions = [i for i, t in enumerate(output_tokens) if t == think_id]
        if len(positions) >= 2:
            # Take tokens after the closing <|think|>
            response_tokens = output_tokens[positions[1] + 1:]
        else:
            # Only an opening think token — still skip past it
            response_tokens = output_tokens[positions[0] + 1:]
    else:
        response_tokens = output_tokens

    return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()


class LocalHFModel:
    """Wrapper around a HuggingFace model for local inference.

    Parameters
    ----------
    model_cfg : dict
        Must contain ``model_path``. Optional: ``offline`` (bool).
    """

    def __init__(self, model_cfg: dict) -> None:
        self.model_cfg = model_cfg
        self.model_path = model_cfg.get("model_path", "")
        self.offline = model_cfg.get("offline", False)

        try:
            import transformers  # noqa: F401
            self._transformers = transformers
        except ImportError:
            raise ImportError(
                "transformers is required for local models. "
                "Install with: pip install transformers torch"
            )

        self._tokenizer = None
        self._model = None
        self._device = None

    def _repetition_penalty(self) -> float:
        """Decoding repetition penalty for this model. See DEFAULT_REPETITION_PENALTY."""
        return float(self.model_cfg.get("repetition_penalty",
                                        DEFAULT_REPETITION_PENALTY))

    def _flash_attn_head_dim(self) -> int | None:
        """Largest declared head dim that flash-attn cannot serve, else ``None``.

        Read off the checkpoint's own config rather than off our YAML. The v2 pilot
        (job 9309218) died on all 276 chunks with "FlashAttention forward only
        supports head dimension at most 256" purely because ``gemma4_4b.yaml`` was
        missing an ``attn_implementation: sdpa`` line that two of the twenty Gemma
        configs happened to carry. That is a fact about the weights, so every config
        for those weights needs it, and the next config added will forget it again.

        Failing open (returning ``None`` when the config cannot be read) is
        deliberate: this is an optimisation guard, and an unreadable config means the
        real load a few lines below is about to raise a better error than this could.
        """
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(
                self.model_path, local_files_only=self.offline)
        except Exception as exc:
            logger.debug("could not pre-read config for %s: %s", self.model_path, exc)
            return None

        # Multimodal checkpoints nest the language model under text_config; the
        # attention that runs here is that one's, not the top-level wrapper's.
        sections = [cfg, getattr(cfg, "text_config", None)]
        oversized = [
            v for section in sections if section is not None
            for key in _HEAD_DIM_KEYS
            for v in [getattr(section, key, None)]
            if isinstance(v, int) and v > _FLASH_ATTN_MAX_HEAD_DIM
        ]
        return max(oversized) if oversized else None

    def _load(self) -> None:
        """Lazy-load tokenizer and model with bfloat16 + auto device placement.

        When model_cfg contains ``quantization: 4bit``, loads with NF4 BitsAndBytes
        quantization (~18 GB for 31B) instead of BF16 (~65 GB), freeing KV cache budget.
        """
        if self._tokenizer is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                local_files_only=self.offline,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            # Auto-detect flash_attn — 1.5-2x speedup on A100 vs SDPA. Falls back
            # cleanly when not installed (older inference jobs).
            try:
                import flash_attn  # noqa: F401
                _attn_impl = "flash_attention_2"
            except ImportError:
                _attn_impl = "sdpa"

            # ...but not every checkpoint can run it, so ask the checkpoint rather
            # than trusting the config file to remember. See _flash_attn_head_dim.
            if _attn_impl == "flash_attention_2":
                bad_dim = self._flash_attn_head_dim()
                if bad_dim is not None:
                    logger.info(
                        "%s declares a head dim of %d (flash-attn caps at %d); "
                        "using sdpa", self.model_path, bad_dim, _FLASH_ATTN_MAX_HEAD_DIM)
                    _attn_impl = "sdpa"

            # Explicit override still wins — interpretability runs need "eager" to
            # read attention weights, and that is not something the checkpoint knows.
            _attn_impl = self.model_cfg.get("attn_implementation", _attn_impl)
            model_kwargs: dict = {
                "device_map": "auto",
                "attn_implementation": _attn_impl,
                "local_files_only": self.offline,
            }

            quantization = self.model_cfg.get("quantization", None)
            if quantization == "4bit":
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                model_kwargs["dtype"] = torch.bfloat16

            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **model_kwargs
            )

            adapter_path = self.model_cfg.get("adapter_path", None)
            if adapter_path:
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(self._model, adapter_path)
                # Merge adapter into base weights so inference uses SDPA/Flash Attention
                # at base model speed. Unmerged PEFT hooks break efficient attention and
                # cause 4-5x throughput regression.
                self._model = self._model.merge_and_unload()

            self._model.eval()
            self._device = next(self._model.parameters()).device

    def _format_prompt(self, prompt: str) -> str:
        """Apply chat template to the raw prompt string.

        For fine-tuned (adapter) models: returns the prompt untouched, because that
        is literally what v2 training fed the model.

        For base models: uses the Gemma 4 chat template with an empty
        thinking block pre-fill to skip the reasoning step (~10x faster).
        """
        # Pass through, unwrapped and un-templated. This branch used to emit v1's
        # "### Instruction / ### Input / ### Response" envelope around a SFT_INSTRUCTION
        # constant, and both halves of that are now wrong:
        #
        #   * SFT_INSTRUCTION no longer exists -- v2's data_prep.py was rewritten for
        #     TRL 1.5.1 and builds `prompt`/`completion` columns instead, so the import
        #     alone would have killed every fine-tuned run at the first chunk.
        #   * The envelope itself was never what v2 trained on. data_prep renders
        #     prompts/stage_a/v2_extract.txt -- the same template Stage A uses at
        #     inference -- and puts the result in the `prompt` column bare. Verified
        #     against the installed TRL: is_conversational() is False for a str/str
        #     example, so no chat template is applied either; TRL only appends its EOS
        #     token to the completion.
        #
        # So the trained format is the Stage-A prompt exactly, and the correct thing to
        # do here is nothing. Rendering was diffed end to end on the real template:
        # data_prep's `.replace()`-plus-manual-`{{`-unescape and Stage A's `.format()`
        # produce byte-identical output over all 4,213 characters, with one exception --
        # Stage A fills `location_note` ("EXCERPT (from apple services's terms of
        # service):") where training left it empty. That difference is deliberate and
        # kept: it is 41 characters of in-distribution apposition, and dropping it would
        # make the fine-tuned arm the only arm of the campaign whose input lacks service
        # provenance, which is the silent cross-arm divergence v2 exists to remove.
        #
        # Its effect on the output is NOT measured. This comment previously claimed it
        # was and pointed at a note in configs/models/v2_gemma4_4b_ft_tosdr.yaml; that
        # file has since been retired and it never contained such a note. The honest
        # statement is that this is a 41-character train/serve divergence that has been
        # reasoned about and not tested, so anyone comparing the fine-tuned arm against
        # the zero-shot one should know it exists. Measuring it means a paired run over
        # heading-bearing chunks with the note filled and empty; it is on the deferred
        # list, not done.
        if self.model_cfg.get("adapter_path"):
            return prompt

        if getattr(self._tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        # What stood here was a hand-built Gemma-4 envelope with a pre-filled empty
        # thinking block, on the premise that "Gemma 4 IT has no chat_template in the
        # config file". That premise is false under transformers 5.9.0: Gemma-4 IT does
        # expose a chat_template, so the branch above always wins and this was never
        # reached (#71/#74). It was also measured harmful when it *was* reachable --
        # 23 empty arrays against 1 -- so it is deleted rather than repaired.
        #
        # Falling through unwrapped is not a safe default and must not become one. Every
        # model this campaign serves is instruction-tuned, and a bare prompt makes them
        # emit <eos> immediately: one-token generations, a 100% parse-failure rate under
        # every condition, and a run that looks finished. That is case D of
        # diagnose_ft_empty.py and it is what voided job 9313350. Failing at the first
        # prompt is strictly cheaper than discovering it in the outputs.
        raise RuntimeError(
            f"{self.model_cfg.get('model_path', '<unknown>')}: tokenizer exposes no "
            "chat_template and no adapter_path is set, so there is no correct way to "
            "wrap this prompt. Serving it bare would yield immediate <eos> and a silent "
            "all-empty run. Point model_path at an instruction-tuned checkpoint, or set "
            "adapter_path if this is a fine-tuned arm that trains on bare prompts."
        )

    def generate(self, prompt: str, max_new_tokens: int = None, **kwargs) -> str:
        """Generate text from *prompt* using the local HuggingFace model."""
        self._load()
        import torch

        if max_new_tokens is None:
            max_new_tokens = int(self.model_cfg.get("max_tokens", 2048))
        # FT cap removed — aux/augmented 27B regurgitate prompt text into explanation
        # field, needing full 2048 tokens for JSON to terminate.

        formatted = self._format_prompt(prompt)

        # Hard-truncate to avoid OOM; default 16k tokens safe for 80GB
        max_input = int(self.model_cfg.get("max_input_tokens", 16384))
        inputs = self._tokenizer(
            formatted, return_tensors="pt", truncation=True, max_length=max_input
        ).to(self._device)

        # Suppress <|think|> token (ID 98 for Gemma 4) to prevent thinking mode.
        # The bypass in _format_prompt handles the prompt side; this handles generation.
        think_token_str = getattr(self._tokenizer, "think_token", None)
        think_id = (
            self._tokenizer.convert_tokens_to_ids(think_token_str)
            if think_token_str else None
        )
        suppress = [think_id] if (think_id and think_id != self._tokenizer.unk_token_id) else []

        # min_new_tokens forces output past immediate-EOS — needed when small FT
        # adapters (e2b) over-fit to short responses and emit EOS on first token.
        min_new_tokens = int(self.model_cfg.get("min_new_tokens", 0))

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                pad_token_id=self._tokenizer.pad_token_id,
                suppress_tokens=suppress if suppress else None,
                repetition_penalty=self._repetition_penalty(),
                do_sample=False,
                **kwargs,
            )

        input_len = inputs["input_ids"].shape[1]
        output_tokens = outputs[0][input_len:].tolist()

        return _extract_post_think(self._tokenizer, output_tokens)

    def generate_batch(self, prompts: list[str], max_new_tokens: int = None,
                       batch_size: int = None, **kwargs) -> list[str]:
        """Generate for several prompts at once. Returns one string per prompt, in order.

        Why this exists: decoding reads the whole weight matrix per step regardless of
        how many sequences are in flight, so at batch 1 the card does a ~15 GB read to
        produce one token and then waits on the host. Measured on the e4b pilot (job
        9309276): 13.4 output tok/s at 40% GPU utilisation and 110 W of a 400 W card.
        The idle fraction is what batching reclaims.

        v1 removed this method, arguing padded batching was *slower* for legal chunks
        because every sequence waits for the longest. That reasoning applies to the
        padded prefill, not to decode, and it does not survive the measurement above --
        a card at 40% has the headroom to serve a batch in the time it currently spends
        idle. v2's chunks are also far more uniform (median 816 tokens, budgeted by the
        chunker) than v1's whole documents, so the padding waste it worried about is
        much smaller.

        Ordering is part of the contract: Stage A pairs each result with the chunk that
        produced it, so a reordered return would silently attach findings to the wrong
        chunk -- and every quote would then fail verification against a chunk it was
        never drawn from.
        """
        self._load()
        import torch

        if not prompts:
            return []
        if max_new_tokens is None:
            max_new_tokens = int(self.model_cfg.get("max_tokens", 2048))
        if batch_size is None:
            batch_size = int(self.model_cfg.get("batch_size", 8))
        batch_size = max(1, batch_size)

        max_input = int(self.model_cfg.get("max_input_tokens", 16384))
        min_new_tokens = int(self.model_cfg.get("min_new_tokens", 0))

        think_token_str = getattr(self._tokenizer, "think_token", None)
        think_id = (
            self._tokenizer.convert_tokens_to_ids(think_token_str)
            if think_token_str else None
        )
        suppress = [think_id] if (think_id and think_id != self._tokenizer.unk_token_id) else []

        # Decoder-only models continue from the rightmost position, so the padding must
        # sit on the LEFT. With right padding the model is asked to continue from pad
        # tokens and the output is quietly wrong rather than an error -- the single
        # easiest way to get this method silently broken.
        previous_side = self._tokenizer.padding_side
        self._tokenizer.padding_side = "left"

        results: list[str] = []
        try:
            for start in range(0, len(prompts), batch_size):
                window = prompts[start:start + batch_size]
                formatted = [self._format_prompt(p) for p in window]

                inputs = self._tokenizer(
                    formatted, return_tensors="pt", padding=True,
                    truncation=True, max_length=max_input,
                ).to(self._device)

                with torch.no_grad():
                    outputs = self._model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        min_new_tokens=min_new_tokens,
                        pad_token_id=self._tokenizer.pad_token_id,
                        suppress_tokens=suppress if suppress else None,
                        repetition_penalty=self._repetition_penalty(),
                        do_sample=False,
                        **kwargs,
                    )

                # Left padding makes the prompt end at the same column for every row,
                # so one offset slices the continuation off all of them.
                input_len = inputs["input_ids"].shape[1]
                for row in outputs:
                    results.append(
                        _extract_post_think(self._tokenizer, row[input_len:].tolist()))
        finally:
            self._tokenizer.padding_side = previous_side

        return results

    def generate_with_reasoning(self, prompt: str,
                                max_new_tokens: int = None) -> dict:
        """Generate while PRESERVING Gemma 4's native reasoning trace.

        Gemma 4's thinking uses a *channel*: ``<|channel>thought ... <channel|>``
        before the answer. The default chat template pre-fills an EMPTY thought
        channel (``<|channel>thought\\n<channel|>``) so the model skips reasoning;
        rendering with ``enable_thinking=True`` leaves the channel open, so the
        model produces its reasoning trace and then the answer in ONE pass (no
        extra CoT prompting — this is the model's own single-pass behaviour).

        We split the output on ``<channel|>`` and return both parts.
        Returns ``{"reasoning": str, "answer": str, "raw": str}``.
        """
        self._load()
        import torch

        if max_new_tokens is None:
            max_new_tokens = int(self.model_cfg.get("max_tokens", 2048))

        tok = self._tokenizer
        messages = [{"role": "user", "content": prompt}]
        try:
            formatted = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=True,
            )
        except TypeError:  # older tokenizer without the kwarg
            formatted = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

        max_input = int(self.model_cfg.get("max_input_tokens", 16384))
        inputs = tok(
            formatted, return_tensors="pt", truncation=True,
            max_length=max_input, add_special_tokens=False,
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                repetition_penalty=self._repetition_penalty(),
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        full = tok.decode(outputs[0][input_len:].tolist(), skip_special_tokens=False)

        def _clean(s: str) -> str:
            for st in tok.all_special_tokens:
                s = s.replace(st, "")
            return s.strip()

        if "<channel|>" in full:
            head, _, tail = full.partition("<channel|>")
            reasoning = _clean(head)
            if reasoning.lower().startswith("thought"):
                reasoning = reasoning[len("thought"):].strip()
            answer = _clean(tail)
        else:
            reasoning, answer = "", _clean(full)
        return {"reasoning": reasoning, "answer": answer, "raw": full}

    # generate_batch intentionally removed: padded-batch inference is slower
    # than serial generate() for variable-length legal chunks (padding overhead
    # forces every item in a batch to wait for the longest one), and it duplicated
    # generation settings that are already correct in generate(). The pipeline
    # dispatch in zero_shot.py falls through to the serial path when generate_batch
    # is absent, which uses the right max_tokens, thinking suppression, and EOS.
