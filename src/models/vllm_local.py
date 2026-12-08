"""Offline, in-process vLLM wrapper — the engine gate V15 actually validated.

There are two ways to serve a model with vLLM, and this repository already had the
other one. ``src/models/api_models.py:VLLMModel`` speaks the OpenAI HTTP protocol to a
``vllm serve`` process; it is a v1 leftover, it carries an Alpaca ``\\n###`` stop
sequence and a ``<think>`` regex stripper, and **nothing measured in this campaign ever
went through it**. Every benchmark (#71, #73) and gate V15 itself drove the *offline*
``vllm.LLM`` API in-process. Routing the rerun through the HTTP client would spend the
gate rather than bank it: the numbers that justify the swap would describe a code path
the runs do not take.

So the knobs below are not defaults chosen here. They are transcribed from
``SCRATCH/tmp/vllm_bench4.py``, the script whose output gate V15 scored:

    LLM(model=..., tensor_parallel_size=tp, max_model_len=...,
        gpu_memory_utilization=0.90, dtype="bfloat16",
        enforce_eager=False, trust_remote_code=True)
    SamplingParams(temperature=0.0, max_tokens=..., repetition_penalty=1.1)

Gate V15, 200 paired prompts against the campaign HF path, both bf16, both greedy,
one GPU each: total findings +0.4% (1109 -> 1113), worst judgment-mix delta 0.6pp,
parse rate 200/200 on both sides, 3 empty arrays on both sides. The pre-registered
criterion was items within 2% and mix within 1pp, so this passes -- though 0.6pp uses
most of the mix budget and the pass should be read as real rather than comfortable.

TENSOR PARALLELISM IS PART OF THE PROVENANCE, not a deployment detail. Greedy decoding
does **not** reproduce across TP sizes: TP=1 vs TP=4 on this model agreed byte-for-byte
on only 9.5% of outputs, while aggregates stayed within 0.8pp. That is why V15 paired
against the TP=1 dump specifically -- pairing against TP=4 would have folded the
tensor-parallel change into the engine change and blamed vLLM for both. It is also why
``tensor_parallel_size`` is written into ``run_report.json`` beside ``precision``: two
runs of the same arm at different TP are not bitwise comparable, and a reader has to be
able to see that from the report.
"""

from __future__ import annotations

import logging

from src.models.call_record import make_record, to_jsonable
from src.models.local_models import DEFAULT_REPETITION_PENALTY

logger = logging.getLogger(__name__)

# Transcribed from the benchmarked configuration; see the module docstring. Changing
# any of these invalidates gate V15 for the runs that use them.
DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
DEFAULT_DTYPE = "bfloat16"

# How many leading positions keep their top-k alternatives in a logprobs record. The
# sampled token's own log probability is kept for every position; the alternatives are
# kept only where the model chooses which sentence to quote.
LOGPROB_TOP_POSITIONS = 8


def sampled_logprobs(completion, top_positions: int = LOGPROB_TOP_POSITIONS) -> dict | None:
    """The log probability of each sampled token of one vLLM completion, as plain JSON.

    Added for RQ2 v4 (token-probability confidence). vLLM returns ``completion.logprobs``
    as a sequence with one entry per generated position, each a dict from token id to a
    ``Logprob`` (``logprob``, ``rank``, ``decoded_token``); the sampled token is always in
    that dict. Both the list form and vLLM's ``FlatLogprobs`` support this indexing.
    vLLM's default ``logprobs_mode`` is ``raw_logprobs``, so these are the model's own
    probabilities before the repetition penalty, which is recorded with the run.

    ``top_positions`` keeps the alternatives at that many leading positions; -1 keeps them
    at every position (module C reads the grade token wherever it falls).

    Returns None when the completion carries no logprobs (they were not requested).
    """
    lps = getattr(completion, "logprobs", None)
    if lps is None:
        return None
    token_ids = list(getattr(completion, "token_ids", None) or [])
    out_ids, out_lp, out_rank, out_tok, top = [], [], [], [], []
    for i in range(len(lps)):
        pos = lps[i] or {}
        tid = token_ids[i] if i < len(token_ids) else None
        if tid is None or tid not in pos:
            # Fall back to the rank-1 entry when the id is unknown; flagged by rank.
            best = min(pos.items(), key=lambda kv: (getattr(kv[1], "rank", None) or 10**9),
                       default=(None, None))
            tid, chosen = best
        else:
            chosen = pos[tid]
        out_ids.append(tid)
        out_lp.append(float(getattr(chosen, "logprob", float("nan")))
                      if chosen is not None else None)
        out_rank.append(getattr(chosen, "rank", None) if chosen is not None else None)
        out_tok.append(getattr(chosen, "decoded_token", None) if chosen is not None else None)
        if top_positions < 0 or i < top_positions:
            top.append(sorted(
                ([int(k), float(getattr(v, "logprob", float("nan"))),
                  getattr(v, "decoded_token", None)] for k, v in pos.items()),
                key=lambda t: -t[1]))
    return {
        "token_ids": out_ids,
        "logprobs": out_lp,
        "ranks": out_rank,
        "tokens": out_tok,
        "top": top,
        "cumulative_logprob": getattr(completion, "cumulative_logprob", None),
        "logprobs_mode": "raw_logprobs (vLLM default)",
    }


class LocalVLLMModel:
    """vLLM served in-process, exposing the interface the v2 pipelines already call.

    The pipelines reach a model through exactly two methods -- ``generate`` for Stage B
    (one pack at a time, inherently sequential) and ``generate_batch`` for Stage A
    (``src/pipelines/stage_a.py:291``). Both are implemented here with the same
    signatures ``LocalHFModel`` uses, so no pipeline needs to know which engine it got.

    Config fields
    -------------
    ``model_path``            checkpoint directory (required)
    ``tensor_parallel_size``  GPUs to shard across; default 1. Recorded in provenance.
    ``max_model_len``         engine context window; default from ``max_context_tokens``
    ``max_tokens``            generation ceiling per call
    ``repetition_penalty``    default 1.1, shared with the HF path (#60)
    ``adapter_path``          LoRA adapter; enables the LoRA engine path
    ``gpu_memory_utilization``/``dtype``/``enforce_eager`` override the benchmarked
    values and are recorded, but doing so puts the run outside what V15 measured.
    """

    def __init__(self, model_cfg: dict) -> None:
        self.model_cfg = model_cfg
        self.model_path = model_cfg.get("model_path", "")
        if not self.model_path:
            # `provider: vllm` used to mean the HTTP client, and the v1 configs still in
            # this tree (gemma3_*_vllm.yaml, gemma4_31b_vllm.yaml) carry base_url and no
            # model_path. They land here after the rename, so say which of the two
            # engines they wanted rather than reporting a missing key.
            if model_cfg.get("base_url"):
                raise ValueError(
                    f"provider: vllm now means the in-process engine (the one gate V15 "
                    f"validated), which loads weights from model_path -- but this "
                    f"config has base_url={model_cfg['base_url']!r} and no model_path. "
                    f"Set model_path to run under the gated engine, or set "
                    f"provider: vllm_server to keep talking to a separate vllm serve "
                    f"process (ungated: it applies its own stop sequence and <think> "
                    f"stripper, and no campaign measurement went through it)."
                )
            raise ValueError("LocalVLLMModel requires model_path")

        self.tensor_parallel_size = int(model_cfg.get("tensor_parallel_size", 1))
        self.adapter_path = model_cfg.get("adapter_path") or None

        self._llm = None
        self._tokenizer = None
        self._lora_request = None

    # ---- configuration ---------------------------------------------------------

    def _repetition_penalty(self) -> float:
        """Shared with the HF path so the two engines decode alike. See #60."""
        return float(self.model_cfg.get("repetition_penalty",
                                        DEFAULT_REPETITION_PENALTY))

    def _max_model_len(self) -> int:
        """Engine context window.

        ``max_context_tokens`` is what the rest of the configs call this, so it is read
        first and ``max_model_len`` accepted as an explicit override. There is no code
        default: vLLM allocates its KV cache from this number, so a wrong guess here is
        either an OOM at load or a silently truncated prompt, and both are worse than
        being told the key is missing.
        """
        v = self.model_cfg.get("max_model_len",
                               self.model_cfg.get("max_context_tokens"))
        if not v:
            raise ValueError(
                f"{self.model_path}: neither max_model_len nor max_context_tokens is "
                "set. vLLM sizes its KV cache from this, so it cannot be guessed -- an "
                "over-estimate OOMs at load and an under-estimate truncates prompts."
            )
        return int(v)

    # ---- engine ----------------------------------------------------------------

    def _load(self) -> None:
        """Build the engine. Lazy, so constructing the object costs no GPU."""
        if self._llm is not None:
            return

        from transformers import AutoTokenizer
        from vllm import LLM

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        kwargs = dict(
            model=self.model_path,
            tensor_parallel_size=self.tensor_parallel_size,
            max_model_len=self._max_model_len(),
            gpu_memory_utilization=float(self.model_cfg.get(
                "gpu_memory_utilization", DEFAULT_GPU_MEMORY_UTILIZATION)),
            dtype=str(self.model_cfg.get("dtype", DEFAULT_DTYPE)),
            enforce_eager=bool(self.model_cfg.get("enforce_eager", False)),
            trust_remote_code=True,
        )
        if self.adapter_path:
            # max_lora_rank is the adapter's r, not a budget: the eight v2 adapters are
            # all r=16, and vLLM rejects an adapter whose rank exceeds what the engine
            # was built for rather than adapting at load.
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = int(self.model_cfg.get("lora_rank", 16))

        logger.info("vLLM loading %s (tp=%d, max_model_len=%d%s)",
                    self.model_path, self.tensor_parallel_size,
                    kwargs["max_model_len"],
                    f", lora={self.adapter_path}" if self.adapter_path else "")
        self._llm = LLM(**kwargs)

        if self.adapter_path:
            from vllm.lora.request import LoRARequest
            self._lora_request = LoRARequest("adapter", 1, self.adapter_path)

    def _sampling_params(self, max_new_tokens: int | None, logprobs: int | None = None):
        from vllm import SamplingParams
        kw = {}
        if logprobs is not None:
            # RQ2 v4 (docs/v4/RQ2_V4_DESIGN.md). Only sent when a caller asks, so every
            # existing path builds exactly the SamplingParams it did before.
            kw["logprobs"] = int(logprobs)
        return SamplingParams(
            temperature=0.0,          # greedy, matching the HF path everywhere
            max_tokens=int(max_new_tokens
                           or self.model_cfg.get("max_tokens", 2048)),
            repetition_penalty=self._repetition_penalty(),
            min_tokens=int(self.model_cfg.get("min_new_tokens", 0)),
            **kw,
        )

    # ---- prompt formatting -----------------------------------------------------

    def _format_prompt(self, prompt: str) -> str:
        """Wrap exactly as ``LocalHFModel._format_prompt`` does.

        This is the fidelity contract, not a convenience. Gate V15's vLLM side called
        ``apply_chat_template`` with these arguments and its HF side reached the same
        call through ``LocalHFModel``; the +0.4% / 0.6pp result describes that pairing
        and nothing else. Formatting differently here would leave the gate measuring a
        path no run takes.

        The two special cases are inherited for the same reason. A fine-tuned arm gets
        the bare prompt because that is what ``data_prep.py`` trained on. A tokenizer
        with no chat template raises rather than passing the prompt through unwrapped,
        because instruction-tuned models answer a bare prompt with an immediate stop
        token -- a run that is 100% empty and looks finished (#74).
        """
        if self.adapter_path:
            return prompt

        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )

        raise RuntimeError(
            f"{self.model_path}: tokenizer exposes no chat_template and no "
            "adapter_path is set, so there is no correct way to wrap this prompt. "
            "Serving it bare would yield immediate <eos> and a silent all-empty run."
        )

    # ---- generation ------------------------------------------------------------

    def _run(self, prompts: list[str], max_new_tokens: int | None) -> list[str]:
        return [r["text"] for r in self._run_meta(prompts, max_new_tokens)]

    def _window_or_none(self) -> int | None:
        try:
            return self._max_model_len()
        except ValueError:
            return None

    def _run_meta(self, prompts: list[str], max_new_tokens: int | None,
                  logprobs: int | None = None,
                  logprob_top_positions: int | None = None) -> list[dict]:
        """Generate, returning one call record per prompt (``src/models/call_record``).

        Each record carries vLLM's ``finish_reason`` ("length" means the output cap was
        hit), its ``stop_reason``, and the prompt and output token counts. In v3 only
        ``o.outputs[0].text`` was kept, which is why no truncation could be counted.

        vLLM does not truncate a prompt; it rejects one longer than ``max_model_len``.
        It does, however, silently stop generation when prompt plus output reaches
        ``max_model_len``, with the same "length" reason as the output cap. So a prompt
        whose length plus the cap exceeds the window is flagged
        ``output_cap_clipped_by_window`` in its record, and with
        ``enforce_context_window: true`` (v4) it is not sent at all and comes back as a
        ``context_overflow`` record, which both stages record as a failure.

        ``logprobs=k`` (RQ2 v4 only) asks vLLM for the log probability of every sampled
        token plus the top k alternatives, and adds them to each record under
        ``logprobs`` (see :func:`sampled_logprobs`). Without it nothing changes.
        """
        self._load()
        params = self._sampling_params(max_new_tokens, logprobs=logprobs)
        cap = int(getattr(params, "max_tokens", 0) or 0)
        window = self._window_or_none()
        formatted = [self._format_prompt(p) for p in prompts]
        recs: list[dict | None] = [None] * len(prompts)
        send = list(range(len(prompts)))
        if self.model_cfg.get("enforce_context_window") and window:
            send = []
            for i, f in enumerate(formatted):
                # add_special_tokens=True counts the BOS vLLM may add, so this can only
                # over-count, never under-count.
                n = len(self._tokenizer.encode(f, add_special_tokens=True))
                if n + cap > window:
                    recs[i] = make_record("", None, input_tokens=n, context_overflow=(
                        f"prompt {n} tokens + max_tokens {cap} > max_model_len "
                        f"{window}; not sent"))
                    logger.error("context overflow: prompt %d + max_tokens %d > "
                                 "max_model_len %d; prompt not sent", n, cap, window)
                else:
                    send.append(i)
        if send:
            kwargs = {"lora_request": self._lora_request} if self._lora_request else {}
            outs = self._llm.generate([formatted[i] for i in send], params, **kwargs)
            # vLLM returns completions in submission order, but says so only in prose,
            # and a silent reordering here would mis-attribute every finding to the
            # wrong chunk -- the exact class of defect v2 exists to remove. Sorting on
            # the request id it assigns makes the guarantee structural instead of
            # trusted.
            outs = sorted(outs, key=lambda o: int(o.request_id))
            for i, o in zip(send, outs):
                recs[i] = self._record(o, cap, window)
                if logprobs is not None:
                    recs[i]["logprobs"] = sampled_logprobs(
                        o.outputs[0], LOGPROB_TOP_POSITIONS if logprob_top_positions is None
                        else logprob_top_positions)
        return recs  # type: ignore[return-value]

    def _record(self, o, cap: int, window: int | None) -> dict:
        c = o.outputs[0]
        ptoks = getattr(o, "prompt_token_ids", None)
        otoks = getattr(c, "token_ids", None)
        n_in = len(ptoks) if ptoks is not None else None
        n_out = len(otoks) if otoks is not None else None
        finish = getattr(c, "finish_reason", None)
        raw = {
            "request_id": getattr(o, "request_id", None),
            "finish_reason": finish,
            "stop_reason": to_jsonable(getattr(c, "stop_reason", None)),
            "prompt_tokens": n_in,
            "output_tokens": n_out,
            "max_tokens": cap,
            "max_model_len": window,
            "lora": self.adapter_path,
        }
        rec = make_record(c.text, finish, input_tokens=n_in, output_tokens=n_out,
                          model_reported=str(self.model_cfg.get("name") or self.model_path),
                          raw=raw)
        if window and n_in is not None and n_in + cap > window:
            rec["output_cap_clipped_by_window"] = True
            logger.warning("prompt %d + max_tokens %d > max_model_len %d: vLLM will stop "
                           "this output at the window, not at the cap", n_in, cap, window)
        return rec

    def generate(self, prompt: str, max_new_tokens: int = None, **kwargs) -> str:
        """One prompt. Stage B's path -- packs are sequential by construction."""
        return self._run([prompt], max_new_tokens)[0]

    def generate_with_meta(self, prompt: str, max_new_tokens: int = None,
                           logprobs: int | None = None, **kwargs) -> dict:
        return self._run_meta([prompt], max_new_tokens, logprobs=logprobs)[0]

    def generate_batch_with_meta(self, prompts: list[str], max_new_tokens: int = None,
                                 batch_size: int = None, on_result=None,
                                 logprobs: int | None = None,
                                 logprob_top_positions: int | None = None,
                                 **kwargs) -> list[dict]:
        """``generate_batch`` returning one record per prompt. See ``_run_meta``."""
        recs = self._run_meta(list(prompts), max_new_tokens, logprobs=logprobs,
                              logprob_top_positions=logprob_top_positions)
        if on_result is not None:
            for i, r in enumerate(recs):
                on_result(i, r)
        return recs

    def _format_prompt_thinking(self, prompt: str) -> str:
        """``_format_prompt`` but leaving Gemma 4's thought channel OPEN.

        The default template pre-fills an empty ``<|channel>thought\\n<channel|>`` so
        the model skips reasoning; ``enable_thinking=True`` leaves it open and the model
        emits its reasoning and then its answer in one pass. Only Stage 2's reasoning
        probe uses this -- every prediction arm goes through ``_format_prompt``, so the
        campaign's fidelity contract with gate V15 is untouched.
        """
        if not getattr(self._tokenizer, "chat_template", None):
            raise RuntimeError(
                f"{self.model_path}: tokenizer exposes no chat_template, so the thought "
                "channel cannot be opened. The reasoning probe needs one.")
        try:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
        except TypeError:  # tokenizer predates the kwarg
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)

    @staticmethod
    def _split_reasoning(full: str, special_tokens) -> dict:
        """Split a thinking generation into reasoning and answer.

        Deliberately identical to ``LocalHFModel.generate_with_reasoning``'s splitter,
        including the ``thought`` prefix strip. The two engines must carve the trace the
        same way or a cross-engine comparison measures the splitter.
        """
        def _clean(s: str) -> str:
            for st in special_tokens:
                s = s.replace(st, "")
            return s.strip()

        if "<channel|>" in full:
            head, _, tail = full.partition("<channel|>")
            reasoning = _clean(head)
            if reasoning.lower().startswith("thought"):
                reasoning = reasoning[len("thought"):].strip()
            return {"reasoning": reasoning, "answer": _clean(tail), "raw": full}
        return {"reasoning": "", "answer": _clean(full), "raw": full}

    def generate_with_reasoning(self, prompt: str,
                                max_new_tokens: int = None) -> dict:
        """One prompt, reasoning trace preserved. Mirrors the HF method's contract."""
        return self.generate_with_reasoning_batch([prompt], max_new_tokens)[0]

    def generate_with_reasoning_batch(self, prompts: list[str],
                                      max_new_tokens: int = None) -> list[dict]:
        """Every reasoning prompt in one call.

        The reason this method exists at all: the probe is a few hundred independent
        chunks, which is exactly the shape vLLM exploits. Serially on the HF path the
        same work is 13-16x slower for no methodological gain.
        """
        self._load()
        formatted = [self._format_prompt_thinking(p) for p in prompts]
        kwargs = {"lora_request": self._lora_request} if self._lora_request else {}

        # vLLM defaults to skip_special_tokens=True, which would delete the
        # ``<channel|>`` boundary this method splits on and silently return every trace
        # as reasoning="" -- a probe that looks like it ran and measured nothing. The HF
        # path decodes with skip_special_tokens=False for the same reason and strips the
        # markers afterwards, which is what _split_reasoning does. Built here rather than
        # in _sampling_params so the prediction arms keep the exact params gate V15 measured.
        params = self._sampling_params(max_new_tokens)
        params.skip_special_tokens = False

        outs = self._llm.generate(formatted, params, **kwargs)
        outs = sorted(outs, key=lambda o: int(o.request_id))
        specials = getattr(self._tokenizer, "all_special_tokens", []) or []
        return [self._split_reasoning(o.outputs[0].text, specials) for o in outs]

    def generate_batch(self, prompts: list[str], max_new_tokens: int = None,
                       batch_size: int = None, **kwargs) -> list[str]:
        """Every prompt in one call.

        ``batch_size`` is accepted and ignored, deliberately. It is a required knob for
        the HF path, where it is the difference between fitting in 80 GB and an OOM.
        vLLM does its own continuous batching against ``gpu_memory_utilization``, so
        honouring the caller's number here would cap throughput below what the engine
        can schedule -- and throughput is the entire reason for the swap. Ignoring it
        silently is safe in the one direction that matters: it cannot cause an OOM,
        because the engine's own admission control still applies.
        """
        return self._run(list(prompts), max_new_tokens)
