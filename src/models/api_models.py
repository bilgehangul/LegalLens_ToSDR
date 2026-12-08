"""Real model provider implementations for OpenAI, Anthropic, Gemini, and xAI.

Classes:
    OpenAIModel: Wraps openai.OpenAI / openai.AsyncOpenAI clients.
    AnthropicModel: Wraps anthropic.Anthropic / anthropic.AsyncAnthropic clients.
    GeminiModel: Wraps google-generativeai SDK.
    XAIModel: Wraps xAI (Grok) API via OpenAI-compatible client at api.x.ai.
    APIModelStub: Deprecated stub retained for backwards compatibility.
"""

from __future__ import annotations

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; rely on shell-exported env vars

import asyncio
import logging
import threading

from src.models.call_record import (ResponseBlocked, TokenRateLimiter,  # noqa: F401
                                    error_record, estimate_tokens, make_record,
                                    to_jsonable)

logger = logging.getLogger(__name__)

# Vendors whose newest families bill hidden reasoning tokens as OUTPUT and reject a
# temperature other than the default. Matched against the configured model id.
_REASONING_HINTS = ("o1", "o3", "o4", "gpt-5", "claude-opus-5", "claude-sonnet-5",
                    "gemini-3", "grok-4")


def _resolve_max_tokens(kwargs: dict, model_cfg: dict, default: int = 4096) -> int:
    """Resolve the output-token cap from either spelling of the argument.

    Stage B calls ``model.generate(prompt, max_new_tokens=...)`` (stage_b.py:626)
    because that is the HuggingFace spelling every local provider takes. Every API
    class here read only ``max_tokens``, so the Stage B value was silently dropped
    and the call fell back to the config default -- no error, no warning, just a
    different output cap than the pipeline asked for. Accept both spellings rather
    than changing the call site, because the call site is shared with the local
    providers whose 25 delivered arms must not change behaviour.
    """
    for key in ("max_tokens", "max_new_tokens"):
        val = kwargs.get(key)
        if val:
            return int(val)
    return int(model_cfg.get("max_tokens", default))


def _record_api_usage(stats: dict, model, resumed: bool = False) -> None:
    """Fold a provider's token counters into a stage's stats dict, if it has any.

    A no-op for every local provider, so both stages can call it unconditionally.

    Two things this exists to prevent. First, the campaign's $97.99 budget was built by
    counting tokens in PARSED FINDINGS, which cannot see reasoning tokens -- they are
    billed as output and never reach a finding. That makes the estimate a floor, and
    these counters are what turn it into a measurement. Second, ``transport_errors``:
    a call that fails after the SDK's own retries returns "" and looks downstream exactly
    like the model declining to emit a finding. One is a broken arm, the other is a
    result, and without this number in the report nothing distinguishes them.

    ``usage_resumed`` is a truthfulness marker, not a knob. The counters live on the
    provider instance, so a resumed run reports only the tokens THIS process spent while
    the finding counts beside them describe the whole run. Reading the pair as one bill
    would understate it, so the flag says which of the two is partial.
    """
    snap = getattr(model, "usage_snapshot", None)
    if not callable(snap):
        return
    usage = snap()
    if not usage.get("n_calls"):
        return
    stats["api_usage"] = usage
    if resumed:
        stats["api_usage"]["usage_resumed"] = True


class _APIModelBase:
    """Shared accounting and concurrency for the four frontier providers.

    Two things every provider needs and none of them had:

    *Usage.* The vendor response object carries the authoritative prompt/completion
    token counts, and every class discarded it. Without them there is no cost table,
    and -- more importantly -- no way to measure REASONING tokens, which are billed
    as output but never appear in a parsed finding. The campaign's cost estimate was
    built by counting parsed output, so it is a FLOOR on any reasoning model. These
    counters are what turn that floor into a measurement.

    *Concurrency.* ``stage_a.py:356`` dispatches to ``generate_batch`` when the model
    has it and falls back to one serial call per chunk when it does not. No API class
    had it, so a 386-chunk arm meant 386 sequential round trips. Each class already
    had a working ``generate_async``, so the batch path here is just those coroutines
    run under a semaphore -- no new transport code, no vendor batch-queue integration.
    """

    _DEFAULT_CONCURRENCY = 8

    def _init_accounting(self, model_cfg: dict) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.n_calls = 0
        self.transport_errors = 0
        self._usage_lock = threading.Lock()
        self._max_concurrent = int(model_cfg.get("max_concurrent",
                                                 self._DEFAULT_CONCURRENCY))
        name = str(model_cfg.get("name", "")).lower()
        # An explicit config key always wins; the substring match is only a default,
        # because a wrong guess here is a 400 on every call rather than a silent skew.
        self.is_reasoning: bool = bool(model_cfg.get(
            "reasoning", any(h in name for h in _REASONING_HINTS)))
        self.reasoning_effort: str | None = model_cfg.get("reasoning_effort")
        # v4. A client-side tokens-per-minute ceiling, counting input plus output. Off
        # unless configured (or unless the class sets a default), so v3 configs send
        # exactly as before; only the timing of calls changes when it is on.
        tpm = model_cfg.get("tokens_per_minute", self._DEFAULT_TPM)
        self._limiter: TokenRateLimiter | None = (
            TokenRateLimiter(int(tpm)) if tpm else None)
        # v4. Refuse to send a prompt whose estimate plus the output cap exceeds the
        # model's context window, instead of letting the vendor cut the answer short.
        self._enforce_context = bool(model_cfg.get("enforce_context_window", False))

    _DEFAULT_TPM: int | None = None

    @staticmethod
    def _usage_numbers(usage) -> tuple[int | None, int | None, int | None]:
        """``(input, output, reasoning)`` tokens from any vendor's usage object.

        None where the vendor did not report the field, so a per-call record can tell
        "zero" from "not reported".
        """
        if usage is None:
            return None, None, None
        def pick(obj, *names):
            for n in names:
                v = (obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None))
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
            return None
        # OpenAI/xAI: prompt_tokens/completion_tokens. Anthropic: input_tokens/
        # output_tokens. Gemini: prompt_token_count/candidates_token_count.
        p = pick(usage, "prompt_tokens", "input_tokens", "prompt_token_count")
        c = pick(usage, "completion_tokens", "output_tokens", "candidates_token_count")
        r = pick(usage, "reasoning_tokens", "thoughts_token_count")
        if not r:
            details = (usage.get("completion_tokens_details") if isinstance(usage, dict)
                       else getattr(usage, "completion_tokens_details", None))
            if details is not None:
                d = pick(details, "reasoning_tokens")
                r = d if d is not None else r
        if not r:
            # Anthropic: usage.output_tokens_details.thinking_tokens, a SUBSET of
            # output_tokens. Unread until 2026-09-15, so Claude 5's default thinking
            # billed as output while the snapshot said reasoning_tokens=0.
            details = (usage.get("output_tokens_details") if isinstance(usage, dict)
                       else getattr(usage, "output_tokens_details", None))
            if details is not None:
                d = pick(details, "thinking_tokens")
                r = d if (d is not None and (r is None or d)) else r
        return p, c, r

    def _record_usage(self, usage) -> None:
        """Accumulate one response's usage. Tolerant of every vendor's field names."""
        if usage is None:
            return
        p, c, r = self._usage_numbers(usage)
        p, c, r = p or 0, c or 0, r or 0
        with self._usage_lock:
            self.prompt_tokens += p
            self.completion_tokens += c
            self.reasoning_tokens += r
            self.n_calls += 1

    def usage_snapshot(self) -> dict:
        """Token totals for this provider instance, for the run report."""
        with self._usage_lock:
            return {
                "model": getattr(self, "name", "?"),
                "n_calls": self.n_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "transport_errors": self.transport_errors,
                # Reasoning tokens are a SUBSET of completion tokens for OpenAI-shaped
                # responses and a sibling field for others; never add them to the
                # billed total here. The cost script decides, with the vendor's rule.
                "is_reasoning": self.is_reasoning,
            }

    def generate_batch(self, prompts: list[str], batch_size: int | None = None,
                       **kwargs) -> list[str]:
        """Run *prompts* concurrently, returning one string per prompt, in order.

        Always returns ``len(prompts)`` entries: a call that fails after the SDK's
        own retries yields ``""`` and bumps ``transport_errors``. Stage A raises if
        the lengths disagree (stage_a.py:305), so padding the failures keeps the
        chunk-to-response alignment that its outcome records depend on. The error
        counter is what stops a transport failure from being read later as the model
        declining to emit a finding -- both look like an empty response downstream.
        """
        if not prompts:
            return []
        limit = min(int(batch_size or self._max_concurrent), self._max_concurrent)

        async def _run() -> list[str]:
            sem = asyncio.Semaphore(max(1, limit))
            async def one(p: str) -> str:
                async with sem:
                    try:
                        return await self.generate_async(p, **kwargs)
                    except Exception as exc:                       # noqa: BLE001
                        with self._usage_lock:
                            self.transport_errors += 1
                        logger.warning("%s: call failed after SDK retries (%s: %s); "
                                       "returning empty for this prompt",
                                       getattr(self, "name", "?"),
                                       type(exc).__name__, exc)
                        return ""
            return await asyncio.gather(*(one(p) for p in prompts))

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_run())
        # Already inside a loop (notebook, async caller): run in a private one so we
        # never call asyncio.run() on a live loop.
        out: list[list[str]] = []
        t = threading.Thread(target=lambda: out.append(asyncio.run(_run())))
        t.start()
        t.join()
        return out[0]

    # -- v4: one record per call -------------------------------------------------

    async def _guarded_call(self, prompt: str, **kwargs) -> dict:
        """One call as a record, behind the context check and the TPM throttle.

        Never raises: a call that fails after retries becomes an error record and
        bumps ``transport_errors``, exactly as ``generate_batch`` pads it with "".
        """
        max_out = _resolve_max_tokens(kwargs, self.model_cfg)
        est_in = estimate_tokens(prompt)
        window = self.model_cfg.get("max_context_tokens")
        if self._enforce_context and window and est_in + max_out > int(window):
            return make_record("", None, context_overflow=(
                f"prompt ~{est_in} tokens (cl100k x 1.15) + max_tokens {max_out} > "
                f"max_context_tokens {window}; not sent"))
        entry = (await self._limiter.acquire_async(est_in + max_out)
                 if self._limiter else None)
        try:
            rec = await self.generate_async_meta(prompt, **kwargs)
        except Exception as exc:                                   # noqa: BLE001
            with self._usage_lock:
                self.transport_errors += 1
            logger.warning("%s: call failed after retries (%s: %s); recorded as an "
                           "error", getattr(self, "name", "?"), type(exc).__name__, exc)
            if entry is not None:
                self._limiter.settle(entry, est_in)
            return error_record(exc)
        if entry is not None:
            used = (rec.get("input_tokens") or 0) + (rec.get("output_tokens") or 0)
            self._limiter.settle(entry, used or None)
        return rec

    def generate_batch_with_meta(self, prompts: list[str],
                                 batch_size: int | None = None,
                                 on_result=None, **kwargs) -> list[dict]:
        """``generate_batch`` returning one record per prompt, in order.

        ``on_result(i, record)`` fires as each call completes, so the caller can write
        a paid-for response to disk before the rest of the batch returns.
        """
        if not prompts:
            return []
        limit = min(int(batch_size or self._max_concurrent), self._max_concurrent)

        async def _run() -> list[dict]:
            sem = asyncio.Semaphore(max(1, limit))
            async def one(i: int, p: str) -> dict:
                async with sem:
                    rec = await self._guarded_call(p, **kwargs)
                if on_result is not None:
                    on_result(i, rec)
                return rec
            return await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_run())
        out: list[list[dict]] = []
        t = threading.Thread(target=lambda: out.append(asyncio.run(_run())))
        t.start()
        t.join()
        return out[0]

    def generate_with_meta(self, prompt: str, **kwargs) -> dict:
        """One prompt as a record. Same guards as the batch path."""
        return self.generate_batch_with_meta([prompt], **kwargs)[0]

    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Text only, for the v3 call sites. The record path is ``generate_async_meta``."""
        return (await self.generate_async_meta(prompt, **kwargs))["text"]


def _openai_record(model: _APIModelBase, response) -> dict:
    """A call record from an OpenAI-shaped chat completion (OpenAI, xAI)."""
    choice = response.choices[0]
    p, c, r = model._usage_numbers(getattr(response, "usage", None))
    model_reported = getattr(response, "model", None)
    return make_record(
        choice.message.content or "", getattr(choice, "finish_reason", None),
        input_tokens=p, output_tokens=c, reasoning_tokens=r,
        model_reported=model_reported if isinstance(model_reported, str) else None,
        raw=to_jsonable(response))


class OpenAIModel(_APIModelBase):
    """Model provider that calls the OpenAI Chat Completions API.

    Reads ``OPENAI_API_KEY`` from the environment at construction time and
    raises :class:`EnvironmentError` immediately if the variable is absent,
    so failures surface at model-init time rather than at the first
    ``generate()`` call.
    """

    def __init__(self, model_cfg: dict) -> None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it or add it to your .env file before using OpenAI models."
            )
        import openai  # noqa: PLC0415
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "gpt-4o")
        # max_retries handles rate-limit (429) and transient (5xx) errors automatically
        self.client = openai.OpenAI(api_key=key, max_retries=6)
        self._async_client: "openai.AsyncOpenAI | None" = None
        self._init_accounting(model_cfg)

    def _call_params(self, kwargs: dict) -> dict:
        """Return the right token-limit param for this model.

        GPT-5 and o-series models only accept max_completion_tokens;
        GPT-4 and earlier accept both but prefer max_completion_tokens.

        Reasoning models reject any temperature other than the default, so the key is
        omitted rather than set -- sending ``temperature=0.0`` to one is a 400 on every
        call. ``reasoning_effort`` is passed only when the config asks for it; the
        campaign sets it to "minimal" so the frontier arms are compared against local
        arms that also ran without extended thinking.
        """
        params = {
            "model": self.name,
            "messages": [{"role": "user", "content": kwargs.get("prompt", "")}],
            "max_completion_tokens": _resolve_max_tokens(kwargs, self.model_cfg),
        }
        if not self.is_reasoning:
            params["temperature"] = kwargs.get("temperature", 0.0)
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    def generate(self, prompt: str, **kwargs) -> str:
        """Call OpenAI Chat Completions and return the response text."""
        kwargs["prompt"] = prompt
        response = self.client.chat.completions.create(**self._call_params(kwargs))
        self._record_usage(getattr(response, "usage", None))
        return response.choices[0].message.content or ""

    async def generate_async_meta(self, prompt: str, **kwargs) -> dict:
        """Async call using openai.AsyncOpenAI (client created lazily), as a record."""
        if self._async_client is None:
            import openai  # noqa: PLC0415
            key = os.environ.get("OPENAI_API_KEY", "")
            self._async_client = openai.AsyncOpenAI(api_key=key, max_retries=6)
        kwargs["prompt"] = prompt
        params = self._call_params(kwargs)
        params["messages"] = [{"role": "user", "content": prompt}]
        response = await self._async_client.chat.completions.create(**params)
        self._record_usage(getattr(response, "usage", None))
        return _openai_record(self, response)


class AnthropicModel(_APIModelBase):
    """Model provider that calls the Anthropic Messages API.

    Reads ``ANTHROPIC_API_KEY`` from the environment at construction time and
    raises :class:`EnvironmentError` immediately if the variable is absent.
    """

    def __init__(self, model_cfg: dict) -> None:
        # v4 runs on a different key (ANTHROPIC_V4_API_KEY) from v3. The variable's
        # NAME is a config value so both can live in one .env; v3 configs omit the key
        # and keep reading ANTHROPIC_API_KEY.
        self._key_env: str = str(model_cfg.get("api_key_env") or "ANTHROPIC_API_KEY")
        key = os.environ.get(self._key_env)
        if not key:
            raise EnvironmentError(
                f"{self._key_env} environment variable is not set. "
                "Export it or add it to your .env file before using Anthropic models."
            )
        import anthropic  # noqa: PLC0415
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "claude-sonnet-4-6")
        # Explicit max_retries: the SDK default is 2, which is lower than the 6 used
        # on the OpenAI path and was never a deliberate choice here. The SDK retries
        # 429 and 5xx with exponential backoff and honours retry-after; the count is a
        # config value so v4 can bound it explicitly.
        self._max_retries = int(model_cfg.get("max_retries", 6))
        # The SDK refuses a non-streaming call whose max_tokens implies more than 10
        # minutes (about 21,333 tokens) unless the client has an explicit timeout. v4's
        # single output cap can exceed that, so v4 configs set timeout_s; v3 configs do
        # not, and keep the SDK default.
        self._client_kwargs: dict = {"max_retries": self._max_retries}
        if model_cfg.get("timeout_s"):
            self._client_kwargs["timeout"] = float(model_cfg["timeout_s"])
        self.client = anthropic.Anthropic(api_key=key, **self._client_kwargs)
        self._async_client: "anthropic.AsyncAnthropic | None" = None
        # Claude 5 rejects the temperature parameter outright ("deprecated for this
        # model", 400). Whether a model accepts it is a CONFIG fact set from a live vendor
        # error by verify_api_models.py, never inferred from the name. When False the key
        # is omitted and the arm is not greedy -- the resolved config records that.
        self.accepts_temperature: bool = bool(model_cfg.get("accepts_temperature", True))
        # Claude 5 thinks BY DEFAULT and bills it as output_tokens; with the campaign's
        # 8,192 cap the whole budget can go to thinking and the text comes back empty
        # (Sonnet 5 pilot: 313 candidates -> 1 finding, 33k output tokens billed). The
        # config says whether to send thinking={"type": "disabled"}; this mirrors
        # Gemini's thinking_budget=0 and keeps the arm comparable to the local ones.
        self.thinking: str | None = model_cfg.get("thinking")
        self._init_accounting(model_cfg)

    def _call_params(self, prompt: str, kwargs: dict) -> dict:
        """Build the Messages payload.

        ``max_tokens`` previously came only from call kwargs, so a model config's
        ``max_tokens:`` never reached the API -- the 4096 literal won every time.
        _resolve_max_tokens consults kwargs (either spelling) then the config.

        temperature is sent unless the config says ``accepts_temperature: false`` (Claude 5
        rejects it: "deprecated for this model"). ``is_reasoning`` means two different
        things across vendors and only one of them is "rejects temperature":

          OpenAI gpt-5.x  -- reasoning is intrinsic; temperature is rejected outright.
          Gemini 3.x      -- thinks by default; temperature is accepted.
          Anthropic       -- extended thinking is OPT-IN and this class never opts in,
                             so temperature is accepted and omitting it would fall back
                             to the vendor default of 1.0.

        That last case is the trap: every one of the 25 local arms decoded greedily, so
        a Claude arm silently running at temperature 1.0 would not be a comparison, and
        nothing in the output would say so. If a ``thinking`` parameter is ever added
        here, temperature must be dropped IN THE SAME EDIT -- the API rejects the pair.
        """
        params = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": _resolve_max_tokens(kwargs, self.model_cfg),
        }
        if self.accepts_temperature:
            params["temperature"] = kwargs.get("temperature", 0.0)
        if self.thinking == "disabled":
            params["thinking"] = {"type": "disabled"}
        return params

    @staticmethod
    def _text(response) -> str:
        """Join the text blocks, skipping thinking blocks.

        A reasoning response puts a thinking block at content[0], so the old
        ``response.content[0].text`` would raise AttributeError or return the
        reasoning trace as if it were the answer.
        """
        parts = [b.text for b in getattr(response, "content", [])
                 if getattr(b, "type", None) == "text" and hasattr(b, "text")]
        return "".join(parts)

    def generate(self, prompt: str, **kwargs) -> str:
        """Call Anthropic Messages API and return the response text."""
        response = self.client.messages.create(**self._call_params(prompt, kwargs))
        self._record_usage(getattr(response, "usage", None))
        return self._text(response)

    async def generate_async_meta(self, prompt: str, **kwargs) -> dict:
        """Async call using anthropic.AsyncAnthropic (client created lazily), as a record.

        ``stop_reason`` is Anthropic's finish field: ``max_tokens`` marks a truncated
        answer and ``refusal`` a blocked one.
        """
        if self._async_client is None:
            import anthropic  # noqa: PLC0415
            key = os.environ.get(self._key_env, "")
            self._async_client = anthropic.AsyncAnthropic(
                api_key=key, **self._client_kwargs)
        response = await self._async_client.messages.create(
            **self._call_params(prompt, kwargs))
        self._record_usage(getattr(response, "usage", None))
        p, c, r = self._usage_numbers(getattr(response, "usage", None))
        model_reported = getattr(response, "model", None)
        return make_record(
            self._text(response), getattr(response, "stop_reason", None),
            input_tokens=p, output_tokens=c, reasoning_tokens=r,
            model_reported=model_reported if isinstance(model_reported, str) else None,
            raw=to_jsonable(response))


# ---------------------------------------------------------------------------
# Backwards-compat stub (deprecated)
# ---------------------------------------------------------------------------


class GeminiModel(_APIModelBase):
    """Model provider that calls the Google Gemini API.

    Reads ``GEMINI_API_KEY`` from the environment at construction time and
    raises :class:`EnvironmentError` immediately if the variable is absent.
    """

    def __init__(self, model_cfg: dict) -> None:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise EnvironmentError(
                "Neither GEMINI_API_KEY nor GOOGLE_API_KEY is set. "
                "Add it to your .env file before using Gemini models."
            )
        from google import genai  # noqa: PLC0415 — new google-genai SDK
        self._client = genai.Client(api_key=key)
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "gemini-3.5-flash")
        self._max_tokens: int = model_cfg.get("max_tokens", 16384)
        self._init_accounting(model_cfg)

    def _config(self, kwargs: dict):
        from google.genai import types  # noqa: PLC0415
        cfg: dict = {
            "temperature": kwargs.get("temperature", 0.0),
            "max_output_tokens": _resolve_max_tokens(kwargs, self.model_cfg,
                                                     self._max_tokens),
        }
        # Gemini 3.x thinks by default and bills those tokens as output. The campaign
        # pins the budget to 0 so the arm matches the local models, which ran without
        # extended thinking. Only sent when the config asks, because the parameter is
        # rejected outright by non-thinking model ids.
        # An explicit thinking_budget in the config wins: gemini-3.1-pro cannot run at 0
        # ("only works in thinking mode") and 128 is the smallest budget that returns
        # text. Such an arm reasons, like grok, and the paper says so.
        tb = self.model_cfg.get("thinking_budget") if hasattr(self, "model_cfg") else None
        if tb is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(tb))
        elif self.reasoning_effort in ("minimal", "none", "0"):
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**cfg)

    def _retry_status(self, e) -> bool:
        """True if this ClientError is worth retrying rather than raising.

        429 was previously re-raised: only ServerError had a backoff, so the single
        most likely failure on a 386-chunk run -- being rate limited -- was the one
        error with no handling at all.
        """
        return getattr(e, "status_code", None) == 429

    def generate(self, prompt: str, **kwargs) -> str:
        import time
        from google.genai.errors import ClientError, ServerError
        for attempt in range(5):
            try:
                response = self._client.models.generate_content(
                    model=self.name, contents=prompt, config=self._config(kwargs),
                )
                self._record_usage(getattr(response, "usage_metadata", None))
                return response.text or ""
            except ClientError as e:
                if self._retry_status(e) and attempt < 4:
                    time.sleep(2 ** attempt * 5)
                    continue
                if getattr(e, "status_code", None) == 400:
                    self.transport_errors += 1
                    return ""  # bad chunk — skip, don't crash the run
                raise
            except ServerError:
                if attempt < 4:
                    time.sleep(2 ** attempt * 5)
                else:
                    self.transport_errors += 1
                    return ""
        self.transport_errors += 1
        return ""

    def _gemini_record(self, response) -> dict:
        """A call record from a generate_content response.

        The finish reason is per candidate (``MAX_TOKENS`` marks truncation; ``SAFETY``,
        ``RECITATION``, ``PROHIBITED_CONTENT`` and the like mark a block), and a blocked
        prompt has no candidate at all, only ``prompt_feedback.block_reason``. Both
        were invisible in v3, which is why two empty gemini responses could not be
        explained (AUDIT Part 2, S9).
        """
        cands = getattr(response, "candidates", None) or []
        finish = getattr(cands[0], "finish_reason", None) if cands else None
        feedback = getattr(response, "prompt_feedback", None)
        prompt_block = getattr(feedback, "block_reason", None) if feedback else None
        p, c, r = self._usage_numbers(getattr(response, "usage_metadata", None))
        try:
            text = response.text or ""
        except Exception:                                          # noqa: BLE001
            text = ""
        model_reported = getattr(response, "model_version", None)
        block_reason = None
        if prompt_block:
            block_reason = f"prompt blocked: {getattr(prompt_block, 'name', prompt_block)}"
        return make_record(
            text, finish, blocked=bool(prompt_block), block_reason=block_reason,
            input_tokens=p, output_tokens=c, reasoning_tokens=r,
            model_reported=model_reported if isinstance(model_reported, str) else None,
            raw=to_jsonable(response))

    async def generate_async_meta(self, prompt: str, **kwargs) -> dict:
        from google.genai.errors import ClientError, ServerError
        for attempt in range(5):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self.name, contents=prompt, config=self._config(kwargs),
                )
                self._record_usage(getattr(response, "usage_metadata", None))
                return self._gemini_record(response)
            except ClientError as e:
                if self._retry_status(e) and attempt < 4:
                    await asyncio.sleep(2 ** attempt * 5)
                    continue
                if getattr(e, "status_code", None) == 400:
                    self.transport_errors += 1
                    return error_record(e)  # bad chunk — skip
                raise
            except ServerError as e:
                if attempt < 4:
                    await asyncio.sleep(2 ** attempt * 5)
                else:
                    self.transport_errors += 1
                    return error_record(e)  # skip chunk after retries, don't crash the run
        self.transport_errors += 1
        return error_record("gave up after 5 attempts")


class XAIModel(_APIModelBase):
    """Model provider that calls the xAI (Grok) API.

    xAI's API is OpenAI-compatible, so this uses the openai SDK pointed at
    https://api.x.ai/v1.  Reads ``XAI_API_KEY`` from the environment.
    """

    _BASE_URL = "https://api.x.ai/v1"

    def __init__(self, model_cfg: dict) -> None:
        key = os.environ.get("XAI_API_KEY")
        if not key:
            raise EnvironmentError(
                "XAI_API_KEY environment variable is not set. "
                "Export it or add it to your .env file before using xAI models."
            )
        import openai  # noqa: PLC0415
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "grok-3")
        # max_retries was absent here while the sibling OpenAI client set it to 6;
        # the SDK default of 2 was inherited by accident, not chosen.
        self.client = openai.OpenAI(api_key=key, base_url=self._BASE_URL,
                                    max_retries=6)
        self._async_client: "openai.AsyncOpenAI | None" = None
        self._init_accounting(model_cfg)

    def _call_params(self, prompt: str, kwargs: dict) -> dict:
        params = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            # Was kwargs-only, so a config's max_tokens never reached the API.
            "max_tokens": _resolve_max_tokens(kwargs, self.model_cfg),
        }
        if not self.is_reasoning:
            params["temperature"] = kwargs.get("temperature", 0.0)
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        return params

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            **self._call_params(prompt, kwargs))
        self._record_usage(getattr(response, "usage", None))
        return response.choices[0].message.content or ""

    async def generate_async_meta(self, prompt: str, **kwargs) -> dict:
        if self._async_client is None:
            import openai  # noqa: PLC0415
            key = os.environ.get("XAI_API_KEY", "")
            self._async_client = openai.AsyncOpenAI(api_key=key,
                                                    base_url=self._BASE_URL,
                                                    max_retries=6)
        response = await self._async_client.chat.completions.create(
            **self._call_params(prompt, kwargs))
        self._record_usage(getattr(response, "usage", None))
        return _openai_record(self, response)


class GatewayOpenAIModel(_APIModelBase):
    """GPT 5.4 behind the Gateway AI gateway (Azure API Management, OpenAI-compatible).

    ``POST {GATEWAY_BASE_URL}/openai/v1/chat/completions`` with the key in an
    ``api-key`` header. Spoken with httpx directly rather than the openai SDK because
    the SDK always sends ``Authorization: Bearer <key>`` and the gateway authenticates
    on ``api-key``; httpx is already installed as the openai SDK's transport.

    Checked by the orchestrator on 2026-11-12 (AUDIT, "Hosted model access for v4"):
    body model ``gpt-5.4`` answers as snapshot ``gpt-5.4-2026-03-05``, and the gateway
    accepts ``temperature: 0`` and ``reasoning_effort: "none"``. So temperature is SENT
    here (unless ``accepts_temperature: false``), unlike ``OpenAIModel``, which omits it
    for every reasoning model.

    Azure applies a content filter to every call. A filtered answer comes back either
    as HTTP 400 with ``error.code == "content_filter"`` (prompt filtered) or as a 200
    whose choice has ``finish_reason: "content_filter"`` or a ``content_filter_results``
    category marked ``filtered: true``. All of these become a record with
    ``blocked: True`` and the filter's reason, and the text-only paths raise
    ``ResponseBlocked``; a filtered call is never returned as an empty result.

    Retries: 429, 5xx and connection errors are retried with exponential backoff
    (``backoff_base_s * 2**attempt``, capped at ``backoff_max_s``, or the server's
    ``retry-after`` when it sends one), at most ``max_retries`` times. Throttling:
    a client-side tokens-per-minute ceiling, 45,000 by default (``tokens_per_minute``).

    Config keys: ``name`` (body model), ``base_url_env`` (default GATEWAY_BASE_URL),
    ``api_key_env`` (default GATEWAY_API_KEY), ``api_path``, ``token_param`` (default
    ``max_completion_tokens``), ``max_retries``, ``backoff_base_s``, ``backoff_max_s``,
    ``timeout_s``, ``tokens_per_minute``, ``reasoning_effort``, ``accepts_temperature``.
    """

    _DEFAULT_TPM = 45_000
    _RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, model_cfg: dict, transport=None) -> None:
        key_env = str(model_cfg.get("api_key_env") or "GATEWAY_API_KEY")
        url_env = str(model_cfg.get("base_url_env") or "GATEWAY_BASE_URL")
        key, base = os.environ.get(key_env), os.environ.get(url_env)
        if not key or not base:
            missing = [n for n, v in ((key_env, key), (url_env, base)) if not v]
            raise EnvironmentError(
                f"{' and '.join(missing)} not set. Add them to your .env file before "
                f"using the Gateway gateway.")
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "gpt-5.4")
        self._key = key
        self.url = (base.rstrip("/")
                    + str(model_cfg.get("api_path", "/openai/v1/chat/completions")))
        self._transport = transport            # tests inject httpx.MockTransport
        self._max_retries = int(model_cfg.get("max_retries", 6))
        self._backoff_base = float(model_cfg.get("backoff_base_s", 2.0))
        self._backoff_max = float(model_cfg.get("backoff_max_s", 60.0))
        self._timeout = float(model_cfg.get("timeout_s", 600.0))
        self._token_param = str(model_cfg.get("token_param", "max_completion_tokens"))
        self.accepts_temperature = bool(model_cfg.get("accepts_temperature", True))
        self._sleep = None                     # tests replace with a no-op
        self._init_accounting(model_cfg)

    # -- request -----------------------------------------------------------

    def _headers(self) -> dict:
        return {"api-key": self._key, "Content-Type": "application/json"}

    def _body(self, prompt: str, kwargs: dict) -> dict:
        body = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            self._token_param: _resolve_max_tokens(kwargs, self.model_cfg),
        }
        if self.accepts_temperature:
            body["temperature"] = kwargs.get("temperature", 0.0)
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def _delay(self, attempt: int, response=None) -> float:
        if response is not None:
            ms = response.headers.get("retry-after-ms")
            s = response.headers.get("retry-after")
            try:
                if ms:
                    return min(self._backoff_max, float(ms) / 1000.0)
                if s:
                    return min(self._backoff_max, float(s))
            except ValueError:
                pass
        return min(self._backoff_max, self._backoff_base * (2 ** attempt))

    # -- response ----------------------------------------------------------

    @staticmethod
    def _filtered(results) -> list[str]:
        """Names of the content-filter categories marked filtered, with severity."""
        hits: list[str] = []
        if isinstance(results, list):                 # prompt_filter_results
            for r in results:
                hits += GatewayOpenAIModel._filtered(
                    (r or {}).get("content_filter_results"))
            return hits
        if not isinstance(results, dict):
            return hits
        for cat, v in results.items():
            if isinstance(v, dict) and v.get("filtered"):
                sev = v.get("severity")
                hits.append(f"{cat}" + (f" ({sev})" if sev else ""))
        return hits

    def _record_from(self, status: int, body: dict) -> dict:
        """Turn one HTTP answer (2xx, or a 400 content-filter refusal) into a record."""
        raw = {"http_status": status, "body": body}
        if status >= 400:
            err = (body or {}).get("error") or {}
            inner = err.get("innererror") or {}
            hits = self._filtered(inner.get("content_filter_result")
                                  or inner.get("content_filter_results"))
            reason = (f"{err.get('code')}: " + (", ".join(hits) if hits else
                                               str(err.get("message", ""))[:300]))
            return make_record("", None, blocked=True, block_reason=reason, raw=raw)

        usage = body.get("usage") or {}
        p, c, r = self._usage_numbers(usage)
        if p or c:
            self._record_usage(usage)
        choices = body.get("choices") or []
        prompt_hits = self._filtered(body.get("prompt_filter_results"))
        if not choices:
            return make_record(
                "", None, blocked=bool(prompt_hits),
                block_reason=("prompt filtered: " + ", ".join(prompt_hits)
                              if prompt_hits else None),
                error=None if prompt_hits else "response carried no choices",
                input_tokens=p, output_tokens=c, reasoning_tokens=r,
                model_reported=body.get("model"), raw=raw)
        ch = choices[0]
        finish = ch.get("finish_reason")
        hits = self._filtered(ch.get("content_filter_results"))
        blocked = bool(hits or prompt_hits) or finish == "content_filter"
        reason = None
        if blocked:
            parts = []
            if finish == "content_filter":
                parts.append("finish_reason content_filter")
            if hits:
                parts.append("completion filtered: " + ", ".join(hits))
            if prompt_hits:
                parts.append("prompt filtered: " + ", ".join(prompt_hits))
            reason = "; ".join(parts)
        return make_record(
            ((ch.get("message") or {}).get("content")) or "", finish,
            blocked=blocked, block_reason=reason,
            input_tokens=p, output_tokens=c, reasoning_tokens=r,
            model_reported=body.get("model"), raw=raw)

    @staticmethod
    def _is_content_filter_400(resp) -> bool:
        if resp.status_code != 400:
            return False
        try:
            err = (resp.json() or {}).get("error") or {}
        except ValueError:
            return False
        inner = err.get("innererror") or {}
        return (err.get("code") == "content_filter"
                or inner.get("code") == "ResponsibleAIPolicyViolation")

    # -- transport ---------------------------------------------------------

    async def generate_async_meta(self, prompt: str, **kwargs) -> dict:
        import httpx  # noqa: PLC0415
        body = self._body(prompt, kwargs)
        sleep = self._sleep or asyncio.sleep
        last: str = ""
        async with httpx.AsyncClient(transport=self._transport,
                                     timeout=self._timeout) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = await client.post(self.url, headers=self._headers(),
                                             json=body)
                except (httpx.TransportError,) as exc:
                    last = f"{type(exc).__name__}: {exc}"
                    if attempt < self._max_retries:
                        await sleep(self._delay(attempt))
                        continue
                    raise
                if resp.status_code < 400 or self._is_content_filter_400(resp):
                    return self._record_from(resp.status_code, resp.json())
                last = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code in self._RETRY_STATUS and attempt < self._max_retries:
                    logger.info("%s: HTTP %d, retry %d/%d", self.name, resp.status_code,
                                attempt + 1, self._max_retries)
                    await sleep(self._delay(attempt, resp))
                    continue
                break
        raise RuntimeError(f"Gateway gateway call failed: {last}")

    def generate(self, prompt: str, **kwargs) -> str:
        """Text only. Raises ``ResponseBlocked`` rather than returning "" on a filter."""
        rec = self.generate_with_meta(prompt, **kwargs)
        if rec["blocked"]:
            raise ResponseBlocked(rec["block_reason"])
        if rec["error"] or rec["context_overflow"]:
            raise RuntimeError(rec["error"] or rec["context_overflow"])
        return rec["text"]

    async def generate_async(self, prompt: str, **kwargs) -> str:
        rec = await self.generate_async_meta(prompt, **kwargs)
        if rec["blocked"]:
            raise ResponseBlocked(rec["block_reason"])
        return rec["text"]


# ---------------------------------------------------------------------------
# vLLM provider (OpenAI-compatible local server)
# ---------------------------------------------------------------------------


class VLLMModel:
    """Model provider that calls a vLLM server via its OpenAI-compatible API.

    Used when Gemma4 31B or other large models are served via vLLM on a GPU
    node.  No API key is required — vLLM accepts ``EMPTY`` as the key.

    Config fields:
    - ``base_url``: e.g. ``http://localhost:8000/v1``
    - ``name``: model name registered in vLLM via ``--served-model-name``
    - ``max_tokens``: default 1024
    - ``completions_mode``: if True, use /v1/completions (raw text, no chat
      template) instead of /v1/chat/completions.  Use this for fine-tuned
      Alpaca-format models where the chat template must NOT be applied.
    """

    def __init__(self, model_cfg: dict) -> None:
        import openai
        self.model_cfg = model_cfg
        self.name: str = model_cfg.get("name", "")
        base_url = model_cfg.get("base_url", "http://localhost:8000/v1")
        self._completions_mode: bool = bool(model_cfg.get("completions_mode", False))
        self.client = openai.OpenAI(api_key="EMPTY", base_url=base_url, max_retries=3)
        self._async_client: "openai.AsyncOpenAI | None" = None
        self._base_url = base_url

    @staticmethod
    def _strip_think(text: str) -> str:
        import re
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def generate(self, prompt: str, **kwargs) -> str:
        """Call vLLM and return the response text.

        Uses /v1/completions (raw text) when ``completions_mode`` is True,
        otherwise /v1/chat/completions (chat template applied by vLLM).
        """
        max_tokens = kwargs.get("max_tokens", self.model_cfg.get("max_tokens", 1024))
        temperature = kwargs.get("temperature", 0.0)

        if self._completions_mode:
            response = self.client.completions.create(
                model=self.name,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["\n###"],  # stop at next Alpaca section boundary
            )
            return self._strip_think(response.choices[0].text or "")

        response = self.client.chat.completions.create(
            model=self.name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return self._strip_think(response.choices[0].message.content or "")

    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Async variant for bounded-concurrency generation."""
        if self._async_client is None:
            import openai
            # Generous per-request timeout: a single slow local-vLLM generation
            # (large RAG prompt, low decode rate under enforce_eager+TP) can take
            # many minutes — the default 600s timed out and aborted the whole run.
            self._async_client = openai.AsyncOpenAI(
                api_key="EMPTY", base_url=self._base_url, max_retries=3,
                timeout=1800.0,
            )
        import openai
        max_tokens = kwargs.get("max_tokens", self.model_cfg.get("max_tokens", 1024))
        temperature = kwargs.get("temperature", 0.0)

        try:
            if self._completions_mode:
                response = await self._async_client.completions.create(
                    model=self.name,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=["\n###"],
                )
                return self._strip_think(response.choices[0].text or "")

            response = await self._async_client.chat.completions.create(
                model=self.name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return self._strip_think(response.choices[0].message.content or "")
        except openai.BadRequestError as e:
            # vLLM rejects prompts longer than its max-model-len. Skip that
            # chunk rather than aborting the whole run (matches the FT path).
            msg = str(e)
            if "maximum context length" in msg or "please reduce" in msg.lower():
                return ""
            raise
        except (openai.APITimeoutError, openai.APIConnectionError):
            # A single slow/stuck generation should not abort the whole async
            # run (asyncio.gather propagates one failure to all). Skip the chunk.
            return ""


# ---------------------------------------------------------------------------
# Mock provider (zero-cost testing)
# ---------------------------------------------------------------------------


class MockModel:
    """Deterministic fake model for dry-run testing. Makes no API calls.

    Returns a single canned finding for every prompt so the full pipeline
    (chunking → prompt formatting → JSON parsing → output writing) can be
    exercised without spending any tokens.

    Usage: set ``model.provider: mock`` in your config or pass
    ``model.provider=mock`` as a CLI override to run_experiment.py.
    """

    def __init__(self, model_cfg: dict) -> None:
        self.name = "mock"

    def generate(self, prompt: str, **kwargs) -> str:
        return (
            '[{"title": "Mock Finding", "topic": "data_collection",'
            ' "judgment": "bad", "severity_score": 60,'
            ' "explanation": "Mock explanation for pipeline testing.",'
            ' "evidence_quote": "mock verbatim quote from text"}]'
        )

    async def generate_async(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt)


# ---------------------------------------------------------------------------
# Backwards-compat stub (deprecated)
# ---------------------------------------------------------------------------


class APIModelStub:
    """Deprecated stub for API-based models.

    .. deprecated::
        Use :class:`OpenAIModel` or :class:`AnthropicModel` instead.
        This class will be removed in a future release.
    """

    def __init__(self, model_cfg: dict) -> None:
        self.model_cfg = model_cfg
        self.provider = model_cfg.get("provider", "unknown")
        self.name = model_cfg.get("name", "unnamed")

    def generate(self, prompt: str, **kwargs) -> str:
        """Raise NotImplementedError — use a real provider instead."""
        raise NotImplementedError(
            "APIModelStub is deprecated. "
            "Set OPENAI_API_KEY or ANTHROPIC_API_KEY and use the real providers."
        )

    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Async stub — raises NotImplementedError."""
        raise NotImplementedError(
            "APIModelStub is deprecated. "
            "Set OPENAI_API_KEY or ANTHROPIC_API_KEY and use the real providers."
        )
