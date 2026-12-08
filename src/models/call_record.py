"""One record per model call: the text, why generation stopped, and what it cost.

v3 kept only the response text, and only for chunks that failed to parse (the first
4,000 characters of it). No file recorded ``finish_reason``, so the number of Stage A
outputs that hit the token cap could not be counted for any arm (docs/v4/AUDIT.md,
Part 2 A3). Every provider now returns a record built here alongside the text, and
both stages write those records to a sidecar file next to their existing outputs. The
existing files keep their schemas.

A record is a plain dict so it can be written as one JSON line without a schema
library. Keys:

    text              the response text the pipeline parses (always present)
    finish_reason     the vendor's own stop field, verbatim (vLLM/OpenAI
                      ``finish_reason``, Anthropic ``stop_reason``, Gemini
                      ``finish_reason``), or None when the call never returned
    truncated         True when generation stopped on the output-token limit
    blocked           True when a vendor safety system withheld or cut the answer
    block_reason      the vendor's reason for the block, when it gave one
    input_tokens, output_tokens, reasoning_tokens
                      per-call usage where the API returns it, else None
    model_reported    the model id the server says answered (snapshot id)
    raw               the full vendor response, serialised as far as possible
    error             set when the call failed after retries; text is then ""
    context_overflow  set when the prompt plus the output cap would not fit the
                      model's context window
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from typing import Any, Callable

# Finish reasons that mean "stopped on the output-token limit", per vendor.
#   vLLM / OpenAI / xAI / Azure: "length"
#   Anthropic:                   "max_tokens"
#   Gemini:                      "MAX_TOKENS" (enum name; FinishReason.MAX_TOKENS)
_TRUNCATION = {"length", "max_tokens", "max_output_tokens"}

# Finish reasons that mean a safety system cut or withheld the answer.
#   OpenAI / Azure:  "content_filter"
#   Anthropic:       "refusal"
#   Gemini:          SAFETY, RECITATION, BLOCKLIST, PROHIBITED_CONTENT, SPII,
#                    IMAGE_SAFETY, LANGUAGE (unsupported language)
_BLOCKED = {"content_filter", "refusal", "safety", "recitation", "blocklist",
            "prohibited_content", "spii", "image_safety", "language"}


class ResponseBlocked(RuntimeError):
    """A vendor safety filter withheld or cut the answer.

    Raised by text-only paths that can see a block, so a filtered response is never
    returned as an empty string. Record-returning paths report ``blocked`` instead.
    """


class ContextOverflowError(RuntimeError):
    """The prompt plus the output cap does not fit the model's context window."""


def record_to_exception(rec: dict) -> Exception | None:
    """The exception a text-only caller should see for a failed record, or None."""
    if rec.get("context_overflow"):
        return ContextOverflowError(rec["context_overflow"])
    if rec.get("error"):
        return RuntimeError(f"transport error: {rec['error']}")
    if rec.get("blocked"):
        return ResponseBlocked(rec.get("block_reason") or "no reason given")
    return None


def normalise_reason(reason: Any) -> str | None:
    """A vendor finish reason as a plain string, or None.

    Gemini returns an enum (``FinishReason.MAX_TOKENS``); its ``name`` is the useful
    part. Everyone else returns a string already.
    """
    if reason is None:
        return None
    name = getattr(reason, "name", None)
    return str(name if name else reason)


def classify(reason: Any) -> tuple[bool, bool]:
    """``(truncated, blocked)`` for a vendor finish reason."""
    r = (normalise_reason(reason) or "").split(".")[-1].lower()
    return r in _TRUNCATION, r in _BLOCKED


def to_jsonable(obj: Any, _depth: int = 0) -> Any:
    """Serialise a vendor SDK response for the sidecar, losing as little as possible.

    The SDKs return pydantic models (openai, anthropic, google-genai), so
    ``model_dump`` gives the whole response. Anything else falls back to its fields or
    its ``repr``; the sidecar must never raise on an unfamiliar object, because the
    call it describes has already been paid for.
    """
    if _depth > 20:
        return repr(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, _depth + 1) for v in obj]
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return to_jsonable(dump(mode="json"), _depth + 1)
        except Exception:                                          # noqa: BLE001
            try:
                return to_jsonable(dump(), _depth + 1)
            except Exception:                                      # noqa: BLE001
                pass
    if hasattr(obj, "name") and type(obj).__module__.startswith("enum"):
        return obj.name
    if hasattr(obj, "__dict__"):
        return {k: to_jsonable(v, _depth + 1) for k, v in vars(obj).items()
                if not k.startswith("_")}
    return repr(obj)


def make_record(text: str | None, finish_reason: Any = None, *,
                blocked: bool | None = None, block_reason: str | None = None,
                input_tokens: int | None = None, output_tokens: int | None = None,
                reasoning_tokens: int | None = None,
                model_reported: str | None = None, raw: Any = None,
                error: str | None = None,
                context_overflow: str | None = None) -> dict:
    """Build one call record. ``truncated`` and ``blocked`` follow from the reason."""
    truncated, by_reason = classify(finish_reason)
    return {
        "text": text or "",
        "finish_reason": normalise_reason(finish_reason),
        "truncated": truncated,
        "blocked": bool(blocked) or by_reason,
        "block_reason": block_reason or (normalise_reason(finish_reason)
                                         if by_reason else None),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "model_reported": model_reported,
        "raw": raw,
        "error": error,
        "context_overflow": context_overflow,
    }


def error_record(exc: BaseException | str) -> dict:
    """The record for a call that never produced a response."""
    msg = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    return make_record("", None, error=msg)


def text_record(text: str) -> dict:
    """The record for a provider that returns text only (mock, HF, v1 HTTP client).

    finish_reason is None, which says "not reported", not "stopped normally".
    """
    return make_record(text, None)


def failure_reason(rec: dict) -> str | None:
    """Why this call's response must be recorded as a failure, or None.

    A blocked response is a failure with its reason even if some text came back: a
    filtered completion is not the model's answer, and reading it as an empty array
    would turn a safety block into "this excerpt has no findings".
    """
    if rec.get("context_overflow"):
        return f"context overflow: {rec['context_overflow']}"
    if rec.get("error"):
        return f"transport error: {rec['error']}"
    if rec.get("blocked"):
        return f"blocked by vendor safety filter: {rec.get('block_reason') or 'no reason given'}"
    return None


def sidecar_row(rec: dict, **ids) -> str:
    """One JSON line for the sidecar: the caller's ids first, then the record."""
    row = dict(ids)
    row.update(rec)
    row["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return json.dumps(row, default=repr)


# ---------------------------------------------------------------------------
# Generic wrappers so every provider exposes the record interface
# ---------------------------------------------------------------------------


def generate_with_meta(model, prompt: str, **kwargs) -> dict:
    """One call through *model*, as a record, whatever the provider supports."""
    fn = getattr(model, "generate_with_meta", None)
    if callable(fn):
        return fn(prompt, **kwargs)
    return text_record(model.generate(prompt, **kwargs))


def generate_batch_with_meta(model, prompts: list[str],
                             on_result: Callable[[int, dict], None] | None = None,
                             **kwargs) -> list[dict]:
    """A batch through *model*, as records, in submission order.

    ``on_result(i, record)`` is called once per prompt as soon as that record exists,
    so a caller can persist each paid-for response before the whole batch returns.
    Providers without a record-returning batch method fall back to their text batch.
    """
    fn = getattr(model, "generate_batch_with_meta", None)
    if callable(fn):
        return fn(prompts, on_result=on_result, **kwargs)
    out = [text_record(t) for t in model.generate_batch(prompts, **kwargs)]
    # Only when aligned: a short batch is rejected by the caller, and firing the
    # callback first would attach responses to the wrong prompts on disk.
    if on_result is not None and len(out) == len(prompts):
        for i, rec in enumerate(out):
            on_result(i, rec)
    return out


# ---------------------------------------------------------------------------
# Client-side token-per-minute throttle
# ---------------------------------------------------------------------------


class TokenRateLimiter:
    """Keep the tokens admitted in any 60-second window under a ceiling.

    Each call reserves its estimated cost (prompt tokens plus the output cap, which is
    how Azure OpenAI itself counts a request against a TPM quota) before it is sent,
    and the reservation is corrected to the billed input plus output once the response
    is back. A single request larger than the whole ceiling is admitted on its own
    into an empty window, so a long document cannot deadlock the run.

    Thread-safe; ``acquire`` blocks and ``acquire_async`` awaits. ``clock`` and the
    sleep functions are injectable so the tests run without waiting.
    """

    WINDOW_S = 60.0

    def __init__(self, tokens_per_minute: int,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 async_sleep: Callable[[float], Any] = asyncio.sleep) -> None:
        if tokens_per_minute <= 0:
            raise ValueError("tokens_per_minute must be positive")
        self.tpm = int(tokens_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._async_sleep = async_sleep
        self._lock = threading.Lock()
        self._events: deque[list] = deque()          # [timestamp, tokens]
        self.waited_s = 0.0

    def _expire(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= self.WINDOW_S:
            self._events.popleft()

    def _try(self, tokens: int) -> tuple[list | None, float]:
        """Admit now and return the entry, or return how long to wait."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            used = sum(e[1] for e in self._events)
            if not self._events or used + tokens <= self.tpm:
                entry = [now, int(tokens)]
                self._events.append(entry)
                return entry, 0.0
            # Wait until enough of the oldest entries have aged out.
            need, freed = used + tokens - self.tpm, 0
            for ts, n in self._events:
                freed += n
                if freed >= need:
                    return None, max(0.01, ts + self.WINDOW_S - now)
            return None, max(0.01, self._events[-1][0] + self.WINDOW_S - now)

    def acquire(self, tokens: int) -> list:
        while True:
            entry, wait = self._try(tokens)
            if entry is not None:
                return entry
            self.waited_s += wait
            self._sleep(wait)

    async def acquire_async(self, tokens: int) -> list:
        while True:
            entry, wait = self._try(tokens)
            if entry is not None:
                return entry
            self.waited_s += wait
            await self._async_sleep(wait)

    def settle(self, entry: list, actual_tokens: int | None) -> None:
        """Replace a reservation with what the call actually consumed."""
        if actual_tokens is None:
            return
        with self._lock:
            entry[1] = int(actual_tokens)

    def used(self) -> int:
        with self._lock:
            self._expire(self._clock())
            return sum(e[1] for e in self._events)


def estimate_tokens(text: str) -> int:
    """cl100k count times 1.15, the same estimate Stage B uses for hosted arms."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return int(len(enc.encode(text or "", disallowed_special=())) * 1.15)
    except Exception:                                              # noqa: BLE001
        return int(len(text or "") / 3)
