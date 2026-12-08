"""Stage A -- candidate extraction, one pass per chunk.

This is the single code path every v2 arm takes. Zero-shot, RAG, fine-tuned and API
runs differ only in which model provider is constructed and whether a context provider
is attached; the chunker, the prompt, the parser and the output contract are identical.
v1 had three sibling pipeline classes that each grew their own version of those four
things, and the drift between them -- most visibly the API arms chunking on
``paragraph`` while the local arms chunked on ``fixed_token`` -- is the largest single
reason its arms were not comparable.

Stage A deliberately does not produce findings. It produces *candidates*: what one
model said about one ~700-token window with no view of the rest of the service.
Overlapping chunks restate the same clause, and a per-chunk pass has no way to know
that. Consolidation is Stage B's job (``scripts/consolidate.py``).

Four files per run, and the relationship between them is the audit surface v1 lacked:

    chunk_manifest.jsonl   every chunk that was sent, with its offsets and token count.
                           Written before generation starts, so a job that dies still
                           says what it intended to do.
    chunk_outcomes.jsonl   exactly one row per chunk: candidates | empty | failure,
                           and how many candidates it yielded.
    candidates.jsonl       every candidate parsed out, each carrying its chunk_id
    parse_failures.jsonl   every chunk whose response could not be parsed, with the
                           raw response kept

A fifth file was added for v4 and changes none of the four above:

    raw_responses.jsonl    one row per model call, successful or not: the full
                           response, the vendor's finish/stop reason, truncated and
                           blocked flags, and input/output/reasoning token counts.
                           A resumed run replays a response found here instead of
                           paying for it again.

Gate V4 is the identity between manifest and outcomes. Outcomes exist as a separate
file because a chunk can legitimately yield nothing -- the prompt tells the model to
return ``[]`` for an excerpt with nothing in it, and boilerplate excerpts do. Without a
third outcome those chunks are indistinguishable from chunks that were never sent, and
"the model found nothing here" is exactly the signal that went missing in v1.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from omegaconf import DictConfig, OmegaConf

from src.findings.quote_verifier import verify_quotes
from src.models.api_models import _record_api_usage
from src.models.call_record import (failure_reason, generate_batch_with_meta,
                                    generate_with_meta, sidecar_row)
from src.models.registry import get_model
from src.preprocessing.chunkers import get_chunker
from src.utils.schema import Candidate, Chunk, Document, ParseFailure
from src.utils.topics import normalize_category

logger = logging.getLogger(__name__)

# Stage A runs one chunker, by name, for every arm. Overriding this is how v1 broke.
REQUIRED_CHUNKER = "legal_structure"

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# Fields a candidate object must carry. A response missing any of them for *every*
# object is a parse failure; missing on one object drops that object only.
_REQUIRED = ("title", "topic", "judgment", "severity_score", "explanation",
             "evidence_quote")

# v4 sidecar: one row per model call with the full response, the vendor's finish
# reason and the token counts. Beside the four files above, which keep their schemas.
RAW_RESPONSES = "raw_responses.jsonl"

# A title shorter than this is a label, not the sentence the prompt asked for. Not
# rejected -- Stage B rewrites titles, and throwing away a real observation because it
# was badly worded is how information gets lost -- but counted, because the rate is a
# direct measure of whether the prompt is landing.
MIN_TITLE_WORDS = 8


# ---------------------------------------------------------------------------
# Context providers
# ---------------------------------------------------------------------------

#: Given a chunk, return ``(context_text, retrieved_ids)``. The RAG arm supplies a
#: real one; every other arm supplies :func:`no_context`.
ContextProvider = Callable[[Chunk], tuple[str, list[str]]]


def no_context(chunk: Chunk) -> tuple[str, list[str]]:
    return "", []


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class StageARunner:
    """Extract candidates from every chunk of every document in a split."""

    def __init__(
        self,
        cfg: DictConfig,
        run_dir: Path,
        run_id: str,
        context_provider: Optional[ContextProvider] = None,
        arm: str = "zero_shot",
    ) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.context_provider = context_provider or no_context
        self.arm = arm
        self._model = None
        self._prompt: str | None = None
        self.stats: dict[str, object] = {}
        self._raw_lock = threading.Lock()

    # -- lazy resources ----------------------------------------------------

    @property
    def model(self):
        if self._model is None:
            self._model = get_model(stage_a_model_config(self.cfg))
        return self._model

    @property
    def salvage_cut_arrays(self) -> bool:
        """v4 parser switch. False (the v3 default) keeps v3's parse exactly."""
        return bool(OmegaConf.select(self.cfg, "stage_a.salvage_cut_arrays",
                                     default=False))

    @property
    def prompt_template(self) -> str:
        if self._prompt is None:
            self._prompt = Path(self.cfg.prompt.path).read_text(encoding="utf-8")
        return self._prompt

    # -- chunking ----------------------------------------------------------

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Chunk with the one permitted strategy, refusing any other.

        The refusal is the point. A config that asks for ``paragraph`` here is asking
        for v1's behaviour, and in v1 nothing would have told you.
        """
        chunking = OmegaConf.to_container(self.cfg.chunking, resolve=True)
        strategy = chunking.pop("strategy")
        if strategy != REQUIRED_CHUNKER:
            raise ValueError(
                f"Stage A requires chunking.strategy={REQUIRED_CHUNKER!r}, got "
                f"{strategy!r}. Every arm must consume identical chunks or the arms "
                f"cannot be compared -- that divergence is the defect v2 exists to fix. "
                f"Use configs/chunking/legal_structure.yaml."
            )
        chunker = get_chunker(strategy, **chunking)
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(chunker.chunk(doc))
        return chunks

    def write_manifest(self, chunks: list[Chunk]) -> Path:
        path = self.run_dir / "chunk_manifest.jsonl"
        with open(path, "w") as f:
            for c in chunks:
                f.write(json.dumps({
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "service_name": c.service_name,
                    "document_type": c.document_type,
                    "chunk_index": c.chunk_index,
                    "chunking_strategy": c.chunking_strategy,
                    "token_count": c.token_count,
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                    "core_start_char": c.core_start_char,
                    "core_end_char": c.core_end_char,
                    "heading_path": c.heading_path,
                }) + "\n")
        return path

    # -- prompting ---------------------------------------------------------

    def format_prompt(self, chunk: Chunk, context: str) -> str:
        """Build the Stage A prompt for one chunk.

        ``location_note`` gives the model the document and heading the excerpt came
        from. Without it the model has no way to tell a privacy policy from a cookie
        banner, and it reads every excerpt as if it were the whole agreement.
        """
        where = chunk.document_type.replace("_", " ")
        if chunk.heading_path:
            where += " — " + " > ".join(chunk.heading_path)
        location_note = f" (from {chunk.service_name}'s {where})"

        context_block = ""
        if context:
            context_block = (
                "REFERENCE MATERIAL (background only; do not quote from it, and do "
                "not report a finding that rests on it rather than on the excerpt):\n"
                f"---\n{context}\n---\n\n"
            )

        return self.prompt_template.format(
            chunk_text=chunk.text,
            context_block=context_block,
            location_note=location_note,
        )

    # -- parsing -----------------------------------------------------------

    def parse(
        self, chunk: Chunk, response: str, retrieved_ids: list[str]
    ) -> tuple[list[Candidate], Optional[str]]:
        """Turn one response into candidates, or return a failure reason.

        Returns ``(candidates, reason)``. ``reason`` is None on success. An empty
        candidate list with no reason is a legitimate outcome -- the prompt says an
        excerpt with nothing in it should return ``[]`` -- and is recorded as such
        rather than being counted as a failure, which is a distinction v1 could not
        make because it logged neither.
        """
        got, reason, _info = self.parse_detailed(chunk, response, retrieved_ids)
        return got, reason

    def parse_detailed(
        self, chunk: Chunk, response: str, retrieved_ids: list[str]
    ) -> tuple[list[Candidate], Optional[str], dict]:
        """``parse`` plus what it had to throw away, for the chunk log and the report.

        The third value counts what v3 dropped without a record:

          partial                 the array was cut off; only the objects that closed
                                  were kept (``stage_a.salvage_cut_arrays: true``)
          first_object_only       v3 parse path only: the array did not decode and the
                                  first object was taken from it (AUDIT Part 2, S1)
          dropped_missing_keys    objects skipped for lacking a required key (S2)
          malformed_json_objects  array elements stepped over because they would not
                                  decode (salvage path only)
        """
        info = {"partial": False, "first_object_only": False,
                "dropped_missing_keys": 0, "malformed_json_objects": 0}
        text = _FENCE.sub("", response or "").strip()
        if not text:
            return [], "empty response", info

        if self.salvage_cut_arrays:
            data, closed, bad = _salvage_array(text)
            info["malformed_json_objects"] = bad
            if data is None:
                return [], "no JSON value in response", info
            if isinstance(data, list) and not data and not closed:
                return [], ("response was cut off before any object closed"), info
            if isinstance(data, list) and not data and bad:
                return [], f"all {bad} array element(s) are invalid JSON", info
            info["partial"] = not closed
        else:
            data, how = _first_json_value_info(text)
            if data is None:
                return [], "no JSON value in response", info
            info["first_object_only"] = (how == "scan_object"
                                         and "[" in text[:text.find("{")])
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            return [], f"expected a JSON array, got {type(data).__name__}", info

        ts = datetime.now(timezone.utc).isoformat()
        prompt_version = Path(self.cfg.prompt.path).stem
        model_name = str(self.cfg.model.name)
        retrieval = self.context_provider is not no_context and self.arm == "rag"

        out: list[Candidate] = []
        skipped = 0
        for item in data:
            if not isinstance(item, dict) or any(k not in item for k in _REQUIRED):
                skipped += 1
                info["dropped_missing_keys"] += 1
                continue
            # Suggested vocabulary, never enforced: an off-list answer keeps the model's own
            # word and is recorded as `freeform`. `category` is deliberately NOT in
            # `_REQUIRED` -- that tuple decides whether an object is kept at all, so adding
            # it would silently discard every candidate from any prompt that omits the field,
            # including the v2 prompts and the categorise-only arm.
            cat, cat_src = normalize_category(item.get("category"))
            try:
                out.append(Candidate(
                    candidate_id=f"c_{uuid.uuid4().hex[:12]}",
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    service_name=chunk.service_name,
                    document_type=chunk.document_type,
                    title=str(item["title"]).strip(),
                    topic=str(item["topic"]).strip().lower().replace(" ", "_"),
                    category=cat,
                    category_raw=(str(item["category"]).strip()
                                  if item.get("category") else None),
                    category_source=cat_src,
                    judgment=item["judgment"],
                    severity_score=item["severity_score"],
                    explanation=str(item["explanation"]).strip(),
                    evidence_quote=str(item["evidence_quote"]).strip(),
                    pipeline=self.arm,
                    model=model_name,
                    prompt_version=prompt_version,
                    chunking_strategy=chunk.chunking_strategy,
                    retrieval_method=(
                        str(OmegaConf.select(self.cfg, "retrieval.method", default="dense"))
                        if retrieval else None
                    ),
                    retrieved_ids=retrieved_ids,
                    run_id=self.run_id,
                    timestamp=ts,
                ))
            except Exception as exc:                      # pragma: no cover - defensive
                logger.debug("dropped one candidate object: %s", exc)
                skipped += 1
                info["dropped_missing_keys"] += 1

        if not out and skipped:
            return [], f"all {skipped} object(s) malformed", info

        # Did the model quote the text it was actually shown? The chunk is the exact
        # input, so this is answerable without ambiguity.
        verified = verify_quotes(out, chunk.text, threshold=float(
            OmegaConf.select(self.cfg, "findings.quote_threshold", default=85.0)))
        return verified, None, info

    # -- main loop ---------------------------------------------------------

    def _generate_window(self, prompts: list[str], can_batch: bool,
                         on_result=None) -> list:
        """Generate for one window of prompts. Returns one entry per prompt, in order.

        Each entry is either the response string or the ``Exception`` that stopped it.
        Errors are returned rather than raised because gate V4 requires every chunk in
        the manifest to end up with exactly one recorded outcome; a model that dies on
        one chunk must not take the other 275 with it.

        The batch path is attempted once and then abandoned for the whole window. A
        length mismatch counts as a failure even though it does not raise: Stage A pairs
        results with chunks positionally, so a short or reordered return would attach
        findings to chunks they were never drawn from. Nothing downstream would notice.
        Quote verification in particular does *not* catch it -- partial_ratio between
        two different chunks of one policy measures ~89 against an 85 threshold, since
        legal documents are mostly shared boilerplate -- so a permuted window produces
        a run that is wrong everywhere and looks clean. Falling back costs one window of
        wall-clock. See test_a_reordered_batch_is_detected.

        Entries are call records (``src/models/call_record.py``), not bare strings, so
        the finish reason and token counts of every call survive to the sidecar.
        ``on_result(i, record)`` is called as each record exists; for a hosted model
        that is as each call returns, so a paid-for response reaches disk before the
        rest of the window does.
        """
        if can_batch and len(prompts) > 1:
            try:
                out = generate_batch_with_meta(self.model, prompts,
                                               on_result=on_result,
                                               batch_size=len(prompts))
                if len(out) != len(prompts):
                    raise RuntimeError(
                        f"generate_batch returned {len(out)} responses for "
                        f"{len(prompts)} prompts")
                return list(out)
            except Exception as exc:
                logger.warning(
                    "batch of %d failed (%s: %s); retrying those prompts one at a time",
                    len(prompts), type(exc).__name__, exc)

        results: list = []
        for i, prompt in enumerate(prompts):
            try:
                rec = generate_with_meta(self.model, prompt)
            except Exception as exc:
                results.append(exc)
                continue
            if on_result is not None:
                on_result(i, rec)
            results.append(rec)
        return results

    def run(self, chunks: list[Chunk], resume: bool = False
            ) -> tuple[list[Candidate], list[ParseFailure]]:
        """Send every chunk, writing candidates and failures incrementally.

        With ``resume=True``, chunks that already have an outcome recorded in this run
        directory are skipped and the output files are appended to. A 31B arm needs
        ~21 h of the 24 h wall limit, so a slow node or a requeue turns a finished-but-
        for-the-last-hour run into nothing; every output is already flushed per chunk,
        so the only thing missing was the ability to pick them back up.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cand_path = self.run_dir / "candidates.jsonl"
        fail_path = self.run_dir / "parse_failures.jsonl"
        out_path = self.run_dir / "chunk_outcomes.jsonl"
        raw_path = self.run_dir / RAW_RESPONSES

        done: set[str] = set()
        cached: dict[str, dict] = {}
        if resume:
            done = self._repair_partial_outputs(chunks)
            cached = _replayable(raw_path)
            before = len(chunks)
            chunks = [c for c in chunks if c.chunk_id not in done]
            logger.info("resume: %d of %d chunks already done, %d to go",
                        len(done), before, len(chunks))
            if not chunks:
                logger.info("resume: nothing left to send")

        candidates: list[Candidate] = []
        failures: list[ParseFailure] = []
        empties = 0
        short_titles = 0
        total = len(chunks)
        services = {c.service_name for c in chunks}
        seen_services: set[str] = set()
        t0 = time.time()

        batch_size = int(OmegaConf.select(self.cfg, "model.batch_size", default=1) or 1)
        can_batch = batch_size > 1 and hasattr(self.model, "generate_batch")
        if batch_size > 1 and not can_batch:
            logger.warning(
                "model.batch_size=%d requested but %s has no generate_batch; "
                "running serially", batch_size, type(self.model).__name__)
        if can_batch:
            logger.info("batched generation: batch_size=%d", batch_size)

        i = 0
        replayed = 0
        mode = "a" if resume else "w"
        with open(cand_path, mode) as cf, open(fail_path, mode) as ff, \
                open(out_path, mode) as of, open(raw_path, "a" if resume else "w") as rf:
            for window in _windows(chunks, batch_size if can_batch else 1):
                prepared = []
                for chunk in window:
                    context, retrieved_ids = self.context_provider(chunk)
                    prepared.append((chunk, self.format_prompt(chunk, context), retrieved_ids))

                # A resumed run does not pay twice for a response it already has: a
                # call whose record reached the sidecar, for the same prompt bytes, is
                # replayed from disk. Only calls that errored or never returned are
                # sent again.
                records: list = [None] * len(prepared)
                todo: list[int] = []
                for k, (chunk, prompt, _) in enumerate(prepared):
                    hit = cached.get(chunk.chunk_id)
                    if hit is not None and hit.get("prompt_sha256") == _sha(prompt):
                        records[k] = {**hit, "replayed": True}
                        replayed += 1
                    else:
                        todo.append(k)

                def _persist(j: int, rec: dict, _todo=todo) -> None:
                    chunk, prompt, _ = prepared[_todo[j]]
                    with self._raw_lock:
                        rf.write(sidecar_row(
                            rec, stage="A", chunk_id=chunk.chunk_id,
                            doc_id=chunk.doc_id, service_name=chunk.service_name,
                            prompt_sha256=_sha(prompt)) + "\n")
                        rf.flush()

                if todo:
                    got_recs = self._generate_window(
                        [prepared[k][1] for k in todo], can_batch, on_result=_persist)
                    for k, rec in zip(todo, got_recs):
                        records[k] = rec

                for (chunk, _, retrieved_ids), rec in zip(prepared, records):
                    i += 1
                    info: dict = {}
                    meta: dict = {}
                    if isinstance(rec, Exception):
                        why = (f"generation error: {type(rec).__name__}: "
                               f"{rec}")
                        logger.warning("%s [%s]", why, chunk.chunk_id)
                        response, got = "", []
                    else:
                        meta = rec
                        response = rec.get("text") or ""
                        why = failure_reason(rec)
                        if why is not None:
                            logger.warning("%s [%s]", why, chunk.chunk_id)
                            got = []
                        else:
                            got, why, info = self.parse_detailed(
                                chunk, response, retrieved_ids)

                    if why is not None:
                        fail = ParseFailure(
                            chunk_id=chunk.chunk_id,
                            doc_id=chunk.doc_id,
                            service_name=chunk.service_name,
                            reason=why,
                            raw_response=(response or "")[:4000],
                            run_id=self.run_id,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                        )
                        failures.append(fail)
                        ff.write(fail.model_dump_json() + "\n")
                        ff.flush()
                        outcome, n = "failure", 0
                    else:
                        if not got:
                            empties += 1
                        for c in got:
                            if len(c.title.split()) < MIN_TITLE_WORDS:
                                short_titles += 1
                            cf.write(c.model_dump_json() + "\n")
                        cf.flush()
                        candidates.extend(got)
                        outcome, n = ("candidates" if got else "empty"), len(got)

                    of.write(json.dumps({
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "service_name": chunk.service_name,
                        "outcome": outcome,
                        "n_candidates": n,
                        "reason": why,
                        # v4, additive. Why generation stopped and what the parser had
                        # to throw away; the full response is in raw_responses.jsonl.
                        "finish_reason": meta.get("finish_reason"),
                        "truncated": bool(meta.get("truncated")),
                        "partial": bool(info.get("partial")),
                        "first_object_only": bool(info.get("first_object_only")),
                        "blocked": bool(meta.get("blocked")),
                        "context_overflow": bool(meta.get("context_overflow")),
                        "output_cap_clipped_by_window": bool(
                            meta.get("output_cap_clipped_by_window")),
                        "n_dropped_missing_keys": int(
                            info.get("dropped_missing_keys") or 0),
                        "n_malformed_json_objects": int(
                            info.get("malformed_json_objects") or 0),
                        "input_tokens": meta.get("input_tokens"),
                        "output_tokens": meta.get("output_tokens"),
                        "reasoning_tokens": meta.get("reasoning_tokens"),
                        "replayed": bool(meta.get("replayed")),
                    }) + "\n")
                    of.flush()

                    seen_services.add(chunk.service_name)
                    if i % 10 == 0 or i == total:
                        self._progress(i, total, len(seen_services), len(services),
                                       len(candidates), len(failures), t0)

        # Counted from the files, not from this process's lists: on a resumed run the
        # in-memory lists hold only the tail, and a report that describes the tail while
        # claiming to describe the run is the kind of half-true number v2 exists to stop.
        all_outcomes = _rows(out_path)
        all_cands = _rows(cand_path)
        n_chunks = len(all_outcomes)
        self.stats = {
            "chunks": n_chunks,
            "candidates": len(all_cands),
            "parse_failures": sum(1 for r in all_outcomes if r.get("outcome") == "failure"),
            "empty_but_valid": sum(1 for r in all_outcomes if r.get("outcome") == "empty"),
            "short_titles": sum(1 for r in all_cands
                                if len(str(r.get("title", "")).split()) < MIN_TITLE_WORDS),
            "candidates_per_chunk": (round(len(all_cands) / n_chunks, 2)
                                     if n_chunks else 0.0),
            "quote_verified": sum(1 for r in all_cands if r.get("quote_verified")),
            "unparsed_judgments": sum(1 for r in all_cands
                                      if r.get("judgment") == "unparsed"),
            "wall_clock_s": round(time.time() - t0, 1),
            # v4, additive: everything v3 could not count (AUDIT Part 2 A3). Read from
            # the outcome log, so a resumed run reports the whole run. Rows written
            # before these fields existed count as zero.
            "output_cap": stage_a_model_config(self.cfg).get("max_tokens"),
            "truncated_responses": sum(1 for r in all_outcomes if r.get("truncated")),
            "partial_chunks": sum(1 for r in all_outcomes if r.get("partial")),
            "first_object_only_chunks": sum(1 for r in all_outcomes
                                            if r.get("first_object_only")),
            "blocked_responses": sum(1 for r in all_outcomes if r.get("blocked")),
            "context_overflow": sum(1 for r in all_outcomes if r.get("context_overflow")),
            "output_cap_clipped_by_window": sum(
                1 for r in all_outcomes if r.get("output_cap_clipped_by_window")),
            "objects_dropped_missing_keys": sum(
                int(r.get("n_dropped_missing_keys") or 0) for r in all_outcomes),
            "malformed_json_objects_skipped": sum(
                int(r.get("n_malformed_json_objects") or 0) for r in all_outcomes),
            "finish_reasons": _histogram(r.get("finish_reason") for r in all_outcomes),
            "raw_responses_file": RAW_RESPONSES,
            "replayed_from_raw_responses": replayed,
        }
        if self.stats["truncated_responses"] or self.stats["context_overflow"]:
            logger.warning(
                "Stage A: %d response(s) stopped on the output cap (%d kept partial "
                "arrays), %d prompt(s) refused for context overflow",
                self.stats["truncated_responses"], self.stats["partial_chunks"],
                self.stats["context_overflow"])
        _record_api_usage(self.stats, self.model, resume)
        if resume:
            self.stats["resumed_from_chunks"] = len(done)
            self.stats["chunks_this_session"] = total
        return candidates, failures

    def _repair_partial_outputs(self, chunks: list[Chunk]) -> set[str]:
        """Truncate the run's outputs back to the last fully-written chunk.

        A killed job can leave a half-written final line, and candidates that were
        flushed for a chunk whose outcome row never landed. Both would break gate V4 --
        and worse, would leave candidates in the file that no outcome accounts for. So
        the outcome log is the authority: rows that parse define what is done, and
        anything in candidates.jsonl outside that set is dropped.

        Refuses to resume if the chunk set changed, because appending this run's chunks
        to a differently-chunked run is precisely the silent-divergence failure that
        made v1's arms incomparable.
        """
        out_path = self.run_dir / "chunk_outcomes.jsonl"
        cand_path = self.run_dir / "candidates.jsonl"
        fail_path = self.run_dir / "parse_failures.jsonl"
        if not out_path.exists():
            logger.info("resume: no chunk_outcomes.jsonl, starting from scratch")
            return set()

        manifest_ids = {r["chunk_id"] for r in _rows(self.run_dir / "chunk_manifest.jsonl")}
        current_ids = {c.chunk_id for c in chunks}
        if manifest_ids and manifest_ids != current_ids:
            raise ValueError(
                f"refusing to resume: the run directory's manifest has "
                f"{len(manifest_ids)} chunks and this invocation produced "
                f"{len(current_ids)}, overlapping on {len(manifest_ids & current_ids)}. "
                f"The corpus, the chunker settings or the service filter changed; "
                f"resuming would mix two chunkings in one run.")

        outcomes = _rows_tolerant(out_path)
        seen: set[str] = set()
        keep_outcomes = []
        for r in outcomes:
            cid = r.get("chunk_id")
            if not cid or cid in seen:                  # a duplicate would fail gate V4
                continue
            seen.add(cid)
            keep_outcomes.append(r)

        if len(keep_outcomes) != len(outcomes):
            logger.warning("resume: dropped %d duplicate outcome row(s)",
                           len(outcomes) - len(keep_outcomes))
        _rewrite(out_path, keep_outcomes)

        cands = _rows_tolerant(cand_path)
        keep_cands = [r for r in cands if r.get("chunk_id") in seen]
        if len(keep_cands) != len(cands):
            logger.warning(
                "resume: dropped %d candidate(s) whose chunk has no recorded outcome "
                "(the job died between writing them and writing the outcome row)",
                len(cands) - len(keep_cands))
        _rewrite(cand_path, keep_cands)

        fails = _rows_tolerant(fail_path)
        keep_fails = [r for r in fails if r.get("chunk_id") in seen]
        if len(keep_fails) != len(fails):
            logger.warning("resume: dropped %d orphaned parse-failure row(s)",
                           len(fails) - len(keep_fails))
        _rewrite(fail_path, keep_fails)

        # The raw sidecar is not trimmed to the outcome log: a response that came back
        # but whose outcome row never landed is exactly what resume replays instead of
        # paying for again. Only a half-written last line is removed.
        raw_path = self.run_dir / RAW_RESPONSES
        if raw_path.exists():
            _rewrite(raw_path, _rows_tolerant(raw_path))

        return seen

    def _progress(self, i, total, svc_done, svc_total, n_cand, n_fail, t0) -> None:
        elapsed = time.time() - t0
        rate = i / elapsed if elapsed else 0
        eta = (total - i) / rate if rate else 0
        msg = (f"{i}/{total} chunks | {svc_done}/{svc_total} services | "
               f"{n_cand} candidates | {n_fail} failures | ETA {_dur(eta)}")
        logger.info("Stage A %s", msg)
        (self.run_dir / "status.txt").write_text(f"stage_a running: {msg}\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _windows(items: list, n: int):
    """Yield successive slices of *items* of length *n* (the last may be shorter)."""
    n = max(1, int(n))
    for start in range(0, len(items), n):
        yield items[start:start + n]


def _first_json_value(text: str):
    """Return the first complete JSON value in *text*, or None.

    Tries the whole string, then scans forward to the first ``[`` or ``{`` and decodes
    from there. This tolerates a model that prefaces its array with a sentence, which
    is common, without tolerating a truncated array, which must be a parse failure --
    v1's ``_JsonDoneStop`` stopped generation at the first complete object and then
    accepted it, capping fine-tuned arms at one finding per chunk by construction.
    """
    return _first_json_value_info(text)[0]


def _first_json_value_info(text: str):
    """``_first_json_value`` plus how the value was found.

    The second value is ``"whole"``, ``"scan_array"``, ``"scan_object"`` or None. The
    v3 parse path is unchanged; the label only lets the chunk log say when it took the
    first object out of an array that did not decode, which is the silent loss the
    docstring above claims cannot happen and AUDIT Part 2 S1 shows does.
    """
    text = _CTRL.sub("", text)
    dec = json.JSONDecoder()
    try:
        value, _ = dec.raw_decode(text)
        return value, "whole"
    except json.JSONDecodeError:
        pass
    for m in re.finditer(r"[\[{]", text):
        try:
            value, _ = dec.raw_decode(text[m.start():])
            return value, ("scan_array" if m.group() == "[" else "scan_object")
        except json.JSONDecodeError:
            continue
    return None, None


def _salvage_array(text: str):
    """The v4 Stage A parse: keep every object of a cut-off array.

    Returns ``(value, closed, malformed)``. ``value`` is the decoded JSON value (a list
    of objects when the array had to be walked) or None; ``closed`` is False when the
    array was cut off; ``malformed`` counts elements stepped over because they would not
    decode. The element walk is Stage B's (``stage_b.walk_json_array``), reused so the
    two stages share one definition of "the objects that closed".

    Order of attempts: the whole text, then the first ``[`` (a preface sentence before
    the array is common), then the walk, and only when there is no ``[`` at all a bare
    object.
    """
    from src.pipelines.stage_b import walk_json_array

    text = _CTRL.sub("", text)
    dec = json.JSONDecoder()
    try:
        return dec.raw_decode(text)[0], True, 0
    except json.JSONDecodeError:
        pass
    start = text.find("[")
    if start != -1:
        try:
            value = dec.raw_decode(text[start:])[0]
            if isinstance(value, list):
                return value, True, 0
        except json.JSONDecodeError:
            pass
        objs, bad, closed = walk_json_array(text, start)
        return objs, closed, bad
    at = text.find("{")
    if at != -1:
        try:
            return dec.raw_decode(text[at:])[0], True, 0
        except json.JSONDecodeError:
            pass
    return None, True, 0


def stage_a_model_config(cfg: DictConfig) -> dict:
    """The model block Stage A builds its provider from, with the v4 run-level knobs.

    ``generation.stage_a_max_tokens`` replaces the per-model ``max_tokens`` so every
    arm, local and hosted, gets one output cap (v3 ran 2,048 on Gemma-4, 4,096 on
    Gemma-3 27B and the hosted arms; AUDIT summary item 1). ``generation.
    enforce_context_window`` makes the provider refuse a prompt whose length plus the
    cap exceeds the context window rather than letting the output be cut by the window.
    Both are absent from v3 configs, which therefore build exactly the model they did.
    """
    mcfg = OmegaConf.to_container(cfg.model, resolve=True)
    cap = OmegaConf.select(cfg, "generation.stage_a_max_tokens", default=None)
    if cap:
        mcfg["max_tokens"] = int(cap)
    if OmegaConf.select(cfg, "generation.enforce_context_window", default=False):
        mcfg["enforce_context_window"] = True
    return mcfg


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _histogram(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        key = "not_reported" if v is None else str(v)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _replayable(raw_path: Path) -> dict[str, dict]:
    """Responses already paid for, by chunk id: the last usable sidecar row per chunk.

    A row is usable when the call returned (no transport error, not refused for
    context overflow). Blocked responses count as returned: asking again costs the
    same and is answered by the same filter.
    """
    out: dict[str, dict] = {}
    for r in _rows_tolerant(raw_path):
        if r.get("chunk_id") and not r.get("error") and not r.get("context_overflow"):
            out[r["chunk_id"]] = r
    return out


def _dur(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _rows_tolerant(path: Path) -> list[dict]:
    """Like ``_rows`` but survives a half-written final line, and says so.

    Only the resume repair uses this. ``_rows`` stays strict because gate V4 reading a
    corrupt file should fail loudly, not quietly count fewer rows.
    """
    if not path.exists():
        return []
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        logger.warning("resume: %s had %d unparseable line(s), almost certainly the "
                       "write that was in flight when the job was killed", path.name, bad)
    return rows


def _rewrite(path: Path, rows: list[dict]) -> None:
    """Replace a jsonl file with exactly these rows, atomically."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def verify_manifest_parity(run_dir: Path) -> tuple[bool, str]:
    """Gate V4: every chunk that was sent has exactly one recorded outcome.

    Three checks, because each catches a different way of losing work silently:

    1. the outcome ids and the manifest ids are the same set -- nothing was skipped,
       nothing was invented, no chunk was processed twice;
    2. the candidate rows partition by chunk exactly as the outcomes claim -- an
       outcome saying "3 candidates" is backed by three rows in candidates.jsonl;
    3. every failure outcome has a row in parse_failures.jsonl with its raw response,
       so a failure can always be diagnosed rather than merely counted.

    Returns ``(ok, message)``. Run at the end of every Stage A run, so a coverage loss
    surfaces at the run that caused it rather than months later in a spreadsheet.
    """
    run_dir = Path(run_dir)
    manifest = {r["chunk_id"] for r in _rows(run_dir / "chunk_manifest.jsonl")}
    outcomes = _rows(run_dir / "chunk_outcomes.jsonl")
    outcome_ids = [r["chunk_id"] for r in outcomes]

    problems: list[str] = []

    missing = manifest - set(outcome_ids)
    extra = set(outcome_ids) - manifest
    if missing:
        problems.append(f"{len(missing)} chunk(s) sent with no outcome recorded "
                        f"(e.g. {sorted(missing)[:3]})")
    if extra:
        problems.append(f"{len(extra)} outcome(s) for chunks not in the manifest "
                        f"(e.g. {sorted(extra)[:3]})")
    if len(outcome_ids) != len(set(outcome_ids)):
        problems.append(f"{len(outcome_ids) - len(set(outcome_ids))} duplicate outcome row(s)")

    claimed: dict[str, int] = {r["chunk_id"]: r["n_candidates"] for r in outcomes}
    actual: dict[str, int] = {}
    for r in _rows(run_dir / "candidates.jsonl"):
        actual[r["chunk_id"]] = actual.get(r["chunk_id"], 0) + 1
    mismatched = [k for k in set(claimed) | set(actual)
                  if claimed.get(k, 0) != actual.get(k, 0)]
    if mismatched:
        problems.append(f"{len(mismatched)} chunk(s) where the outcome count and "
                        f"candidates.jsonl disagree (e.g. {sorted(mismatched)[:3]})")

    failed = {r["chunk_id"] for r in outcomes if r["outcome"] == "failure"}
    logged = {r["chunk_id"] for r in _rows(run_dir / "parse_failures.jsonl")}
    if failed - logged:
        problems.append(f"{len(failed - logged)} failure(s) with no raw response kept")

    if problems:
        return False, "V4 FAIL: " + "; ".join(problems)

    by_kind: dict[str, int] = {}
    for r in outcomes:
        by_kind[r["outcome"]] = by_kind.get(r["outcome"], 0) + 1
    summary = ", ".join(f"{v} {k}" for k, v in sorted(by_kind.items()))
    return True, f"V4 PASS: {len(manifest)} chunks all accounted for ({summary})"


# Defect #83. V4 is a *bookkeeping* gate: it asks whether every chunk has an outcome, and
# a run where all 76 chunks failed satisfies it perfectly -- 76 chunks, 76 outcomes, 76
# logged failures, "V4 PASS". Six runs on scratch exited 0 that way, printed a report, and
# went on to a Stage B that reported "complete" over an empty candidate set.
#
# The ceiling is 20% and it is not a guess. Across the 53 Stage A runs on scratch the two
# populations do not overlap and are not close: every run that produced work failed at
# most 0.7% of its chunks (worst: 10 of 1,420), and every broken run failed 100% of them.
# 20% sits 28x above the worst real run and 5x below the best broken one, so it cannot
# fail a legitimate arm and cannot pass a dead one.
YIELD_FAILURE_CEILING = 0.20


def verify_yield(run_dir: Path) -> tuple[bool, str]:
    """Gate V16: the run actually extracted something.

    Returns ``(ok, message)``. Separate from V4 rather than folded into it because the
    two answer different questions and a caller may reasonably want V4's answer about a
    partial run -- but no caller should ever consolidate a run this one fails.
    """
    run_dir = Path(run_dir)
    outcomes = _rows(run_dir / "chunk_outcomes.jsonl")
    n = len(outcomes)
    if not n:
        return False, ("V16 FAIL: no chunk outcomes recorded at all, so the run did no "
                       "work. Nothing downstream of this is measuring the model.")

    n_failed = sum(1 for r in outcomes if r["outcome"] == "failure")
    n_cands = sum(int(r.get("n_candidates") or 0) for r in outcomes)
    rate = n_failed / n

    # The distinct diagnosis: a run can have a tolerable failure rate and still extract
    # nothing, if the model answered with well-formed empty arrays every time. That is a
    # prompt or model problem, not a plumbing one, and it must not reach Stage B either.
    if n_cands == 0:
        return False, (f"V16 FAIL: {n} chunks produced 0 candidates "
                       f"({n_failed} failed, {n - n_failed} parsed but returned nothing). "
                       f"There is nothing for Stage B to consolidate; consolidating it "
                       f"would report 'complete' over an empty set (defect #83). "
                       f"Read parse_failures.jsonl -- the first reason there is usually "
                       f"the whole story.")
    if rate > YIELD_FAILURE_CEILING:
        return False, (f"V16 FAIL: {n_failed} of {n} chunks failed ({rate:.1%}), above "
                       f"the {YIELD_FAILURE_CEILING:.0%} ceiling. No run that produced "
                       f"usable work has ever exceeded 0.7%, so this is a broken arm, "
                       f"not a hard corpus. {n_cands} candidates survived and they are "
                       f"not a sample of anything.")
    return True, (f"V16 PASS: {n_cands} candidates from {n} chunks, "
                  f"{n_failed} failures ({rate:.1%})")
