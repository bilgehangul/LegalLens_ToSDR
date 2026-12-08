"""Base pipeline with template method pattern.

All pipelines inherit from BasePipeline and implement generate_findings().
The run() method orchestrates: load_data -> chunk_documents -> generate_findings -> save_outputs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import tiktoken
from omegaconf import DictConfig, OmegaConf

from src.findings.quote_verifier import verify_quotes
from src.preprocessing.chunkers import get_chunker
from src.utils.corpus_health import check_text
from src.utils.schema import Chunk, Document, Finding

logger = logging.getLogger(__name__)


def _fmt_dur(seconds: float) -> str:
    """Format a duration in seconds as HH:MM:SS or MM:SS."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _strip_code_fences(text: str) -> str:
    """Extract the JSON array or object from LLM output.

    Handles: markdown fences, preamble prose, Python-style None/True/False.
    """
    text = text.strip()
    # Strip markdown code fences
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()
    # If the JSON hasn't started yet (model added preamble prose), find it
    for start_char in ("[", "{"):
        idx = text.find(start_char)
        if idx > 0:
            # Find last matching close bracket
            close = "]" if start_char == "[" else "}"
            last = text.rfind(close)
            if last > idx:
                text = text[idx:last + 1]
                break
    # Normalize Python-style literals that aren't valid JSON
    text = text.replace(": None", ": null").replace(":None", ":null")
    text = text.replace(": True", ": true").replace(":True", ":true")
    text = text.replace(": False", ": false").replace(":False", ":false")
    return text


# ----------------------------------------------------------------------
# Scraped-directory resolution
#
# Service names in the splits use spaces/apostrophes/dots; scraped dirs use
# underscores or hyphens.  These helpers are module level so offline analysis
# tooling can resolve services exactly the way ``load_data`` does.
# ----------------------------------------------------------------------


def normalize_service_name(name: str) -> str:
    """Normalize a service or directory name for fuzzy matching."""
    s = name.lower()
    s = re.sub(r"['\".+]", "", s)
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s.strip("_")


def build_scraped_index(scraped_dir: Path) -> dict[str, Path]:
    """Map normalized directory name -> directory path under *scraped_dir*."""
    index: dict[str, Path] = {}
    if scraped_dir.is_dir():
        for d in scraped_dir.iterdir():
            if d.is_dir():
                index[normalize_service_name(d.name)] = d
    return index


def find_scraped_dir(
    service_name: str,
    scraped_dir: Path,
    scraped_index: dict[str, Path],
) -> Path | None:
    """Resolve *service_name* to a scraped directory, or None if ambiguous.

    Tries exact match, then normalized match, then a unique
    prefix/suffix/substring match, e.g. "apple services" -> ``apple`` and
    "ynab. (you need a budget)" -> ``you_need_a_budget``.
    """
    exact = scraped_dir / service_name
    if exact.is_dir():
        return exact
    key = normalize_service_name(service_name)
    if key in scraped_index:
        return scraped_index[key]
    candidates = [p for k, p in scraped_index.items()
                  if k.startswith(key) or key.startswith(k)
                  or key.endswith(k) or k.endswith(key)]
    if len(candidates) == 1:
        return candidates[0]
    return None


class BasePipeline(ABC):
    """Abstract base class for all experiment pipelines.

    Subclasses must implement :meth:`generate_findings`.
    """

    def __init__(self, cfg: DictConfig, run_dir: Path, run_id: str) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_id = run_id

    # ------------------------------------------------------------------
    # Template method
    # ------------------------------------------------------------------

    def run(self) -> list[Finding]:
        """Execute the full pipeline: load -> chunk -> generate -> save."""
        logger.info("Pipeline run started: %s", self.run_id)

        docs = self.load_data()
        logger.info("Loaded %d documents", len(docs))

        chunks = self.chunk_documents(docs)
        services = {c.service_name for c in chunks}
        logger.info(
            "=== GENERATION PLAN: %d chunks across %d services ===",
            len(chunks), len(services),
        )
        for svc in sorted(services):
            svc_chunks = sum(1 for c in chunks if c.service_name == svc)
            logger.info("  service: %-40s  chunks: %d", svc, svc_chunks)

        self._validate_context_fit(chunks)

        findings = self.generate_findings(chunks)
        logger.info("Generated %d findings", len(findings))

        self.save_outputs(findings)
        logger.info("Outputs saved to %s", self.run_dir)

        return findings

    # ------------------------------------------------------------------
    # Shared steps
    # ------------------------------------------------------------------

    def load_data(self) -> list[Document]:
        """Load Documents from scraped policy files for services in the split.

        Steps:
        1. Read ``cfg.dataset.split_path`` to get the set of service names
           in the split (supports Parquet and JSONL).
        2. Scan ``cfg.dataset.scraped_docs_dir`` (default ``data/scraped``)
           for .txt files belonging to those services.
        3. Return Document objects built from the file contents.

        The split file is used only to know *which* services to evaluate —
        the pipeline analyses full scraped policy documents, not annotations.
        """
        split_path = Path(self.cfg.dataset.split_path)
        if not split_path.exists():
            raise FileNotFoundError(f"Dataset split not found: {split_path}")

        # ── Step 1: collect service names from the split ──────────────────
        service_names: set[str] = set()

        if split_path.suffix == ".parquet":
            import pyarrow.parquet as pq
            col_names = pq.read_schema(str(split_path)).names
            # Prefer service_name; fall back to source
            target_col = "service_name" if "service_name" in col_names else "source"
            table = pq.read_table(str(split_path), columns=[target_col])
            for val in table.column(target_col).to_pylist():
                if val:
                    service_names.add(str(val))
        elif split_path.suffix in (".jsonl", ".json"):
            with open(split_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    val = rec.get("service_name") or rec.get("source")
                    if val:
                        service_names.add(str(val))
        else:
            raise ValueError(f"Unsupported split format: {split_path.suffix}")

        service_names = {s for s in service_names if s}
        if not service_names:
            raise ValueError(f"No service names found in split: {split_path}")

        # ── Step 2: load scraped .txt files for those services ────────────
        scraped_dir = Path(
            OmegaConf.select(self.cfg, "dataset.scraped_docs_dir",
                             default="data/scraped")
        )

        # Build a normalized lookup table of existing scraped directories.
        scraped_index = build_scraped_index(scraped_dir)

        docs: list[Document] = []
        missing: list[str] = []
        unusable: list[str] = []

        for service_name in sorted(service_names):
            service_dir = find_scraped_dir(service_name, scraped_dir, scraped_index)
            if service_dir is None:
                missing.append(service_name)
                continue
            for txt_file in sorted(service_dir.glob("*.txt")):
                raw_text = txt_file.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if not raw_text:
                    continue
                # Not every .txt under data/scraped/ is text. Two are raw PDF binaries
                # saved with a .txt extension -- one of them for a service in the
                # seed-42 test set -- and v1 chunked those bytes and fed them to models
                # as a legal document. See src/utils/corpus_health.py.
                verdict = check_text(raw_text)
                if not verdict.ok:
                    unusable.append(
                        f"{txt_file.parent.name}/{txt_file.stem} "
                        f"[{verdict.reason}: {verdict.detail}]"
                    )
                    continue
                stem = txt_file.stem          # e.g. "privacy_policy"
                document_type = stem.replace("-", "_")
                doc_id = f"{service_name}_{stem}"
                mtime = datetime.fromtimestamp(
                    txt_file.stat().st_mtime, tz=timezone.utc
                ).isoformat()
                docs.append(Document(
                    doc_id=doc_id,
                    service_name=service_name,
                    document_type=document_type,
                    source=str(txt_file),
                    raw_text=raw_text,
                    sections=[],
                    ingested_at=mtime,
                ))

        if missing:
            logger.warning(
                "No scraped directory for %d service(s): %s",
                len(missing), missing[:10],
            )
        if unusable:
            logger.warning(
                "Skipped %d unusable scraped file(s): %s",
                len(unusable), unusable,
            )

        # ── Optional limit ────────────────────────────────────────────────
        limit = OmegaConf.select(self.cfg, "dataset.limit", default=None)
        if limit is not None:
            docs = docs[: int(limit)]

        if not docs:
            raise FileNotFoundError(
                f"No scraped documents found for services in {split_path}. "
                f"Checked: {scraped_dir}"
            )

        logger.info(
            "Loaded %d documents for %d services from %s",
            len(docs), len(service_names) - len(missing), scraped_dir,
        )
        return docs

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Chunk all documents using the configured chunking strategy."""
        from omegaconf import OmegaConf
        chunking_cfg = OmegaConf.to_container(self.cfg.chunking, resolve=True)
        strategy = chunking_cfg.pop("strategy")
        chunker = get_chunker(strategy, **chunking_cfg)

        all_chunks: list[Chunk] = []
        for doc in docs:
            doc_chunks = chunker.chunk(doc)
            all_chunks.extend(doc_chunks)

        return all_chunks

    def save_outputs(self, findings: list[Finding]) -> None:
        """Write predictions.jsonl to run_dir and update status.

        When called after _run_chunks_with_progress, predictions.jsonl already
        exists and this just updates the status file (no double-write).
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = self.run_dir / "predictions.jsonl"
        if not predictions_path.exists():
            with open(predictions_path, "w") as f:
                for finding in findings:
                    f.write(finding.model_dump_json() + "\n")
        self._write_status(f"completed: {len(findings)} findings")
        logger.info("Wrote %d findings to %s", len(findings), predictions_path)

    def _write_status(self, message: str) -> None:
        """Overwrite status.txt with *message* for live progress monitoring."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "status.txt").write_text(message + "\n")

    def _run_chunks_with_progress(
        self,
        chunks: list[Chunk],
        generate_fn: Callable[[Chunk], list[Finding]],
        log_every: int = 5,
    ) -> list[Finding]:
        """Iterate chunks with incremental writes, ETA, and service tracking.

        Writes each prediction immediately to predictions.jsonl so progress is
        visible in real-time via ``wc -l predictions.jsonl``.  Logs a progress
        line every ``log_every`` chunks with elapsed time and ETA.

        Parameters
        ----------
        chunks:
            Full list of chunks to process.
        generate_fn:
            Callable that takes one Chunk and returns list[Finding].
        log_every:
            How often to emit a progress log line (default: every 5 chunks).
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = self.run_dir / "predictions.jsonl"
        total = len(chunks)
        total_services = len({c.service_name for c in chunks})
        findings: list[Finding] = []
        covered_services: set[str] = set()
        failures = 0
        start_time = time.time()

        with open(predictions_path, "w") as pred_f:
            for i, chunk in enumerate(chunks, 1):
                chunk_findings = generate_fn(chunk)
                if not chunk_findings:
                    failures += 1
                for f in chunk_findings:
                    pred_f.write(f.model_dump_json() + "\n")
                pred_f.flush()
                findings.extend(chunk_findings)
                covered_services.add(chunk.service_name)

                if i % log_every == 0 or i == total:
                    elapsed = time.time() - start_time
                    rate = i / elapsed if elapsed > 0 else 0
                    eta = (total - i) / rate if rate > 0 else 0
                    logger.info(
                        "Progress %d/%d chunks | %d/%d services | "
                        "%d findings | %d failures | "
                        "elapsed %s | ETA %s",
                        i, total,
                        len(covered_services), total_services,
                        len(findings), failures,
                        _fmt_dur(elapsed), _fmt_dur(eta),
                    )
                    self._write_status(
                        f"running: {i}/{total} chunks | "
                        f"{len(covered_services)}/{total_services} services | "
                        f"{len(findings)} findings | {failures} failures | "
                        f"ETA {_fmt_dur(eta)}"
                    )

        return findings

    # ------------------------------------------------------------------
    # Response parsing (shared; subclasses may override)
    # ------------------------------------------------------------------

    def _parse_response(
        self, chunk: Chunk, response: str
    ) -> list[Finding]:
        """Parse model response JSON into Finding objects.

        On parse failure: retry once with repair prompt, then log and skip.
        Captures err_msg before the except block exits to avoid UnboundLocalError.
        """
        try:
            return self._extract_findings(chunk, response)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            err_msg = str(e)  # capture before Python 3 deletes 'e'
            logger.warning("Parse failure (attempt 1): %s", err_msg)

        # Retry with repair prompt using err_msg (NOT e, which is unbound here)
        repair_prompt = (
            f"The following JSON response had an error: {err_msg}\n\n"
            f"Original response:\n{response}\n\n"
            f"Please output a corrected JSON array of findings."
        )
        try:
            repaired = self.model.generate(repair_prompt)
            return self._extract_findings(chunk, repaired)
        except (json.JSONDecodeError, KeyError, ValueError) as e2:
            logger.warning("Parse failure (attempt 2): %s", e2)
            self._log_parse_failure(chunk, response, str(e2))
            return []

    def _extract_findings(
        self, chunk: Chunk, response: str
    ) -> list[Finding]:
        """Extract Finding objects from a JSON response string.

        Generates timestamp internally and sets pipeline from class name.
        Subclasses may override to accept additional parameters (e.g. timestamp).
        """
        text = _strip_code_fences(response)

        # raw_decode stops at the first complete JSON value, ignoring trailing text
        try:
            data, _ = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            # Fall back to strict loads (will give a cleaner error message)
            data = json.loads(text)

        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            raise ValueError(f"Expected list, got {type(data).__name__}")

        findings: list[Finding] = []
        timestamp = datetime.now(timezone.utc).isoformat()
        # Use explicit _pipeline_name if set by subclass, else derive from class
        pipeline_name = getattr(self, "_pipeline_name", None)
        if not pipeline_name:
            pipeline_name = self.__class__.__name__.lower().replace("pipeline", "") or "base"

        for item in data:
            if not isinstance(item, dict):
                logger.warning("Skipping non-dict item in findings list: %r", item)
                continue
            finding = Finding(
                finding_id=f"f_{uuid.uuid4().hex[:12]}",
                doc_id=chunk.doc_id,
                service_name=self._get_service_name(chunk),
                document_type=self._get_document_type(chunk),
                title=item["title"],
                topic=item["topic"],
                judgment=item["judgment"],
                severity_score=item["severity_score"],
                explanation=item["explanation"],
                evidence_quote=item["evidence_quote"],
                pipeline=pipeline_name,
                model=self.cfg.model.name,
                chunking_strategy=chunk.chunking_strategy,
                prompt_version=Path(self.cfg.prompt.path).stem,
                run_id=self.run_id,
                timestamp=timestamp,
            )
            findings.append(finding)

        return self._verify_quotes(findings, chunk)

    def _verify_quotes(
        self, findings: list[Finding], chunk: Chunk
    ) -> list[Finding]:
        """Populate ``quote_verified`` by matching quotes against *chunk*.

        The chunk text is the exact source the model was shown, so this asks
        the only meaningful question: did the model quote what it was given?
        Set ``findings.verify_quotes=false`` in the config to skip, or
        ``findings.quote_threshold`` to change the fuzzy-match cutoff.
        """
        if not OmegaConf.select(self.cfg, "findings.verify_quotes", default=True):
            return findings
        threshold = float(
            OmegaConf.select(self.cfg, "findings.quote_threshold", default=85.0)
        )
        return verify_quotes(findings, chunk.text, threshold=threshold)

    def _get_service_name(self, chunk: Chunk) -> str:
        return chunk.service_name

    def _get_document_type(self, chunk: Chunk) -> str:
        return chunk.document_type

    # Gemini's HTTP API rejects request bodies over ~120k chars regardless of token limit.
    _GEMINI_CHAR_LIMIT = 100_000

    def _validate_context_fit(self, chunks: list[Chunk]) -> None:
        """Sanitize and truncate chunks to fit within the model context window.

        1. Strips control characters (causes API 400 errors on some providers).
        2. Truncates by token count to 80% of the model context window.
        3. For Gemini, also caps by character count due to HTTP body size limits.
        """
        if not chunks:
            return
        _ctrl = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
        max_context = self.cfg.model.max_context_tokens
        overhead = self.cfg.model.prompt_overhead_tokens
        max_tokens = int(0.8 * max_context) - overhead
        is_gemini = str(getattr(self.cfg.model, "provider", "")).lower() == "gemini"
        enc = tiktoken.get_encoding("cl100k_base")
        for chunk in chunks:
            # Strip control characters
            clean = _ctrl.sub('', chunk.text)
            if len(clean) != len(chunk.text):
                chunk.text = clean
            # Token truncation
            tokens = enc.encode(chunk.text)
            if len(tokens) > max_tokens:
                logger.warning(
                    "Chunk %s exceeds context limit (%d > %d tokens) — truncating.",
                    chunk.chunk_id, len(tokens), max_tokens,
                )
                chunk.text = enc.decode(tokens[:max_tokens])
            # Gemini character cap
            if is_gemini and len(chunk.text) > self._GEMINI_CHAR_LIMIT:
                logger.warning(
                    "Chunk %s exceeds Gemini char limit (%d > %d) — truncating.",
                    chunk.chunk_id, len(chunk.text), self._GEMINI_CHAR_LIMIT,
                )
                chunk.text = chunk.text[:self._GEMINI_CHAR_LIMIT]

    def _log_parse_failure(
        self, chunk: Chunk, response: str, error: str
    ) -> None:
        """Log a parse failure to parse_failures.jsonl."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        failures_path = self.run_dir / "parse_failures.jsonl"
        entry = {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "error": error,
            "response_preview": response[:500],
        }
        with open(failures_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    # ------------------------------------------------------------------
    # Concurrency helpers (called by subclasses' generate_findings)
    # ------------------------------------------------------------------

    async def _generate_findings_async(
        self,
        prompt_chunk_pairs: list[tuple[str, Chunk]],
        max_concurrent: int = 5,
    ) -> list[Finding]:
        """Process prompt-chunk pairs concurrently, writing each result immediately.

        Uses asyncio.Semaphore to bound concurrency. As each coroutine finishes,
        its findings are written to predictions.jsonl and status.txt is updated,
        so progress is visible in real-time even for concurrent API calls.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = self.run_dir / "predictions.jsonl"
        total = len(prompt_chunk_pairs)
        total_services = len({c.service_name for _, c in prompt_chunk_pairs})
        sem = asyncio.Semaphore(max_concurrent)
        completed = 0
        covered_services: set[str] = set()
        all_findings: list[Finding] = []
        failures = 0
        start_time = time.time()

        pred_f = open(predictions_path, "w")

        async def process(prompt: str, chunk: Chunk) -> list[Finding]:
            nonlocal completed, failures
            async with sem:
                response = await self.model.generate_async(prompt)
                chunk_findings = self._parse_response(chunk, response)
                if not chunk_findings:
                    failures += 1
                for f in chunk_findings:
                    pred_f.write(f.model_dump_json() + "\n")
                pred_f.flush()
                covered_services.add(chunk.service_name)
                all_findings.extend(chunk_findings)
                completed += 1
                if completed % 5 == 0 or completed == total:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total - completed) / rate if rate > 0 else 0
                    logger.info(
                        "Progress %d/%d chunks | %d/%d services | "
                        "%d findings | %d failures | elapsed %s | ETA %s",
                        completed, total,
                        len(covered_services), total_services,
                        len(all_findings), failures,
                        _fmt_dur(elapsed), _fmt_dur(eta),
                    )
                    self._write_status(
                        f"running: {completed}/{total} chunks | "
                        f"{len(covered_services)}/{total_services} services | "
                        f"{len(all_findings)} findings | {failures} failures | "
                        f"ETA {_fmt_dur(eta)}"
                    )
                return chunk_findings

        try:
            await asyncio.gather(*[process(p, c) for p, c in prompt_chunk_pairs])
        finally:
            pred_f.close()

        return all_findings

    def _generate_findings_batch(
        self,
        prompt_chunk_pairs: list[tuple[str, Chunk]],
        batch_size: int = 4,
    ) -> list[Finding]:
        """Process prompt-chunk pairs in batches via ``model.generate_batch``.

        Note: LocalLLM no longer implements generate_batch (removed in favour of
        the serial path). This method remains for model backends that do implement
        it (e.g. future vLLM batch endpoint). Writes predictions incrementally
        per batch for fault tolerance.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = self.run_dir / "predictions.jsonl"
        total = len(prompt_chunk_pairs)
        findings: list[Finding] = []
        start_time = time.time()

        with open(predictions_path, "w") as pred_f:
            for i in range(0, total, batch_size):
                batch = prompt_chunk_pairs[i : i + batch_size]
                prompts = [p for p, _ in batch]
                chunks = [c for _, c in batch]
                responses = self.model.generate_batch(prompts)
                for chunk, response in zip(chunks, responses):
                    batch_findings = self._parse_response(chunk, response)
                    for f in batch_findings:
                        pred_f.write(f.model_dump_json() + "\n")
                    findings.extend(batch_findings)
                pred_f.flush()
                done = min(i + batch_size, total)
                if done % (batch_size * 5) == 0 or done == total:
                    elapsed = time.time() - start_time
                    rate = done / elapsed if elapsed > 0 else 0
                    eta = (total - done) / rate if rate > 0 else 0
                    logger.info(
                        "Batch progress %d/%d chunks | %d findings | elapsed %s | ETA %s",
                        done, total, len(findings), _fmt_dur(elapsed), _fmt_dur(eta),
                    )
                    self._write_status(
                        f"running: {done}/{total} chunks | {len(findings)} findings | ETA {_fmt_dur(eta)}"
                    )
        return findings

    # ------------------------------------------------------------------
    # Abstract
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def model(self):
        """Model provider used for generation and parse-repair calls."""
        ...

    @abstractmethod
    def generate_findings(self, chunks: list[Chunk]) -> list[Finding]:
        """Generate findings from chunks. Subclasses must implement."""
        ...
