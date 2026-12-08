"""RAG pipeline — retrieval-augmented generation for legal document analysis.

Extends BasePipeline to add a retrieval step between chunking and generation.
For each chunk, retrieves relevant findings from a knowledge base and injects
them as context into the prompt before LLM generation.

Supports all 6 retrieval modes: dense, bm25, hybrid, hybrid_rerank, hyde, multi_query.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import DictConfig

from src.models.registry import get_model
from src.pipelines.base import BasePipeline, _strip_code_fences
from src.rag_utils.index_builder import load_index
from src.rag_utils.retriever import retrieve
from src.utils.schema import Chunk, Finding

logger = logging.getLogger(__name__)


class RAGPipeline(BasePipeline):
    """Retrieval-augmented generation pipeline.

    For each document chunk:
    1. Retrieve relevant findings from the knowledge base.
    2. Format retrieved results as context in the prompt.
    3. Call the LLM with the enriched prompt.
    4. Parse output into Finding objects with retrieval metadata.
    """

    _pipeline_name = "rag"

    def __init__(self, cfg: DictConfig, run_dir: Path, run_id: str) -> None:
        super().__init__(cfg, run_dir, run_id)
        self._prompt_template: str | None = None
        self._model = None
        self._index_data = None
        self._embedder = None
        self._reranker = None

    # ------------------------------------------------------------------
    # Lazy initialization
    # ------------------------------------------------------------------

    @property
    def prompt_template(self) -> str:
        """Lazily load the RAG prompt template."""
        if self._prompt_template is None:
            path = Path(self.cfg.prompt.path)
            self._prompt_template = path.read_text(encoding="utf-8")
        return self._prompt_template

    @property
    def model(self):
        """Lazily initialize the model provider."""
        if self._model is None:
            from omegaconf import OmegaConf
            model_cfg = OmegaConf.to_container(self.cfg.model, resolve=True)
            self._model = get_model(model_cfg)
        return self._model

    @property
    def index_data(self):
        """Lazily load the FAISS + BM25 index."""
        if self._index_data is None:
            kb_name = self.cfg.retrieval.kb_name
            data_dir = Path(self.cfg.retrieval.get("data_dir", "data"))
            self._index_data = load_index(kb_name, data_dir)
        return self._index_data

    @property
    def embedder(self):
        """Lazily create the embedder for dense retrieval."""
        if self._embedder is None:
            from src.rag_utils.embedder import Embedder
            self._embedder = Embedder.get_or_create(self.embedding_config)
        return self._embedder

    @property
    def reranker(self):
        """Lazily load cross-encoder reranker (only for hybrid_rerank mode)."""
        if self._reranker is None and self.retrieval_mode == "hybrid_rerank":
            from sentence_transformers import CrossEncoder
            reranker_model = self.cfg.retrieval.get(
                "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            self._reranker = CrossEncoder(reranker_model)
        return self._reranker

    @property
    def retrieval_mode(self) -> str:
        """Return the configured retrieval mode."""
        return self.cfg.retrieval.mode

    @property
    def top_k(self) -> int:
        """Return the configured top_k for retrieval."""
        return self.cfg.retrieval.get("top_k", 10)

    @property
    def embedding_config(self) -> str:
        """Return embedder YAML path used for query embeddings."""
        return self.cfg.retrieval.get("embedding_config", "configs/embedding/minilm.yaml")

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate_findings(self, chunks: list[Chunk]) -> list[Finding]:
        """Generate findings with retrieval-augmented context.

        For non-async models: serial retrieve-then-generate per chunk.
        For models with ``generate_async``: async bounded-concurrency path
        where each chunk's full retrieve+generate is an independent coroutine.
        """
        mode = self.retrieval_mode
        timestamp = datetime.now(timezone.utc).isoformat()

        if hasattr(self.model, "generate_async") and inspect.iscoroutinefunction(
            self.model.generate_async
        ):
            max_concurrent = self.cfg.model.get("max_concurrent", 5)
            return asyncio.run(
                self._generate_findings_rag_async(chunks, mode, timestamp, max_concurrent)
            )

        # Serial path with incremental writes + ETA
        def _rag_fn(chunk: Chunk) -> list[Finding]:
            retrieved = retrieve(
                query=chunk.text,
                mode=mode,
                index_data=self.index_data,
                embedder=self.embedder,
                top_k=self.top_k,
                model=self.model,
                reranker=self.reranker,
            )
            context_str = self._format_retrieved_context(retrieved)
            prompt = (self.prompt_template
                      .replace("{retrieved_context}", context_str)
                      .replace("{chunk_text}", chunk.text))
            response = self.model.generate(prompt)
            chunk_findings = self._parse_response(chunk, response, timestamp)
            retrieved_ids = [r["finding_id"] for r in retrieved if "finding_id" in r]
            for finding in chunk_findings:
                finding.retrieval_method = mode
                finding.retrieved_cases = retrieved_ids
            return chunk_findings

        return self._run_chunks_with_progress(chunks, _rag_fn)

    async def _generate_findings_rag_async(
        self,
        chunks: list[Chunk],
        mode: str,
        timestamp: str,
        max_concurrent: int,
    ) -> list[Finding]:
        """Async path: retrieve + generate for each chunk concurrently.

        Each chunk's retrieve+generate is independent (different context), so
        the full operation is wrapped in a semaphore-bounded coroutine.
        Retrieval is synchronous inside each coroutine since the FAISS/BM25
        index is not async-capable.
        """
        sem = asyncio.Semaphore(max_concurrent)

        async def process_chunk(chunk: Chunk) -> list[Finding]:
            async with sem:
                # Retrieval is synchronous + CPU-bound. Run it in a worker
                # thread so it does NOT block the event loop — otherwise each
                # serial retrieval drains the in-flight generations and vLLM
                # alternates burst→idle (≈5x slower). Offloading keeps all
                # `max_concurrent` generations continuously in flight.
                retrieved = await asyncio.to_thread(
                    retrieve,
                    query=chunk.text,
                    mode=mode,
                    index_data=self.index_data,
                    embedder=self.embedder,
                    top_k=self.top_k,
                    model=self.model,
                    reranker=self.reranker,
                )
                context_str = self._format_retrieved_context(retrieved)
                prompt = (self.prompt_template
                          .replace("{retrieved_context}", context_str)
                          .replace("{chunk_text}", chunk.text))
                response = await self.model.generate_async(prompt)
                chunk_findings = self._parse_response(chunk, response, timestamp)
                retrieved_ids = [
                    r["finding_id"] for r in retrieved if "finding_id" in r
                ]
                for finding in chunk_findings:
                    finding.retrieval_method = mode
                    finding.retrieved_cases = retrieved_ids
                return chunk_findings

        results = await asyncio.gather(*[process_chunk(c) for c in chunks])
        return [f for findings in results for f in findings]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _format_retrieved_context(self, retrieved: list[dict]) -> str:
        """Format retrieved entries as a readable context string."""
        if not retrieved:
            return "No relevant reference findings found."

        parts = []
        for i, entry in enumerate(retrieved, 1):
            title = entry.get("title", "Untitled")
            text = entry.get("text", entry.get("explanation", ""))
            parts.append(f"{i}. {title}: {text}")

        return "\n".join(parts)

    def _parse_response(
        self, chunk: Chunk, response: str, timestamp: str
    ) -> list[Finding]:
        """Parse model response JSON into Finding objects.

        Overrides BasePipeline._parse_response to accept and thread through
        the timestamp parameter (shared across all findings in one
        generate_findings() call).

        On parse failure: retry once with repair prompt, then log and skip.
        """
        try:
            return self._extract_findings(chunk, response, timestamp)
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
            return self._extract_findings(chunk, repaired, timestamp)
        except (json.JSONDecodeError, KeyError, ValueError) as e2:
            logger.warning("Parse failure (attempt 2): %s", e2)
            self._log_parse_failure(chunk, response, str(e2))
            return []

    def _extract_findings(
        self, chunk: Chunk, response: str, timestamp: str
    ) -> list[Finding]:
        """Extract Finding objects from a JSON response string.

        Overrides BasePipeline._extract_findings to accept a caller-supplied
        timestamp (so all findings in one generate_findings() batch share the
        same timestamp) and to set pipeline="rag".
        """
        text = _strip_code_fences(response)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            if "Extra data" not in str(e):
                raise
            # Model generated multiple JSON arrays (one per retrieved passage).
            # Decode sequentially and merge into a flat list.
            decoder = json.JSONDecoder()
            data = []
            pos = 0
            text = text.strip()
            while pos < len(text):
                val, pos = decoder.raw_decode(text, pos)
                if isinstance(val, list):
                    data.extend(val)
                elif isinstance(val, dict):
                    data.append(val)
                while pos < len(text) and text[pos] in " \n\t\r,":
                    pos += 1

        if isinstance(data, dict):
            data = [data]

        if not isinstance(data, list):
            raise ValueError(f"Expected list, got {type(data).__name__}")

        findings: list[Finding] = []

        for item in data:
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
                pipeline="rag",
                model=self.cfg.model.name,
                chunking_strategy=chunk.chunking_strategy,
                prompt_version=Path(self.cfg.prompt.path).stem,
                run_id=self.run_id,
                timestamp=timestamp,
            )
            findings.append(finding)

        return self._verify_quotes(findings, chunk)

    # _get_service_name, _get_document_type, _log_parse_failure,
    # _verify_quotes are inherited from BasePipeline.
