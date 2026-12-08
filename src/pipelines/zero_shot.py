"""Zero-shot pipeline with 7 prompting strategies.

Strategies: zero_shot, few_shot, cot, self_consistency, structured_output,
role, constitutional.

Self-consistency runs the model 5 times per chunk and aggregates by majority
vote on the judgment field.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from src.models.registry import get_model
from src.pipelines.base import BasePipeline
from src.utils.schema import Chunk, Finding

logger = logging.getLogger(__name__)

# Number of runs for self-consistency strategy
SELF_CONSISTENCY_N = 5

# JSON output format description inserted into prompts
OUTPUT_FORMAT = (
    'JSON array of objects with fields: "title" (str), "topic" (str), '
    '"judgment" ("good"|"bad"|"neutral"|"blocker"), "severity_score" (int 0-100), '
    '"explanation" (str), "evidence_quote" (str verbatim from text).'
)


class ZeroShotPipeline(BasePipeline):
    """Zero-shot analysis pipeline with multiple prompting strategies."""

    _pipeline_name = "zero_shot"

    def __init__(self, cfg: DictConfig, run_dir: Path, run_id: str) -> None:
        super().__init__(cfg, run_dir, run_id)
        self._prompt_template: str | None = None
        self._model = None
        self._embedder = None

    # ------------------------------------------------------------------
    # Prompt loading
    # ------------------------------------------------------------------

    @property
    def prompt_template(self) -> str:
        """Lazily load the prompt template from cfg.prompt.path."""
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
    def embedder(self):
        """Lazily initialize the Embedder singleton."""
        if self._embedder is None:
            from src.rag_utils.embedder import Embedder
            self._embedder = Embedder.get_or_create()
        return self._embedder

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate_findings(self, chunks: list[Chunk]) -> list[Finding]:
        """Generate findings from chunks using the configured prompting strategy.

        Dispatch order (for non-self_consistency strategies):
        1. ``model.generate_async`` present -> async bounded-concurrency path
           (API models: OpenAI, Anthropic, Gemini, vLLM)
        2. ``model.generate_batch`` present -> batched GPU-inference path
        3. Neither -> serial path with incremental writes + ETA

        Self-consistency always runs serially because each chunk needs N
        independent model calls for majority voting.

        All paths write predictions incrementally and update status.txt so
        progress is visible in real-time via ``wc -l predictions.jsonl`` or
        ``cat status.txt``.
        """
        strategy = self.cfg.prompting.strategy

        # Self-consistency: serial, N runs per chunk for majority vote
        if strategy == "self_consistency":
            def _sc_fn(chunk: Chunk) -> list[Finding]:
                prompt = self._format_prompt(chunk)
                return self._self_consistency(chunk, prompt)
            return self._run_chunks_with_progress(chunks, _sc_fn)

        # Async path: API models and vLLM — concurrent requests, incremental writes
        if hasattr(self.model, "generate_async") and inspect.iscoroutinefunction(
            self.model.generate_async
        ):
            max_concurrent = self.cfg.model.get("max_concurrent", 5)
            return asyncio.run(
                self._generate_findings_async(
                    [(self._format_prompt(c), c) for c in chunks], max_concurrent
                )
            )

        # Batch path — _generate_findings_batch handles incremental writes
        if hasattr(self.model, "generate_batch"):
            batch_size = self.cfg.model.get("batch_size", 4)
            findings = self._generate_findings_batch(
                [(self._format_prompt(c), c) for c in chunks], batch_size
            )
            self._write_status(f"completed: {len(findings)} findings")
            return findings

        # Serial path: incremental writes + live ETA
        def _serial_fn(chunk: Chunk) -> list[Finding]:
            response = self.model.generate(self._format_prompt(chunk))
            return self._parse_response(chunk, response)
        return self._run_chunks_with_progress(chunks, _serial_fn)

    def _format_prompt(self, chunk: Chunk) -> str:
        """Format the prompt template with chunk text and output format."""
        return self.prompt_template.format(
            chunk_text=chunk.text,
            output_format=OUTPUT_FORMAT,
        )

    def _single_generation(
        self, chunk: Chunk, prompt: str
    ) -> list[Finding]:
        """Run model once and parse findings."""
        response = self.model.generate(prompt)
        return self._parse_response(chunk, response)

    def _self_consistency(
        self, chunk: Chunk, prompt: str
    ) -> list[Finding]:
        """Run model N times, aggregate by semantic majority vote on judgment."""
        n = self.cfg.prompting.get("self_consistency_n", SELF_CONSISTENCY_N)
        all_runs: list[list[Finding]] = []

        for _ in range(n):
            response = self.model.generate(prompt)
            run_findings = self._parse_response(chunk, response)
            all_runs.append(run_findings)

        return self._semantic_majority_vote(all_runs, n)

    def _semantic_majority_vote(
        self,
        all_runs: list[list[Finding]],
        n_runs: int,
        sim_threshold: float = 0.85,
    ) -> list[Finding]:
        """Cluster findings across runs by embedding similarity, keep >50% majority.

        Findings are grouped by cosine similarity of their title embeddings.
        Only clusters with more than n_runs/2 members are kept. The majority
        judgment within each cluster is selected for the result finding.
        """
        all_findings = [f for run in all_runs for f in run]
        if not all_findings:
            return []

        titles = [f.title for f in all_findings]
        embeddings = self.embedder.encode(titles)  # (N, dim) normalized vectors

        # Greedy clustering: assign each finding to first cluster with sim >= threshold
        clusters: list[list[int]] = []
        cluster_reps: list[int] = []
        for i in range(len(all_findings)):
            assigned = False
            for ci, rep in enumerate(cluster_reps):
                sim = float(np.dot(embeddings[i], embeddings[rep]))
                if sim >= sim_threshold:
                    clusters[ci].append(i)
                    assigned = True
                    break
            if not assigned:
                clusters.append([i])
                cluster_reps.append(i)

        majority_threshold = n_runs / 2  # >50% means strictly greater
        result: list[Finding] = []
        for cluster_indices in clusters:
            if len(cluster_indices) <= majority_threshold:
                continue
            cluster_findings = [all_findings[i] for i in cluster_indices]
            judgment_counts = Counter(f.judgment for f in cluster_findings)
            majority_judgment = judgment_counts.most_common(1)[0][0]
            # Return the representative finding (first matching majority judgment)
            for f in cluster_findings:
                if f.judgment == majority_judgment:
                    result.append(f)
                    break

        return result

    # _parse_response, _extract_findings, _log_parse_failure,
    # _get_service_name, _get_document_type are inherited from BasePipeline.
    # BasePipeline._extract_findings uses self._pipeline_name = "zero_shot".
