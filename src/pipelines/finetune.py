"""Fine-tuning pipeline for training and inference with adapted models.

Supports two modes controlled by ``cfg.finetune.mode``:
- ``train``: Run fine-tuning via ``src.training.trainer.train()``.
- ``inference``: Load base model + PEFT adapter, generate findings.

Classes:
    FineTunePipeline: Pipeline for fine-tuning and inference with adapted models.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.pipelines.base import BasePipeline, _strip_code_fences
from src.training.checkpoint import handle_training_failure
from src.training.trainer import train
from src.utils.schema import Chunk, Finding

logger = logging.getLogger(__name__)

# JSON output format description
OUTPUT_FORMAT = (
    'JSON array of objects with fields: "title" (str), "topic" (str), '
    '"judgment" ("good"|"bad"|"neutral"|"blocker"), "severity_score" (int 0-100), '
    '"explanation" (str), "evidence_quote" (str verbatim from text).'
)


class FineTunePipeline(BasePipeline):
    """Fine-tuning pipeline: train an adapter or run inference with one.

    When ``cfg.finetune.mode == "train"``, delegates to the training
    infrastructure.  When ``cfg.finetune.mode == "inference"``, loads a
    PEFT adapter and generates findings like :class:`ZeroShotPipeline`.
    """

    _pipeline_name = "finetune"

    def __init__(self, cfg: DictConfig, run_dir: Path, run_id: str) -> None:
        super().__init__(cfg, run_dir, run_id)
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def model(self):
        """FineTunePipeline uses _generate() directly, not a ModelProvider."""
        raise NotImplementedError(
            "FineTunePipeline handles generation via _generate(); "
            "model provider protocol is not used."
        )

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> list[Finding]:
        """Execute fine-tune pipeline in train or inference mode."""
        mode = self.cfg.finetune.mode

        if mode == "train":
            return self._run_train()
        elif mode in ("inference", "vllm_inference"):
            return super().run()  # uses template method -> generate_findings
        else:
            raise ValueError(
                f"Unknown finetune mode: '{mode}'. "
                "Supported: train, inference, vllm_inference."
            )

    # ------------------------------------------------------------------
    # Training mode
    # ------------------------------------------------------------------

    def _run_train(self) -> list[Finding]:
        """Run fine-tuning, handling failures gracefully."""
        logger.info("Starting fine-tune training run: %s", self.run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        try:
            adapter_path = train(self.cfg, self.run_dir)
            logger.info("Training complete. Adapter saved to: %s", adapter_path)

            # Write success status
            status_path = self.run_dir / "status.txt"
            status_path.write_text("completed\n")

        except Exception as exc:
            logger.error("Training failed: %s", exc)
            runs_csv = Path(self.cfg.get("tracking", {}).get(
                "runs_csv", "experiments/runs.csv"
            ))
            handle_training_failure(self.run_dir, runs_csv, self.run_id, exc)
            raise

        return []  # Training mode produces no findings

    # ------------------------------------------------------------------
    # Inference mode
    # ------------------------------------------------------------------

    def _load_inference_model(self) -> None:
        """Load the fine-tuned model for inference, as base+adapter or merged.

        This docstring used to assert that QLoRA models "must" be loaded in 4-bit
        at inference and that bfloat16 "gives degraded outputs". That was never
        measured, and when it finally was (Gemma-4 e4b, same adapter and chunks,
        precision the only variable) bf16 parsed strictly better: 20 findings and
        0 parse failures against 4-bit's 18 and 2. Do not reinstate the claim
        without a run behind it -- it propagated into docs/DESIGN.md 5.5 and
        shaped the whole Gemma-4 inference protocol before anyone checked it.

        What the same experiment *did* show is that base precision shifts the
        judgment distribution outright (neutral 39% -> 10%, and a `blocker` class
        that 4-bit never emitted). So precision is not a free knob: it has to
        match across any arms being compared, which for this project means bf16,
        because that is what the Gemma-3 arm ran.

        Leaving ``finetune.adapter_path`` unset serves ``model_name_or_path``
        directly, for a model that already has the adapter merged in. That
        matters for speed, not just tidiness: with a live PEFT wrapper every
        decoded token pays two extra small matmuls per adapted module, and
        Gemma-4 adapts 258 (e4b) or 410 (31b) of them. At batch 1 the GPU is
        latency-bound, so this overhead dominates — measured 9.4 tok/s flat on
        e4b whether the prompt was 1.3k or 6k tokens, i.e. independent of
        context, which is the signature of fixed per-token cost. Merging also
        makes the Gemma-4 arm match what the Gemma-3 arm actually did (merged
        bf16 weights, differing only in vLLM serving).
        """
        if self._model is not None:
            return

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from omegaconf import OmegaConf

        model_name = self.cfg.training.model_name_or_path
        adapter_path = OmegaConf.select(self.cfg, "finetune.adapter_path", default=None)
        # "none"/"" are what a CLI override looks like when someone means "no
        # adapter"; OmegaConf will not turn either into None on its own.
        if isinstance(adapter_path, str) and adapter_path.strip().lower() in ("", "none", "null"):
            adapter_path = None
        offline = getattr(self.cfg, "offline", False)

        quantization = OmegaConf.select(self.cfg, "model.quantization", default=None)
        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "attn_implementation": "sdpa",
        }
        if offline:
            model_kwargs["local_files_only"] = True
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

        # Report the precision actually requested. This line used to say
        # "bfloat16" unconditionally, including on 4-bit runs, so the logs
        # asserted the opposite of what the job was doing.
        logger.info(
            "Loading model (%s): %s",
            "4-bit NF4" if quantization == "4bit" else "bfloat16",
            model_name,
        )
        base_model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

        if adapter_path:
            logger.info("Loading adapter from: %s", adapter_path)
            self._model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            logger.info("No adapter path set — serving %s as an already-merged model", model_name)
            self._model = base_model
        self._model.eval()

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=offline
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def generate_findings(self, chunks: list[Chunk]) -> list[Finding]:
        """Generate findings using the fine-tuned model.

        In ``vllm_inference`` mode the base model + adapter are served by a
        vLLM server running on this node; _generate routes to the completions API.
        In ``inference`` mode the model is loaded in-process via HuggingFace.
        Either way, uses _run_chunks_with_progress for incremental writes + ETA.
        """
        if self.cfg.finetune.mode != "vllm_inference":
            self._load_inference_model()

        def _fn(chunk: Chunk) -> list[Finding]:
            prompt = self._format_prompt(chunk)
            response = self._generate(prompt)
            return self._parse_response(chunk, response)

        return self._run_chunks_with_progress(chunks, _fn)


    def _format_prompt(self, chunk: Chunk) -> str:
        """Format inference prompt using the same template as SFT training.

        Training used one finding per example (single JSON object).
        Inference mirrors that: one finding per chunk call.

        Pre-fills an empty Gemma 4 thinking block (<|think|><|think|>) before
        the JSON opening brace so the base model skips its thinking phase and
        outputs the JSON directly.  The LoRA adapter was trained on non-thinking
        Alpaca format; the bypass makes inference speed consistent with training.
        """
        from src.training.data_prep import SFT_INSTRUCTION
        return (
            f"### Instruction:\n{SFT_INSTRUCTION}\n\n"
            f"### Input:\n{chunk.text}\n\n"
            f"### Response:\n<|think|><|think|>{{"
        )

    def _generate(self, prompt: str) -> str:
        """Generate text from prompt.

        Routes to vLLM completions API when mode is ``vllm_inference``,
        otherwise uses the in-process HuggingFace model.
        """
        if self.cfg.finetune.mode == "vllm_inference":
            return self._generate_via_vllm(prompt)
        # ── in-process HuggingFace path ───────────────────────────────────
        import torch
        from omegaconf import OmegaConf
        from transformers import StoppingCriteria, StoppingCriteriaList

        class _JsonDoneStop(StoppingCriteria):
            """Stop when the JSON object opened by the { in the prompt is closed.

            The prompt ends with ``### Response:\n{`` so the generated text
            never contains the opening ``{``.  We track depth starting at 1
            (for the prompt's ``{``) and stop when it reaches 0.
            """
            def __init__(self, tokenizer, prompt_len: int):
                self._tok = tokenizer
                self._plen = prompt_len
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                text = self._tok.decode(input_ids[0][self._plen:], skip_special_tokens=True)
                # Start at 1 because { is already in the prompt
                depth = 1 + sum(1 if c == "{" else -1 if c == "}" else 0 for c in text)
                return depth <= 0 and "}" in text and len(text.strip()) > 4

        device = next(self._model.parameters()).device
        # Match ZS context budget: ~4100 tiktoken ≈ 5000 Gemma tokens + ~100 prompt overhead
        max_input_len = int(
            OmegaConf.select(self.cfg, "model.max_input_tokens", default=None) or 6000
        )
        inputs = self._tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_input_len
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        # Use model config max_tokens; fall back to 1024 (enough for one JSON object)
        max_new_tokens = int(
            OmegaConf.select(self.cfg, "generation.max_new_tokens", default=None)
            or OmegaConf.select(self.cfg, "model.max_tokens", default=None)
            or 1024
        )
        temperature = float(OmegaConf.select(self.cfg, "generation.temperature", default=0.2))

        # Suppress <|think|> to keep the model out of thinking mode. Resolves to
        # an empty list for non-thinking tokenizers, where there is nothing to
        # suppress.
        think_token_str = getattr(self._tokenizer, "think_token", None)
        think_id = (
            self._tokenizer.convert_tokens_to_ids(think_token_str)
            if think_token_str else None
        )
        thinking_suppressed = (
            think_id is not None and think_id != self._tokenizer.unk_token_id
        )
        suppress = [think_id] if thinking_suppressed else []

        # _JsonDoneStop counts brace depth to detect JSON completion. It used to
        # be switched off for any tokenizer that had a think_token, on the
        # reasoning that Gemma-4 emits thinking before the JSON and brace
        # counting would fire early on a brace inside that thinking. But the two
        # conditions were exactly anti-correlated: the stop was disabled in
        # precisely the case where `suppress` above makes thinking unreachable in
        # the same generate() call, so there was never any thinking content for
        # it to trip over -- only an unbounded decode.
        #
        # The cost was not theoretical. With no stopping criterion every chunk
        # decodes to the full max_new_tokens (2048) long after the JSON object
        # closed. On the 20-chunk e4b smoke (job 9264247) that was ~130 s per
        # chunk, i.e. ~45 h for the 1,247-chunk seed-42 test split, to produce
        # ~200 tokens of useful output per chunk.
        #
        # One object per chunk is the right stopping rule here: the prompt ends
        # with `### Response:\n{`, so the model is completing a single finding.
        # This is also what the Gemma-3 arm did, via vLLM's `stop=["\n###"]`.
        stop_criteria = StoppingCriteriaList([_JsonDoneStop(self._tokenizer, input_len)])

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                suppress_tokens=suppress if suppress else None,
                do_sample=False,
                stopping_criteria=stop_criteria,
            )
        gen_s = time.perf_counter() - t0

        from src.models.local_models import _extract_post_think
        output_tokens = outputs[0][input_len:].tolist()
        # Decode throughput, per call. Without this the only observable is total
        # walltime, which cannot distinguish "generating far too many tokens"
        # from "generating a sane number of tokens far too slowly" -- and those
        # have opposite fixes. The 20-chunk e4b smokes cost ~130 s/chunk and
        # guessing between the two wasted a queue cycle.
        n_new = len(output_tokens)
        logger.info(
            "generate: in=%d tok  out=%d tok  %.1f s  %.1f tok/s%s",
            input_len, n_new, gen_s, n_new / gen_s if gen_s > 0 else 0.0,
            "  [hit max_new_tokens]" if n_new >= max_new_tokens else "",
        )
        response = _extract_post_think(self._tokenizer, output_tokens)
        if not response.startswith("{"):
            response = "{" + response
        return response

    def _generate_via_vllm(self, prompt: str) -> str:
        """Call the vLLM completions endpoint with the Alpaca-format prompt.

        Uses ``/v1/completions`` (not chat completions) so the server does NOT
        apply the IT model's chat template — matching the training format.
        """
        import openai
        from omegaconf import OmegaConf
        base_url = OmegaConf.select(
            self.cfg, "finetune.vllm_base_url", default="http://localhost:8000/v1"
        )
        max_new_tokens = int(
            OmegaConf.select(self.cfg, "generation.max_new_tokens", default=None)
            or OmegaConf.select(self.cfg, "model.max_tokens", default=None)
            or 1024
        )
        # temperature 0.0 to match zero-shot/RAG (deterministic) — was 0.2,
        # which made FT inference non-comparable to the other conditions.
        _temp = float(OmegaConf.select(self.cfg, "generation.temperature", default=0.0))
        client = openai.OpenAI(api_key="EMPTY", base_url=base_url, max_retries=3)
        try:
            response = client.completions.create(
                model="adapter",  # served-model-name of the merged model
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=_temp,
                stop=["\n###"],
            )
        except openai.BadRequestError as e:
            # Oversized chunk (a "paragraph" with no breaks can exceed the model
            # context). Skip it rather than aborting the whole run — recorded as a
            # parse failure downstream. Same tolerance the ZS path has.
            msg = str(e)
            if "maximum context length" in msg or "please reduce" in msg.lower():
                return ""
            raise
        text = response.choices[0].text or ""
        if not text.startswith("{"):
            text = "{" + text
        return text

    @staticmethod
    def _try_salvage_json(text: str) -> str:
        """Return the longest prefix of *text* that forms valid JSON, or original."""
        # If truncated mid-object, try closing at the last complete field boundary
        for end in range(len(text), 0, -1):
            if text[end - 1] == "}":
                candidate = text[:end]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue
        return text

    def _parse_response(
        self, chunk: Chunk, response: str
    ) -> list[Finding]:
        """Parse with salvage + repair retry."""
        # Attempt 1: direct parse
        try:
            return self._build_findings(chunk, response)
        except json.JSONDecodeError:
            # Try salvaging truncated JSON before giving up
            salvaged = self._try_salvage_json(response)
            if salvaged != response:
                try:
                    return self._build_findings(chunk, salvaged)
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass
        except (KeyError, ValueError):
            pass

        # Capture the error for the repair prompt
        try:
            self._build_findings(chunk, response)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            err_msg = str(e)
        else:
            err_msg = "unknown parse error"
        logger.warning("Parse failure (attempt 1): %s", err_msg)

        # Attempt 2: repair prompt — must be wrapped in Alpaca format so the model
        # receives it in the same format as training (raw strings cause empty output).
        repair_context = (
            f"The previous response was malformed JSON. Error: {err_msg}\n\n"
            f"Bad response:\n{response[:300]}\n\n"
            f"Rewrite as a valid JSON object with keys: "
            f"title, topic, judgment, severity_score, explanation, evidence_quote."
        )
        from src.training.data_prep import SFT_INSTRUCTION
        repair_prompt = (
            f"### Instruction:\n{SFT_INSTRUCTION}\n\n"
            f"### Input:\n{chunk.text[:500]}\n\n"
            f"### Context:\n{repair_context}\n\n"
            f"### Response:\n<|think|><|think|>{{"
        )
        try:
            repaired = self._generate(repair_prompt)
            return self._build_findings(chunk, repaired)
        except (json.JSONDecodeError, KeyError, ValueError) as e2:
            logger.warning("Parse failure (attempt 2): %s", e2)
            self._log_parse_failure(chunk, response, str(e2))
            return []

    _VALID_JUDGMENTS = {"good", "bad", "neutral", "blocker"}
    _JUDGMENT_KEYWORDS = {
        "good":    {"good", "positive", "benefit", "allow", "right", "protect",
                    "compliant", "low risk", "favorable", "transparent"},
        "bad":     {"bad", "negative", "risk", "restrict", "limit", "concern",
                    "high", "strict", "restricted", "non-compliant", "harmful",
                    "moderate", "excessive", "unclear"},
        "blocker": {"blocker", "illegal", "violat", "unacceptable", "prohibited",
                    "severe", "critical"},
    }

    def _normalize_judgment(self, value: str) -> str:
        v = str(value).lower().strip()
        if v in self._VALID_JUDGMENTS:
            return v
        for judgment, keywords in self._JUDGMENT_KEYWORDS.items():
            if any(kw in v for kw in keywords):
                return judgment
        return "neutral"

    def _build_findings(self, chunk: Chunk, response: str) -> list[Finding]:
        """Extract findings from JSON response string."""
        text = _strip_code_fences(response)

        data = json.loads(text)
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            raise ValueError(f"Expected list, got {type(data).__name__}")

        findings: list[Finding] = []
        timestamp = datetime.now(timezone.utc).isoformat()
        for item in data:
            # Skip non-dict array elements — weaker FT models sometimes emit a
            # malformed array like [{...}, 5] or [1, 2]; those items aren't findings.
            if not isinstance(item, dict):
                continue
            # explanation: prefer explicit field; fall back to any *_analysis field the
            # IT model generates instead, then to empty string.
            expl = item.get("explanation") or next(
                (v for k, v in item.items() if "analysis" in k or "description" in k), None
            ) or ""
            if isinstance(expl, dict):
                expl = expl.get("summary") or expl.get("text") or str(expl)

            finding = Finding(
                finding_id=f"f_{uuid.uuid4().hex[:12]}",
                doc_id=chunk.doc_id,
                service_name=chunk.service_name,
                document_type=chunk.document_type,
                title=item.get("title") or item.get("name") or "Untitled",
                topic=item.get("topic") or item.get("category") or "general",
                judgment=self._normalize_judgment(item.get("judgment") or "neutral"),
                severity_score=int(item.get("severity_score") or 50),
                explanation=str(expl),
                evidence_quote=item.get("evidence_quote") or item.get("quote") or "",
                pipeline=self._pipeline_name,
                model=self.cfg.training.model_name_or_path,
                chunking_strategy=chunk.chunking_strategy,
                prompt_version="finetune_v1",
                run_id=self.run_id,
                timestamp=timestamp,
            )
            findings.append(finding)
        return self._verify_quotes(findings, chunk)
