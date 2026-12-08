"""Stage B -- per-service consolidation of Stage A candidates into final findings.

Stage A works one ~700-token excerpt at a time and cannot see the service as a whole.
So it repeats itself wherever chunks overlap, it cannot tell that the arbitration clause
in the terms of service and the one quoted again in the FAQ are the same term, and it
writes titles that read as labels because it is answering about a fragment. Stage B
reads all of one service's candidates together and produces the finding set: merged,
pruned, re-scored with the whole picture in view, and rewritten as statements a reader
who has never seen the contract can understand.

The one rule that makes this auditable rather than a second guess at the document:
**every finding must descend from at least one candidate.** ``source_candidate_ids`` is
required, is checked against the candidate ids that were actually in the prompt, and a
finding citing an id that was not offered is dropped with the reason recorded. Without
that check a consolidation pass is free to write plausible findings about a service it
has only partially read, and nothing downstream could tell the difference.

Overflow. Large services exceed the context window. Three levels, chosen from the
measured token count and recorded in the run report so a service's level is never a
guess after the fact:

    level 0   one pass over all candidates
    level 1   whole topic groups packed into as few passes as fit, then a merge round
    level 2   as level 1, plus batching for any single topic too large for one pass

Levels 1 and 2 are strictly worse than level 0 -- a pass that cannot see every candidate
cannot merge across the ones it cannot see -- so the level is reported alongside the
findings rather than hidden. What they preserve is that a *topic* is never split, since
near-duplicates almost always share one; what they lose is merging across topics, which
the merge round then recovers by feeding round one's own findings back through the same
prompt. Only level 2 can emit the same clause twice, and only inside the topics it names
in its notes.

The budget these levels are measured against is ``max_input_tokens``, not the
architectural context window, and it is measured with the model's own tokenizer. Both of
those were wrong in the first implementation and the failure was silent: see
``StageBConsolidator.budget`` and ``_json_findings``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import tiktoken
from omegaconf import DictConfig, OmegaConf

from src.findings.quote_verifier import verify_quotes
from src.models.call_record import (ContextOverflowError, ResponseBlocked,
                                    generate_batch_with_meta, generate_with_meta,
                                    record_to_exception)
from src.models.registry import get_model
from src.utils.schema import SEVERITY_IN_JUDGMENT, Candidate, Finding

logger = logging.getLogger(__name__)


def _is_number(s: str) -> bool:
    """True for a bare score written into the judgment field, e.g. "75" (9 in the
    campaign). Those carry a severity and no polarity, same as the severity words."""
    try:
        float(s)
        return True
    except ValueError:
        return False

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)

# Where the next element of a findings array plausibly starts, used to step over an
# object that will not parse. Anchored on a line break so it does not match a ``{``
# sitting inside the string value that broke the object in the first place.
_NEXT_ELEMENT = re.compile(r"\n\s*\{")
_ENC = tiktoken.get_encoding("cl100k_base")

# cl100k is not Gemma's vocabulary. Measured over the ten pilot services it undercounts
# the Gemma tokenizer by 8.7-11.6%, consistently. The consolidator loads the model's own
# tokenizer when it can and only falls back to this factor when it cannot (API arms).
_FALLBACK_TOKENIZER_SLACK = 1.15

# Room for the chat template wrapper that LocalHFModel._format_prompt adds around the
# prompt, which is not in the string measured here.
PROMPT_BUDGET_FRACTION = 0.95
BATCH_CANDIDATES = 40          # level 2 batch size
MIN_TITLE_WORDS = 8

# A pass over ~250 candidates can legitimately emit 40 findings of ~130 tokens each.
# The first pilot allowed 2,048 and every array came back cut off; see _json_findings.
DEFAULT_MAX_OUTPUT_TOKENS = 8192

# Below this a pass is not worth splitting again: two candidates cannot be merged into
# fewer than one finding, and the salvage path keeps whatever the model did produce.
MIN_SPLIT_CANDIDATES = 6
MAX_SPLIT_DEPTH = 4            # 2^4 = a pack can shrink to 1/16 before we give up

# How many Stage B prompts go to the engine at once. See the batch_size property for why
# this is not Stage A's 128.
DEFAULT_BATCH_SIZE = 16

# THE MERGE ROUND RUNS AT MOST ONCE PER SERVICE, AND IS NEVER SUBDIVIDED.
#
# Both of the obvious ways to do more were built, measured, and removed, so the record is
# kept here rather than rediscovered. The merge prompt is the full consolidation prompt,
# and its remit includes DROPPING weak candidates -- so it is not idempotent, and it is
# destructive whenever it is applied to anything but a complete set in a single pass.
#
# 1. Cascading to further rounds (job 9350570, e2b, byte-identical candidates). Coverage
#    kept, measured as distinct candidates still cited by some finding:
#
#        rounds run   services   coverage kept
#            0            24        102.4%
#            1            16         87.0%   (1-vs-1 control keeps 86.3%, so this row
#                                             is run-to-run noise, not a cost)
#            2             5         41.1%
#            3             3         42.5%
#
#    1,263 candidates that had a finding ended with none; parents-per-finding FELL,
#    1.25 -> 1.14.
#
# 2. Subdividing an oversized merge into packs (job 9350674, e2b, whole-service):
#
#        merge not needed      33 svc   102.8%
#        merge in ONE pass     26 svc   102.8%
#        merge PACKED           2 svc    52.9%   (apple services 21%, unity 59%)
#
#    687 candidates orphaned, and that pair of services was the arm's entire 14.8%
#    coverage deficit.
#
# The trap both share: a shrinking finding count is equally consistent with deduplication
# and with deletion, so every guard phrased as "did this round make it smaller" is blind
# by construction. Both failures terminated, converged, and moved the counts the way a
# real dedup would. CANDIDATE COVERAGE is the discriminator -- a merge moves a candidate
# onto the surviving finding, only a deletion orphans it. Check it before changing
# anything here.
#
# What is kept from that work: the merge is skipped rather than subdivided when it
# overflows, and ``merge_rounds``/``merge_incomplete`` are report fields so a service
# carrying un-merged duplicates can be filtered instead of silently averaged in.

# The most of a pack either half may hold before the split counts as no progress. At
# 0.65 a pack still shrinks by a third in the worst allowed case, so the depth budget
# above buys a real reduction (0.65^4 = 0.18) rather than a nominal one. See _split_pack.
MAX_SPLIT_SHARE = 0.65


class _PackTooBig(Exception):
    """This pass asked the model for more than it could answer in one go.

    Not an error condition -- a signal to ``_pass`` that the pack should be halved and
    retried. Raised for a CUDA OOM and for an output cut off at the token ceiling,
    because the remedy for both is the same.
    """


def _is_oom(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory, without importing torch to find out.

    Stage B runs against API models too, where torch may not be installed, so this
    matches on the exception's name and message rather than on its type.
    """
    if type(exc).__name__ in {"OutOfMemoryError", "CudaOutOfMemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text


def _free_cuda_cache() -> None:
    """Return the failed allocation's reserved blocks before retrying.

    Without this the retry competes with the fragments of the attempt that just died,
    so a halved pack can OOM on memory that is free but unusable.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:            # no torch, no CUDA, or a driver that refuses -- fine
        pass


def _split_pack(cands: list[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
    """Halve a pack, keeping topic groups whole where that actually halves it.

    A topic that is split can have the same clause consolidated twice, once in each
    half, which is the one thing packing exists to prevent. So the seam is cut between
    topics by preference, and inside a topic only when cutting between them would not
    shrink the pack.

    That last clause is #64. Cutting only between topics leaves a dominant topic whole,
    and a pack that is mostly one topic then "splits" into itself plus a scrap. Measured
    over the campaign's 260 splits: the median larger half is 50.5%, but six splits
    exceeded 65% and five of those were 89-98% -- ``unity`` twice went 108 -> 105 + 3,
    and once 82 -> 80 + 2. The 105 side is the pack that just failed, retried unchanged;
    it burns one of the four available depth levels and a full generation pass on the
    most expensive kind of prompt to arrive back where it started.

    This costs GPU time rather than data: the only pack the campaign ever gave up on
    was 9 candidates, reached down a balanced chain, so the lopsided splits wasted
    passes without losing candidates. Worth fixing before the rerun for the time, not
    for the counts.
    """
    groups = list(_by_topic(cands).values())
    while True:
        # Largest-first into whichever half is smaller: balances tokens, not group count.
        groups.sort(key=len, reverse=True)
        left: list[Candidate] = []
        right: list[Candidate] = []
        for g in groups:
            (left if len(left) <= len(right) else right).extend(g)

        if max(len(left), len(right)) <= MAX_SPLIT_SHARE * len(cands):
            return left, right
        if len(groups[0]) < 2:
            # Every group is a singleton and they still will not balance, which can only
            # happen for a pack of one. Nothing left to cut.
            return left, right

        # The largest topic is most of the pack. Cut inside it and re-balance. Each turn
        # halves that group, so this ends.
        head = groups.pop(0)
        mid = len(head) // 2
        groups += [head[:mid], head[mid:]]


# ---------------------------------------------------------------------------
# Rendering candidates for the prompt
# ---------------------------------------------------------------------------


def _by_topic(cands: Iterable[Candidate]) -> dict[str, list[Candidate]]:
    groups: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        groups[c.topic or "uncategorised"].append(c)
    return dict(groups)


def _parent_category(parents: list[Candidate]) -> dict[str, object]:
    """The consolidated finding's category, derived from its parents.

    Category is a fact about the clause, not a service-level judgement, so unlike `judgment`
    and `severity_score` it is **not** re-asked of the consolidator. That is a deliberate
    cost-avoidance, not laziness: adding a category to the consolidation prompt would change
    `render_candidates` output, which changes `count_tokens`, which decides `choose_level`.
    A service sitting near the budget would flip from level 0 to level 1, split across
    passes, trigger a merge round -- and the resulting findings would differ from the same
    model on the same candidates while looking like model variance.

    Mode of the parents. Ties break toward the most severe parent's category, because when a
    clause is genuinely two things at once the harsher reading is the one a reviewer needs to
    see. ~80% of findings have a single parent, so this is usually just "the parent's
    category".
    """
    votes: dict[str, int] = defaultdict(int)
    for p in parents:
        if p.category:
            votes[p.category] += 1
    if not votes:
        return {"category": "", "category_raw": None, "category_source": "missing"}

    top = max(votes.values())
    tied = {c for c, n in votes.items() if n == top}
    if len(tied) == 1:
        winner = next(iter(tied))
    else:
        winner = max((p for p in parents if p.category in tied),
                     key=lambda p: p.severity_score).category

    src = next((p.category_source for p in parents if p.category == winner), "missing")
    raw = next((p.category_raw for p in parents if p.category == winner), None)
    return {"category": winner, "category_raw": raw, "category_source": src}


def render_candidates(cands: Iterable[Candidate]) -> str:
    """Render candidates grouped by topic, each with its id and provenance.

    Grouping by topic is what makes duplicates visible to the model: three chunks that
    each noticed the same arbitration clause land next to each other instead of being
    scattered through the list in chunk order.
    """
    by_topic = _by_topic(cands)
    out: list[str] = []
    for topic in sorted(by_topic):
        out.append(f"\n### topic: {topic}")
        for c in sorted(by_topic[topic], key=lambda x: -x.severity_score):
            flag = "" if c.quote_verified else "   [quote not found verbatim in source]"
            out.append(
                f"\n[{c.candidate_id}] ({c.document_type}, judgment={c.judgment}, "
                f"severity={c.severity_score}){flag}\n"
                f"  title: {c.title}\n"
                f"  explanation: {c.explanation}\n"
                f"  quote: \"{c.evidence_quote}\""
            )
    return "\n".join(out)


@dataclass
class _Job:
    """One planned generation, carrying everything needed to interpret its answer.

    Stage B used to call ``generate`` with a single prompt and wait (see
    ``vllm_local.py``, whose ``generate`` still describes this as "Stage B's path --
    packs are sequential by construction"). They are not. Which passes a service needs
    is decided by ``choose_level`` and ``_pack_topics``, both of which are pure token
    arithmetic over candidates already on disk -- no model call informs either. So every
    round-one pass for every service in the run is knowable before the first token is
    generated, and the only reason they went one at a time is that nothing collected
    them first.

    A job is that collection unit. It travels with its own service, so one batch can
    hold round-one passes from all 61 services at once, and the answers can still be
    attributed correctly on the way back.
    """
    service: str
    cands: list[Candidate]
    n_chunks: int
    label: str = "pass"
    depth: int = 0
    is_merge: bool = False
    # How many of ``depth``'s splits were made because a vendor safety filter blocked
    # the pass, not because it was too big. The too-big rule's MAX_SPLIT_DEPTH budget
    # counts only the other kind, so a block split never uses it up. Always 0 locally.
    block_splits: int = 0
    # Ids of the blocked ancestor passes this job descends from, so a candidate
    # abandoned further down marks every one of them as not recovered.
    blocked_lineage: tuple = ()


# ---------------------------------------------------------------------------
# Consolidator
# ---------------------------------------------------------------------------


class StageBConsolidator:
    """Turn one run's candidates into final per-service findings."""

    def __init__(self, cfg: DictConfig, run_id: str) -> None:
        self.cfg = cfg
        self.run_id = run_id
        self._model = None
        self._prompt: str | None = None
        self._tok = False          # False = not attempted, None = unavailable
        self.reports: list[dict] = []
        # Every pass whose response did not parse cleanly, with the response itself.
        # Stage A has parse_failures.jsonl and Stage B had no equivalent, which is why
        # its first failure took a whole GPU job to explain rather than one `head`.
        self.failures: list[dict] = []

        # #66's recovery counter. It was written as ``self.stats[...]`` against a dict
        # that __init__ never created, so the first finding carrying a severity in its
        # judgment field would have raised AttributeError out of consolidate_service and
        # taken the whole run with it -- nothing between there and consolidate.py's
        # per-service loop catches it. #66 measured 299 such findings in the HF campaign;
        # 0 of the 69,222 findings on disk from the vLLM campaign carry a string
        # severity, which is the only reason it never fired, not a reason to leave it.
        self.recovered_severities = 0

        # How many times each service's packs had to be split. Keyed by service rather
        # than a single counter because a batched round holds passes from every service
        # at once, so "the service being consolidated" no longer names anything -- a
        # scalar here would attribute one service's splits to whichever service happened
        # to be read next. Read per service to decide whether it needs a merge round.
        self._splits: dict[str, int] = defaultdict(int)

        # v4. One record per model call (src/models/call_record.py), successful or
        # not, with the pass it belonged to. consolidate.py writes them to
        # raw_responses_stage_b.jsonl and counts them in the report. v3 kept a
        # response only when it failed to parse, and never a finish reason.
        self.raw_records: list[dict] = []

        # Vendor safety blocks (hosted arms only; local vLLM never reports one). A
        # blocked extraction pass is split and retried like a pass that was too big,
        # down to one candidate. One entry per blocked pass: its service, whether it was
        # split, whether it was a merge pass, and whether every candidate under it
        # finally reached a pass that answered.
        self._blocked_passes: list[dict] = []
        self._blocked_abandoned: dict[str, int] = defaultdict(int)
        # Services whose merge pass was blocked. The merge is not split (see the note at
        # the top of this module), so round one's findings are kept and the service is
        # marked merge_incomplete.
        self._merge_blocked: set[str] = set()
        # Services with a pass that failed with a transport or other generation error
        # (not a block, not a parse failure, not a size signal). consolidate.py does not
        # commit such a service, so --resume retries it.
        self._transport_failed: dict[str, list[str]] = defaultdict(list)

    @property
    def model(self):
        if self._model is None:
            mcfg = OmegaConf.to_container(self.cfg.model, resolve=True)
            # The one line that keeps the plan and the reality the same number.
            #
            # ``budget`` decides how much prompt a pass may use; ``LocalHFModel.generate``
            # decides how much prompt actually survives, from its own max_input_tokens.
            # Raising only the first is what the second pilot did: choose_level correctly
            # said 10,450 tokens fits a 30,844 budget, the model then cut it to 8,192, and
            # because this prompt puts its instructions after the candidate block the pass
            # came back with nothing. Setting it here means there is no second number to
            # forget -- whatever Stage B plans against is what the tokenizer enforces.
            mcfg["max_input_tokens"] = self.input_limit
            # v4: the run-level cap is also stamped onto the model config, so the
            # provenance record and the provider default agree with what is sent.
            if OmegaConf.select(self.cfg, "generation.stage_b_max_tokens", default=None):
                mcfg["max_tokens"] = self.max_output_tokens
            if OmegaConf.select(self.cfg, "generation.enforce_context_window",
                                default=False):
                mcfg["enforce_context_window"] = True
            self._model = get_model(mcfg)
        return self._model

    @property
    def prompt_template(self) -> str:
        if self._prompt is None:
            path = Path(OmegaConf.select(
                self.cfg, "consolidate.prompt_path",
                default="prompts/consolidate/v2_consolidate.txt"))
            self._prompt = path.read_text(encoding="utf-8")
        return self._prompt

    @property
    def tokenizer(self):
        """The tokenizer that will actually truncate this prompt, when it exists.

        Loading it costs no GPU and no weights, and it removes the only real source of
        error in the fit calculation. Returns None for API models, where the request is
        measured with cl100k plus a slack factor instead.
        """
        if self._tok is False:
            self._tok = None
            path = OmegaConf.select(self.cfg, "model.model_path", default=None)
            if path:
                try:
                    from transformers import AutoTokenizer
                    self._tok = AutoTokenizer.from_pretrained(str(path))
                except Exception as exc:      # noqa: BLE001 -- fall back, never fail
                    logger.warning("could not load %s tokenizer (%s); measuring fit "
                                   "with cl100k x %.2f instead",
                                   path, type(exc).__name__, _FALLBACK_TOKENIZER_SLACK)
        return self._tok

    def count_tokens(self, text: str) -> int:
        tok = self.tokenizer
        if tok is not None:
            return len(tok.encode(text))
        return int(len(_ENC.encode(text, disallowed_special=()))
                   * _FALLBACK_TOKENIZER_SLACK)

    @property
    def input_limit(self) -> int:
        """The prompt-token ceiling this run enforces, before overhead.

        Authoritative in both directions: ``budget`` plans against it and the ``model``
        property stamps it onto the model config, so the number Stage B reasons about is
        the number the tokenizer truncates at. See the comment in ``model``.
        """
        return (
            int(OmegaConf.select(self.cfg, "consolidate.max_input_tokens", default=0))
            or int(OmegaConf.select(self.cfg, "model.max_input_tokens", default=0))
            or int(OmegaConf.select(self.cfg, "model.max_context_tokens", default=8192))
        )

    @property
    def budget(self) -> int:
        """How many prompt tokens one pass may use.

        This has to be measured against the limit that truncates, which is
        ``max_input_tokens`` -- ``LocalHFModel.generate`` tokenises with
        ``truncation=True, max_length=max_input_tokens``. Reading
        ``max_context_tokens`` instead, as this did, took the architectural window
        (131,072) for the usable one (8,192): ``choose_level`` then returned 0 for every
        service, and 66,000-token prompts were cut to 8,192 on the way in. Because this
        prompt puts its instructions *after* the candidate block, a cut prompt is a
        prompt with no task left in it. Eight of ten pilot services came back
        unparseable for exactly that reason.

        ``consolidate.max_input_tokens`` overrides it, because Stage B sends one prompt
        per service where Stage A sends one per chunk, so it can afford a longer input
        than the per-chunk default without changing Stage A's memory profile.
        """
        overhead = int(OmegaConf.select(
            self.cfg, "model.prompt_overhead_tokens", default=300))
        return int((self.input_limit - overhead) * PROMPT_BUDGET_FRACTION)

    @property
    def max_output_tokens(self) -> int:
        """Stage B's output cap: ``generation.stage_b_max_tokens`` (v4, one value for
        every arm) when set, else ``consolidate.max_tokens`` as in v3."""
        v4 = OmegaConf.select(self.cfg, "generation.stage_b_max_tokens", default=None)
        if v4:
            return int(v4)
        return int(OmegaConf.select(self.cfg, "consolidate.max_tokens",
                                    default=DEFAULT_MAX_OUTPUT_TOKENS))

    @property
    def batch_size(self) -> int:
        """How many Stage B prompts to hand the engine at once.

        Deliberately not Stage A's 128. A Stage A prompt is one ~700-token chunk; a
        Stage B prompt is a whole service's candidate block, 10-30k tokens, and the KV
        cache scales with the sum. Stage A's number here would ask for roughly forty
        times its memory. 16 is what fits alongside the 31b arm's weights at
        tensor_parallel_size=4 with room for the 8,192-token completions; smaller models
        can raise it in config.
        """
        return int(OmegaConf.select(self.cfg, "consolidate.batch_size",
                                    default=DEFAULT_BATCH_SIZE))

    # -- prompt ------------------------------------------------------------

    def build_prompt(self, service: str, cands: list[Candidate], n_chunks: int) -> str:
        return self.prompt_template.format(
            service_name=service,
            n_chunks=n_chunks,
            candidate_block=render_candidates(cands),
        )

    def choose_level(self, service: str, cands: list[Candidate], n_chunks: int) -> int:
        """0 if everything fits, 1 if every topic group fits on its own, else 2."""
        if self.count_tokens(self.build_prompt(service, cands, n_chunks)) <= self.budget:
            return 0
        if all(self.count_tokens(self.build_prompt(service, g, n_chunks)) <= self.budget
               for g in _by_topic(cands).values()):
            return 1
        return 2

    # -- one model call ----------------------------------------------------

    def _prepare(self, job: _Job) -> tuple[str, int, list[str]]:
        """Everything that happens before the model call. No model call in it.

        Split out of ``_one_pass`` so a batch can build every prompt it is about to
        issue before issuing any of them. Nothing here consults the model, which is the
        property that makes batching possible at all.
        """
        prompt = self.build_prompt(job.service, job.cands, job.n_chunks)
        n_prompt = self.count_tokens(prompt)
        notes: list[str] = []

        # Belt and braces on top of choose_level: a pass that overflows would be
        # truncated by the tokenizer into a prompt with no instructions in it, and the
        # only evidence would be a strange answer. Say so instead.
        if n_prompt > self.budget:
            notes.append(f"{job.label}: prompt is {n_prompt} tokens against a budget of "
                         f"{self.budget}; it will be truncated on the way in")

        # #68. Progress was written once per *service*, after it finished. A service is
        # not the unit of slowness: unity is level 2 and runs many passes over hours, and
        # for all of them the log said nothing at all, so a slow pass and a hung one
        # looked identical from outside and the only way to tell was to wait. One line
        # before each generate and one after is enough to tell them apart, because
        # generate is where the time goes.
        logger.info("%s: %s starting -- %d candidate(s), %d prompt tokens",
                    job.service, job.label, len(job.cands), n_prompt)
        return prompt, n_prompt, notes

    def _record_generation_error(self, job: _Job, exc: BaseException,
                                 n_prompt: int) -> None:
        self.failures.append({
            "service_name": job.service, "pass": job.label,
            "reason": ("blocked by vendor safety filter"
                       if isinstance(exc, ResponseBlocked) else "generation error"),
            "detail": f"{type(exc).__name__}: {exc}",
            "prompt_tokens": n_prompt, "n_candidates": len(job.cands),
            # Stated, not inferred downstream. V14 used to decide how much a failure
            # cost by substring-matching this record's `reason`, which silently
            # scored every anomaly-shaped failure at zero (#67).
            "n_salvaged": 0, "is_merge": job.is_merge,
        })

    def _interpret(self, job: _Job, response: str, n_prompt: int,
                   notes: list[str]) -> tuple[list[dict], list[str]]:
        """Everything that happens after the model call. Raises ``_PackTooBig``.

        The other half of the old ``_one_pass``. Kept a pure function of (job,
        response) so a batched round can interpret its answers in any order and get the
        same result the serial path would have got.
        """
        service, cands, label = job.service, job.cands, job.label
        allowed = {c.candidate_id for c in cands}
        is_merge = job.is_merge

        data, anomaly = _json_findings(response)
        if anomaly and "cut off" in anomaly and len(cands) >= MIN_SPLIT_CANDIDATES:
            # The output hit its ceiling, not a natural stop. Salvaging half an array
            # and moving on loses every candidate the model had not reached yet, and
            # nothing downstream can tell that from a service that genuinely had few
            # findings. Same remedy as an OOM: this pack asked for too much at once.
            raise _PackTooBig(f"output cut off after {len(data)} finding(s)")
        if anomaly:
            notes.append(f"{label}: {anomaly}")
            self.failures.append({
                "service_name": service, "pass": label, "reason": anomaly,
                "prompt_tokens": n_prompt, "n_candidates": len(cands),
                "n_salvaged": len(data), "is_merge": is_merge,
                "response": _excerpt(response),
            })
        if not data:
            return [], notes

        kept: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            ids = item.get("source_candidate_ids") or []
            if isinstance(ids, str):
                ids = [ids]
            ids = [str(i).strip() for i in ids]
            real = [i for i in ids if i in allowed]
            if not real:
                # The rule that keeps Stage B a review pass rather than a second,
                # worse extraction pass. Recorded, not silently dropped.
                notes.append(
                    f"dropped ungrounded finding {item.get('title', '')[:60]!r} "
                    f"(cited {ids[:3]}, none of which were offered)")
                continue
            if len(real) < len(ids):
                notes.append(f"finding cited {len(ids) - len(real)} unknown candidate id(s)")
            item["source_candidate_ids"] = real
            kept.append(item)
        return kept, notes

    def _generate_many(
        self, prepared: list[tuple[_Job, str]]
    ) -> list[str | BaseException]:
        """Issue a whole round in as few model calls as the engine allows.

        Returns one entry per job, in submission order, each either the response or the
        exception that prompt died of -- never raises for a single bad prompt, because
        one service's failure must not take the other sixty with it.

        Takes the jobs alongside their prompts rather than the prompts alone so a
        failure can be named. A batched round mixes passes from every service in the
        group, so "the prompt that OOM'd" is not identifiable from the prompt list
        position alone once a slice is retried.

        The round is sliced into ``consolidate.batch_size`` submissions rather than sent
        whole. vLLM would schedule an unbounded submission itself, but the HF engine
        would not, and a Stage B prompt is 10-30k tokens where a Stage A chunk is ~700 --
        the same slice count means a very different amount of KV cache.

        If a batched call dies wholesale, the slice is retried one prompt at a time. A
        batch failure is not evidence that every prompt in it was bad, and attributing
        one prompt's OOM to all sixteen would split fifteen packs that were fine.
        """
        results: list[str | BaseException] = []
        size = self.batch_size or len(prepared) or 1
        for start in range(0, len(prepared), size):
            slice_ = prepared[start:start + size]
            prompts = [p for _, p in slice_]
            batched = getattr(self.model, "generate_batch", None)
            if batched is not None and len(slice_) > 1:
                try:
                    got = generate_batch_with_meta(
                        self.model, prompts, max_new_tokens=self.max_output_tokens)
                    if len(got) != len(prompts):
                        raise RuntimeError(
                            f"generate_batch returned {len(got)} responses for "
                            f"{len(prompts)} prompts")
                    results.extend(self._unwrap(job, rec)
                                   for (job, _), rec in zip(slice_, got))
                    continue
                except Exception as exc:
                    logger.warning("batched call of %d prompts failed (%s: %s); "
                                   "retrying them one at a time so the failure can be "
                                   "attributed", len(slice_), type(exc).__name__, exc)
                    _free_cuda_cache()
            for job, prompt in slice_:
                try:
                    rec = generate_with_meta(
                        self.model, prompt, max_new_tokens=self.max_output_tokens)
                    results.append(self._unwrap(job, rec))
                except Exception as exc:                       # noqa: PERF203
                    logger.warning("%s: %s failed (%s: %s)", job.service, job.label,
                                   type(exc).__name__, exc)
                    results.append(exc)
        return results

    def _unwrap(self, job: _Job, rec: dict) -> str | BaseException:
        """Keep the call record, hand ``_run_jobs`` the text or the failure.

        A blocked, refused or errored call becomes an exception, so ``_run_jobs``
        records it as a failed pass with its reason. A context overflow becomes
        ``ContextOverflowError``, which ``_run_jobs`` treats like an OOM: the pack is
        too big for the window, so it is halved and retried.
        """
        self.raw_records.append({
            "stage": "B", "service_name": job.service, "pass": job.label,
            "depth": job.depth, "is_merge": job.is_merge,
            "n_candidates": len(job.cands), **rec})
        if rec.get("truncated"):
            logger.warning("%s: %s stopped on the output cap (%s)", job.service,
                           job.label, rec.get("finish_reason"))
        exc = record_to_exception(rec)
        return exc if exc is not None else (rec.get("text") or "")

    def _split_job(self, job: _Job, exc: BaseException,
                   n_prompt: int) -> tuple[list[_Job], list[str]]:
        """Halve a pack that was too big to answer, or record giving up on it.

        Two different symptoms mean the same thing:

          * a CUDA OOM. Gemma-4 cannot use flash attention (head_dim 512 against a 256
            kernel cap), so it runs under sdpa, which materialises the attention matrix
            -- memory is quadratic in prompt length. Measured on the e4b pilot: a
            30,828-token prompt asked for a 28.34 GiB allocation and died; 13,900 tokens
            fit comfortably.
          * a response cut off at ``max_output_tokens``.

        Before this existed, either one discarded the whole pack. On the e4b pilot that
        was 1,329 of 2,106 candidates -- 63% -- never reaching a pass that answered,
        while the run exited 0 and gate V8 passed, because V8 checks that findings trace
        to candidates and not that candidates reached a finding. betterhelp came out at
        3 findings from 229 candidates and looked like a quiet service.

        Splitting is by topic group where there is more than one, so the guarantee that
        makes packing safe -- near-duplicates share a topic, so they always meet in the
        same pass -- survives the retry.
        """
        _free_cuda_cache()
        size_depth = job.depth - job.block_splits     # == job.depth unless a block split
        if len(job.cands) < MIN_SPLIT_CANDIDATES or size_depth >= MAX_SPLIT_DEPTH:
            self.failures.append({
                "service_name": job.service, "pass": job.label,
                "reason": "too big to answer, and too small to split further",
                "detail": str(exc), "n_candidates": len(job.cands),
                "depth": job.depth, "prompt_tokens": n_prompt,
                "n_salvaged": 0, "is_merge": job.is_merge,
            })
            logger.warning("%s: %s -- %s: giving up on %d candidate(s)",
                           job.service, job.label, exc, len(job.cands))
            return [], [f"{job.label}: {exc}; could not split further"]

        left, right = _split_pack(job.cands)
        # Counted so the service's report knows its findings came from more than one
        # pass even at level 0, and runs the merge round.
        self._splits[job.service] += 1
        logger.info("%s: %s too big (%s); splitting %d -> %d + %d",
                    job.service, job.label, exc, len(job.cands), len(left), len(right))
        children = [
            _Job(job.service, half, job.n_chunks, f"{job.label}.{tag}",
                 job.depth + 1, job.is_merge, job.block_splits, job.blocked_lineage)
            for half, tag in ((left, "a"), (right, "b"))
        ]
        return children, [f"{job.label}: too big to answer ({exc}); split into "
                          f"{len(left)} + {len(right)} candidates and retried"]

    def _lose_lineage(self, job: _Job) -> None:
        """Mark every blocked ancestor of *job* as not fully recovered."""
        for k in job.blocked_lineage:
            self._blocked_passes[k]["recovered"] = False

    def _split_blocked(self, job: _Job, exc: BaseException,
                       n_prompt: int) -> tuple[list[_Job], list[str]]:
        """Halve an extraction pass that a vendor safety filter blocked, or give up on
        a single candidate.

        Same remedy as a pack that was too big: the filter judged the prompt or the
        completion as a whole, so a smaller pack usually passes and only the candidate
        that trips the filter is lost. Measured case: askfm on the GPT 5.4 arm, a
        92-candidate pack blocked by the Azure filter ("completion filtered: sexual
        (high)") after 12,470 output tokens, which abandoned all 92 candidates.

        There is no depth limit and no minimum pack size here, unlike the too-big rule:
        the split goes down to one candidate, and only a single candidate that is still
        blocked is abandoned and recorded as a failure with the block reason and its
        candidate id. Applies to blocks on the prompt side and on the completion side
        alike; both arrive as ``ResponseBlocked``.
        """
        reason = str(exc)
        k = len(self._blocked_passes)
        node = {"service": job.service, "pass": job.label, "split": False,
                "recovered": True, "is_merge": False, "n_candidates": len(job.cands),
                "root": not job.blocked_lineage}
        self._blocked_passes.append(node)

        if len(job.cands) <= 1:
            node["recovered"] = False
            self._lose_lineage(job)
            self._blocked_abandoned[job.service] += len(job.cands)
            self.failures.append({
                "service_name": job.service, "pass": job.label,
                "reason": "blocked by vendor safety filter",
                "detail": f"{type(exc).__name__}: {exc}",
                "block_reason": reason,
                "candidate_ids": [c.candidate_id for c in job.cands],
                "prompt_tokens": n_prompt, "n_candidates": len(job.cands),
                "depth": job.depth, "abandoned_after_split": job.block_splits > 0,
                "n_salvaged": 0, "is_merge": False,
            })
            logger.warning("%s: %s blocked (%s); giving up on candidate %s",
                           job.service, job.label, reason,
                           [c.candidate_id for c in job.cands])
            return [], [f"{job.label}: blocked by vendor safety filter ({reason}); "
                        f"single candidate abandoned"]

        left, right = _split_pack(job.cands)
        node["split"] = True
        # Counted as a split so a level-0 service whose single pass was halved gets its
        # merge round, exactly as after a too-big split.
        self._splits[job.service] += 1
        lineage = job.blocked_lineage + (k,)
        logger.info("%s: %s blocked (%s); splitting %d -> %d + %d", job.service,
                    job.label, reason, len(job.cands), len(left), len(right))
        children = [
            _Job(job.service, half, job.n_chunks, f"{job.label}.{tag}",
                 job.depth + 1, False, job.block_splits + 1, lineage)
            for half, tag in ((left, "a"), (right, "b")) if half
        ]
        return children, [f"{job.label}: blocked by vendor safety filter ({reason}); "
                          f"split into {len(left)} + {len(right)} candidates and retried"]

    def block_summary(self, service: str) -> dict:
        """Per-service block counts for the Stage B report.

        ``blocked_passes`` counts every blocked call, including the halves of a split
        pack that were blocked again. ``blocked_passes_recovered`` counts blocked passes
        that were split and all of whose candidates then reached a pass that answered.
        ``blocked_candidates_recovered`` counts candidates of the first blocked pass in
        each chain that reached an answer anyway, and ``blocked_candidates_abandoned``
        the single candidates that stayed blocked (one failure record each).
        """
        mine = [n for n in self._blocked_passes if n["service"] == service]
        abandoned = self._blocked_abandoned[service]
        return {
            "blocked_passes": len(mine),
            "blocked_passes_recovered": sum(1 for n in mine
                                            if n["split"] and n["recovered"]),
            "blocked_candidates_recovered": max(0, sum(
                n["n_candidates"] for n in mine if n["root"]) - abandoned),
            "blocked_candidates_abandoned": abandoned,
            "blocked_merge_passes": sum(1 for n in mine if n["is_merge"]),
        }

    def _run_jobs(self, jobs: list[_Job]) -> tuple[dict[str, list[dict]],
                                                   dict[str, list[str]]]:
        """Run every job, batching each round, until nothing needs splitting again.

        This is the change that makes Stage B cost what it should. The work was always
        parallel -- which passes a service needs is decided by token arithmetic before
        any generation (``plan_service``), and no pass reads another pass's output --
        but it was issued one prompt at a time into an engine built to run hundreds
        concurrently, so a 61-service arm spent ten hours doing what its Stage A does in
        eleven minutes.

        Rounds exist only because a pack that turns out to be too big has to be halved
        and retried, and the halves are not known until the answer comes back. Round one
        is every planned pass in the run; each later round is only the retries, so the
        round count is bounded by MAX_SPLIT_DEPTH rather than by the service count.
        """
        raw: dict[str, list[dict]] = defaultdict(list)
        notes: dict[str, list[str]] = defaultdict(list)
        pending, round_no = list(jobs), 0

        while pending:
            round_no += 1
            logger.info("stage B round %d: %d pass(es) over %d service(s)",
                        round_no, len(pending), len({j.service for j in pending}))
            prepared = [(job, *self._prepare(job)) for job in pending]
            t0 = time.monotonic()
            responses = self._generate_many([(j, p) for j, p, _, _ in prepared])
            logger.info("stage B round %d: %d response(s) in %.0fs",
                        round_no, len(responses), time.monotonic() - t0)

            retry: list[_Job] = []
            for (job, _prompt, n_prompt, jnotes), response in zip(prepared, responses):
                n_fail = len(self.failures)
                self._handle(job, response, n_prompt, jnotes, raw, notes, retry)
                # A blocked pass counts as recovered only if every candidate under it
                # finally reached a pass that answered. Any abandonment below it (a
                # record with nothing salvaged, which is what V14 counts) says otherwise.
                if job.blocked_lineage and any(
                        not int(r.get("n_salvaged") or 0)
                        for r in self.failures[n_fail:]):
                    self._lose_lineage(job)
            pending = retry
        return raw, notes

    def _handle(self, job: _Job, response, n_prompt: int, jnotes: list[str],
                raw: dict, notes: dict, retry: list) -> None:
        """Interpret one job's answer: keep its findings, split it, or record it.

        The body of ``_run_jobs``'s loop, unchanged for every case a local run can hit.
        Two cases are new and only a hosted arm reaches them: a blocked extraction pass
        is split (``_split_blocked``), and a transport or other generation error marks
        the service in ``_transport_failed`` so consolidate.py does not commit it.
        """
        too_big: BaseException | None = None
        if isinstance(response, BaseException):
            # An OOM is a pack-size signal; anything else is a real failure of this
            # pass and is recorded as one.
            if _is_oom(response) or isinstance(response, ContextOverflowError):
                too_big = response
            elif isinstance(response, ResponseBlocked) and not job.is_merge:
                children, split_notes = self._split_blocked(job, response, n_prompt)
                notes[job.service].extend(jnotes + split_notes)
                retry.extend(children)
                return
            else:
                if isinstance(response, ResponseBlocked):
                    # A blocked MERGE pass is not split: a merge packed across passes
                    # was measured to delete findings (top of module). Round one's
                    # findings are kept by _merge_finish and the service is marked
                    # merge_incomplete.
                    self._merge_blocked.add(job.service)
                    self._blocked_passes.append({
                        "service": job.service, "pass": job.label, "split": False,
                        "recovered": False, "is_merge": True, "root": False,
                        "n_candidates": len(job.cands)})
                else:
                    self._transport_failed[job.service].append(
                        f"{job.label}: {type(response).__name__}: {response}")
                self._record_generation_error(job, response, n_prompt)
                notes[job.service].extend(jnotes + [
                    f"generation error: {type(response).__name__}: {response}"])
                return
        else:
            logger.info("%s: %s generated %d chars",
                        job.service, job.label, len(response or ""))
            try:
                kept, jnotes = self._interpret(job, response, n_prompt, jnotes)
            except _PackTooBig as exc:
                too_big = exc
            else:
                raw[job.service].extend(kept)
                notes[job.service].extend(jnotes)
                return

        children, split_notes = self._split_job(job, too_big, n_prompt)
        notes[job.service].extend(jnotes + split_notes)
        retry.extend(children)

    # -- overflow strategies ----------------------------------------------

    def _pack_topics(self, service, cands, n_chunks) -> list[list[Candidate]]:
        """Fill each pass with as many whole topic groups as the budget allows.

        One pass per topic -- what this used to do -- is the wrong unit. The pilot's
        candidates carry 377 distinct topics over 10 services and 63% of them appear
        exactly once, so per-topic passes means hundreds of model calls that each show
        the model a single candidate and ask it to merge duplicates. Packing gives the
        same guarantee that matters (a topic is never split, so near-duplicates, which
        almost always share a topic, always meet) in a small number of full passes.
        """
        groups = sorted(_by_topic(cands).values(), key=len, reverse=True)
        base = self.count_tokens(self.build_prompt(service, [], n_chunks))
        room = self.budget - base
        packs: list[list[Candidate]] = []
        sizes: list[int] = []
        for group in groups:
            cost = self.count_tokens(render_candidates(group))
            for i, used in enumerate(sizes):
                if used + cost <= room:
                    packs[i].extend(group)
                    sizes[i] = used + cost
                    break
            else:
                packs.append(list(group))
                sizes.append(cost)
        return packs

    def _plan_level1(self, service, cands, n_chunks) -> tuple[list[_Job], list[str]]:
        packs = self._pack_topics(service, cands, n_chunks)
        notes = [f"level 1: {len(cands)} candidates over {len(_by_topic(cands))} "
                 f"topics did not fit one pass; packed into {len(packs)} passes "
                 f"with no topic split"]
        return ([_Job(service, pack, n_chunks, f"pack {i}")
                 for i, pack in enumerate(packs)], notes)

    def _plan_level2(self, service, cands, n_chunks) -> tuple[list[_Job], list[str]]:
        """Pack what fits, then batch the topics that are too big to fit anywhere.

        A topic larger than a whole pass is the one case that forces a split, and a
        split topic is the one place a duplicate can survive to the output -- so it is
        named in the notes rather than left to look like a genuine second finding.
        """
        base = self.count_tokens(self.build_prompt(service, [], n_chunks))
        room = self.budget - base
        oversized, rest = [], []
        for group in _by_topic(cands).values():
            (oversized if self.count_tokens(render_candidates(group)) > room
             else rest).append(group)

        split = sorted({g[0].topic or "uncategorised" for g in oversized})
        notes = [f"level 2: topic(s) {split} are larger than one pass and had to "
                 f"be batched, so a duplicate inside them can survive"]
        jobs: list[_Job] = []

        if rest:
            flat = [c for g in rest for c in g]
            sub, n = self._plan_level1(service, flat, n_chunks)
            jobs.extend(sub)
            notes.extend(n)

        for group in oversized:
            # Batched by token cost, not by a count: a fixed count of candidates is not
            # a fixed number of tokens -- explanations vary by several times -- so a
            # count-based batch of an oversized topic can still overflow the window,
            # which is the failure this level exists to avoid. Most severe first, so if
            # anything is lost to a later cut it is the least consequential.
            ordered = sorted(group, key=lambda c: -c.severity_score)
            batch: list[Candidate] = []
            used = 0
            for c in ordered:
                cost = self.count_tokens(render_candidates([c]))
                if batch and (used + cost > room or len(batch) >= BATCH_CANDIDATES):
                    jobs.append(self._batch_job(service, batch, n_chunks))
                    batch, used = [], 0
                batch.append(c)
                used += cost
            if batch:
                jobs.append(self._batch_job(service, batch, n_chunks))
        return jobs, notes

    @staticmethod
    def _batch_job(service, batch, n_chunks) -> _Job:
        return _Job(service, list(batch), n_chunks,
                    f"{batch[0].topic or 'uncategorised'} batch of {len(batch)}")

    def plan_service(self, service: str, cands: list[Candidate],
                     n_chunks: int) -> tuple[int, list[_Job], list[str]]:
        """Every round-one pass this service needs, decided without a model call.

        This is the whole basis for batching Stage B: ``choose_level``, ``_pack_topics``
        and the level-2 batching are all arithmetic over candidates that are already on
        disk. Nothing here consults the model, so the passes for all 61 services can be
        planned up front and issued together.
        """
        level = self.choose_level(service, cands, n_chunks)
        if level == 0:
            return 0, [_Job(service, cands, n_chunks)], []
        if level == 1:
            jobs, notes = self._plan_level1(service, cands, n_chunks)
        else:
            jobs, notes = self._plan_level2(service, cands, n_chunks)
        return level, jobs, notes

    def _merge_jobs(self, service: str, raw: list[dict], cands: list[Candidate],
                    n_chunks: int) -> tuple[list[_Job], dict[str, list[str]], list[str]]:
        """Plan one merge round over a multi-pass level's output, without running it.

        Levels 1 and 2 merge within a pass and cannot merge across one, so the same
        clause filed by Stage A under two different topic names survives twice. The
        remedy is to feed round one's own output back through the same prompt as
        candidates.

        When that output does not fit a single pass, this returns several packed jobs
        rather than nothing. Giving up was the old behaviour and it was the single
        largest defect in the finding counts: the services it gave up on hold 46.6% of
        every finding this campaign has produced, and it gave up far more often on some
        arms than others, so it moved arms relative to each other. A packed round cannot
        catch a duplicate whose two halves land in different packs, but it does shrink
        the set, and the caller re-runs until one pass holds everything -- that last
        round is where cross-topic duplicates actually die.

        Planning and running are separate here for the same reason they are separate in
        ``plan_service``: every service that needs a merge needs it independently, so
        all the merges in a round are one more batch rather than sixty-one more waits.
        Returns the jobs to issue (empty if there is nothing useful left to try), the
        stand-in-to-parent map ``_merge_finish`` needs to restore provenance, and any
        notes.
        """
        by_id = {c.candidate_id: c for c in cands}
        stand_ins: list[Candidate] = []
        parents: dict[str, list[str]] = {}
        for i, item in enumerate(raw):
            src = item["source_candidate_ids"]
            head = by_id[src[0]]
            # Shaped like a real candidate id, because that is the shape the prompt
            # teaches the model to echo back, but drawn from a range Stage A's uuid4
            # slice will not produce -- so a stand-in can never be mistaken for the
            # candidate it stands in for.
            pid = f"c_ffff{i:08x}"
            if pid in by_id:
                raise RuntimeError(f"round-two id {pid} collides with a real candidate")
            parents[pid] = src
            stand_ins.append(head.model_copy(update={
                "candidate_id": pid,
                "title": str(item.get("title", head.title)),
                "topic": str(item.get("topic", head.topic)),
                "judgment": item.get("judgment", head.judgment),
                "severity_score": int(item.get("severity_score", head.severity_score)),
                "explanation": str(item.get("explanation", head.explanation)),
                "evidence_quote": str(item.get("evidence_quote", head.evidence_quote)),
            }))

        if self.count_tokens(
                self.build_prompt(service, stand_ins, n_chunks)) <= self.budget:
            return ([_Job(service, stand_ins, n_chunks, "merge", is_merge=True)],
                    parents, [])

        # Too big for one pass, so there is no merge round. Skipping leaves this
        # service's duplicates in place, which inflates its count -- but the alternative
        # was measured and it is much worse. Packing the merge across several passes was
        # tried (job 9350674, e2b, whole-service, byte-identical candidates against the
        # same shape):
        #
        #     merge not needed      33 svc   102.8% of candidate coverage kept
        #     merge in ONE pass     26 svc   102.8%
        #     merge PACKED           2 svc    52.9%   <- apple services 21%, unity 59%
        #
        # 687 candidates lost every finding they had, and the arm's whole 14.8% coverage
        # deficit came from those two services. Each pack consolidates hard inside its
        # own slice with no view of the others, so packing does not dedupe across packs,
        # it deletes within them. A duplicate is a cosmetic defect the workbook already
        # flags (#57); an orphaned candidate is a clause the report no longer mentions.
        #
        # Recorded as ``merge_incomplete`` on the report, not merely as this note, so a
        # count from this service can be filtered rather than silently averaged in.
        return [], parents, [
            f"merge round skipped: {len(raw)} findings do not fit one pass, so "
            f"cross-pass duplicates may remain; not packed, because packing was measured "
            f"to orphan roughly half of a large service's candidates"]

    @staticmethod
    def _merge_finish(raw: list[dict], got: list[dict], parents: dict[str, list[str]],
                      notes: list[str]) -> tuple[list[dict], list[str]]:
        """Flatten round two's provenance back onto the Stage A candidate ids.

        A finding that went through two rounds still has to cite the candidates it
        descends from or gate V8 fails, and the stand-ins it actually cited are not
        candidates.
        """
        if not got:
            return raw, [f"merge round returned nothing; keeping round one's "
                         f"{len(raw)} findings"] + notes

        for item in got:
            flat: list[str] = []
            for pid in item["source_candidate_ids"]:
                flat.extend(parents.get(pid, []))
            item["source_candidate_ids"] = sorted(set(flat))
        got = [g for g in got if g["source_candidate_ids"]]
        return got, [f"merge round: {len(raw)} -> {len(got)} findings"] + notes

    # -- public ------------------------------------------------------------

    def consolidate_many(
        self, items: list[tuple[str, list[Candidate], int]]
    ) -> list[tuple[str, list[Finding], dict]]:
        """Consolidate a group of services together, batching every model call.

        The unit of work is a group of services, not one service, because that is the
        only unit that can fill the engine. Every service's round-one passes are planned
        first -- ``plan_service`` needs no model -- and issued as one batch; then every
        service that needs a merge round contributes one more job to a second batch.
        Two batched rounds where there used to be sixty-one sequential services, and the
        results are identical in shape: same passes, same packs, same splitting rule,
        same merge gate. Only the order they are issued in changes.

        Returns one ``(service, findings, report)`` per input, in input order.
        """
        plans: dict[str, tuple[int, list[Candidate], int]] = {}
        jobs: list[_Job] = []
        planned_notes: dict[str, list[str]] = defaultdict(list)
        for service, cands, n_chunks in items:
            level, svc_jobs, notes = self.plan_service(service, cands, n_chunks)
            plans[service] = (level, cands, n_chunks)
            jobs.extend(svc_jobs)
            planned_notes[service].extend(notes)

        raw, notes = self._run_jobs(jobs)
        for service, extra in planned_notes.items():
            # Planning notes read before the passes they describe, which is the order
            # they happened in.
            notes[service] = extra + notes[service]

        # -- merge rounds, every service that still needs one issued as a single batch
        round1: dict[str, list[dict]] = {}
        pending: set[str] = set()
        for service, (level, cands, n_chunks) in plans.items():
            round1[service] = list(raw[service])
            # The merge round exists because a finding cannot be merged against one the
            # model never saw. Levels 1 and 2 always split the service across passes, so
            # they always needed it -- but so does a level-0 service whose single pack
            # was split on retry, and that case only started existing when splitting
            # did. Measured on the e4b arm: 10minutemail is level 0, was split 38 + 38,
            # and its two halves were consolidated with no pass ever seeing both.
            if raw[service] and (level > 0 or self._splits[service]):
                # A service with a transport error in round one is not committed by
                # consolidate.py and is retried whole on --resume, so a merge over its
                # partial output would be paid for and thrown away.
                if service in self._transport_failed:
                    notes[service].append("merge round not run: a pass failed with a "
                                          "transport or generation error")
                    continue
                pending.add(service)

        # Recorded as numbers, not left to be read back out of the prose. Downstream
        # scoring off note text is exactly how V14 came to under-report by 441
        # candidates (#67), and "did this service's duplicates actually get merged" is
        # now load-bearing for every finding count in the campaign.
        merge_rounds: dict[str, int] = defaultdict(int)
        merge_incomplete: set[str] = set()

        # One round, issued as one batch. There is deliberately no loop here: a merge
        # either fits a single pass -- in which case every finding saw every other and a
        # second round has nothing left to find -- or it does not fit, in which case it
        # is skipped rather than subdivided. Both alternatives were built and measured,
        # and both destroyed findings; the numbers are at the top of this module.
        merge_jobs: list[_Job] = []
        merge_parents: dict[str, dict[str, list[str]]] = {}
        for service in sorted(pending):
            _level, cands, n_chunks = plans[service]
            svc_jobs, parents, mnotes = self._merge_jobs(
                service, raw[service], cands, n_chunks)
            notes[service].extend(mnotes)
            if not svc_jobs:
                merge_incomplete.add(service)
                continue
            merge_rounds[service] += 1
            merge_jobs.extend(svc_jobs)
            merge_parents[service] = parents

        if merge_jobs:
            merged, mnotes = self._run_jobs(merge_jobs)
            for service in merge_parents:
                raw[service], finish_notes = self._merge_finish(
                    raw[service], merged[service], merge_parents[service],
                    mnotes[service])
                notes[service].extend(finish_notes)
                if service in self._merge_blocked:
                    # Round one's findings were kept unmerged, so this service carries
                    # the same un-merged duplicates as one whose merge was skipped.
                    merge_incomplete.add(service)

        out: list[tuple[str, list[Finding], dict]] = []
        for service, cands, n_chunks in items:
            level = plans[service][0]
            by_id = {c.candidate_id: c for c in cands}
            findings = self._to_findings(service, raw[service], by_id)

            short = sum(1 for f in findings if len(f.title.split()) < MIN_TITLE_WORDS)
            report = {
                "service_name": service,
                "overflow_level": level,
                "n_chunks": n_chunks,
                "n_candidates": len(cands),
                "n_findings": len(findings),
                "n_round1_findings": len(round1[service]),
                "n_splits": self._splits[service],
                "merge_rounds": merge_rounds[service],
                # True means this service's findings still contain duplicates that no
                # pass ever saw together, so its count is not comparable with a service
                # whose merge converged. Filter or report on it -- do not average over it.
                "merge_incomplete": service in merge_incomplete,
                "quotes_verified": sum(1 for f in findings if f.quote_verified),
                "survival_rate": round(len(findings) / len(cands), 3) if cands else 0.0,
                "short_titles": short,
                "median_title_words": _median([len(f.title.split()) for f in findings]),
                "median_explanation_words": _median(
                    [len(f.explanation.split()) for f in findings]),
                "notes": notes[service],
                # v4, additive. Vendor safety blocks (always 0 for a local run).
                **self.block_summary(service),
                # v4, additive. Non-empty means a pass failed with a transport or other
                # generation error; consolidate.py then does not commit this service.
                "transport_errors": list(self._transport_failed.get(service, [])),
            }
            self.reports.append(report)
            out.append((service, findings, report))
        return out

    def consolidate_service(
        self, service: str, cands: list[Candidate], n_chunks: int
    ) -> tuple[list[Finding], dict]:
        """One service. A group of one, so there is only ever one code path.

        Kept because it is what the tests and any single-service caller use, and because
        a second implementation of the same logic is how the split-shape and
        whole-service arms would drift apart again.
        """
        _, findings, report = self.consolidate_many([(service, cands, n_chunks)])[0]
        return findings, report

    def _to_findings(
        self, service: str, raw: list[dict], by_id: dict[str, Candidate]
    ) -> list[Finding]:
        ts = datetime.now(timezone.utc).isoformat()
        out: list[Finding] = []
        for item in raw:
            parents = [by_id[i] for i in item["source_candidate_ids"] if i in by_id]
            if not parents:
                continue
            head = parents[0]

            # The model routinely writes a SEVERITY into the judgment field -- 299 of
            # the campaign's 361 dropped findings were "medium"/"high"/"low"/a bare
            # score. Recover it as severity when the model gave no severity_score of its
            # own, rather than letting the value vanish with the finding. The judgment
            # itself still normalizes to "unparsed": a severity carries no polarity, and
            # inventing one here is the imputation that collapsed v1's aux adapters.
            raw_j = item.get("judgment", head.judgment)
            key = str(raw_j).strip().lower()
            if (key in SEVERITY_IN_JUDGMENT or _is_number(key)) and "severity_score" not in item:
                item = {**item, "severity_score": key}
                self.recovered_severities += 1

            try:
                f = Finding(
                    finding_id=f"F_{uuid.uuid4().hex[:12]}",
                    # A merged finding may span documents; the first parent's document
                    # is recorded and the full parent list is kept in retrieved_cases.
                    doc_id=head.doc_id,
                    service_name=service,
                    document_type=head.document_type,
                    title=str(item.get("title", "")).strip(),
                    topic=str(item.get("topic", head.topic)).strip().lower().replace(" ", "_"),
                    judgment=item.get("judgment", head.judgment),
                    severity_score=item.get("severity_score", head.severity_score),
                    explanation=str(item.get("explanation", "")).strip(),
                    evidence_quote=str(item.get("evidence_quote", head.evidence_quote)).strip(),
                    pipeline=head.pipeline,
                    model=head.model,
                    chunking_strategy=head.chunking_strategy,
                    retrieval_method=head.retrieval_method,
                    prompt_version=Path(OmegaConf.select(
                        self.cfg, "consolidate.prompt_path",
                        default="prompts/consolidate/v2_consolidate.txt")).stem,
                    # Provenance: which candidates, and which chunks they came from.
                    source_candidate_ids=item["source_candidate_ids"],
                    source_chunk_ids=sorted({p.chunk_id for p in parents}),
                    # Every parent's quote, not just the one the consolidator kept. When N
                    # candidates merge, the other N-1 quotes are equally valid support for
                    # the same clause; without this they survive only in candidates.jsonl
                    # with nothing linking them back, and "which sentence drove this?"
                    # becomes unanswerable because it has a SET of right answers.
                    #
                    # Safe on the merge path without further work: `_to_findings` runs after
                    # `_merge_finish` has already flattened stand-in ids back to real ones,
                    # so `parents` here is always real Stage A candidates.
                    source_evidence_quotes={p.candidate_id: p.evidence_quote
                                            for p in parents},
                    **_parent_category(parents),
                    run_id=self.run_id,
                    timestamp=ts,
                )
            except Exception as exc:
                logger.warning("dropped a consolidated finding for %s: %s", service, exc)
                continue
            # The prompt requires the quote to be copied from one of the candidates the
            # finding descends from, so that is what it is checked against -- not the
            # chunk. A quote that is in the chunk but not in any cited candidate means
            # the provenance is wrong even though the words are real, and only this
            # check can tell the two apart. Stage B previously set nothing here, so
            # every consolidated finding read as unverified in the workbook.
            f = verify_quotes([f], "\n\n".join(p.evidence_quote for p in parents),
                              threshold=float(OmegaConf.select(
                                  self.cfg, "findings.quote_threshold", default=85.0)))[0]
            out.append(f)
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _median(xs: list[int]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _excerpt(text: str, head: int = 6000, tail: int = 4000) -> str:
    """Keep both ends of a response that would not parse, for later diagnosis.

    This kept the last 4,000 characters only. Every one of the campaign's eleven "array
    opened but no complete object in it" records turned out to be a defect in the
    *first* object, so the part that was kept showed a clean-looking ending and the part
    that would have explained the failure was the part thrown away. Ten of the eleven
    were undiagnosable for that reason; the root cause was found from the one response
    short enough that its head survived.
    """
    text = text or ""
    if len(text) <= head + tail:
        return text
    return (f"{text[:head]}\n... [{len(text) - head - tail} characters omitted] ...\n"
            f"{text[-tail:]}")


def _json_findings(text: str) -> tuple[list[dict], str | None]:
    """Parse the answer into finding dicts. Returns ``(objects, anomaly)``.

    ``anomaly`` is None on a clean parse and a description otherwise; it is recorded
    rather than raised, because a partial consolidation is worth keeping as long as it
    is labelled as partial.

    Why this is not one ``json.loads``. The first pilot capped Stage B output at 2,048
    tokens, so the arrays came back cut off mid-object. The previous parser tried
    ``raw_decode`` on the whole string, failed, then scanned forward for the next ``[``
    or ``{`` -- which is the array's *first element* -- decoded that single object and
    returned it as the answer. A pass that emitted fifteen findings was recorded as
    one, with no error raised, nothing written to a log, and a plausible-looking
    finding in the output file. Walking the array and keeping every object that closed
    turns that into a partial result that says it is partial.
    """
    text = _FENCE.sub("", text or "").strip()
    if not text:
        return [], "empty response"

    dec = json.JSONDecoder()
    try:
        value = dec.raw_decode(text)[0]
    except json.JSONDecodeError:
        value = None
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)], None
    if isinstance(value, dict):
        return [value], None

    start = text.find("[")
    if start == -1:
        # No array. A bare object is a legitimate one-finding answer, so try that
        # before giving up -- but only when there is no array to be truncated.
        at = text.find("{")
        if at != -1:
            try:
                value = dec.raw_decode(text[at:])[0]
                if isinstance(value, dict):
                    return [value], None
            except json.JSONDecodeError:
                pass
        return [], "no JSON array or object in response"

    # Reaching here means the whole-array decode failed. Two different things cause
    # that, and they have opposite remedies, so the walk below distinguishes them by
    # whether it ever reaches the closing bracket.
    out, skipped, closed = walk_json_array(text, start)

    if not out:
        return [], "array opened but no complete object in it"
    if skipped and closed:
        # Deliberately does not say "cut off": _interpret splits and retries the pack on
        # that word, and splitting cannot fix a JSON syntax error. The model would emit
        # the same broken quote against half the candidates and cost a second pass.
        return out, (f"{skipped} malformed object(s) skipped, {len(out)} kept; the "
                     f"array closed, so this is a JSON validity defect rather than a "
                     f"length limit")
    return out, (f"response was cut off; salvaged {len(out)} complete finding(s)"
                 + (f" and skipped {skipped} malformed one(s)" if skipped else "")
                 + " -- raise consolidate.max_tokens")


def walk_json_array(text: str, start: int) -> tuple[list[dict], int, bool]:
    """Walk the JSON array that opens at ``text[start] == "["`` element by element.

    Returns ``(objects, skipped, closed)``: every object that decoded, how many
    elements were stepped over because they would not decode, and whether the walk
    reached the closing ``]``. ``closed is False`` means the array was cut off. Shared
    by Stage B (``_json_findings``) and Stage A (``stage_a._salvage_array``) so the two
    stages cannot drift apart again.
    """
    dec = json.JSONDecoder()
    out: list[dict] = []
    skipped = 0
    closed = False
    i = start + 1
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text):
            break
        if text[i] == "]":
            closed = True
            break
        try:
            value, consumed = dec.raw_decode(text[i:])
        except json.JSONDecodeError:
            # This used to ``break``, which is right for the object that was being
            # written when the output cut -- there is nothing after it. It is wrong for
            # a malformed object in the middle, and that is the commoner case: it threw
            # away every *later* object too. The disney+ record is the proof. Its
            # response was 3,854 characters, opened with ``[``, closed with ``]``, and
            # was reported as "array opened but no complete object in it" because its
            # first evidence_quote held an unescaped ``"`` inside a German clause. One
            # bad quote, and a complete answer was recorded as empty (#63).
            nxt = _NEXT_ELEMENT.search(text, i + 1)
            if not nxt:
                break
            skipped += 1
            i = nxt.end() - 1          # the '{' itself; strictly ahead, so this ends
            continue
        if isinstance(value, dict):
            out.append(value)
        i += consumed
    return out, skipped, closed


RAW_RESPONSES_B = "raw_responses_stage_b.jsonl"


def summarise_calls(records: Iterable[dict]) -> dict:
    """Per-stage call counts from call records, for the stage report (v4).

    ``truncated`` counts calls that stopped on the output cap. In Stage B such a call
    is split and retried when its pack is large enough, so this is how often the cap
    bit, not how many findings were lost.
    """
    out = {"calls": 0, "truncated": 0, "blocked": 0, "context_overflow": 0,
           "transport_errors": 0, "output_cap_clipped_by_window": 0,
           "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
           "finish_reasons": {}}
    for r in records:
        out["calls"] += 1
        out["truncated"] += bool(r.get("truncated"))
        out["blocked"] += bool(r.get("blocked"))
        out["context_overflow"] += bool(r.get("context_overflow"))
        out["transport_errors"] += bool(r.get("error"))
        out["output_cap_clipped_by_window"] += bool(r.get("output_cap_clipped_by_window"))
        for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
            out[k] += int(r.get(k) or 0)
        fr = "not_reported" if r.get("finish_reason") is None else str(r["finish_reason"])
        out["finish_reasons"][fr] = out["finish_reasons"].get(fr, 0) + 1
    out["finish_reasons"] = dict(sorted(out["finish_reasons"].items()))
    return out


def _is_merge_failure(rec: dict) -> bool:
    """True for a failure record from the merge round rather than an extraction pass.

    ``is_merge`` is authoritative; the ``pass`` label is a fallback for records written
    before that field existed, so gate V14 can re-score runs already on disk rather than
    only future ones. Merge labels are ``"merge"`` and its split children (``"merge.a"``,
    ``"merge.b.a"``, ...), so the first dotted component decides.
    """
    if "is_merge" in rec:
        return bool(rec["is_merge"])
    return str(rec.get("pass", "")).split(".")[0] == "merge"


def score_v14(failures: Iterable[dict], n_candidates: int) -> dict:
    """Gate V14: how many Stage A candidates never reached a pass that answered.

    V8 asks whether every finding came from a real candidate; it says nothing about
    whether every candidate reached a pass that answered. The e4b pilot passed V8 with
    1,329 of 2,106 candidates (63%) lost to OOM'd passes, and the only visible symptom
    was that betterhelp reported 3 findings and looked like a quiet service.

    How much a failure cost is read off the record, not guessed from its prose (#67).
    This used to substring-match ``reason`` against "could not" / "too small to split" /
    "generation error". Those cover two of the three shapes a pass records; the
    third -- a pass that DID answer, with text that would not parse -- carries the
    anomaly text itself as its reason ("array opened but no complete object in it",
    "empty response", ...), matched nothing, and was scored at zero cost. Re-scoring the
    campaign found 441 candidates lost this way against the 9 the old rule reported, and
    six of the seven runs with a failure file were printing V14 PASS while losing
    candidates -- the same class of silent loss V14 was written to end.

    Merge-round failures are excluded, and that is not a loophole: ``_merge_round``
    falls back to round one's findings when the merge does not answer, and its
    candidates are stand-ins for those findings rather than Stage A candidates. Counting
    them would report a loss that did not happen, and could report more candidates lost
    than the service has.

    A pass that salvaged part of a cut-off array lost the candidates the model had not
    reached yet. That count is not recoverable from the response, so it is reported as a
    separate bound rather than folded into ``abandoned``: overstating the loss would be
    as misleading as the understatement this replaces.
    """
    failures = list(failures)          # walked more than once below
    extraction = [r for r in failures if not _is_merge_failure(r)]
    abandoned = sum(int(r.get("n_candidates") or 0) for r in extraction
                    if not int(r.get("n_salvaged") or 0))
    partial = [r for r in extraction if int(r.get("n_salvaged") or 0)]
    ok = abandoned == 0
    if ok:
        msg = (f"V14 PASS: every one of {n_candidates} candidates reached a "
               f"consolidation pass that answered")
    else:
        # The percentage is guarded rather than assumed unreachable: this gate is the
        # last line of a job that can run for 24 h, and crashing here would lose the
        # report for a run whose findings are already safely on disk.
        pct = f" ({100 * abandoned / n_candidates:.1f}%)" if n_candidates else ""
        msg = (f"V14 FAIL: {abandoned} of {n_candidates} candidates{pct} were in a "
               f"pass that never produced findings; every count below under-reports "
               f"by that much")
    return {
        "pass": ok,
        "abandoned_candidates": abandoned,
        "partially_answered_passes": len(partial),
        "candidates_in_partially_answered_passes":
            sum(int(r.get("n_candidates") or 0) for r in partial),
        "merge_round_failures_excluded": sum(1 for r in failures if _is_merge_failure(r)),
        "message": msg,
    }


def verify_provenance(findings_path: Path, candidates_path: Path) -> tuple[bool, str]:
    """Gate V8: every finding's ``source_candidate_ids`` resolve to real candidates."""
    known = set()
    with open(candidates_path) as f:
        for line in f:
            if line.strip():
                known.add(json.loads(line)["candidate_id"])

    total = bad = missing_field = 0
    with open(findings_path) as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            ids = rec.get("source_candidate_ids")
            if not ids:
                missing_field += 1
                continue
            if any(i not in known for i in ids):
                bad += 1

    if missing_field or bad:
        return False, (
            f"V8 FAIL: {missing_field}/{total} finding(s) carry no source_candidate_ids, "
            f"{bad}/{total} cite an id that is not in candidates.jsonl")
    return True, f"V8 PASS: all {total} findings trace to real candidates"
