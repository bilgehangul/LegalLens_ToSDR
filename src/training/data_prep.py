"""Training data preparation for v2 fine-tuning (TRL 1.5.1, LoRA / QLoRA).

Emits a ``Dataset`` with ``prompt`` and ``completion`` columns. That column pair is not
cosmetic: TRL 1.5.1 computes the completion-only loss mask from it, and the alternative
routes do not work in this version -- ``DataCollatorForCompletionOnlyLM`` was removed
(importing it raises), and passing ``formatting_func`` alongside
``completion_only_loss=True`` raises. Verified against the installed library.

Three things here are corrections of specific, measured v1 defects:

1. **No imputed polarity.** v1 did ``_POLARITY_TO_JUDGMENT.get(polarity, "neutral")``,
   so the 72.4% of harmonized rows whose polarity is NULL were all trained as
   "neutral" -- and every aux_only adapter collapsed to emitting nothing but neutral.
   The four NULL datasets (c3pa, opp115, ppgdpr, goppc150) are labelled with what a
   clause is *about*, not whether it is good or bad; "Data Retention Period" has no
   valence and there is no field to recover one from. Here they supervise a separate
   category task whose completion has no judgment field at all, so judgment is absent
   from the loss rather than invented.

2. **Multi-finding completions.** v1 wrapped every example as a one-element array, so
   the model only ever saw "one excerpt -> one finding" and reproduced that at
   inference. Consecutive clauses from the same source document are packed into one
   synthetic excerpt here, so a training completion carries as many findings as the
   excerpt has clauses -- the shape Stage A actually asks for.

3. **The training prompt is the inference prompt.** Built from the same template file
   Stage A uses, so there is no train/inference skew to discover later.

The category task is also **capped** relative to the findings task -- see
``DEFAULT_CATEGORY_RATIO``. Uncapped it is 93% of the augmented arm, which is an
accident of the aux datasets being larger, not a statement that categorisation matters
13x more than the task Stage A actually issues.

Deliberately absent: empty-array examples. No-clause chunks are excluded from the
training set (recorded decision), which biases the model toward over-emission rather
than under-emission. That asymmetry is the right one for this task -- a spurious
finding is visible and removable in review, a missing one is not.
"""
from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from datasets import Dataset
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

# Judgment supervision comes from ToS;DR only. app350 and claudette carry real
# polarity, but their label spaces are not ToS;DR's ("unfair clause" is not a judgment
# on the same axis as good/bad/neutral/blocker), and mixing them is what made v1's data
# arms incomparable. They supervise the category task instead, with their polarity
# unused rather than reinterpreted.
#
# Overridable per arm via ``training.judgment_datasets``, for one purpose: the aux_only
# ablation, which by definition has no ToS;DR and so would otherwise produce an arm with
# zero findings-task examples -- every example on the *categorize* prompt and 3-field
# schema, which is not the prompt or schema Stage A issues at inference. There the
# label-space objection above does not apply, because there is nothing to mix with: an
# aux label space is the treatment. Measured for that arm (seed_42): 4,263 examples,
# 33.3% findings-task, against 13,251 / 0.0% with the default. Every other arm leaves
# this key unset and is unchanged.
JUDGMENT_DATASETS = {"tosdr", "tosdr_services"}

# Everything else supervises category only. Listed explicitly rather than derived as
# "not ToS;DR" so that a newly added dataset has to be classified on purpose.
CATEGORY_DATASETS = {
    "c3pa", "opp115", "ppgdpr", "goppc150",
    "app350", "claudette", "claudette_unfair_tos",
}

_VALID_JUDGMENTS = {"good", "bad", "neutral", "blocker"}

# Real polarity vocabularies, mapped only where the source label means the same thing.
# There is no default: a polarity this does not cover makes the row category-only.
_POLARITY_TO_JUDGMENT = {
    "good": "good", "positive": "good",
    "bad": "bad", "negative": "bad",
    "neutral": "neutral",
    "blocker": "blocker",
}

# Target size of a synthetic excerpt, in words. Chosen to sit just under the
# legal_structure chunker's 1024-token budget (~750 words) so training excerpts and
# inference chunks are the same order of magnitude.
EXCERPT_TARGET_WORDS = 600
MAX_CLAUSES_PER_EXCERPT = 12

# How many category-task examples may accompany each findings-task example.
#
# Uncapped, the augmented arm measured 1,365 findings-task examples against 16,946
# category-task ones -- 7% / 93%. The aux datasets are 11x larger than ToS;DR simply
# because they are clause-level annotations of the same kind of document, not because
# the category task is 11x more important. Judgment, severity and explanation are
# supervised *only* by the findings task, and that is the task Stage A actually issues
# at inference; letting it be outnumbered 13:1 risks the augmented adapters preferring
# the three-field schema, which is v1's aux collapse arriving by a different road.
#
# 2.0 keeps the auxiliary signal clearly dominant in the category half while leaving the
# findings task a third of the examples. Override per arm with
# ``training.max_category_ratio``; 0 disables the cap.
DEFAULT_CATEGORY_RATIO = 2.0

# Fixed, so an arm rebuilt from the same file is the same dataset.
SHUFFLE_SEED = 20260807


def prepare_sft_data(cfg: DictConfig) -> Dataset:
    """Build the SFT dataset for one training arm.

    ``cfg.training.datasets`` selects the arm:
      ``["tosdr"]``          -> the clean ToS;DR-only baseline
      ``["tosdr", "opp115", ...]`` -> augmented, ToS;DR plus category-task auxiliaries
    """
    train_file = Path(cfg.dataset.train_file)
    allowed = set(cfg.training.datasets)
    use_all = "all" in allowed

    findings_tpl = _read_prompt(cfg, "training.findings_prompt_path",
                                "prompts/stage_a/v2_extract.txt")
    category_tpl = _read_prompt(cfg, "training.category_prompt_path",
                                "prompts/stage_a/v2_categorize.txt")

    judgment_datasets = set(OmegaConf.select(
        cfg, "training.judgment_datasets", default=None) or JUDGMENT_DATASETS)
    if judgment_datasets != JUDGMENT_DATASETS:
        logger.info("judgment supervision overridden for this arm: %s",
                    sorted(judgment_datasets))

    records = _load_jsonl(train_file)
    kept = [r for r in records
            if use_all or _dataset_key(r) in allowed or r.get("dataset") in allowed]
    kept = _filter_splits(cfg, kept)

    findings: list[dict] = []
    category: list[dict] = []
    for (dataset, _source), rows in _group_by_document(kept).items():
        judgment_task = dataset in judgment_datasets
        template = findings_tpl if judgment_task else category_tpl
        for clauses in _pack_clauses(rows):
            objs = [_row_to_finding(r, judgment_task) for r in clauses]
            objs = [o for o in objs if o]
            if not objs:
                continue
            (findings if judgment_task else category).append({
                "prompt": _render(template, "\n\n".join(
                    (c.get("text") or "").strip() for c in clauses)),
                "completion": json.dumps(objs, ensure_ascii=False, indent=None),
                "_dataset": dataset,
            })

    ratio = float(OmegaConf.select(
        cfg, "training.max_category_ratio", default=DEFAULT_CATEGORY_RATIO))
    if findings and category and ratio > 0:
        category = _cap_category(category, len(findings), ratio)

    examples = findings + category
    if not examples:
        raise ValueError(
            f"no training examples produced from {train_file} for datasets={sorted(allowed)}"
            " -- check training.datasets against the 'dataset' field in the file")

    # Interleave the two tasks. Without this the findings examples are every example in
    # the first third and none thereafter, so the last optimizer steps of every epoch see
    # only the category schema regardless of what the overall mixture says.
    random.Random(SHUFFLE_SEED).shuffle(examples)

    n_obj = sum(e["completion"].count('{"') for e in examples)
    n_multi = sum(1 for e in examples if e["completion"].count('{"') > 1)
    logger.info(
        "SFT data prep: %d rows -> %d examples (%d findings-task, %d category-task), "
        "%d objects total, %.1f objects/example, %.0f%% multi-object",
        len(kept), len(examples), len(findings), len(category),
        n_obj, n_obj / len(examples), 100.0 * n_multi / len(examples))
    if findings and category:
        logger.info("mixture: %.0f%% findings-task / %.0f%% category-task",
                    100.0 * len(findings) / len(examples),
                    100.0 * len(category) / len(examples))

    return Dataset.from_list([{k: v for k, v in e.items() if not k.startswith("_")}
                              for e in examples])


def _filter_splits(cfg: DictConfig, rows: list[dict]) -> list[dict]:
    """Restrict to ``training.allowed_splits`` when it is set.

    Redundant for the configured training files -- ``train.parquet`` and
    ``train_augmented.parquet`` *are* the train split, and their ``split`` column is null
    for 110,764 of 132,533 rows, which is why the null-split default has to be "keep".
    Kept anyway because the only thing standing between this function and training on the
    test set is that ``dataset.train_file`` happens to point at the right file, and that
    is a one-line mistake to make.
    """
    allowed = OmegaConf.select(cfg, "training.allowed_splits", default=None)
    if not allowed:
        return rows
    allowed = set(allowed)
    keep_null = bool(OmegaConf.select(cfg, "training.include_null_split", default=True))
    out = [r for r in rows
           if (r.get("split") in allowed) or (keep_null and not r.get("split"))]
    if len(out) != len(rows):
        logger.info("split filter %s (null kept: %s): %d of %d rows",
                    sorted(allowed), keep_null, len(out), len(rows))
    return out


def _cap_category(category: list[dict], n_findings: int, ratio: float) -> list[dict]:
    """Subsample the category task to ``ratio`` examples per findings example.

    Round-robin across datasets rather than proportional: c3pa alone is 45k of the 109k
    aux rows, so proportional sampling would spend most of the budget on one annotation
    taxonomy. Taking turns gives every aux dataset the same voice until it runs out, and
    redistributes what a small dataset cannot fill. Order within each dataset is file
    order, so the result is deterministic and does not depend on a seed.

    Logs what it dropped. A cap that reports 4,095 examples without saying it discarded
    12,851 reads as "this is all the data there was", which is how a silent limit
    becomes a finding-count you cannot explain six weeks later.
    """
    budget = int(n_findings * ratio)
    if len(category) <= budget:
        return category

    queues: dict[str, list[dict]] = defaultdict(list)
    for e in category:
        queues[e["_dataset"]].append(e)

    kept: list[dict] = []
    order = sorted(queues)
    cursors = dict.fromkeys(order, 0)
    while len(kept) < budget:
        progressed = False
        for ds in order:
            if len(kept) >= budget:
                break
            i = cursors[ds]
            if i < len(queues[ds]):
                kept.append(queues[ds][i])
                cursors[ds] = i + 1
                progressed = True
        if not progressed:
            break

    per_ds = {ds: cursors[ds] for ds in order}
    logger.info(
        "category task capped at %.1fx the findings task: %d of %d examples kept "
        "(%d dropped); per dataset %s",
        ratio, len(kept), len(category), len(category) - len(kept),
        ", ".join(f"{ds} {per_ds[ds]}/{len(queues[ds])}" for ds in order))
    return kept


# ---------------------------------------------------------------------------
# Row -> training object
# ---------------------------------------------------------------------------


def _row_to_finding(row: dict, judgment_task: bool) -> dict | None:
    """One harmonized row as one output object, or None if it cannot be represented.

    Returning None rather than a default-filled object is the whole point: a row with
    no usable judgment is dropped from the findings task instead of being taught as
    "neutral".
    """
    text = (row.get("text") or "").strip()
    if not text:
        return None
    extra = _as_dict(row.get("extra"))
    labels = _as_labels(row.get("labels"))

    title = extra.get("summary") or (labels[0] if labels else "")
    if not title:
        return None
    topic = _topic(extra, labels)
    quote = " ".join(text.split()[:60])

    if not judgment_task:
        # The category task's only output of substance is the topic. A row without a
        # usable one has nothing to teach here, so it goes rather than carrying "other".
        if not topic:
            return None
        return {"title": str(title), "topic": topic, "evidence_quote": quote}

    # The findings task keeps the row even when the topic is weak: judgment supervision
    # comes from ToS;DR alone and is scarce (966 examples against the category task's
    # thousands), and the fields that matter here -- judgment, severity, explanation --
    # are all still real. In practice every ToS;DR row resolves via topic_id, so this
    # fallback is a guard rather than a path.
    obj = {"title": str(title), "topic": topic or "other", "evidence_quote": quote}

    judgment = _POLARITY_TO_JUDGMENT.get(
        (row.get("polarity") or "").lower().strip())
    if judgment not in _VALID_JUDGMENTS:
        # The row cannot supervise judgment. v1 called this "neutral" and that single
        # default is what collapsed the aux adapters.
        return None

    case_desc = extra.get("case_description")
    if isinstance(case_desc, dict):
        case_desc = case_desc.get("summary") or case_desc.get("text")
    obj.update({
        "judgment": judgment,
        "severity_score": _severity(row, judgment),
        "explanation": str(case_desc or text),
    })
    # Field order matching the prompt's own schema block, so the model sees one layout.
    return {k: obj[k] for k in
            ("title", "topic", "judgment", "severity_score", "explanation",
             "evidence_quote")}


# Labels that are not topics, however they are spelled. "fair" is claudette's fairness
# verdict (88.6% of its rows), "other" is opp115's and ppgdpr's miscellaneous bucket
# (83.9% of ppgdpr). Supervising ``topic`` with any of these teaches the model that
# "categorise this clause" can be answered without categorising it.
_NON_TOPICS = {"", "other", "fair", "unfair", "none", "n_a", "na", "unknown", "misc"}


def _topic(extra: dict, labels: list[str]) -> str:
    """The ``topic`` supervision target, or "" when the row has no usable one.

    ToS;DR rows carry ``extra.topic_id``, which resolves to one of the 25 canonical
    topics -- the same vocabulary the review workbooks use, so training labels and the
    sheets the findings are reviewed in finally speak the same language.

    Falling back to ``labels[0]`` is only right for the aux datasets, whose labels really
    are category names ("Data Retention Period"). For ToS;DR, ``labels[0]`` is the *case
    title*: 239 distinct values over 9,490 rows, which is how ``topic`` came out as
    ``your_personal_data_is_aggregated_into_statistics`` -- a snake_cased restatement of
    the title, not a category.

    Returns "" for a label that cannot be a topic: a bare GDPR article number
    (goppc150's entire label space is ``"11"``, ``"8"``, ``"17.1"`` -- the article names
    appear nowhere in the corpus, only ``extra.raw_label: "8,9,11"``), or one of
    ``_NON_TOPICS``.
    """
    from src.utils.topics import slug, topic_slug_for

    topic = topic_slug_for(extra.get("topic_id"))
    if topic:
        return topic
    candidate = slug(extra.get("topic") or (labels[0] if labels else ""))
    if candidate in _NON_TOPICS or _is_number(candidate):
        return ""
    return candidate


def _is_number(s: str) -> bool:
    return bool(s) and all(c.isdigit() or c == "_" for c in s)


def _severity(row: dict, judgment: str) -> int:
    """Prefer a real severity from the source; fall back to a band midpoint.

    v1 derived severity from judgment alone, which made it a deterministic function of
    another output field -- the model could learn the mapping without reading anything,
    and the number carried no information.
    """
    extra = _as_dict(row.get("extra"))
    for key in ("severity", "severity_score", "weight"):
        val = extra.get(key)
        if isinstance(val, (int, float)) and 0 <= float(val) <= 100:
            return int(val)
    return {"good": 30, "neutral": 50, "bad": 70, "blocker": 90}[judgment]


# ---------------------------------------------------------------------------
# Grouping and packing
# ---------------------------------------------------------------------------


def _group_by_document(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Bucket rows by (dataset, source document), preserving file order.

    Order matters: consecutive rows from one document are adjacent clauses, so packing
    them together produces an excerpt that reads like a real passage rather than a bag
    of unrelated sentences.
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(_dataset_key(r), str(r.get("source") or ""))].append(r)
    return groups


def _pack_clauses(rows: list[dict]) -> list[list[dict]]:
    """Greedily pack consecutive clauses into excerpt-sized groups."""
    out: list[list[dict]] = []
    cur: list[dict] = []
    words = 0
    for r in rows:
        n = len((r.get("text") or "").split())
        if cur and (words + n > EXCERPT_TARGET_WORDS
                    or len(cur) >= MAX_CLAUSES_PER_EXCERPT):
            out.append(cur)
            cur, words = [], 0
        cur.append(r)
        words += n
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _render(template: str, chunk_text: str) -> str:
    """Fill the Stage A template, leaving the optional context slots empty.

    ``str.replace`` rather than ``str.format``: the templates contain literal ``{{``
    JSON braces meant for the model, and formatting them here would consume the
    escaping and hand the model a different schema block than inference does.
    """
    return (template
            .replace("{context_block}", "")
            .replace("{location_note}", "")
            .replace("{chunk_text}", chunk_text)
            .replace("{{", "{").replace("}}", "}"))


def _read_prompt(cfg: DictConfig, key: str, default: str) -> str:
    return Path(OmegaConf.select(cfg, key, default=default)).read_text(encoding="utf-8")


def _dataset_key(row: dict) -> str:
    ds = str(row.get("dataset") or "")
    if ds in {"tosdr", "tosdr_services"}:
        return "tosdr"
    if ds in {"claudette", "claudette_unfair_tos"}:
        return "claudette"
    return ds


def _as_dict(val) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def _as_labels(val) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (str, bytes)):
        return [val.decode("utf-8", "replace") if isinstance(val, bytes) else val]
    try:
        return [(l.decode("utf-8", "replace") if isinstance(l, bytes) else str(l))
                for l in val]
    except TypeError:
        return [str(val)]


def _load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict(orient="records")
    records: list[dict] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records
