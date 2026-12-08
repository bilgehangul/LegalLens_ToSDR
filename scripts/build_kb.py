"""Knowledge base builder CLI with evaluation-set exclusion.

Builds a FAISS + BM25 index from specified datasets, excluding all services
present in the test split to prevent data contamination (RAG-09).

The loader supports two source formats:
- harmonized JSONL (preferred)
- processed findings JSONL

Usage:
    python scripts/build_kb.py --kb-name combined --datasets tosdr,claudette --splits-dir data/splits

Functions:
    get_test_service_names: Extract unique service names from the test split.
    load_findings_for_datasets: Load findings from specified datasets.
    build_knowledge_base: Build the knowledge base with exclusion list.
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401  -- must precede src imports; see scripts/_bootstrap.py

from src.rag_utils.embedder import Embedder
from src.rag_utils.index_builder import build_index
from src.utils.schema import Finding

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Both halves of the evaluation set, not just test. A service held out for
# validation is still a service the model must never be handed labelled answers
# for -- the knowledge base is built from human annotations, so a val service in
# the index means retrieval returns the graded answer itself.
_EVAL_SPLITS = ("test.parquet", "val.parquet")


# Knowledge base entries that belong to the same company as an evaluation service
# but share no string form with it, so no amount of normalising will connect them.
# Gate V9's containment tier surfaced these for a human to rule on; this is the
# ruling. "adobe services" is evaluated against www.adobe.com's own annotations,
# "apple services" against Apple's own app -- retrieval there returns the graded
# answer about the same company's practices.
#
# Applied as EXACT knowledge-base names, deliberately not through the normalising
# tiers. The fuzzy path would read a domain core of "google" out of
# com.cybermind.google.superstarFashionGirl and drop 123 rows of an unrelated game.
#
# Costs 2,477 records, 1.9% of the index.
#
# How this list was arrived at matters, because for three rebuilds it was wrong in
# the same way each time. It is derived from gate_v9_report.json's
# near_matches_for_review. That report was itself truncating: it reported one KB
# name per evaluation service and one KB name per squashed key, so removing an
# entry only revealed the next one behind it. Each rebuild passed V9 and then
# turned up one more of a company's own policy pages on reading -- www.apple.com,
# then policies.google.com and 105_amazon.com, then Amazon.com. Fixing the gate
# (see the containment loop in scripts/gate_v9_kb_leakage.py) took the review list
# from 38 matches over 17 KB names to 72 over 22 and exposed four more Google
# properties at once. Do not shorten that loop again.
#
# Residual limit, stated rather than hidden: this list can only contain what the
# containment tier can surface, which is same-company pairs that share a substring.
# A KB entry named for a parent company that shares no letters with the evaluation
# service -- an "Alphabet" record against "google chrome" -- would not appear in the
# report and is not excluded here.
#
# Everything the gate flagged and this omits is a different company and must stay:
# canva (not canvas), LINE (not lineageos), support.office.com (not libreoffice),
# SlackerRadio (not slack), 207_reference.com (not wordreference),
# cloudfront.net and cdn.appcloudbox.net (neither is pcloud -- "ap|pcloud|box" is a
# letter coincidence), xiaoming-user-policy (not xiaomi),
# com.andrewshu.android.reddit (a third-party client, not Reddit),
# com.cybermind.google.superstarFashionGirl (a Cybermind game, not Google), and
# 744_minecraft.gamepedia.com (a wiki host's policy, not Mojang's).
_SAME_COMPANY_AS_AN_EVALUATION_SERVICE = {
    "Microsoft", "go.microsoft.com",                    # microsoft services
    "www.adobe.com", "Adobe",                           # adobe services
    "com.apple.movetoios", "www.apple.com",             # apple services
    "SamsungGlobal",                                    # samsung
    "Google", "policies.google.com", "www.google.com",  # google chrome, analytics
    "591_google.com", "docs.google.com",                #   "
    "sites.google.com",                                 #   "
    "Snap",                                             # snapchat
    "Amazon", "105_amazon.com", "Amazon.com",           # amazon aws, prime video
}


def _services_in_split_dir(splits_dir: Path) -> set[str]:
    """Unique service names across every evaluation split in one seed directory."""
    names: set[str] = set()
    for split in _EVAL_SPLITS:
        path = splits_dir / split
        if not path.exists():
            logger.warning("%s not found; not excluded.", path)
            continue
        df = pd.read_parquet(path)
        if "service_name" not in df.columns:
            logger.warning("No 'service_name' column in %s; not excluded.", path)
            continue
        names |= {str(s) for s in df["service_name"].dropna().unique()}
    return names


def get_test_service_names(splits_dir: Path) -> list[str]:
    """Every service the knowledge base must not contain.

    If *splits_dir* holds ``seed_*`` subdirectories the exclusion set is the
    **union across all of them**, so one index is valid for every seed. Building
    against a single seed's splits produces a knowledge base that is clean for
    that seed and contaminated for the other four -- gate V9 measured ~58 of 69
    test services leaking on each non-42 seed from exactly that mistake.

    Parameters
    ----------
    splits_dir : Path
        Either a seed directory containing the parquet splits, or their parent
        containing ``seed_*`` directories.

    Returns
    -------
    list[str]
        Unique service names held out for evaluation.
    """
    splits_dir = Path(splits_dir)
    seed_dirs = sorted(d for d in splits_dir.glob("seed_*") if d.is_dir())

    if seed_dirs:
        names: set[str] = set()
        for seed_dir in seed_dirs:
            found = _services_in_split_dir(seed_dir)
            logger.info("%s: %d evaluation services", seed_dir.name, len(found))
            names |= found
        logger.info("Union over %d seed(s): %d services to exclude from KB.",
                    len(seed_dirs), len(names))
    else:
        names = _services_in_split_dir(splits_dir)
        logger.info("Found %d evaluation services to exclude from KB.", len(names))

    if not names:
        logger.warning("No exclusions found under %s -- KB will be unfiltered.",
                       splits_dir)
    return sorted(names)


def load_findings_for_datasets(datasets: list[str]) -> list[Finding]:
    """Load findings from datasets, preferring harmonized JSONL.

    Search order for each dataset (first found is used):
    1) data/harmonized/{dataset}.jsonl (with dataset aliases supported)
    2) data/processed/{dataset}/findings.jsonl
    3) data/processed/{dataset}.jsonl

    Parameters
    ----------
    datasets : list[str]
        Dataset names to load (e.g., ``["tosdr", "claudette"]``).

    Returns
    -------
    list[Finding]
        Combined findings from all specified datasets.
    """
    return _load_findings_for_datasets_impl(datasets, data_dir=Path("data"), source_format="auto")


def _dataset_aliases(name: str) -> list[str]:
    """Return candidate dataset IDs for path resolution."""
    aliases = {
        "tosdr": ["tosdr_services"],
        "claudette": ["claudette_unfair_tos"],
    }
    out = [name]
    out.extend(aliases.get(name, []))
    return out


def _normalize_label(label: str) -> str:
    return label.lower().replace(" ", "_").replace("-", "_")


def _judgment_from_polarity(polarity: str | None) -> str:
    v = (polarity or "").strip().lower()
    mapping = {
        "good": "good",
        "positive": "good",
        "bad": "bad",
        "negative": "bad",
        "neutral": "neutral",
        "blocker": "blocker",
    }
    return mapping.get(v, "neutral")


def _severity_from_judgment(judgment: str) -> int:
    mapping = {"good": 20, "neutral": 50, "bad": 75, "blocker": 95}
    return mapping[judgment]


def _harmonized_to_finding(record: dict, dataset_name: str, row_idx: int) -> Finding:
    """Convert one harmonized row into a Finding for KB indexing."""
    extra = record.get("extra") or {}
    labels = record.get("labels") or []
    text = record.get("text", "")
    source = record.get("source") or dataset_name

    if extra.get("summary"):
        title = str(extra["summary"])
    elif labels:
        title = str(labels[0])
    else:
        title = (text[:80] + "...") if len(text) > 80 else text

    topic = _normalize_label(str(labels[0])) if labels else "other"
    judgment = _judgment_from_polarity(record.get("polarity"))
    severity_score = _severity_from_judgment(judgment)
    explanation = str(extra.get("case_description") or text)

    point_id = extra.get("point_id")
    stable_suffix = str(point_id) if point_id is not None else str(row_idx)
    now = datetime.now(timezone.utc).isoformat()
    finding_id = f"kb_{dataset_name}_{stable_suffix}"
    doc_id = f"{dataset_name}_{source}_{stable_suffix}"

    return Finding(
        finding_id=finding_id,
        doc_id=doc_id,
        service_name=str(source),
        document_type="harmonized",
        title=title,
        topic=topic,
        judgment=judgment,
        severity_score=severity_score,
        explanation=explanation,
        evidence_quote=text,
        pipeline="kb_seed",
        model="human_harmonized",
        prompt_version="harmonized",
        run_id=f"kb_build_{uuid.uuid4().hex[:8]}",
        timestamp=now,
    )


def _load_harmonized_jsonl(path: Path, dataset_name: str) -> list[Finding]:
    findings: list[Finding] = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            findings.append(_harmonized_to_finding(record, dataset_name, idx))
    return findings


def _load_processed_findings_jsonl(path: Path) -> list[Finding]:
    findings: list[Finding] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                findings.append(Finding(**data))
    return findings


def _load_findings_for_datasets_impl(
    datasets: list[str],
    data_dir: Path,
    source_format: str = "auto",
) -> list[Finding]:
    """Internal loader supporting harmonized-first or explicit source format."""
    if source_format not in {"auto", "harmonized", "processed"}:
        raise ValueError(f"Unknown source_format={source_format!r}")

    findings: list[Finding] = []

    for dataset_name in datasets:
        candidates = _dataset_aliases(dataset_name)

        harmonized_paths = [data_dir / "harmonized" / f"{name}.jsonl" for name in candidates]
        processed_paths = (
            [data_dir / "processed" / name / "findings.jsonl" for name in candidates]
            + [data_dir / "processed" / f"{name}.jsonl" for name in candidates]
        )
        if source_format == "harmonized":
            paths = [("harmonized", p) for p in harmonized_paths]
        elif source_format == "processed":
            paths = [("processed", p) for p in processed_paths]
        else:
            paths = [("harmonized", p) for p in harmonized_paths] + [("processed", p) for p in processed_paths]

        loaded = False
        for kind, path in paths:
            if not path.exists():
                continue
            before = len(findings)
            if kind == "harmonized":
                findings.extend(_load_harmonized_jsonl(path, dataset_name))
            else:
                findings.extend(_load_processed_findings_jsonl(path))
            logger.info(
                "Loaded %d findings from %s (%s)",
                len(findings) - before,
                path,
                kind,
            )
            loaded = True
            break
        if not loaded:
            logger.warning(
                "No %s findings file found for dataset: %s",
                source_format if source_format != "auto" else "harmonized/processed",
                dataset_name,
            )

    return findings


def build_knowledge_base(
    kb_name: str,
    datasets: list[str],
    splits_dir: Path,
    data_dir: Path = Path("data"),
    embedding_config: str = "configs/embedding/minilm.yaml",
    source_format: str = "auto",
    embedder=None,
) -> Path:
    """Build knowledge base index with test-set exclusion.

    Steps:
    1. Load findings from specified datasets.
    2. Read test split service names for exclusion.
    3. Call :func:`build_index` with the exclusion list.

    Parameters
    ----------
    kb_name : str
        Name for the knowledge base (directory name under ``data/indices/``).
    datasets : list[str]
        Dataset names to include.
    splits_dir : Path
        Directory containing train/val/test Parquet splits.
    data_dir : Path
        Root data directory for index output.
    embedding_config : str
        YAML config path for the sentence-transformers embedder.
    source_format : str
        One of ``auto``, ``harmonized``, ``processed``.
    embedder
        Optional embedder instance (for testing).

    Returns
    -------
    Path
        Directory where index was written.
    """
    # 1. Load findings
    findings = _load_findings_for_datasets_impl(datasets, data_dir=data_dir, source_format=source_format)
    logger.info("Loaded %d total findings from %d datasets.", len(findings), len(datasets))

    # 1a. Same-company entries -- see the constant for why each one is here.
    before = len(findings)
    findings = [f for f in findings
                if f.service_name not in _SAME_COMPANY_AS_AN_EVALUATION_SERVICE]
    logger.info("Dropped %d records belonging to the same company as an "
                "evaluation service.", before - len(findings))

    # 1b. Build embedder from config unless dependency-injected
    if embedder is None:
        embedder = Embedder.get_or_create(embedding_config)

    # 2. Get test-set exclusion list
    exclusion_list = get_test_service_names(splits_dir)
    logger.info("Excluding %d evaluation services (test + val) from KB.",
                len(exclusion_list))

    # 3. Build index with exclusion
    index_dir = build_index(
        findings=findings,
        kb_name=kb_name,
        exclusion_list=exclusion_list,
        embedder=embedder,
        data_dir=data_dir,
    )

    logger.info("Knowledge base '%s' built at %s", kb_name, index_dir)
    return index_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for knowledge base building."""
    parser = argparse.ArgumentParser(
        description="Build RAG knowledge base with evaluation-set exclusion."
    )
    parser.add_argument(
        "--kb-name",
        required=True,
        help="Name for the knowledge base (e.g., 'combined').",
    )
    parser.add_argument(
        "--datasets",
        required=True,
        help="Comma-separated dataset names (e.g., 'tosdr,claudette,opp115').",
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits",
        help="Directory containing train/val/test Parquet splits (default: data/splits).",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory for index output (default: data).",
    )
    parser.add_argument(
        "--embedding-config",
        default="configs/embedding/minilm.yaml",
        help="Embedder YAML config path (default: configs/embedding/minilm.yaml).",
    )
    parser.add_argument(
        "--source-format",
        default="auto",
        choices=["auto", "harmonized", "processed"],
        help="KB source format preference (default: auto, prefers harmonized).",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    datasets = [d.strip() for d in args.datasets.split(",")]

    build_knowledge_base(
        kb_name=args.kb_name,
        datasets=datasets,
        splits_dir=Path(args.splits_dir),
        data_dir=Path(args.data_dir),
        embedding_config=args.embedding_config,
        source_format=args.source_format,
    )


if __name__ == "__main__":
    main()
