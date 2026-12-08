"""Finding generation pipeline: parse, verify, deduplicate, aggregate."""

from src.findings.aggregator import aggregate_findings
from src.findings.deduplicator import deduplicate_findings
from src.findings.parser import parse_findings
from src.findings.quote_verifier import verify_quotes

__all__ = [
    "parse_findings",
    "verify_quotes",
    "deduplicate_findings",
    "aggregate_findings",
]
