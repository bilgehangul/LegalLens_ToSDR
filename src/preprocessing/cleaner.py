"""Text cleaning pipeline for Legal Lens document ingestion.

Functions:
    strip_html: Remove HTML tags, returning plain text.
    fix_encoding: Fix mojibake and encoding artifacts via ftfy.
    normalize_whitespace: Collapse multiple spaces/newlines.
    clean_text: Full pipeline (strip_html -> fix_encoding -> normalize_whitespace).
"""

from __future__ import annotations

import re

import ftfy
from bs4 import BeautifulSoup


def strip_html(text: str) -> str:
    """Remove HTML tags and return plain text.

    Uses BeautifulSoup with lxml parser. If no HTML-like characters are
    detected (no < or >), returns text unchanged to avoid parser overhead.
    """
    if not text:
        return text
    if "<" not in text and ">" not in text:
        return text
    soup = BeautifulSoup(text, "lxml")
    # get_text with separator can produce multiple spaces at tag boundaries
    result = soup.get_text(separator=" ")
    # Collapse runs of spaces (not newlines) produced by tag boundaries
    result = re.sub(r" {2,}", " ", result)
    return result.strip()


def fix_encoding(text: str) -> str:
    """Fix mojibake, smart quotes, and other encoding artifacts via ftfy."""
    return ftfy.fix_text(text)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces to single, 3+ newlines to 2, strip edges."""
    # Collapse multiple spaces (but not newlines) to single space
    text = re.sub(r"[^\S\n]+", " ", text)
    # Collapse 3+ newlines to exactly 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline: strip HTML, fix encoding, normalize whitespace."""
    text = strip_html(text)
    text = fix_encoding(text)
    text = normalize_whitespace(text)
    return text
