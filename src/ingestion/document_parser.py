"""Document ingestion for Legal Lens.

Ingests legal documents from URL, .txt, .docx, and .pdf sources into
validated Pydantic Document objects. All raw text is cleaned via the
preprocessing pipeline before Document creation.

Functions:
    ingest_txt: Ingest a plain text file.
    ingest_docx: Ingest a .docx file, extracting sections from heading styles.
    ingest_pdf: Ingest a PDF file using pymupdf.
    ingest_url: Ingest a web page using trafilatura (with bs4 fallback).
    ingest_document: Dispatch to the correct ingester based on source type.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import fitz  # pymupdf
import trafilatura
from bs4 import BeautifulSoup
from docx import Document as DocxDocument

from src.preprocessing.cleaner import clean_text
from src.utils.schema import Document, DocumentSection


def _make_metadata(source: str, service_name: str, document_type: str) -> dict:
    """Build common metadata fields for a Document."""
    return {
        "doc_id": str(uuid.uuid4()),
        "service_name": service_name,
        "document_type": document_type,
        "source": source,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }


def ingest_txt(path: Path, service_name: str, document_type: str) -> Document:
    """Ingest a plain .txt file into a Document."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    cleaned = clean_text(raw)
    meta = _make_metadata(str(path), service_name, document_type)
    return Document.model_validate({
        **meta,
        "raw_text": cleaned,
        "sections": [{"text": cleaned}],
    })


def ingest_docx(path: Path, service_name: str, document_type: str) -> Document:
    """Ingest a .docx file, extracting sections from heading styles."""
    path = Path(path)
    docx_doc = DocxDocument(str(path))

    sections: list[dict] = []
    current_heading: str | None = None
    current_texts: list[str] = []

    for para in docx_doc.paragraphs:
        if para.style and para.style.name and para.style.name.startswith("Heading"):
            # Flush previous section
            if current_texts:
                sections.append({
                    "heading": current_heading,
                    "text": clean_text("\n".join(current_texts)),
                })
            current_heading = para.text.strip()
            current_texts = []
        else:
            text = para.text.strip()
            if text:
                current_texts.append(text)

    # Flush last section
    if current_texts or current_heading:
        sections.append({
            "heading": current_heading,
            "text": clean_text("\n".join(current_texts)) if current_texts else "",
        })

    # Build raw_text from all sections
    all_text = "\n\n".join(
        (f"{s['heading']}\n{s['text']}" if s.get("heading") else s["text"])
        for s in sections
    )
    raw_text = clean_text(all_text) if all_text else ""

    meta = _make_metadata(str(path), service_name, document_type)
    return Document.model_validate({
        **meta,
        "raw_text": raw_text,
        "sections": sections if sections else [{"text": raw_text}],
    })


def ingest_pdf(path: Path, service_name: str, document_type: str) -> Document:
    """Ingest a PDF file using pymupdf, extracting text page by page."""
    path = Path(path)
    pdf_doc = fitz.open(str(path))
    pages_text = []
    for page in pdf_doc:
        pages_text.append(page.get_text())
    pdf_doc.close()

    raw = "\n".join(pages_text)
    cleaned = clean_text(raw)

    meta = _make_metadata(str(path), service_name, document_type)
    return Document.model_validate({
        **meta,
        "raw_text": cleaned,
        "sections": [{"text": cleaned}],
    })


def ingest_url(url: str, service_name: str, document_type: str) -> Document:
    """Ingest a web page using trafilatura, with bs4 fallback."""
    downloaded = trafilatura.fetch_url(url)
    extracted = None
    if downloaded:
        extracted = trafilatura.extract(downloaded)

    if extracted:
        cleaned = clean_text(extracted)
    elif downloaded:
        # Fallback: use BeautifulSoup to extract text from raw HTML
        soup = BeautifulSoup(downloaded, "lxml")
        cleaned = clean_text(soup.get_text(separator=" "))
    else:
        raise ValueError(f"Failed to fetch content from URL: {url}")

    meta = _make_metadata(url, service_name, document_type)
    return Document.model_validate({
        **meta,
        "raw_text": cleaned,
        "sections": [{"text": cleaned}],
    })


def ingest_document(source: str, service_name: str, document_type: str) -> Document:
    """Dispatch to the correct ingester based on source type.

    URLs (http:// or https://) go to ingest_url.
    File paths are dispatched by extension: .txt, .docx, .pdf.
    Raises ValueError for unsupported formats.
    """
    if source.startswith("http://") or source.startswith("https://"):
        return ingest_url(source, service_name, document_type)

    path = Path(source)
    ext = path.suffix.lower()

    dispatch = {
        ".txt": ingest_txt,
        ".docx": ingest_docx,
        ".pdf": ingest_pdf,
    }

    if ext not in dispatch:
        raise ValueError(f"Unsupported format: {ext!r} (source: {source})")

    return dispatch[ext](path, service_name, document_type)
