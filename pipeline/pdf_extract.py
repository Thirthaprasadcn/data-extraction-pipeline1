"""
pipeline/pdf_extract.py
-----------------------
Database-free PDF → Chunk helpers for the upload-and-extract UI.

The full Ingester resolves every chunk against ``curriculum_master`` and drops
unmatched chapters. For the standalone "upload a PDF and extract questions to
Excel" flow there is no curriculum DB, so these helpers build :class:`Chunk`
objects directly from the PDF's text — segmenting by the PDF outline when one is
present, otherwise by fixed-size windows — assigning a synthetic curriculum id
so downstream validation still passes.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import List, Optional

from pipeline.ingester import (
    Chunk,
    _default_ocr_fn,
    _derive_chunk_id,
    _extract_text_layer,
    _extract_toc_from_pdf,
    _split_text_by_headings,
)


def _fast_text_pypdf(pdf_path: str) -> str:
    """Extract text with pypdf — much faster than pdfminer for text-layer PDFs.

    Returns an empty string on any failure so the caller falls back to pdfminer.
    """
    try:
        import pypdf  # already a dependency

        reader = pypdf.PdfReader(pdf_path)
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(parts)
    except Exception:
        return ""


# UI/API language code -> tesseract traineddata code. The UI's "Content
# language" dropdown (backend/main.py's tsv_languages) offers every one of
# these; OCR must be able to target whichever script the uploaded textbook is
# actually printed in, not just English.
LANGUAGE_TO_TESSERACT = {
    "en": "eng", "kn": "kan", "hi": "hin", "ta": "tam", "te": "tel",
    "mr": "mar", "ur": "urd", "sa": "san", "ml": "mal", "bn": "ben",
    "gu": "guj", "pa": "pan", "or": "ori", "as": "asm",
}

# Every script the pack list above can name, "+"-joined for tesseract's
# multi-language mode. Used when the language is "auto"/unknown/unrecognized,
# so a scan still OCRs correctly instead of silently assuming English.
_OCR_ALL_LANGS = "+".join(sorted(set(LANGUAGE_TO_TESSERACT.values())))


def _tesseract_lang(language: Optional[str]) -> str:
    """Map the UI language to installed Tesseract data.

    For ``auto``, use OCR_LANG when configured. Asking Tesseract for every
    known script fails on native Windows installations that only have a small
    set of trained-data files installed.
    """
    code = (language or "").strip().lower()
    if code in LANGUAGE_TO_TESSERACT:
        return LANGUAGE_TO_TESSERACT[code]
    return os.environ.get("OCR_LANG", "").strip() or "eng"


def extract_pdf_text(pdf_path: str, ocr_fn=None, language: str = "auto") -> str:
    """Return the PDF's text, fastest path first.

    Order: pypdf (fast) → pdfminer (slower, more layout-aware) → OCR (scanned).
    The pypdf result is accepted only when it yields a reasonable amount of text,
    so sparse/garbled pypdf output still falls through to pdfminer.

    *language* only matters for the OCR fallback (scanned PDFs) — it selects
    which tesseract script pack(s) to read the page images with. text-layer
    PDFs are Unicode already and read correctly in any script regardless.
    """
    fast = _fast_text_pypdf(pdf_path)
    if fast and len(fast.strip()) >= 200:
        return fast

    text = _extract_text_layer(pdf_path)
    if text and text.strip():
        return text

    # pypdf produced *some* text but under the threshold — better than nothing.
    if fast and fast.strip():
        return fast

    if ocr_fn is not None:
        return ocr_fn(pdf_path)
    return _default_ocr_fn(pdf_path, lang=_tesseract_lang(language))


def split_pdf_into_sections(
    pdf_path: str,
    fallback_text: str,
    desired_sections: int = 5,
    max_pages: int = 10,
    max_chars: int = 48_000,
) -> List[tuple[str, str]]:
    """Return page-aware PDF sections suitable for parallel LLM requests.

    Text-layer PDFs retain true page ranges. The initial range size is chosen
    to create at least ``desired_sections`` tasks (when enough pages exist),
    while never exceeding ``max_pages``. Oversized ranges are split again by
    character count. For scanned PDFs, whose OCR fallback currently returns
    one text stream, equivalent balanced text windows are used.
    """
    pages: List[str] = []
    try:
        import pypdf

        reader = pypdf.PdfReader(pdf_path)
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception:
        pages = []

    useful_chars = sum(len(page) for page in pages)
    if pages and useful_chars >= 200:
        page_count = len(pages)
        group_size = max(1, min(max_pages, math.ceil(page_count / max(1, desired_sections))))
        sections: List[tuple[str, str]] = []
        for start in range(0, page_count, group_size):
            end = min(start + group_size, page_count)
            text = "\n\n".join(page for page in pages[start:end] if page).strip()
            if not text:
                continue
            windows = _window_chunks(text, max_chars)
            for part, window in enumerate(windows, start=1):
                label = f"Pages {start + 1}-{end}"
                if len(windows) > 1:
                    label += f" (section {part})"
                sections.append((label, window))
        if sections:
            return sections

    text = (fallback_text or "").strip()
    if not text:
        return []
    # Balance OCR/plain text across the available keys instead of leaving one
    # giant section on key 1. Keep the normal token-safe ceiling as an upper bound.
    balanced_chars = max(8_000, math.ceil(len(text) / max(1, desired_sections)))
    window_size = min(max_chars, balanced_chars)
    return [
        (f"Section {i + 1}", window)
        for i, window in enumerate(_window_chunks(text, window_size))
    ]


def pdf_hash(pdf_path: str) -> str:
    """Return the SHA-256 hex digest of the PDF file bytes (for traceability)."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _window_chunks(text: str, max_chars: int) -> List[str]:
    """Split *text* into windows of at most *max_chars*, breaking on whitespace."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    out: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            brk = text.rfind(" ", start + int(max_chars * 0.6), end)
            if brk != -1:
                end = brk
        out.append(text[start:end].strip())
        start = end
    return [c for c in out if c]


def build_chunks(
    pdf_path: str,
    board: str,
    grade: str,
    subject: str,
    language: str,
    source_reference: str,
    max_chars: int = 6000,
    ocr_fn=None,
) -> List[Chunk]:
    """Build :class:`Chunk` objects from a PDF with no curriculum DB required.

    Segments by the PDF outline when available (one chunk per heading), else by
    fixed-size windows. Each chunk gets a synthetic ``curriculum_id`` derived
    from its heading/sequence so validation downstream does not reject it.

    Args:
        pdf_path:         Path to the PDF.
        board/grade/subject/language/source_reference: runtime params echoed onto
                          every chunk.
        max_chars:        Target maximum characters per chunk when windowing.
        ocr_fn:           Optional OCR override for scanned PDFs.

    Returns:
        A list of :class:`Chunk` objects (possibly empty for a blank PDF).
    """
    full_text = extract_pdf_text(pdf_path, ocr_fn=ocr_fn, language=language)
    headings = _extract_toc_from_pdf(pdf_path)

    segments: List[tuple[str, str]] = []  # (heading, text)
    if headings:
        parts = _split_text_by_headings(full_text, headings)
        for heading, part in zip(headings, parts):
            for i, window in enumerate(_window_chunks(part, max_chars)):
                seg_heading = heading if i == 0 else f"{heading} (cont. {i})"
                segments.append((seg_heading, window))
    else:
        for window in _window_chunks(full_text, max_chars):
            segments.append(("", window))

    chunks: List[Chunk] = []
    for seq, (heading, seg_text) in enumerate(segments):
        curriculum_id = _synthetic_curriculum_id(heading, seq)
        chunks.append(
            Chunk(
                chunk_id=_derive_chunk_id(source_reference, seq),
                curriculum_id=curriculum_id,
                unit=heading or "",
                topic=heading or "",
                board=board,
                grade=grade,
                subject=subject,
                language=language,
                source_reference=source_reference,
                chunk_sequence=seq,
                text=seg_text,
            )
        )
    return chunks


def _synthetic_curriculum_id(heading: str, seq: int) -> str:
    """Derive a stable, pipe-free synthetic curriculum id for an unmapped chunk."""
    base = (heading or "").strip()
    if base:
        slug = "".join(c if c.isalnum() else "-" for c in base).strip("-")[:60]
        return f"UNMAPPED-{slug or seq}"
    return f"UNMAPPED-{seq}"
