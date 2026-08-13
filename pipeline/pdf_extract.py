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


import re as _re

# Patterns that indicate the start of an "Answers" section in educational PDFs.
# Matches headings like "Answers", "ANSWERS", "Answer Key", "Solutions",
# "II. Answers", "उत्तर", "ಉತ್ತರಗಳು" at the start of a line.
# Does NOT match "Answer the following" (that's a question heading).
_ANSWER_SECTION_RE = _re.compile(
    r"^\s*(?:(?:[IVX]+|\d+)\s*[.)\:\-]\s*)?"
    r"(?:answers?(?:\s+key)?|answer\s*key|solutions?|"
    r"उत्तर(?:माला)?|ಉತ್ತರಗಳು|ಉತ್ತರ|"
    r"விடைகள்|సమాధానాలు|उत्तरे)"
    r"(?:\s+(?:section|key))?"
    r"\s*[:.\-]?\s*$",
    _re.IGNORECASE | _re.MULTILINE,
)

# Patterns that indicate question boundaries (for detecting Q&A structure)
_QUESTION_MARKER_RE = _re.compile(
    r"(?:^|\n)\s*(?:Q\.?\s*\d+|q\.?\s*\d+|\d+\s*[.)]\s|"
    r"(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\s*[.)]\s)",
    _re.MULTILINE,
)


def _find_answer_section_start(text: str) -> Optional[int]:
    """Return the character offset where an 'Answers' section begins, or None.

    This identifies the boundary between questions and answers in PDFs that
    have them in separate sections (common in LBA/question papers). Prefers
    the last heading that still leaves a substantial question block before it,
    so a table-of-contents 'Answers' line is ignored.
    """
    matches = list(_ANSWER_SECTION_RE.finditer(text or ""))
    if not matches:
        return None
    for match in reversed(matches):
        if match.start() >= 200 and (len(text) - match.start()) >= 80:
            return match.start()
    last = matches[-1]
    if last.start() >= 40:
        return last.start()
    return None


def _has_qa_structure(text: str) -> bool:
    """Return True if the text has both questions and an answer section."""
    has_questions = len(_QUESTION_MARKER_RE.findall(text)) >= 2
    has_answers = _ANSWER_SECTION_RE.search(text) is not None
    return has_questions and has_answers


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

    Q&A AWARENESS: When the PDF has a clear question section followed by an
    answer section, the answers are appended to every split section so the
    model can always match questions to their answers. This prevents the
    common failure where questions land in section A and answers in section B,
    causing hallucinated or mismatched answers.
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
        full_text = "\n\n".join(page for page in pages if page)
        page_count = len(pages)

        answer_start = _find_answer_section_start(full_text)
        answer_block: Optional[str] = None
        if answer_start is not None:
            answer_block = full_text[answer_start:].strip()
            cap = max(2000, int(max_chars * 0.45))
            if len(answer_block) > cap:
                answer_block = answer_block[:cap]

        # 1-2 page PDFs stay as one request. Anything larger is split so
        # several LLM calls can run in parallel — one call tops out around
        # 10-15 questions, which is why a whole chapter was returning ~10 rows.
        tiny = page_count <= 2
        if tiny:
            label = "Full chapter (with answers)" if answer_block else "Full chapter"
            return [(label, full_text)]

        if answer_block:
            questions_text = full_text[:answer_start].strip()
            q_budget = max(4_000, math.ceil(len(questions_text) / max(1, desired_sections)))
            q_max = max(2_000, min(max_chars - len(answer_block) - 200, q_budget))
            windows = _window_chunks(questions_text, q_max)
            sections: List[tuple[str, str]] = []
            for i, window in enumerate(windows):
                label = f"Section {i + 1} (with answers)"
                combined = (
                    f"{window}\n\n"
                    f"{'=' * 50}\n"
                    f"ANSWERS SECTION (for matching to questions above)\n"
                    f"{'=' * 50}\n\n"
                    f"{answer_block}"
                )
                sections.append((label, combined))
            if sections:
                return sections

        # --- Standard page-range splitting ---
        group_size = max(1, min(max_pages, math.ceil(page_count / max(1, desired_sections))))
        sections = []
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

    # --- Q&A-aware splitting for OCR/plain text ---
    answer_start = _find_answer_section_start(text)
    if answer_start is not None:
        if len(text) <= 8_000:
            return [("Full chapter (with answers)", text)]

        answer_block = text[answer_start:].strip()
        cap = max(2000, int(max_chars * 0.45))
        if len(answer_block) > cap:
            answer_block = answer_block[:cap]
        questions_text = text[:answer_start].strip()
        q_budget = max(4_000, math.ceil(len(questions_text) / max(1, desired_sections)))
        q_max = max(2_000, min(max_chars - len(answer_block) - 200, q_budget))
        windows = _window_chunks(questions_text, q_max)
        return [
            (f"Section {i + 1} (with answers)",
             f"{w}\n\n{'=' * 50}\nANSWERS SECTION\n{'=' * 50}\n\n{answer_block}")
            for i, w in enumerate(windows)
        ]

    # Balance OCR/plain text across the available keys instead of leaving one
    # giant section on key 1. Keep the normal token-safe ceiling as an upper bound.
    balanced_chars = max(4_000, math.ceil(len(text) / max(1, desired_sections)))
    window_size = min(max_chars, balanced_chars)
    windows = _window_chunks(text, window_size)
    # Merge a tiny trailing fragment (< 1% of total) into the previous section
    # to avoid sending a useless 20-character chunk as its own LLM request.
    if len(windows) > 1 and len(windows[-1]) < max(200, len(text) // 100):
        windows[-2] = windows[-2] + " " + windows[-1]
        windows = windows[:-1]
    return [
        (f"Section {i + 1}", window)
        for i, window in enumerate(windows)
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
