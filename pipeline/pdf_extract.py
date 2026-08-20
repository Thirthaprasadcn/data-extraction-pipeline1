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
import unicodedata
from typing import List, Optional

from pipeline.ingester import (
    Chunk,
    _broken_indic_text,
    _default_ocr_fn,
    _derive_chunk_id,
    _extract_text_layer,
    _extract_toc_from_pdf,
    _split_text_by_headings,
)


def sanitize_extracted_text(text: str) -> str:
    """Return PDF text that is safe to encode as UTF-8.

    Math textbooks often extract supplementary-plane symbols (bold/italic
    letters) as UTF-16 surrogate pairs such as U+D835. A lone surrogate
    cannot be encoded as UTF-8 and crashes every API client. Pair them back
    into real characters when both halves are present; replace the rest.
    """
    if not text:
        return ""
    try:
        repaired = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    except Exception:
        repaired = text
    repaired = unicodedata.normalize("NFC", repaired)
    return "".join(
        "\ufffd" if 0xD800 <= ord(char) <= 0xDFFF or char == "\x00" else char
        for char in repaired
    )


def _fast_text_pypdf(pdf_path: str) -> str:
    """Extract text with pypdf — much faster than pdfminer for text-layer PDFs.

    Returns an empty string on any failure so the caller falls back to pdfminer.
    """
    text, _pages = _pypdf_text_and_pages(pdf_path)
    return text


def _pypdf_text_and_pages(pdf_path: str) -> tuple:
    """Return ``(text, page_count)`` from pypdf, or ``("", 0)`` on failure."""
    try:
        import pypdf  # already a dependency

        reader = pypdf.PdfReader(pdf_path)
        parts = []
        for page in reader.pages:
            try:
                try:
                    extracted = page.extract_text(extraction_mode="layout") or ""
                except TypeError:
                    extracted = ""
                if not extracted.strip():
                    extracted = page.extract_text() or ""
                parts.append(extracted)
            except Exception:
                continue
        return sanitize_extracted_text("\n".join(parts)), len(reader.pages)
    except Exception:
        return "", 0


# UI/API language code -> tesseract traineddata code. The UI's "Content
# language" dropdown (backend/main.py's tsv_languages) offers every one of
# these; OCR must be able to target whichever script the uploaded textbook is
# actually printed in, not just English.
LANGUAGE_TO_TESSERACT = {
    "en": "eng", "kn": "kan", "hi": "hin", "ta": "tam", "te": "tel",
    "mr": "mar", "ur": "urd", "sa": "san", "ml": "mal", "bn": "ben",
    "gu": "guj", "pa": "pan", "or": "ori", "as": "asm",
}


# UI language code → Unicode ranges used to check that a text layer actually
# contains the requested script (so a scan with English headers is not treated
# as a finished extraction).
_LANG_SCRIPT_RANGES = {
    "kn": ((0x0C80, 0x0CFF),),
    "hi": ((0x0900, 0x097F),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "ml": ((0x0D00, 0x0D7F),),
    "ur": ((0x0600, 0x06FF),),
    "bn": ((0x0980, 0x09FF),),
    "gu": ((0x0A80, 0x0AFF),),
    "pa": ((0x0A00, 0x0A7F),),
    "or": ((0x0B00, 0x0B7F),),
    "sa": ((0x0900, 0x097F),),
    "mr": ((0x0900, 0x097F),),
    "as": ((0x0980, 0x09FF),),
}


def _script_code_from_text(text: str) -> str:
    """Return the UI language code for the dominant printed script, or ''."""
    latin = 0
    counts = {code: 0 for code in _LANG_SCRIPT_RANGES}
    for char in text or "":
        if ("A" <= char <= "Z") or ("a" <= char <= "z"):
            latin += 1
            continue
        point = ord(char)
        for code, ranges in _LANG_SCRIPT_RANGES.items():
            if any(start <= point <= end for start, end in ranges):
                counts[code] += 1
                break
    code, amount = max(counts.items(), key=lambda item: item[1])
    if amount >= 12:
        return code
    if latin >= 20:
        return "en"
    return ""


def _tesseract_lang(language: Optional[str], hint_text: str = "") -> str:
    """Map the UI medium to one Tesseract pack. Never mix two scripts."""
    code = (language or "").strip().lower()
    if code in LANGUAGE_TO_TESSERACT:
        return LANGUAGE_TO_TESSERACT[code]
    detected = _script_code_from_text(hint_text)
    if detected in LANGUAGE_TO_TESSERACT:
        return LANGUAGE_TO_TESSERACT[detected]
    return "eng"


def _thin_scan_text_layer(
    pdf_path: str, text: str, file_size: Optional[int] = None,
) -> bool:
    """True when a large PDF yielded too little text to be the real chapter.

    Image-heavy scans often embed a few thousand characters of titles while
    the questions live in page images. Treating that layer as finished skips
    OCR and the model only sees a fragment.
    """
    if file_size is None:
        try:
            file_size = os.path.getsize(pdf_path)
        except OSError:
            return False
    chars = len((text or "").strip())
    if file_size >= 500_000 and chars < 15_000:
        return True
    if file_size >= 150_000 and chars < 3_000:
        return True
    return False


def _prefer_fallback_text(page_texts: List[str], fallback_text: str) -> bool:
    """True when the already-extracted stream is much richer than pypdf pages."""
    pypdf_chars = sum(len(page) for page in page_texts)
    fallback = (fallback_text or "").strip()
    if not fallback:
        return False
    if pypdf_chars < 200:
        return True
    return len(fallback) >= max(pypdf_chars * 2, pypdf_chars + 800)


def _script_layer_is_garbled(text: str) -> bool:
    """True when a non-Latin text layer has letters but not real words.

    Broken font encodings dump the right script with either no spaces or a
    space after every glyph. A length check treats that as usable, then the
    model copies nonsense into question_text_en.
    """
    letters = [char for char in text if char.isalpha()]
    non_latin = [char for char in letters if ord(char) > 127]
    if len(non_latin) < 40:
        return False
    spaces = sum(1 for char in text if char.isspace())
    if spaces < max(3, len(non_latin) // 20):
        return True
    tokens = [token for token in text.split() if any(char.isalpha() for char in token)]
    if len(tokens) >= 20:
        short = sum(1 for token in tokens if len(token) <= 2)
        if short / len(tokens) > 0.7:
            return True
    if _broken_indic_text(text):
        return True
    return False


def _script_char_count(text: str, language: str) -> int:
    ranges = _LANG_SCRIPT_RANGES.get((language or "").strip().lower())
    if not ranges:
        return 0
    return sum(
        1
        for char in (text or "")
        if any(start <= ord(char) <= end for start, end in ranges)
    )


def _quality_score(text: str, language: str) -> float:
    """Higher is better OCR/transcription quality for selected medium."""
    body = (text or "").strip()
    if not body:
        return -1e9
    letters = sum(1 for char in body if char.isalpha())
    spaces = sum(1 for char in body if char.isspace())
    replacement = body.count("\ufffd")
    latin = sum(1 for char in body if ("A" <= char <= "Z") or ("a" <= char <= "z"))
    symbol_noise = sum(1 for char in body if char in "*_#@|~^")
    target_script = _script_char_count(body, language)
    garbled_penalty = 300 if _script_layer_is_garbled(body) else 0
    code = (language or "").strip().lower()
    non_en_latin_penalty = 0
    if code and code != "en":
        non_en_latin_penalty = latin * 1.8
    return (
        len(body)
        + (letters * 0.25)
        + (spaces * 0.5)
        + (target_script * 1.2)
        - (replacement * 25)
        - (symbol_noise * 8)
        - non_en_latin_penalty
        - garbled_penalty
    )


def _usable_extracted_text(
    text: str, language: str = "auto", page_count: int = 1,
) -> bool:
    """True when *text* is enough to skip OCR.

    Scanned medium-language books often have only English headers/footers in
    the text layer. Accepting that (~200 characters) skips OCR and yields no
    real questions. Require a dense letter layer, and when a specific script
    was requested, require that script to be present.
    """
    if not text or len(text.strip()) < 80:
        return False
    if text.count("(cid:") >= 3:
        return False
    if text.count("\ufffd") >= 10:
        return False
    letters = sum(1 for char in text if char.isalpha())
    if letters < 80:
        return False
    pages = max(int(page_count or 1), 1)
    if len(text.strip()) / pages < 300:
        return False
    if _script_layer_is_garbled(text):
        return False
    code = (language or "auto").strip().lower()
    ranges = _LANG_SCRIPT_RANGES.get(code)
    if ranges:
        script_chars = sum(
            1 for char in text
            if any(start <= ord(char) <= end for start, end in ranges)
        )
        if script_chars < 12:
            return False
    return True


def needs_visual_read(language: str, hint_text: str = "") -> bool:
    """True when page images should be read instead of Tesseract.

    Selected non-English media (and auto-detected non-Latin PDFs) need a
    vision pass because fast OCR splits conjuncts into look-alike letters.
    """
    code = (language or "").strip().lower()
    if code in LANGUAGE_TO_TESSERACT and code != "en":
        return True
    if code in ("", "auto"):
        detected = _script_code_from_text(hint_text)
        return bool(detected and detected != "en")
    return False


def extract_pdf_text(
    pdf_path: str,
    ocr_fn=None,
    language: str = "auto",
    transcribe_fn=None,
) -> str:
    """Return the PDF's text, fastest path first.

    Order: pypdf (fast) → pdfminer (slower, more layout-aware) → page-image
    transcription (scanned non-English) → OCR (scanned).
    A selected non-English medium never trusts the PDF text layer: broken
    font encodings look like real letters and skip the page-image read.
    """
    fast, page_count = _pypdf_text_and_pages(pdf_path)
    text = sanitize_extracted_text(_extract_text_layer(pdf_path))
    hint = text or fast
    use_visual = needs_visual_read(language, hint)
    vision_text = ""
    # #region agent log
    try:
        import json as _j, time as _t
        from pathlib import Path as _P
        with open(_P(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
            _f.write(_j.dumps({"sessionId":"56cf54","hypothesisId":"H2","location":"pdf_extract.py:extract_pdf_text","message":"text path decision","data":{"language":language,"use_visual":use_visual,"has_transcribe":transcribe_fn is not None,"fast_len":len(fast or ""),"layer_len":len(text or ""),"page_count":page_count},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
    except Exception:
        pass
    # #endregion

    if not use_visual:
        if (
            _usable_extracted_text(fast, language, page_count)
            and not _thin_scan_text_layer(pdf_path, fast)
            and not _broken_indic_text(fast)
        ):
            return sanitize_extracted_text(fast)
        if (
            _usable_extracted_text(text, language, page_count or 1)
            and not _thin_scan_text_layer(pdf_path, text)
            and not _broken_indic_text(text)
        ):
            return text

    if transcribe_fn is not None and use_visual:
        code = (language or "").strip().lower()
        vision_text = sanitize_extracted_text(transcribe_fn(pdf_path) or "")
        ocr_candidate = ""
        # For Kannada/non-English scans, always compute a script-specific OCR
        # candidate too and keep whichever looks cleaner.
        if code and code != "en" and vision_text.strip():
            try:
                ocr_candidate = _default_ocr_fn(
                    pdf_path, lang=_tesseract_lang(language, hint),
                ) or ""
            except Exception:
                ocr_candidate = ""
            ocr_candidate = sanitize_extracted_text(ocr_candidate)
            if ocr_candidate.strip():
                vision_score = _quality_score(vision_text, language)
                ocr_score = _quality_score(ocr_candidate, language)
                if ocr_score > vision_score:
                    return ocr_candidate
        if vision_text.strip() and not _script_layer_is_garbled(vision_text):
            # #region agent log
            try:
                import json as _j, time as _t
                from pathlib import Path as _P
                with open(_P(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
                    _f.write(_j.dumps({"sessionId":"56cf54","hypothesisId":"H2","location":"pdf_extract.py:vision_ok","message":"using vision text","data":{"vision_len":len(vision_text),"preview":vision_text[:80].replace("\n"," "),"garbled":False},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
            except Exception:
                pass
            # #endregion
            return vision_text
        # If vision text is present but garbled, compare with script-specific OCR
        # and keep whichever produces cleaner medium-language text.
        if vision_text.strip():
            if ocr_candidate.strip():
                vision_score = _quality_score(vision_text, language)
                ocr_score = _quality_score(ocr_candidate, language)
                if ocr_score > vision_score:
                    return ocr_candidate
            # #region agent log
            try:
                import json as _j, time as _t
                from pathlib import Path as _P
                with open(_P(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
                    _f.write(_j.dumps({"sessionId":"56cf54","hypothesisId":"H2","location":"pdf_extract.py:vision_garbled","message":"vision used though flagged","data":{"vision_len":len(vision_text),"preview":vision_text[:80].replace("\n"," "),"garbled":True},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
            except Exception:
                pass
            # #endregion
            return vision_text
        # #region agent log
        try:
            import json as _j, time as _t
            from pathlib import Path as _P
            with open(_P(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
                _f.write(_j.dumps({"sessionId":"56cf54","hypothesisId":"H2","location":"pdf_extract.py:vision_empty","message":"vision empty skip ocr","data":{"vision_len":0},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
        except Exception:
            pass
        # #endregion
        return ""

    if ocr_fn is not None:
        try:
            ocr_text = ocr_fn(pdf_path) or ""
        except Exception:
            ocr_text = ""
    else:
        try:
            ocr_text = _default_ocr_fn(
                pdf_path, lang=_tesseract_lang(language, hint),
            ) or ""
        except Exception:
            ocr_text = ""
    ocr_text = sanitize_extracted_text(ocr_text)
    if ocr_text.strip() and not _broken_indic_text(ocr_text):
        return ocr_text
    return sanitize_extracted_text(vision_text or ocr_text or text or fast or "")


import re as _re

# Patterns that indicate the start of an "Answers" section in educational PDFs.
# Matches headings like "Answers", "ANSWERS", "Answer Key", "Solutions",
# "II. Answers", "उत्तर", "ಉತ್ತರಗಳು" at the start of a line.
# Does NOT match "Answer the following" (that's a question heading).
_ANSWER_SECTION_RE = _re.compile(
    r"^\s*(?:(?:[IVX]+|\d+)\s*[.)\:\-]\s*)?"
    r"(?:answers?(?:\s+key)?|answer\s*key|solutions?|"
    r"उत्तर(?:माला)?|ಉತ್ತರಗಳು|ಉತ್ತರ|"
    r"விடைகள்|సమాధానాలు|उत्तरे|"
    r"উত্তর(?:মালা)?|જવાબો|ਉੱਤਰ|ଉତ୍ତର|"
    r"ഉത്തരങ്ങൾ|ഉത്തരം|جوابات|جواب)"
    r"(?:\s+(?:section|key))?"
    r"\s*[:.\-]?\s*$",
    _re.IGNORECASE | _re.MULTILINE,
)

# Patterns that indicate question boundaries (for detecting Q&A structure)
_QUESTION_MARKER_RE = _re.compile(
    r"(?:^|\n)\s*(?:Q\.?\s*\d+|q\.?\s*\d+|\d+\s*[.)]\s|"
    r"[೦-೯]+\s*[.)]\s|"
    r"(?:I|II|III|IV|V|VI|VII|VIII|IX|X)\s*[.)]\s)",
    _re.MULTILINE,
)

# End-of-chapter / textbook exercise headings. Used to skip theory pages and
# extract from the question blocks at the end of a chapter or book.
_EXERCISE_HEADING_RE = _re.compile(
    r"^\s*(?:(?:[IVX]+|\d+)\s*[.)\:\-]\s*)?(?:"
    r"exercises?|let'?s\s+(?:practi[sz]e|recall|revise|try)|"
    r"in[\s-]?text\s+questions?|review\s+questions?|"
    r"questions?\s+(?:for\s+)?(?:practice|exercise)|"
    r"terminal\s+questions?|assess\s+yourself|"
    r"think\s+and\s+(?:answer|discuss)|"
    r"answer\s+the\s+following|fill\s+in\s+the\s+blanks|"
    r"choose\s+the\s+correct|match\s+the\s+following|"
    r"अभ्यास|प्रश्नावली|प्रश्न|ಅಭ್ಯಾಸ|ಕಾರ್ಯಾಭ್ಯಾಸ|ಸ್ವಾಧ್ಯಾಯ|ಪ್ರಶ್ನೆಗಳು|"
    r"ಈ\s+ಕೆಳಗಿನ|ಖಾಲಿ\s+ಜಾಗ|ಸರಿಯಾದ\s+ಉತ್ತರ|"
    r"வினாக்கள்|ప్రశ్నలు|પ્રશ્નો|প্রশ্ন|"
    r"ਪ੍ਰਸ਼ਨ|ପ୍ରଶ୍ନ|ചോദ്യങ്ങൾ|سوالات"
    r").*$",
    _re.IGNORECASE | _re.MULTILINE,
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


def _first_exercise_offset(text: str) -> Optional[int]:
    match = _EXERCISE_HEADING_RE.search(text or "")
    return match.start() if match else None


def _looks_like_textbook(text: str) -> bool:
    """True when the PDF is a chapter/book with theory before the questions.

    A dedicated questions-and-answers PDF has numbered items near the start.
    A textbook usually has a long lesson body, then Exercises / review
    questions, then sometimes an answer key at the end of the book.
    """
    text = text or ""
    if len(text) < 4000:
        return False
    exercise_at = _first_exercise_offset(text)
    if exercise_at is not None and exercise_at >= max(2500, int(len(text) * 0.2)):
        return True
    front = text[: max(1, len(text) // 5)]
    back = text[int(len(text) * 0.7) :]
    return (
        len(_QUESTION_MARKER_RE.findall(front)) < 2
        and len(_QUESTION_MARKER_RE.findall(back)) >= 3
    )


def detect_pdf_source_type(text: str) -> str:
    """Classify upload as a textbook chapter or a dedicated Q&A / LBA booklet.

    Textbook chapters have long theory before exercises. LBA PDFs are mostly
    numbered questions (often with a separate Answers section) from the start.
    """
    text = (text or "").strip()
    if not text:
        return "lba"
    if _looks_like_textbook(text):
        return "textbook"
    front = text[: min(4000, len(text))]
    early_questions = len(_QUESTION_MARKER_RE.findall(front))
    if _has_qa_structure(text):
        return "lba"
    if early_questions >= 2:
        return "lba"
    if len(text) < 10_000 and early_questions >= 1:
        return "lba"
    return "textbook"


def resolve_pdf_source_type(text: str, requested: str = "auto") -> str:
    """Apply UI choice, or auto-detect when requested is ``auto``."""
    choice = (requested or "auto").strip().lower()
    if choice in {"textbook", "lba"}:
        return choice
    return detect_pdf_source_type(text)


def _prepare_question_and_answer_text(text: str) -> tuple[str, Optional[str]]:
    """Return (questions_text, answer_block) for both Q&A PDFs and textbooks.

    Q&A PDF: keep the full question paper and any Answers section.
    Textbook: skip leading theory and keep end-of-chapter exercises plus the
    answer key (or the last stretch of the book if no Answers heading exists).
    """
    text = (text or "").strip()
    if not text:
        return "", None

    answer_start = _find_answer_section_start(text)
    answer_block: Optional[str] = None
    if answer_start is not None:
        answer_block = text[answer_start:].strip() or None

    questions_limit = answer_start if answer_start is not None else len(text)
    questions_text = text[:questions_limit].strip()

    if _looks_like_textbook(text):
        exercise_at = _first_exercise_offset(text)
        focus = exercise_at
        if focus is None:
            # Fall back to the last 40% — that is where chapter exercises live.
            focus = int(len(text) * 0.6)
        if focus < questions_limit:
            questions_text = text[focus:questions_limit].strip() or questions_text
        if answer_block is None and len(text) > 8000:
            tail = text[int(len(text) * 0.8) :].strip()
            if tail and tail not in questions_text:
                answer_block = tail

    return questions_text, answer_block


def _sections_with_answers(
    questions_text: str,
    answer_block: Optional[str],
    desired_sections: int,
    max_chars: int,
) -> List[tuple[str, str]]:
    """Window the question text and append the answer key to every window."""
    if not questions_text:
        return []
    if answer_block:
        cap = max(2000, int(max_chars * 0.45))
        if len(answer_block) > cap:
            answer_block = answer_block[:cap]
        q_budget = max(4_000, math.ceil(len(questions_text) / max(1, desired_sections)))
        q_max = max(2_500, min(20_000, max_chars - len(answer_block) - 200, q_budget))
        suffix = (
            f"\n\n{'=' * 50}\n"
            f"ANSWERS SECTION — use ONLY to fill answer columns.\n"
            f"Do NOT copy these numbered answer-key lines into question_text_en.\n"
            f"question_text_en must be the full question stem from the exercises above.\n"
            f"{'=' * 50}\n\n"
            f"{answer_block}"
        )
        windows = _window_chunks(questions_text, q_max)
        return [
            (f"Section {i + 1} (exercises + answers)", w + suffix)
            for i, w in enumerate(windows)
        ]

    balanced = max(2_500, math.ceil(len(questions_text) / max(1, desired_sections)))
    windows = _window_chunks(questions_text, min(20_000, max_chars, balanced))
    if len(windows) > 1 and len(windows[-1]) < max(200, len(questions_text) // 100):
        windows[-2] = windows[-2] + " " + windows[-1]
        windows = windows[:-1]
    return [(f"Section {i + 1}", w) for i, w in enumerate(windows)]


def _answer_suffix(answer_block: str) -> str:
    return (
        f"\n\n{'=' * 50}\n"
        f"ANSWERS SECTION — use ONLY to fill answer columns.\n"
        f"Do NOT copy these numbered answer-key lines into question_text_en.\n"
        f"question_text_en must be the full question stem from the chapter above.\n"
        f"{'=' * 50}\n\n"
        f"{answer_block}"
    )


def _volume_sections(
    text: str,
    desired_sections: int,
    max_chars: int,
) -> List[tuple[str, str]]:
    """Split the full chapter for Maximum generation (theory + exercises).

    Copy-only mode trims textbooks down to end exercises. Maximum mode needs
    the whole chapter so the model can invent many grounded questions from
    definitions, examples, and diagrams — not just the printed exercise list.
    """
    text = (text or "").strip()
    if not text:
        return []
    answer_start = _find_answer_section_start(text)
    answer_block: Optional[str] = None
    body = text
    if answer_start is not None:
        answer_block = text[answer_start:].strip() or None
        body = text[:answer_start].strip() or text
    if answer_block:
        cap = max(2000, int(max_chars * 0.35))
        if len(answer_block) > cap:
            answer_block = answer_block[:cap]
        suffix = _answer_suffix(answer_block)
        suffix_len = len(suffix)
    else:
        suffix = ""
        suffix_len = 0
    balanced = max(4_000, math.ceil(len(body) / max(1, desired_sections)))
    window_size = max(4_000, min(20_000, max_chars - suffix_len - 200, balanced))
    windows = _window_chunks(body, window_size)
    if len(windows) > 1 and len(windows[-1]) < max(400, len(body) // 100):
        windows[-2] = windows[-2] + " " + windows[-1]
        windows = windows[:-1]
    if len(windows) < desired_sections and len(body) > window_size * 1.5:
        smaller = max(3_000, math.ceil(len(body) / desired_sections))
        windows = _window_chunks(body, smaller)
    return [
        (f"Section {i + 1} (chapter part {i + 1})", w + suffix)
        for i, w in enumerate(windows)
    ]


def split_pdf_into_sections(
    pdf_path: str,
    fallback_text: str,
    desired_sections: int = 5,
    max_pages: int = 10,
    max_chars: int = 48_000,
    volume_mode: bool = False,
    source_type: str = "auto",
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

    When *source_type* is ``lba``, never use *volume_mode* (full-chapter theory
    split). LBA uploads must stay on the printed question paper + answer key.
    """
    if source_type == "lba":
        volume_mode = False
    pages: List[str] = []
    try:
        import pypdf

        reader = pypdf.PdfReader(pdf_path)
        pages = [
            sanitize_extracted_text((page.extract_text() or "")).strip()
            for page in reader.pages
        ]
    except Exception:
        pages = []

    useful_chars = sum(len(page) for page in pages)
    fallback = sanitize_extracted_text(fallback_text or "").strip()
    if _prefer_fallback_text(pages, fallback):
        pages = []
        useful_chars = 0
    if pages and useful_chars >= 200:
        full_text = "\n\n".join(page for page in pages if page)
        page_count = len(pages)

        if volume_mode:
            volume = _volume_sections(full_text, desired_sections, max_chars)
            if volume:
                return volume

        tiny = page_count <= 2
        questions_text, answer_block = _prepare_question_and_answer_text(full_text)
        if tiny:
            focused = _sections_with_answers(
                questions_text or full_text, answer_block, 1, max_chars,
            )
            return focused or [("Full chapter", full_text)]
        focused = _sections_with_answers(
            questions_text or full_text, answer_block, desired_sections, max_chars,
        )
        if focused:
            return focused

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

    text = fallback or sanitize_extracted_text(fallback_text or "").strip()
    if not text:
        return []

    if volume_mode:
        volume = _volume_sections(text, desired_sections, max_chars)
        if volume:
            return volume

    questions_text, answer_block = _prepare_question_and_answer_text(text)
    focused = _sections_with_answers(
        questions_text or text, answer_block, desired_sections, max_chars,
    )
    if focused:
        return focused

    # Balance OCR/plain text across the available keys instead of leaving one
    # giant section on key 1. Keep the normal token-safe ceiling as an upper bound.
    balanced_chars = max(2_500, math.ceil(len(text) / max(1, desired_sections)))
    window_size = min(20_000, max_chars, balanced_chars)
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
            brk = text.rfind("\n", start + int(max_chars * 0.5), end)
            if brk == -1:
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
