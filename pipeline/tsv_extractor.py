"""
pipeline/tsv_extractor.py
-------------------------
Karnataka-Board LBA extraction into strict TSV.

Unlike the generic question-generation pipeline, this mode reads a PDF that
already contains QUESTIONS and ANSWERS, and asks the LLM (OpenAI) to structure
+ enrich them into the fixed 17-column TSV contract
(see config/karnataka_tsv_prompt.txt).

Provides:
  * render_prompt   — fill the template with CLASS/SUBJECT/CHAPTER/SELECTION + text.
  * extract_tsv     — call OpenAI and return the raw TSV string.
  * tsv_to_workbook — parse the TSV (quoted, multiline cells) into an .xlsx.

An OpenAI API key is required — the enrichment (800–2000 char explanations,
answer matching) cannot be done offline.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, NamedTuple, Optional

import pandas as pd

_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Roughly ~4 chars/token; cap input well under the model's context window
# (gpt-4o: 128K tokens) so the instruction prompt and the generated output
# still fit. A single chapter is far below this; a whole textbook is far above
# it (and must be split first).
MAX_INPUT_CHARS = 400_000


class InputTooLargeError(ValueError):
    """Raised when the PDF text is too big to process in one request."""


# Chapter-heading lines used to split a whole textbook when it has no embedded
# bookmarks. Covers English plus the Indic-script words for chapter/lesson.
_CHAPTER_HEADING_RE = re.compile(
    r"^[ \t]*(?:chapter|unit|lesson|ಅಧ್ಯಾಯ|ಪಾಠ|अध्याय|पाठ|प्रकरण|"
    r"அத்தியாயம்|இயல்|అధ్యాయం|పాఠం|অধ্যায়|પ્રકરણ|"
    r"ਅਧਿਆਇ|ଅଧ୍ୟାୟ|അധ്യായം|باب|سبق)[ \t]*[-–—:.]?[ \t]*"
    r"(?:\d{1,2}|[IVXLC]{1,5})\b.*$",
    re.IGNORECASE | re.MULTILINE,
)


def split_textbook(
    pdf_text: str,
    pdf_path: Optional[str] = None,
    max_chars: int = MAX_INPUT_CHARS,
) -> List[tuple]:
    """Split a whole textbook's text into ``(chapter_name, chapter_text)`` pairs.

    Strategy, in order of preference:
      1. The PDF's embedded bookmarks/outline (needs *pdf_path*).
      2. Chapter-heading lines in the text ("Chapter 3", "ಅಧ್ಯಾಯ 2", ...).
      3. Fixed-size windows ("Part 1", "Part 2", ...).

    Any chapter still longer than *max_chars* is windowed into
    "name (part i)" segments, so every returned text fits one request.
    """
    from pipeline.ingester import _extract_toc_from_pdf, _split_text_by_headings
    from pipeline.pdf_extract import _window_chunks

    pairs: List[tuple] = []

    headings = _extract_toc_from_pdf(pdf_path) if pdf_path else []
    headings = [h.strip() for h in headings if h and h.strip()]
    if len(headings) >= 2:
        parts = _split_text_by_headings(pdf_text, headings)
        pairs = [(h, p) for h, p in zip(headings, parts) if p and p.strip()]

    if not pairs:
        matches = list(_CHAPTER_HEADING_RE.finditer(pdf_text))
        if len(matches) >= 2:
            starts = [m.start() for m in matches] + [len(pdf_text)]
            # Front matter before the first heading belongs with chapter 1.
            pairs = []
            for i, m in enumerate(matches):
                begin = 0 if i == 0 else starts[i]
                name = " ".join(m.group(0).split())[:80]
                pairs.append((name, pdf_text[begin:starts[i + 1]]))

    if not pairs:
        windows = _window_chunks(pdf_text, max_chars)
        pairs = [(f"Part {i + 1}", w) for i, w in enumerate(windows)]

    # Window any oversized chapter so every segment fits one request.
    fitted: List[tuple] = []
    for name, text in pairs:
        text = text.strip()
        if not text:
            continue
        if len(text) <= max_chars:
            fitted.append((name, text))
        else:
            for i, w in enumerate(_window_chunks(text, max_chars)):
                fitted.append((f"{name} (part {i + 1})" if i else name, w))
    return fitted

TSV_COLUMNS = [
    "board_id", "grade", "subject", "topic", "unit", "question_type",
    "question_from", "marks", "difficulty", "cognitive_level", "question_text_en",
    "options", "correct_answer", "easy_explanation", "memory_tip",
    "two_to_five_options", "two_to_five_correct_answer",
]

_TEMPLATE_NAME = "karnataka_tsv_prompt.txt"


def _template_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config" / _TEMPLATE_NAME


def load_template() -> str:
    """Load the Karnataka TSV prompt template from config."""
    path = _template_path()
    if not path.is_file():
        raise FileNotFoundError(f"Karnataka TSV prompt template not found at {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(
    pdf_text: str,
    class_value: str,
    subject: str,
    chapter_name: str,
    question_selection: str = "All Questions",
    language: str = "auto",
    board_id: str = "KARNATAKA_STATE",
) -> str:
    """Fill the template with run values and the extracted PDF text."""
    template = load_template()
    replacements = {
        "{{CLASS}}": class_value,
        "{{SUBJECT}}": subject,
        "{{CHAPTER_NAME}}": chapter_name,
        "{{QUESTION_SELECTION}}": question_selection or "All Questions",
        "{{LANGUAGE}}": language or "auto",
        "{{BOARD_ID}}": board_id or "KARNATAKA_STATE",
        "{{CONTENT}}": pdf_text,
    }
    for placeholder, value in replacements.items():
        template = template.replace(placeholder, value)
    return template


def _strip_code_fence(text: str) -> str:
    """Remove a surrounding ``` / ```tsv code fence if the model added one."""
    # Strip leading whitespace and trailing newlines/spaces, but preserve
    # trailing tabs on the last data line (they represent empty TSV columns).
    cleaned = text.lstrip()
    # Remove trailing newlines and spaces only (not tabs which are delimiters)
    cleaned = cleaned.rstrip('\n\r ')
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip("\n")


_SYSTEM = (
    "You convert educational PDF content into STRICT TSV. "
    "Output EVERY required row — never stop early, never output just a sample. "
    "When the user asks for generation, add extra grounded questions after the "
    "printed ones. Otherwise copy only printed questions. "
    "Header row first, then ALL data rows. No commentary. "
    "Extract only the selected textbook medium. Never translate printed stems. "
    "Never mix English-medium rows with another-medium rows. "
    "The column name question_text_en is only a field id — put the printed "
    "script of the selected medium in it. "
    "easy_explanation and memory_tip MUST be written in that same script "
    "(English medium → English enrichment; any other LANGUAGE code → that script). "
    "Never write English paragraphs for a non-English question. "
    "options is A/B/C/D JSON, correct_answer is the letter or short printed "
    "answer, easy_explanation is Steps A-E, memory_tip is Parts 1-5. "
    "Never put Step A text in correct_answer or Parts 1-5 in easy_explanation."
)

_SCRIPT_RANGES = {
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
}


def _script_counts(text: str) -> dict:
    counts = {code: 0 for code in _SCRIPT_RANGES}
    latin = 0
    for char in text or "":
        point = ord(char)
        if ("A" <= char <= "Z") or ("a" <= char <= "z"):
            latin += 1
            continue
        for code, ranges in _SCRIPT_RANGES.items():
            if any(start <= point <= end for start, end in ranges):
                counts[code] += 1
                break
    counts["en"] = latin
    return counts


def detect_present_scripts(text: str, min_chars: int = 12) -> set:
    """Return every script that appears often enough in *text*."""
    return {code for code, amount in _script_counts(text).items() if amount >= min_chars}


def is_kannada_medium(language: str) -> bool:
    """True when the UI textbook medium is Kannada."""
    return (language or "").strip().lower() in {"kn", "ka", "kannada"}


def detect_source_language(text: str) -> str:
    """Return the dominant script in extracted PDF text.

    This is deliberately deterministic and local: the language selection is
    derived independently for every uploaded PDF, so no model response or
    previous batch can influence it. A non-Latin body wins over Latin
    headers/footers so a medium-language scan is not classified as English.
    """
    counts = _script_counts(text)
    latin = counts.get("en", 0)
    others = {code: amount for code, amount in counts.items() if code != "en"}
    code, amount = max(others.items(), key=lambda item: item[1])
    if amount >= 20:
        return code
    if latin >= 20:
        return "en"
    return "auto"


def filter_rows_to_source_script(
    tsv_text: str, source_text: str, language: str = "auto",
) -> tuple[str, int]:
    """Keep rows that match the selected textbook medium.

    LANGUAGE=en keeps English-medium questions and drops other-script rows.
    LANGUAGE=kn (and other codes) keeps that script and drops English-only rows.
    LANGUAGE=auto uses the dominant script of this PDF, not both.
    """
    target = (language or "auto").strip().lower()
    if target == "auto":
        target = detect_source_language(source_text)
    source_scripts: set = set()
    if target == "auto":
        source_scripts = detect_present_scripts(source_text, min_chars=20)
        source_scripts |= detect_present_scripts(source_text, min_chars=8) - {"en"}
        if not source_scripts:
            return tsv_text, 0
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text, 0
    header = [cell.strip().lower() for cell in rows[0]]
    if "question_text_en" not in header:
        return tsv_text, 0
    question_at = header.index("question_text_en")
    kept = [rows[0]]
    rejected = 0
    for row in rows[1:]:
        question = row[question_at] if len(row) > question_at else ""
        row_scripts = detect_present_scripts(question, min_chars=8)
        row_lang = detect_source_language(question)
        if target == "en":
            if row_lang != "en" and any(code != "en" for code in row_scripts):
                rejected += 1
                continue
        elif target != "auto":
            if row_lang == "en" and target not in row_scripts:
                rejected += 1
                continue
            if row_scripts and target not in row_scripts and row_lang != target:
                rejected += 1
                continue
        elif row_scripts and not (row_scripts & source_scripts):
            rejected += 1
            continue
        kept.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(kept)
    return buf.getvalue().rstrip("\n"), rejected


# Numbered answer-key lines look like questions ("19. False", "20. a) (-2)")
# but are the printed answers. Strip the numbering, then test the remainder.
_QUESTION_NUMBER_PREFIX_RE = re.compile(
    r"^(?:q(?:uestion)?\.?\s*)?(?:\d{1,3}\s*[.):\-]\s*)+"
    r"(?:(?:[a-z]|[ivx]+|\([a-z]\))\s*[.):\-]?\s*)*",
    re.IGNORECASE,
)
_ANSWER_KEY_BODY_RE = re.compile(
    r"^(?:true|false|yes|no|t|f|none|nil|n/?a|"
    r"positive|negative|zero|infinity|∞|"
    r"[\d+\-−–—()[\].,\s/×÷=*∞a-ei]+(?:\s*(?:m|cm|kg|rs|₹))?)$",
    re.IGNORECASE,
)
_QUESTION_CUE_RE = re.compile(
    r"[?]|\b(?:what|why|how|which|who|when|where|define|explain|find|write|"
    r"state|choose|fill|name|give|identify|describe|calculate|prove|show|"
    r"match|tick|say|classify)\b|"
    r"ವ್ಯಾಖ್ಯಾನಿಸಿ|ವಿವರಿಸಿ|ಹೆಸರಿಸಿ|ಬರೆಯಿರಿ|ತಿಳಿಸಿ|ಆರಿಸಿ|ತುಂಬಿರಿ|"
    r"ಏನು|ಯಾವುದು|ಹೇಗೆ|ಏಕೆ|ಯಾರು",
    re.IGNORECASE,
)
_INDIC_LETTER_RE = re.compile(r"[\u0900-\u0D7F\u0A00-\u0A7F\u0600-\u06FF]")
_INDIC_ANSWER_STUB_RE = re.compile(
    r"^(?:ಸತ್ಯ|ಸುಳ್ಳು|ಹೌದು|ಇಲ್ಲ|ಧನಾತ್ಮಕ|ಋಣಾತ್ಮಕ|"
    r"सत्य|असत्य|हाँ|नहीं)$",
)


def _is_answer_key_stub(question: str) -> bool:
    """True when *question* is an answer-key line, not a question stem."""
    text = re.sub(r"\s+", " ", question or "").strip()
    if not text:
        return True
    stripped = _QUESTION_NUMBER_PREFIX_RE.sub("", text).strip(" .:-")
    if not stripped:
        return True
    if _INDIC_LETTER_RE.search(stripped):
        return bool(_INDIC_ANSWER_STUB_RE.match(stripped))
    if stripped.count("_") >= 3:
        return False
    if _ANSWER_KEY_BODY_RE.match(stripped) and len(stripped) <= 80:
        return True
    if _QUESTION_NUMBER_PREFIX_RE.match(text) and len(stripped) < 18:
        if not _QUESTION_CUE_RE.search(stripped):
            return True
    return False


def filter_answer_key_stub_rows(tsv_text: str) -> tuple[str, int]:
    """Drop rows whose question_text_en is a numbered answer, not a stem."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text, 0
    header = [cell.strip().lower() for cell in rows[0]]
    if "question_text_en" not in header:
        return tsv_text, 0
    question_at = header.index("question_text_en")
    kept = [rows[0]]
    rejected = 0
    for row in rows[1:]:
        question = row[question_at] if len(row) > question_at else ""
        if _is_answer_key_stub(question):
            rejected += 1
        else:
            kept.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(kept)
    return buf.getvalue().rstrip("\n"), rejected


def filter_garbled_question_rows(tsv_text: str) -> tuple[str, int]:
    """Drop rows whose question stem is jammed look-alike letters."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text, 0
    header = [cell.strip().lower() for cell in rows[0]]
    if "question_text_en" not in header:
        return tsv_text, 0
    question_at = header.index("question_text_en")
    kept = [rows[0]]
    rejected = 0
    for row in rows[1:]:
        question = row[question_at] if len(row) > question_at else ""
        if _looks_garbled_stem(question):
            rejected += 1
        else:
            kept.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(kept)
    return buf.getvalue().rstrip("\n"), rejected


# Mark bands each selection fans out to. Selections not listed here (or with a
# single band) run as one request, exactly like the original serial path.
_BAND_PLAN = {
    "All Questions": ["1 Mark", "2 Mark", "3 Mark", "4 Mark", "5 Mark"],
    "Only 2-5 Marks": ["2 Mark", "3 Mark", "4 Mark", "5 Mark"],
    "Long Answers Only": ["4 Mark", "5 Mark"],
}


_ANSWER_REQUIRED_DIRECTIVE = (
    "THIS PDF ONLY (mandatory): extract every question and its printed answer "
    "from the content above. Copy the FULL printed stem — never a truncated "
    "fragment such as '13. ______ xx'. If this PDF has 40 questions, output "
    "40 rows. Do not invent extra questions unless generation mode is on. "
    "Copy every answer WORD-FOR-WORD from the printed ANSWERS / answer key in "
    "this same PDF (Q&A booklet, next to the question, end of chapter, or end "
    "of textbook). Never invent or paraphrase answers. "
    "Never put Easy/Medium/Hard (or a one-word difficulty label) in "
    "correct_answer. "
    "Also extract EVERY question from end-of-chapter Exercises, not only from a "
    "dedicated LBA booklet. Extract only the selected LANGUAGE medium; never "
    "translate and never mix the other medium into this TSV. "
    "question_text_en must be the FULL printed question stem — never only the "
    "question number, and never the answer-key line (for example '19. False' "
    "or '20. a) (-2)'). Those lines belong in the answer columns. "
    "1-mark with printed choices: copy EVERY option into options JSON and put "
    "A/B/C/D in correct_answer. "
    "1-mark fill-in-the-blank / true-false without printed choices: leave "
    "options empty; put the exact printed answer text in correct_answer. "
    "2-5 mark: leave options empty; put the exact printed answer text in both "
    "correct_answer and two_to_five_correct_answer. Do not invent a second option. "
    "easy_explanation MUST be 800-2000 characters using Steps A-E, written in "
    "the selected LANGUAGE script (never English prose when LANGUAGE is not en). "
    "memory_tip MUST be 500-1200 characters using Parts 1-5, in that same script. "
    "Never skip long answers or essays."
)

_LBA_SEVENTEEN_COLUMN_DIRECTIVE = (
    "LBA / Q&A BOOKLET — COPY ONLY. Extract ONLY questions and answers printed "
    "in this PDF. If the PDF has N numbered questions, output exactly N data "
    "rows (plus the header). Never invent questions. Never invent answers. "
    "Never pad to a quota. Never synthesize A/B/C/D options that were not "
    "printed — leave options empty for short-answer rows without printed choices.\n\n"
    "Every data row MUST contain exactly 17 tab-separated columns in this order: "
    "board_id, grade, subject, topic, unit, question_type, question_from, marks, "
    "difficulty, cognitive_level, question_text_en, options, correct_answer, "
    "easy_explanation, memory_tip, two_to_five_options, two_to_five_correct_answer. "
    "Count exactly 16 TAB characters per row. Empty fields still need their tabs.\n\n"
    "Set question_from to LBA on every row. Copy printed stems into "
    "question_text_en and printed answers into correct_answer (and "
    "two_to_five_correct_answer for 2-5 mark rows). easy_explanation and "
    "memory_tip are the only generated fields — write them from the printed "
    "correct_answer using Steps A-E and Parts 1-5."
)


def _band_directive(band: str) -> str:
    return (
        f"FOR THIS REQUEST: extract ONLY the {band} questions from the content "
        "above, following every rule already given. Other requests handle the "
        "other mark bands, so do NOT include any question of a different mark "
        "value. If the chapter has no questions of this mark value, output only "
        f"the header row. {_ANSWER_REQUIRED_DIRECTIVE}"
    )


# Sampling settings. The extraction task is "copy what is in the document",
# which has one right answer, so there is nothing for sampling temperature to
# buy. Leaving it at the API default of 1.0 was why the same PDF returned 7
# questions on one run and 10 on the next. temperature=0 plus a fixed seed
# makes repeat runs of the same chapter reproducible.
_TEMPERATURE = 0.0
_SEED = 20240101
# gpt-4o / gpt-4o-mini completion cap. Sending more than this is a 400.
_MAX_COMPLETION_TOKENS = 16384


def _capped_completion_tokens(requested: int) -> int:
    try:
        value = int(requested)
    except (TypeError, ValueError):
        value = _MAX_COMPLETION_TOKENS
    return max(1024, min(value, _MAX_COMPLETION_TOKENS))


class CallResult(NamedTuple):
    """One model response plus whether it was cut off.

    ``truncated`` matters because a cut-off response still *looks* like valid
    TSV — it just stops early, usually mid-cell. Treating it as complete
    silently drops questions, which is precisely the failure this pipeline is
    supposed not to have.
    """

    text: str
    truncated: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0


# How many follow-up requests a single section may make after a short or
# truncated response. One response typically carries ~10-15 enriched rows, so
# 6 continuations give a dense section enough runway to finish the questions
# that are actually printed there. The loop stops earlier as soon as a
# follow-up adds no new questions.
MAX_CONTINUATIONS = 12


def _continuation_directive(already_captured: List[str]) -> str:
    """Ask for the questions that did not fit in the previous response.

    The model is told what it already produced so it can resume rather than
    start over. Question text is truncated in the list — enough to identify a
    question, not enough to pay for repeating the whole chapter back.
    """
    listed = "\n".join(f"- {q[:110]}" for q in already_captured)
    return (
        "CONTINUATION REQUEST.\n\n"
        "Your previous response was cut off by the output limit. You already "
        f"returned these {len(already_captured)} questions:\n\n{listed}\n\n"
        "Now output ONLY the questions you have NOT yet returned, following "
        "every rule already given. Do NOT repeat any question listed above. "
        "Output the header row followed by the remaining questions. If there "
        "are none left, output only the header row."
    )


def _more_questions_directive(already_captured: List[str]) -> str:
    """Ask for remaining printed questions after the model stopped early.

    Unlike :func:`_continuation_directive`, this is used when the previous
    response finished cleanly (not truncated) but returned too few rows.
    """
    listed = "\n".join(f"- {q[:110]}" for q in already_captured)
    return (
        "MORE QUESTIONS REQUIRED.\n\n"
        f"You returned only {len(already_captured)} questions and stopped early. "
        "Extract EVERY remaining printed question from THIS PDF that is not in "
        "this list. Output the FULL printed stem for each one, including "
        "fill-in-the-blank sentences. Copy printed options and printed answers. "
        "Do NOT invent questions unless this request is in generation mode. "
        "Do NOT repeat any question listed below. "
        "Do NOT copy answer-key lines into question_text_en. "
        "If a listed stem is truncated, replace it with the full printed question. "
        "If none remain, output only the header row.\n\n"
        f"{listed}"
    )


def _question_texts(tsv_text: str) -> List[str]:
    """Pull question_text_en out of a TSV fragment, in order."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return []
    header = [c.strip().lower() for c in rows[0]]
    has_header = bool(header) and header[0] == "board_id"
    cols = header if has_header else [c.lower() for c in TSV_COLUMNS]
    body = rows[1:] if has_header else rows
    try:
        position = cols.index("question_text_en")
    except ValueError:
        return []
    return [r[position].strip() for r in body if len(r) > position and r[position].strip()]


def _count_printed_question_numbers(text: str) -> int:
    """How many numbered questions appear in this PDF section."""
    found = [
        int(number)
        for number in re.findall(
            r"(?m)^\s*(?:Q(?:uestion)?\.?\s*)?(\d{1,3})\s*[.)\]]",
            text or "",
        )
        if 1 <= int(number) <= 120
    ]
    if not found:
        return 0
    unique = sorted(set(found))
    if unique[0] == 1:
        return max(unique)
    return len(unique)


def _looks_garbled_stem(question: str) -> bool:
    """True when the stem is jammed look-alike letters, not real words.

    Relaxed for Indic scripts: Kannada/Devanagari conjuncts naturally have
    adjacent non-ASCII characters with few spaces, so we only flag stems
    that are extremely short AND have zero spaces.
    """
    body = _QUESTION_NUMBER_PREFIX_RE.sub("", question or "").strip()
    if not body:
        return True
    letters = [char for char in body if char.isalpha()]
    non_latin = [char for char in letters if ord(char) > 127]
    if len(non_latin) < 8:
        return False
    spaces = sum(1 for char in body if char.isspace())
    # Only flag truly jammed strings: no spaces AND very short
    if spaces == 0 and len(non_latin) >= 15:
        return True
    return False


def _looks_truncated_stem(question: str) -> bool:
    """True when the model copied a fragment instead of the printed stem."""
    body = _QUESTION_NUMBER_PREFIX_RE.sub("", question or "").strip()
    if not body:
        return True
    letters = sum(1 for char in body if char.isalpha())
    if letters < 10 and body.count("_") >= 2:
        return True
    return _looks_garbled_stem(question)


def _section_question_floor(text: str, configured_min: int = 0, copy_only: bool = False) -> int:
    """Keep asking until this section's printed questions are actually extracted."""
    counted = _count_printed_question_numbers(text)
    if copy_only:
        return max(configured_min, counted)
    dense = 0
    length = len((text or "").strip())
    if length >= 2_500:
        dense = min(40, max(12, length // 400))
    elif length >= 800:
        dense = 8
    return max(configured_min, counted, dense)


def _drop_last_row(tsv_text: str) -> str:
    """Discard the final data row of a truncated response.

    When generation stops at the token ceiling it stops mid-token, so the last
    row is almost always a partial one — a question with its explanation cut in
    half, or a row missing trailing columns entirely. Keeping it would put a
    corrupt record in the output; the continuation request asks for it again.
    """
    rows = parse_tsv(tsv_text)
    if len(rows) <= 1:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    if has_header and len(rows) <= 2:
        return tsv_text
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(rows[:-1])
    return buf.getvalue().rstrip("\n")





def _stream_call(
    client,
    model: str,
    max_tokens: int,
    user_prompt: str,
    first_token_evt: Optional[threading.Event] = None,
) -> CallResult:
    """Run one streaming OpenAI request and return the stripped TSV plus truncation flag.

    Streaming is essential: long enriched generations otherwise exceed the
    gateway's response timeout and come back as a 502/524 Bad Gateway.

    Raises:
        RuntimeError: on API or connection errors.
    """
    import openai  # lazy import
    from pipeline.pdf_extract import sanitize_extracted_text

    max_tokens = _capped_completion_tokens(max_tokens)
    user_prompt = sanitize_extracted_text(user_prompt)

    finish_reason: Optional[str] = None
    request: dict = {
        "model": model,
        "max_completion_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "temperature": _TEMPERATURE,
        "seed": _SEED,
        "stream_options": {"include_usage": True},
    }
    # Gemini's OpenAI-compatible endpoint rejects seed / stream_options.
    if "gemini" in (model or "").lower():
        request.pop("seed", None)
        request.pop("stream_options", None)
    prompt_tokens = completion_tokens = 0

    try:
        parts: List[str] = []
        try:
            stream = client.chat.completions.create(**request)
        except openai.BadRequestError as exc:
            # Some newer models reject temperature/seed. gpt-4o also rejects
            # max_completion_tokens above 16384.
            request.pop("temperature", None)
            request.pop("seed", None)
            request.pop("stream_options", None)
            request["max_completion_tokens"] = _MAX_COMPLETION_TOKENS
            stream = client.chat.completions.create(**request)

        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            text = choice.delta.content
            if text:
                if first_token_evt is not None and not first_token_evt.is_set():
                    first_token_evt.set()
                parts.append(text)
        raw_text = _strip_code_fence("".join(parts))
    except openai.APIStatusError as exc:
        detail = getattr(exc, "message", None) or str(exc)
        raise RuntimeError(f"OpenAI API error ({exc.status_code}): {str(detail)[:300]}") from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError(
            "Could not complete the request to OpenAI (connection/timeout). "
            "Try again, or use a smaller chapter / lower max-tokens."
        ) from exc
    finally:
        if first_token_evt is not None:
            first_token_evt.set()

    return CallResult(
        raw_text,
        finish_reason == "length",
        prompt_tokens,
        completion_tokens,
    )


def _merge_tsv(parts: List[str]) -> str:
    """Concatenate per-band TSVs into one, with a single canonical header."""
    merged: List[List[str]] = [list(TSV_COLUMNS)]
    total_input_rows = 0
    accepted_rows = 0
    for part in parts:
        rows = parse_tsv(part)
        if not rows:
            continue

        # Models occasionally return all required headings in a different
        # order.  A width check alone cannot detect that: the row still has 17
        # fields, but question text/options/answers land under the wrong UI and
        # Excel columns.  Remap named columns into the canonical contract.
        header = [cell.strip().lower() for cell in rows[0]]
        expected = [cell.lower() for cell in TSV_COLUMNS]
        if set(header) == set(expected) and len(header) == len(expected):
            positions = [header.index(name) for name in expected]
            for row in rows[1:]:
                total_input_rows += 1
                padded = False
                if 14 <= len(row) < len(header):
                    row = list(row) + [""] * (len(header) - len(row))
                    padded = True
                if len(row) != len(header):
                    continue
                remapped = [row[position] for position in positions]
                if padded and _is_column_shifted(remapped):
                    continue
                merged.append(remapped)
                accepted_rows += 1
            continue

        # Accept rows with exact canonical width even without a matching header
        has_header = header and header[0] == "board_id"
        data_rows = rows[1:] if has_header else rows
        for row in data_rows:
            total_input_rows += 1
            width = len(TSV_COLUMNS)
            if len(row) == width:
                merged.append(row)
                accepted_rows += 1
            elif 14 <= len(row) < width:
                padded = list(row) + [""] * (width - len(row))
                if not _is_column_shifted(padded):
                    merged.append(padded)
                    accepted_rows += 1

    import logging
    logger = logging.getLogger("odee.api")
    if total_input_rows > 0 and accepted_rows == 0:
        logger.warning(
            "MERGE_TSV: %d input rows but 0 accepted! All rows rejected due to "
            "column count mismatch (expected %d columns). Sample row widths: %s",
            total_input_rows, len(TSV_COLUMNS),
            [len(r) for r in parse_tsv(parts[0])[1:3]] if parts and parse_tsv(parts[0]) else "N/A"
        )

    # --- Field-level validation and auto-fix pass ---
    # Validate each accepted row and fix minor issues (capitalization, marks,
    # option placement). Drop rows that are unfixably shifted.
    validated: List[List[str]] = [list(TSV_COLUMNS)]
    for row in merged[1:]:  # skip header
        fixed = _validate_and_fix_row(row)
        if fixed is not None:
            validated.append(fixed)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(validated)
    return buf.getvalue().rstrip("\n")


def _repair_model_tsv(tsv_text: str) -> str:
    """Recover rows the model wrapped without quoting.

    Long easy_explanation / memory_tip cells are often emitted as raw line
    breaks instead of quoted multiline TSV. csv.reader then treats each
    physical line as a new 1-column row, which shows up as hundreds of
    "malformed" rows. Join those wrap lines back into the previous cell,
    fold extra tabs, and pad a single missing trailing field.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    width = len(TSV_COLUMNS)
    coalesced: List[List[str]] = [list(rows[0])]
    for row in rows[1:]:
        row = list(row)
        prev = coalesced[-1]
        if len(row) == 1:
            prev[-1] = prev[-1] + "\n" + row[0]
            continue
        if 0 < len(prev) < width and 0 < len(row) < width:
            if len(prev) + len(row) == width:
                prev.extend(row)
                continue
            if len(prev) + len(row) - 1 == width:
                prev[-1] = prev[-1] + "\n" + row[0]
                prev.extend(row[1:])
                continue
        coalesced.append(row)
    repaired: List[List[str]] = []
    for i, row in enumerate(coalesced):
        if i > 0 and len(row) > width:
            row = row[: width - 1] + ["\t".join(row[width - 1 :])]
        elif i > 0 and 14 <= len(row) < width:
            padded = row + [""] * (width - len(row))
            if not _is_column_shifted(padded):
                row = padded
        repaired.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(repaired)
    return buf.getvalue().rstrip("\n")


def _invalid_schema_rows(tsv_text: str) -> int:
    """Count data rows that violate the 17-column contract.

    A row is invalid if:
    - It does not have exactly 17 fields
    - It has exactly 17 fields but fails field-level validation (column shift)
    """
    rows = parse_tsv(tsv_text)
    if rows and rows[0] and rows[0][0].strip().lower() == "board_id":
        rows = rows[1:]
    width = len(TSV_COLUMNS)
    invalid = 0
    for row in rows:
        if len(row) != width:
            invalid += 1
        elif _is_column_shifted(row):
            invalid += 1
    return invalid


# Valid enum values for field-level validation (detect column shifts)
_VALID_QUESTION_TYPES = {"MCQ", "SA", "LA", "VLA", "Essay"}
_VALID_MARKS = {"1", "2", "3", "4", "5"}
_VALID_DIFFICULTIES = {"Easy", "Medium", "Hard"}
_VALID_COGNITIVE_LEVELS = {"Remembering", "Understanding", "Applying", "Analyzing"}


def _is_column_shifted(row: List[str]) -> bool:
    """Return True if a 17-field row has data in the wrong columns.

    Checks that enum-constrained fields contain valid values. If marks,
    question_type, or difficulty contain values that don't match any allowed
    enum, the row is almost certainly shifted.
    """
    if len(row) != len(TSV_COLUMNS):
        return False

    # Column indices (0-based)
    idx = {name: i for i, name in enumerate(TSV_COLUMNS)}

    # marks (col 7) must be 1-5
    marks_val = row[idx["marks"]].strip()
    if marks_val and marks_val not in _VALID_MARKS:
        # Could be a number like "1.0" — extract the integer part
        import re as _re_local
        m = _re_local.search(r"[1-5]", marks_val)
        if not m:
            return True

    # question_type (col 5) must be one of the valid types
    qtype = row[idx["question_type"]].strip()
    if qtype and qtype not in _VALID_QUESTION_TYPES:
        return True

    # difficulty (col 8) must be one of the valid difficulties
    diff = row[idx["difficulty"]].strip()
    if diff and diff not in _VALID_DIFFICULTIES:
        return True

    # cognitive_level (col 9) must be one of the valid levels
    cog = row[idx["cognitive_level"]].strip()
    if cog and cog not in _VALID_COGNITIVE_LEVELS:
        return True

    # question_text_en (col 10) must not be empty — every row needs a question
    question = row[idx["question_text_en"]].strip()
    if not question:
        return True

    # question_from (col 6) should be "LBA" or empty, not a long string
    qfrom = row[idx["question_from"]].strip()
    if qfrom and len(qfrom) > 20:
        return True

    return False


def _validate_and_fix_row(row: List[str]) -> Optional[List[str]]:
    """Validate a single row and attempt to fix minor issues.

    Returns the fixed row, or None if the row is unfixable (should be dropped).
    Only drops rows when question_text_en is empty (no question = no value).
    Other fields are fixed with best-effort defaults.
    """
    if len(row) != len(TSV_COLUMNS):
        return None

    idx = {name: i for i, name in enumerate(TSV_COLUMNS)}
    row = list(row)  # make a mutable copy
    for field in (
        "question_text_en",
        "options",
        "correct_answer",
        "easy_explanation",
        "memory_tip",
        "two_to_five_options",
        "two_to_five_correct_answer",
    ):
        pos = idx.get(field)
        if pos is not None and pos < len(row):
            value = str(row[pos] or "")
            value = value.replace("\ufffd", "").replace("�", "")
            value = "".join(char for char in value if char == "\n" or char == "\t" or ord(char) >= 32)
            value = re.sub(r"[ \t]{2,}", " ", value).strip()
            row[pos] = value

    question = row[idx["question_text_en"]].strip()
    if not question or _is_answer_key_stub(question):
        return None

    # Fix marks: extract the digit 1-5
    marks_val = row[idx["marks"]].strip()
    if marks_val:
        import re as _re_local
        m = _re_local.search(r"[1-5]", marks_val)
        if m:
            row[idx["marks"]] = m.group(0)
        # If no digit found, leave as-is (don't drop)

    # Fix question_type based on marks (only if marks is valid)
    marks = row[idx["marks"]].strip()
    if marks in _VALID_MARKS:
        expected_type = {"1": "MCQ", "2": "SA", "3": "LA", "4": "VLA", "5": "Essay"}[marks]
        row[idx["question_type"]] = expected_type

    ca = row[idx["correct_answer"]].strip()
    options = row[idx["options"]].strip()
    ttf_options = row[idx["two_to_five_options"]].strip()
    if (
        marks == "1"
        and _LETTER_ONLY_ANSWER.match(ca)
        and not options
        and not ttf_options
        and _looks_like_descriptive_stem(question)
    ):
        marks = "2"
        row[idx["marks"]] = "2"
        row[idx["question_type"]] = "SA"

    # Fix difficulty capitalization (only fix case variants, don't override unknown)
    diff = row[idx["difficulty"]].strip()
    diff_map = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}
    if diff.lower() in diff_map:
        row[idx["difficulty"]] = diff_map[diff.lower()]

    # Fix cognitive level capitalization (only fix case variants, don't override unknown)
    cog = row[idx["cognitive_level"]].strip()
    cog_map = {
        "remembering": "Remembering", "understanding": "Understanding",
        "applying": "Applying", "analyzing": "Analyzing",
    }
    if cog.lower() in cog_map:
        row[idx["cognitive_level"]] = cog_map[cog.lower()]

    # Fix question_from
    qfrom = row[idx["question_from"]].strip()
    if not qfrom or qfrom.lower() in ("lba", ""):
        row[idx["question_from"]] = "LBA"

    _realign_misplaced_qa_fields(row, idx)
    _place_answer_columns(row, idx, marks)
    return row


def _schema_retry_directive() -> str:
    return (
        "SCHEMA CORRECTION: your previous TSV contained rows with incorrect "
        "column counts or data in wrong columns. Regenerate the complete response.\n\n"
        "RULES:\n"
        f"- Every data row MUST contain exactly {len(TSV_COLUMNS)} tab-separated fields.\n"
        "- Empty fields still require their tab separators.\n"
        "- marks must be a single digit: 1, 2, 3, 4, or 5.\n"
        "- question_type must be: MCQ, SA, LA, VLA, or Essay.\n"
        "- difficulty must be: Easy, Medium, or Hard.\n"
        "- cognitive_level must be: Remembering, Understanding, Applying, or Analyzing.\n"
        "- question_text_en must never be empty and must be the full question "
        "stem, never only a number or an answer-key line.\n"
        "- correct_answer must never be empty. For 2-5 mark questions also fill "
        "two_to_five_correct_answer with the same full answer text.\n"
        "- Count exactly 16 TAB characters per row.\n\n"
        "Output only the corrected TSV."
    )


# Things the model writes when it means "nothing here". They read as noise in
# a spreadsheet — an operator seeing "{}" cannot tell it apart from real data
# that failed to render.
_EMPTY_PLACEHOLDERS = {
    "", "{}", "{ }", "[]", "[ ]", "null", "none", "nil", "n/a", "na", "-", "--", '""',
}

_OPTION_COLUMNS = ("options", "two_to_five_options")


def _format_options(value: str) -> str:
    """Turn the prompt's JSON option format into something Excel can show.

    The prompt asks for {"A":"...","B":"..."}. Left as raw JSON that is hard to
    read in a cell, and the embedded quotes are a standing risk to TSV quoting —
    a single stray newline inside the object splits one option across several
    cells. Rendering it as "A) ... | B) ..." keeps every option visible and
    removes the quoting hazard.

    Anything that is not parseable JSON is returned unchanged; a value we do not
    understand is safer preserved than discarded.
    """
    text = (value or "").strip()
    if text.lower() in _EMPTY_PLACEHOLDERS:
        return ""
    if not (text.startswith("{") and text.endswith("}")):
        return text
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return text
    if not isinstance(parsed, dict) or not parsed:
        return ""
    rendered = " | ".join(
        f"{key}) {str(val).strip()}" for key, val in sorted(parsed.items()) if str(val).strip()
    )
    return rendered or ""


def _wrong_option_variants(correct: str) -> List[str]:
    text = re.sub(r"\s+", " ", (correct or "").strip())
    variants: List[str] = ["None of the above", "All of the above"]
    if "," in text:
        parts = [p.strip(" .") for p in text.split(",") if p.strip(" .")]
        if len(parts) >= 2:
            variants.append(parts[0])
            variants.append(", ".join(parts[:2]))
    elif text:
        variants.append(f"Not {text[:160]}")
        variants.append("This is not the complete answer for this question.")
    out: List[str] = []
    seen = {text.casefold()}
    for item in variants:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
        if len(out) >= 3:
            break
    extra = 1
    while len(out) < 3:
        filler = f"None of these is the complete printed answer ({extra})."
        if filler.casefold() not in seen:
            out.append(filler)
            seen.add(filler.casefold())
        extra += 1
    return out[:3]


def _synthesize_four_options(question: str, answer: str) -> str:
    """Build A-D JSON so the options column is never empty."""
    correct = re.sub(r"\s+", " ", (answer or "").strip())
    if not correct or _LETTER_ONLY_ANSWER.match(correct) or correct.lower() in _EMPTY_PLACEHOLDERS:
        correct = "The statement that matches the printed answer in this chapter."
    letters = ["A", "B", "C", "D"]
    values = _wrong_option_variants(correct)
    idx = hashlib.sha256((question or correct).encode("utf-8")).digest()[0] % 4
    values.insert(idx, correct)
    values = values[:4]
    while len(values) < 4:
        values.append("None of the above")
    return json.dumps({letters[i]: values[i] for i in range(4)}, ensure_ascii=False)


def _ensure_options_for_all_rows(tsv_text: str, *, synthesize_missing: bool = True) -> str:
    """Guarantee every question has visible A/B/C/D choices when allowed."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    if "options" not in idx or "question_text_en" not in idx:
        return tsv_text
    width = len(cols)
    out: List[List[str]] = [list(cols)]
    for row in body:
        padded = (list(row) + [""] * width)[:width]
        options = _cell(padded, idx, "options")
        ttf_options = _cell(padded, idx, "two_to_five_options")
        if not options and ttf_options:
            padded[idx["options"]] = padded[idx["two_to_five_options"]]
            options = ttf_options
        elif options and "two_to_five_options" in idx and not ttf_options:
            marks_val = _cell(padded, idx, "marks")
            match = re.search(r"[1-5]", marks_val)
            if match and match.group(0) != "1":
                padded[idx["two_to_five_options"]] = padded[idx["options"]]
        if not _cell(padded, idx, "options"):
            if not synthesize_missing:
                out.append(padded)
                continue
            question = _cell(padded, idx, "question_text_en")
            answer = _cell(padded, idx, "correct_answer") or _cell(
                padded, idx, "two_to_five_correct_answer"
            )
            synthesized = _synthesize_four_options(question, answer)
            padded[idx["options"]] = synthesized
            marks_val = _cell(padded, idx, "marks")
            match = re.search(r"[1-5]", marks_val)
            if match and match.group(0) != "1" and "two_to_five_options" in idx:
                padded[idx["two_to_five_options"]] = synthesized
        out.append(padded)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


_ANSWER_COLUMN_PAIRS = (
    ("options", "correct_answer"),
    ("two_to_five_options", "two_to_five_correct_answer"),
)

_TYPE_BY_MARK = {"1": "MCQ", "2": "SA", "3": "LA", "4": "VLA", "5": "Essay"}
_LETTER_ONLY_ANSWER = re.compile(r"^[A-Da-d]$")
_DESCRIPTIVE_STEM_RE = re.compile(
    r"^(?:"
    # Math / Science
    r"find|prove|show\s+that|evaluate|calculate|derive|solve|determine|integrate|"
    r"differentiate|verify|construct|draw|sketch|plot|measure|"
    r"area\s+(?:of|lying)|the\s+area\s+|"
    # General / all subjects
    r"explain|describe|discuss|state|define|list|mention|name\s+(?:the|any|two|three|four|five)|"
    r"write|give|classify|compare|contrast|distinguish|differentiate\s+between|"
    r"what\s+(?:is|are|do|does|did|was|were|happens|happened)|"
    r"why\s+(?:is|are|do|does|did|was|were)|"
    r"how\s+(?:is|are|do|does|did|was|were|can|could|would|will|many|much)|"
    r"who\s+(?:is|are|was|were)|when\s+(?:is|are|was|were|did)|"
    r"where\s+(?:is|are|was|were|did)|"
    r"enumerate|elaborate|illustrate|justify|analyse|analyze|assess|"
    r"comment|examine|outline|summarise|summarize|trace|account\s+for|"
    r"bring\s+out|point\s+out|"
    # Kannada / Hindi imperative stems
    r"ವಿವರಿಸಿ|ವ್ಯಾಖ್ಯಾನಿಸಿ|ಪಟ್ಟಿ\s*ಮಾಡಿ|ಬರೆಯಿರಿ|ಹೆಸರಿಸಿ|ವಿವರಿಸು|"
    r"ವರ್ಣಿಸಿ|ಚರ್ಚಿಸಿ|ಸಾಬೀತು|ಕಂಡುಹಿಡಿಯಿರಿ|"
    r"समझाइए|वर्णन\s*कीजिए|लिखिए|बताइए|सिद्ध\s*कीजिए"
    r")",
    re.IGNORECASE,
)


def _cell(row: List[str], idx: dict, name: str) -> str:
    pos = idx.get(name)
    if pos is None or pos >= len(row):
        return ""
    return (row[pos] or "").strip()


def _looks_like_step_explanation(text: str) -> bool:
    t = text or ""
    return bool(re.search(r"Step\s*A\s*:", t, re.I)) or (
        "ಹಂತ" in t and len(t.strip()) >= 200
    )


def _looks_like_memory_tip_text(text: str) -> bool:
    t = text or ""
    return bool(re.search(r"Part\s*1\s*:", t, re.I)) or (
        "ಭಾಗ" in t and ("mnemonic" in t.lower() or len(t.strip()) >= 120)
    )


def _looks_like_options_payload(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 8:
        return False
    if t.startswith("{") and ("\"A\"" in t or "'A'" in t or "A)" in t):
        return True
    return bool(re.match(r"^[A-D]\)\s+", t) and " | " in t)


def _is_enrichment_text(text: str) -> bool:
    return _looks_like_step_explanation(text) or _looks_like_memory_tip_text(text)


def _realign_misplaced_qa_fields(row: List[str], idx: dict) -> None:
    """Undo the common one-column left shift of options/answer/explanation/tip."""
    if "options" not in idx or "correct_answer" not in idx:
        return
    if "easy_explanation" not in idx or "memory_tip" not in idx:
        return

    opts = _cell(row, idx, "options")
    ca = _cell(row, idx, "correct_answer")
    expl = _cell(row, idx, "easy_explanation")
    tip = _cell(row, idx, "memory_tip")
    ttf_ca = _cell(row, idx, "two_to_five_correct_answer")

    letter_in_options = bool(_LETTER_ONLY_ANSWER.match(opts))
    expl_in_answer = _looks_like_step_explanation(ca)
    tip_in_explanation = _looks_like_memory_tip_text(expl) and not _looks_like_step_explanation(expl)

    if letter_in_options and expl_in_answer and (tip_in_explanation or (expl and not tip)):
        row[idx["memory_tip"]] = expl if expl else tip
        row[idx["easy_explanation"]] = ca
        row[idx["correct_answer"]] = opts.upper()
        row[idx["options"]] = ""
        return

    if expl_in_answer and tip_in_explanation:
        row[idx["memory_tip"]] = expl
        row[idx["easy_explanation"]] = ca
        if letter_in_options:
            row[idx["correct_answer"]] = opts.upper()
            row[idx["options"]] = ""
        elif _LETTER_ONLY_ANSWER.match(ttf_ca):
            row[idx["correct_answer"]] = ttf_ca.upper()
        elif _is_enrichment_text(ca):
            row[idx["correct_answer"]] = ttf_ca if ttf_ca and not _is_enrichment_text(ttf_ca) else ""
        return

    if _looks_like_memory_tip_text(expl) and _looks_like_step_explanation(tip):
        row[idx["easy_explanation"]], row[idx["memory_tip"]] = tip, expl
        return

    if tip_in_explanation and not tip:
        row[idx["memory_tip"]] = expl
        row[idx["easy_explanation"]] = ca if expl_in_answer else ""
        if expl_in_answer:
            if letter_in_options:
                row[idx["correct_answer"]] = opts.upper()
                row[idx["options"]] = ""
            elif not _looks_like_options_payload(opts):
                row[idx["correct_answer"]] = ttf_ca if ttf_ca and not _is_enrichment_text(ttf_ca) else ""
        return

    if letter_in_options and not _looks_like_options_payload(opts) and not _LETTER_ONLY_ANSWER.match(ca):
        if _is_enrichment_text(ca) or _is_blank_answer(ca):
            if _is_enrichment_text(ca) and not _looks_like_step_explanation(expl):
                if _looks_like_memory_tip_text(expl) and not tip:
                    row[idx["memory_tip"]] = expl
                if _looks_like_step_explanation(ca):
                    row[idx["easy_explanation"]] = ca
            row[idx["correct_answer"]] = opts.upper()
            row[idx["options"]] = ""


def _is_blank_answer(value: str) -> bool:
    return (value or "").strip().lower() in _EMPTY_PLACEHOLDERS


def _place_answer_columns(row: List[str], idx: dict, marks: str) -> None:
    """Keep the printed answer visible for every mark value.

    1-mark answers live in options/correct_answer. 2-5 mark answers live in
    two_to_five_* AND are copied into correct_answer so the main answer column
    is never empty for SA/LA/VLA/Essay rows.
    """
    if "correct_answer" not in idx or "two_to_five_correct_answer" not in idx:
        return
    ca = _cell(row, idx, "correct_answer")
    ttf = _cell(row, idx, "two_to_five_correct_answer")
    options = _cell(row, idx, "options")
    ttf_options = _cell(row, idx, "two_to_five_options")
    if _is_enrichment_text(ca):
        ca = ""
    if _is_enrichment_text(ttf):
        ttf = ""

    if marks == "1":
        if not options and ttf_options:
            row[idx["options"]] = row[idx["two_to_five_options"]]
            if _is_blank_answer(ca) and ttf:
                row[idx["correct_answer"]] = ttf
            row[idx["two_to_five_options"]] = ""
            row[idx["two_to_five_correct_answer"]] = ""
        elif _is_blank_answer(ca) and ttf:
            row[idx["correct_answer"]] = ttf
            row[idx["two_to_five_correct_answer"]] = ""
        return

    if marks not in ("2", "3", "4", "5"):
        return

    if options and not ttf_options:
        row[idx["two_to_five_options"]] = row[idx["options"]]
    elif ttf_options and not options:
        row[idx["options"]] = row[idx["two_to_five_options"]]
    if _is_blank_answer(ttf) and not _is_blank_answer(ca):
        row[idx["two_to_five_correct_answer"]] = ca if ca else row[idx["correct_answer"]]
        if _is_enrichment_text(row[idx["two_to_five_correct_answer"]]):
            row[idx["two_to_five_correct_answer"]] = ""
    elif _is_blank_answer(ca) and not _is_blank_answer(ttf):
        row[idx["correct_answer"]] = ttf


def _question_identity(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _looks_like_descriptive_stem(text: str) -> bool:
    """True when a stem reads like a 2-5 mark problem, not a 1-mark MCQ.

    Works across all subjects: math, science, social studies, languages, etc.
    """
    stem = re.sub(r"\s+", " ", (text or "").strip())
    if len(stem) >= 80:
        return True
    if _DESCRIPTIVE_STEM_RE.match(stem):
        return True
    if stem.endswith(" is") and "?" not in stem and len(stem) > 30:
        return True
    if "?" in stem and len(stem) > 60:
        return True
    return False


def _row_has_any_options(row: List[str], idx: dict) -> bool:
    return bool(
        _cell(row, idx, "options") or _cell(row, idx, "two_to_five_options")
    )


def _row_missing_mcq_options(row: List[str], idx: dict) -> bool:
    """True when a question has no A/B/C/D choices in either options column."""
    q_pos = idx.get("question_text_en")
    if q_pos is None or len(row) <= q_pos or not row[q_pos].strip():
        return False
    return not _row_has_any_options(row, idx)


def _questions_missing_mcq_options(tsv_text: str) -> List[str]:
    rows = parse_tsv(tsv_text)
    if not rows:
        return []
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return []
    missing = []
    for row in body:
        if len(row) <= q_pos:
            continue
        if _row_missing_mcq_options(row, idx) and row[q_pos].strip():
            missing.append(row[q_pos].strip())
    return missing


def _row_missing_descriptive_answer(row: List[str], idx: dict) -> bool:
    """True when a 2-5 mark question has no usable written answer."""
    marks_val = _cell(row, idx, "marks")
    match = re.search(r"[1-5]", marks_val)
    qtype = _cell(row, idx, "question_type").upper()
    descriptive = qtype in {"SA", "LA", "VLA", "ESSAY"} or (
        bool(match) and match.group(0) != "1"
    )
    if not descriptive:
        return False
    ca = _cell(row, idx, "correct_answer")
    ttf = _cell(row, idx, "two_to_five_correct_answer")
    opts = _cell(row, idx, "two_to_five_options") or _cell(row, idx, "options")
    text = ttf if not _is_blank_answer(ttf) else ca
    if _is_blank_answer(text):
        return True
    return bool(_LETTER_ONLY_ANSWER.match(text) and not opts)


def _questions_missing_descriptive_answers(tsv_text: str) -> List[str]:
    rows = parse_tsv(tsv_text)
    if not rows:
        return []
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return []
    missing = []
    for row in body:
        if len(row) <= q_pos:
            continue
        if _row_missing_descriptive_answer(row, idx) and row[q_pos].strip():
            missing.append(row[q_pos].strip())
    return missing


def _answer_fill_directive(missing_questions: List[str]) -> str:
    listed = "\n".join(f"- {q[:160]}" for q in missing_questions)
    return (
        "ANSWER FILL REQUIRED. These 2-5 mark questions were extracted without "
        "their printed answers. Look in the PDF content, especially any ANSWERS / "
        "Answer Key / Solutions section, and copy each answer WORD-FOR-WORD.\n\n"
        "Output a complete 17-column TSV containing ONLY these questions. Fill "
        "BOTH correct_answer and two_to_five_correct_answer with the full answer "
        "text. Do not summarise. Do not leave answers blank.\n\n"
        f"{listed}"
    )


def _options_fill_directive(missing_questions: List[str]) -> str:
    listed = "\n".join(f"- {q[:160]}" for q in missing_questions)
    return (
        "OPTIONS FILL REQUIRED. These questions have no A/B/C/D choices. "
        "If the PDF printed options, copy them WORD-FOR-WORD. If it did not, "
        "create four distinct grounded choices. Put the printed/correct answer "
        "as exactly one of A/B/C/D. Fill the options column as JSON "
        '{"A":"...","B":"...","C":"...","D":"..."}. Also copy the same JSON '
        "into two_to_five_options for 2-5 mark rows. Keep correct_answer as "
        "the matching letter when the row is 1-mark; keep the full answer text "
        "for 2-5 mark rows.\n\n"
        "Output a complete 17-column TSV containing ONLY these questions.\n\n"
        f"{listed}"
    )


def _overlay_answers(base_tsv: str, fill_tsv: str) -> str:
    """Copy filled answers onto matching questions without dropping any row."""
    fill_rows = parse_tsv(fill_tsv)
    if not fill_rows:
        return base_tsv
    fill_header = [c.strip() for c in fill_rows[0]]
    fill_has_header = bool(fill_header) and fill_header[0].lower() == "board_id"
    fill_cols = fill_header if fill_has_header else list(TSV_COLUMNS)
    fill_body = fill_rows[1:] if fill_has_header else fill_rows
    fill_idx = {c.strip().lower(): i for i, c in enumerate(fill_cols)}
    q_fill = fill_idx.get("question_text_en")
    if q_fill is None:
        return base_tsv

    by_id = {}
    for row in fill_body:
        if len(row) <= q_fill:
            continue
        identity = _question_identity(row[q_fill])
        if identity and not _row_missing_descriptive_answer(row, fill_idx):
            by_id[identity] = row
    if not by_id:
        return base_tsv

    base_rows = parse_tsv(base_tsv)
    if not base_rows:
        return base_tsv
    header = [c.strip() for c in base_rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = base_rows[1:] if has_header else base_rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return base_tsv

    answer_fields = (
        "correct_answer", "two_to_five_correct_answer",
        "options", "two_to_five_options",
    )
    out = [list(cols)]
    for row in body:
        padded = list(row)
        if len(padded) > q_pos and _row_missing_descriptive_answer(padded, idx):
            incoming = by_id.get(_question_identity(padded[q_pos]))
            if incoming is not None:
                for field in answer_fields:
                    src = fill_idx.get(field)
                    dst = idx.get(field)
                    if src is None or dst is None or src >= len(incoming):
                        continue
                    value = incoming[src]
                    if dst >= len(padded):
                        padded.extend([""] * (dst - len(padded) + 1))
                    if not _is_blank_answer(value):
                        padded[dst] = value
        out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _overlay_mcq_options(base_tsv: str, fill_tsv: str) -> str:
    """Copy filled MCQ options onto matching questions without dropping rows."""
    fill_rows = parse_tsv(fill_tsv)
    if not fill_rows:
        return base_tsv
    fill_header = [c.strip() for c in fill_rows[0]]
    fill_has_header = bool(fill_header) and fill_header[0].lower() == "board_id"
    fill_cols = fill_header if fill_has_header else list(TSV_COLUMNS)
    fill_body = fill_rows[1:] if fill_has_header else fill_rows
    fill_idx = {c.strip().lower(): i for i, c in enumerate(fill_cols)}
    q_fill = fill_idx.get("question_text_en")
    if q_fill is None:
        return base_tsv

    by_id = {}
    for row in fill_body:
        if len(row) <= q_fill:
            continue
        identity = _question_identity(row[q_fill])
        if identity and not _row_missing_mcq_options(row, fill_idx):
            by_id[identity] = row
    if not by_id:
        return base_tsv

    base_rows = parse_tsv(base_tsv)
    if not base_rows:
        return base_tsv
    header = [c.strip() for c in base_rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = base_rows[1:] if has_header else base_rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return base_tsv

    option_fields = ("options", "correct_answer", "two_to_five_options")
    out = [list(cols)]
    for row in body:
        padded = list(row)
        if len(padded) > q_pos and _row_missing_mcq_options(padded, idx):
            incoming = by_id.get(_question_identity(padded[q_pos]))
            if incoming is not None:
                for field in option_fields:
                    src = fill_idx.get(field)
                    dst = idx.get(field)
                    if src is None or dst is None or src >= len(incoming):
                        continue
                    value = incoming[src]
                    if dst >= len(padded):
                        padded.extend([""] * (dst - len(padded) + 1))
                    if not _is_blank_answer(value):
                        padded[dst] = value
        out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _enrichment_is_wrong_script(text: str, language: str) -> bool:
    """True when enrichment is English prose but the selected medium is not."""
    code = (language or "").strip().lower()
    if not code or code in ("auto", "en"):
        return False
    counts = _script_counts(text)
    latin = counts.get("en", 0)
    target = counts.get(code, 0)
    return latin >= 80 and target < 40


def _questions_with_wrong_enrichment_script(tsv_text: str, language: str) -> List[str]:
    rows = parse_tsv(tsv_text)
    if not rows:
        return []
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    expl_pos = idx.get("easy_explanation")
    tip_pos = idx.get("memory_tip")
    if q_pos is None:
        return []
    missing = []
    for row in body:
        if len(row) <= q_pos or not row[q_pos].strip():
            continue
        expl = row[expl_pos] if expl_pos is not None and len(row) > expl_pos else ""
        tip = row[tip_pos] if tip_pos is not None and len(row) > tip_pos else ""
        if _enrichment_is_wrong_script(expl, language) or _enrichment_is_wrong_script(tip, language):
            missing.append(row[q_pos].strip())
    return missing


def _enrichment_rewrite_directive(questions: List[str], language: str) -> str:
    listed = "\n".join(f"- {q[:160]}" for q in questions)
    return (
        "ENRICHMENT LANGUAGE CORRECTION. These rows have English easy_explanation "
        "or memory_tip, but LANGUAGE="
        f"{language}. Rewrite ONLY those two columns in LANGUAGE={language} "
        "script. Keep formulas, digits, and SI units in Latin. Use section "
        "labels in LANGUAGE script too (no English labels when LANGUAGE is non-English). "
        "easy_explanation 800-2000 characters. memory_tip "
        "500-1200 characters. Output a complete 17-column TSV of ONLY these "
        "questions.\n\n"
        f"{listed}"
    )


def _has_step_pattern(text: str) -> bool:
    t = text or ""
    if len(t.strip()) < 600:
        return False
    has_a = bool(re.search(r"Step\s*A", t, re.I)) or "ಹಂತ" in t
    has_e = bool(re.search(r"Step\s*E", t, re.I)) or t.count("ಹಂತ") >= 4
    return has_a and has_e


def _has_memory_pattern(text: str) -> bool:
    t = text or ""
    if len(t.strip()) < 400:
        return False
    return bool(re.search(r"Part\s*1", t, re.I) and re.search(r"Part\s*5", t, re.I)) or t.count("ಭಾಗ") >= 3


def _questions_with_thin_enrichment(tsv_text: str) -> List[str]:
    rows = parse_tsv(tsv_text)
    if not rows:
        return []
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    expl_pos = idx.get("easy_explanation")
    tip_pos = idx.get("memory_tip")
    if q_pos is None:
        return []
    missing = []
    for row in body:
        if len(row) <= q_pos or not row[q_pos].strip():
            continue
        expl = row[expl_pos] if expl_pos is not None and len(row) > expl_pos else ""
        tip = row[tip_pos] if tip_pos is not None and len(row) > tip_pos else ""
        if not _has_step_pattern(expl) or not _has_memory_pattern(tip):
            missing.append(row[q_pos].strip())
    return missing


def _enrichment_pattern_directive(questions: List[str]) -> str:
    listed = "\n".join(f"- {q[:160]}" for q in questions[:80])
    return (
        "EXPLANATION PATTERN REQUIRED. These questions are missing a complete "
        "easy_explanation / memory_tip. Rewrite ONLY those two columns so they "
        "match the printed correct_answer. Do not skip any question in this list.\n\n"
        "easy_explanation MUST be 800-2000 characters and MUST use this pattern:\n"
        "Step A: core idea in simple language and 2-3 examples.\n"
        "Step B: full method or why the correct option is correct.\n"
        "Step C: real-life analogy.\n"
        "Step D: five very simple recap points.\n"
        "Step E: exam scoring trick.\n"
        "memory_tip MUST be 500-1200 characters with Parts 1-5 "
        "(mnemonic, story, exam tips, variations, rough-sheet note).\n\n"
        "Output a complete 17-column TSV containing ONLY these questions.\n\n"
        f"{listed}"
    )


def _overlay_enrichment(base_tsv: str, fill_tsv: str) -> str:
    """Copy rewritten explanations/tips onto matching questions."""
    fill_rows = parse_tsv(fill_tsv)
    if not fill_rows:
        return base_tsv
    fill_header = [c.strip() for c in fill_rows[0]]
    fill_has_header = bool(fill_header) and fill_header[0].lower() == "board_id"
    fill_cols = fill_header if fill_has_header else list(TSV_COLUMNS)
    fill_body = fill_rows[1:] if fill_has_header else fill_rows
    fill_idx = {c.strip().lower(): i for i, c in enumerate(fill_cols)}
    q_fill = fill_idx.get("question_text_en")
    if q_fill is None:
        return base_tsv
    by_id = {}
    for row in fill_body:
        if len(row) <= q_fill:
            continue
        identity = _question_identity(row[q_fill])
        if identity:
            by_id[identity] = row
    if not by_id:
        return base_tsv
    base_rows = parse_tsv(base_tsv)
    if not base_rows:
        return base_tsv
    header = [c.strip() for c in base_rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = base_rows[1:] if has_header else base_rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return base_tsv
    out = [list(cols)]
    for row in body:
        padded = list(row)
        if len(padded) > q_pos:
            incoming = by_id.get(_question_identity(padded[q_pos]))
            if incoming is not None:
                expl_src = fill_idx.get("easy_explanation")
                tip_src = fill_idx.get("memory_tip")
                ca_src = fill_idx.get("correct_answer")
                expl_val = incoming[expl_src] if expl_src is not None and expl_src < len(incoming) else ""
                tip_val = incoming[tip_src] if tip_src is not None and tip_src < len(incoming) else ""
                ca_val = incoming[ca_src] if ca_src is not None and ca_src < len(incoming) else ""
                if _looks_like_memory_tip_text(expl_val) and _looks_like_step_explanation(ca_val):
                    expl_val, tip_val = ca_val, expl_val
                elif _looks_like_memory_tip_text(expl_val) and not _looks_like_step_explanation(expl_val):
                    if not _looks_like_memory_tip_text(tip_val):
                        tip_val = expl_val
                    expl_val = ca_val if _looks_like_step_explanation(ca_val) else ""
                elif _looks_like_step_explanation(tip_val) and _looks_like_memory_tip_text(expl_val):
                    expl_val, tip_val = tip_val, expl_val
                for field, value in (
                    ("easy_explanation", expl_val),
                    ("memory_tip", tip_val),
                ):
                    dst = idx.get(field)
                    if dst is None:
                        continue
                    if dst >= len(padded):
                        padded.extend([""] * (dst - len(padded) + 1))
                    if value and str(value).strip():
                        padded[dst] = value
        out.append(padded)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _fill_thin_enrichment(
    client, model: str, max_tokens: int, base: str, merged_tsv: str,
    *, synthesize_missing: bool = True,
) -> tuple:
    """Fill Step A-E / Parts 1-5 in batches after volume generation."""
    merged = merged_tsv
    prompt_tokens = 0
    completion_tokens = 0
    for _ in range(16):
        leftover = _questions_with_thin_enrichment(merged)
        if not leftover:
            break
        fill = _stream_call(
            client, model, max_tokens,
            f"{base}\n\n{_enrichment_pattern_directive(leftover[:8])}",
        )
        prompt_tokens += fill.prompt_tokens
        completion_tokens += fill.completion_tokens
        merged = _overlay_enrichment(merged, fill.text)
        merged = _merge_tsv([merged])
        merged = _ensure_options_for_all_rows(merged, synthesize_missing=synthesize_missing)
    return merged, prompt_tokens, completion_tokens


def _data_row_count(tsv_text: str) -> int:
    rows = parse_tsv(tsv_text)
    if not rows:
        return 0
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    body = rows[1:] if has_header else rows
    return sum(1 for row in body if any(str(cell or "").strip() for cell in row))


def _script_polish_directive(language: str, current_tsv: str) -> str:
    code = (language or "").strip().lower()
    return (
        "SCRIPT ACCURACY CORRECTION PASS.\n\n"
        f"LANGUAGE={code}. Rewrite the TSV so wording is natural, correct {code} script, "
        "and grammatically clean, while preserving the same question meaning and answer meaning.\n"
        "Do NOT add/remove/reorder rows. Do NOT change board/class/subject/unit/marks/question_type.\n"
        "Keep all numbers, formulas, option letters (A/B/C/D), and mathematical symbols intact.\n"
        "Do NOT invent new questions. Do NOT translate medium.\n"
        "Fix OCR-style broken words and malformed conjuncts.\n"
        "Output a full strict 17-column TSV with header.\n\n"
        "CURRENT TSV TO CORRECT:\n"
        f"{current_tsv}"
    )


def _overlay_script_polish(base_tsv: str, fill_tsv: str) -> str:
    """Copy polished wording onto existing rows without dropping any question."""
    fill_rows = parse_tsv(fill_tsv)
    if not fill_rows:
        return base_tsv
    fill_header = [c.strip() for c in fill_rows[0]]
    fill_has_header = bool(fill_header) and fill_header[0].lower() == "board_id"
    fill_cols = fill_header if fill_has_header else list(TSV_COLUMNS)
    fill_body = fill_rows[1:] if fill_has_header else fill_rows
    fill_idx = {c.strip().lower(): i for i, c in enumerate(fill_cols)}
    q_fill = fill_idx.get("question_text_en")
    if q_fill is None or not fill_body:
        return base_tsv

    base_rows = parse_tsv(base_tsv)
    if not base_rows:
        return base_tsv
    header = [c.strip() for c in base_rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = base_rows[1:] if has_header else base_rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = idx.get("question_text_en")
    if q_pos is None:
        return base_tsv

    text_fields = (
        "question_text_en", "options", "correct_answer",
        "easy_explanation", "memory_tip",
        "two_to_five_options", "two_to_five_correct_answer",
    )

    def _copy_fields(padded: List[str], incoming: List[str]) -> List[str]:
        for field in text_fields:
            src = fill_idx.get(field)
            dst = idx.get(field)
            if src is None or dst is None or src >= len(incoming):
                continue
            value = incoming[src]
            if dst >= len(padded):
                padded.extend([""] * (dst - len(padded) + 1))
            if value and str(value).strip():
                padded[dst] = value
        return padded

    out = [list(cols)]
    if len(fill_body) == len(body):
        for row, incoming in zip(body, fill_body):
            out.append(_copy_fields(list(row), incoming))
    else:
        by_id = {}
        for incoming in fill_body:
            if len(incoming) <= q_fill:
                continue
            identity = _question_identity(incoming[q_fill])
            if identity:
                by_id[identity] = incoming
        for row in body:
            padded = list(row)
            if len(padded) > q_pos:
                incoming = by_id.get(_question_identity(padded[q_pos]))
                if incoming is not None:
                    padded = _copy_fields(padded, incoming)
            out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def normalize_mark_columns(tsv_text: str) -> str:
    """Enforce mark/type and option-column placement deterministically."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    body = rows[1:] if header and header[0].lower() == "board_id" else rows
    cols = header if header and header[0].lower() == "board_id" else list(TSV_COLUMNS)
    index = {c.lower(): i for i, c in enumerate(cols)}
    out = [list(TSV_COLUMNS)]
    for row in body:
        if len(row) != len(TSV_COLUMNS):
            continue
        row = list(row)
        match = re.search(r"[1-5]", row[index["marks"]])
        if match:
            mark = match.group(0)
            row[index["marks"]] = mark
            row[index["question_type"]] = _TYPE_BY_MARK[mark]
            _place_answer_columns(row, index, mark)
        out.append(row)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _reassign_correct_letter(options_json: str, correct_letter: str, seed_text: str) -> tuple:
    """Move the correct answer to a deterministically-varied letter.

    Models default to placing the correct option first far more often than
    chance — asking nicely in the prompt ("must not always be A") is not
    something a model can be trusted to self-enforce, the same way it cannot
    be trusted to echo board_id/grade/subject correctly (see
    :func:`stamp_known_columns`). So the position is re-derived here from a
    stable hash of the question text: the same chapter always shuffles the
    same way on a re-run (matching the run's temperature=0/seed determinism),
    while the letter still varies roughly evenly across the many rows in a
    chapter.

    Returns ``(options_json, correct_letter)`` unchanged if the value is not
    parseable JSON, has no options, or the given letter is not among them.
    """
    text = (options_json or "").strip()
    if not (text.startswith("{") and text.endswith("}")):
        return options_json, correct_letter
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return options_json, correct_letter
    if not isinstance(parsed, dict) or not parsed:
        return options_json, correct_letter

    letter = (correct_letter or "").strip().upper()
    if letter not in parsed:
        return options_json, correct_letter

    letters = sorted(parsed.keys())
    values = [parsed[l] for l in letters]
    values.pop(letters.index(letter))

    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    new_index = digest[0] % len(letters)
    correct_value = parsed[letter]
    values.insert(new_index, correct_value)

    new_options = {letters[i]: values[i] for i in range(len(letters))}
    return json.dumps(new_options, ensure_ascii=False), letters[new_index]


def shuffle_correct_answer_positions(tsv_text: str) -> str:
    """Re-derive every row's correct-answer letter so it isn't always A.

    Must run on the raw JSON options *before* :func:`normalize_option_cells`,
    which turns that JSON into a display string and leaves nothing to
    reorder.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text

    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows

    index = {c.strip().lower(): i for i, c in enumerate(cols)}
    q_pos = index.get("question_text_en")
    width = len(cols)

    out: List[List[str]] = [list(cols)]
    for row in body:
        padded = (list(row) + [""] * width)[:width]
        seed_text = padded[q_pos] if q_pos is not None else ""
        for options_col, answer_col in _ANSWER_COLUMN_PAIRS:
            options_pos = index.get(options_col)
            answer_pos = index.get(answer_col)
            if options_pos is None or answer_pos is None:
                continue
            new_options, new_letter = _reassign_correct_letter(
                padded[options_pos], padded[answer_pos], seed_text,
            )
            padded[options_pos] = new_options
            padded[answer_pos] = new_letter
        out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def normalize_option_cells(tsv_text: str) -> tuple:
    """Clean the option columns and count rows that ended up with none.

    Returns:
        ``(tsv, rows_without_any_options)``. Per the prompt every question
        should carry options in exactly one of the two columns — 1-mark MCQs in
        ``options``, 2-5 mark questions in ``two_to_five_options`` — so a row
        with neither means the model dropped something it was asked for.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text, 0

    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows

    index = {c.strip().lower(): i for i, c in enumerate(cols)}
    positions = [index[c] for c in _OPTION_COLUMNS if c in index]
    width = len(cols)

    out: List[List[str]] = [list(cols)]
    missing = 0
    for row in body:
        padded = (list(row) + [""] * width)[:width]
        for position in positions:
            padded[position] = _format_options(padded[position])
        if positions and not any(padded[p] for p in positions):
            missing += 1
        out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n"), missing


def stamp_known_columns(
    tsv_text: str,
    *,
    board_id: str = "",
    grade: str = "",
    subject: str = "",
    unit: str = "",
    question_from: str = "",
) -> str:
    """Overwrite the columns whose correct values are already known.

    ``board_id``, ``grade`` and ``subject`` are constants supplied with the
    request, and the prompt merely asks the model to echo them back. ``unit``
    is worse: it is listed as an output column but the prompt defines no rule
    for it, so the model has nothing to go on.

    Rather than depend on a generative model reproducing values we already
    hold, we write them in afterwards. That makes those four columns
    deterministic and — because chapter-wise extraction knows which chapter
    each request covered — keeps every row traceable to its source chapter.

    Blank arguments are left alone, so callers can stamp only what they know.

    Args:
        tsv_text: The model's TSV output (header optional).
        board_id/grade/subject/unit: Values to write into every row.

    Returns:
        TSV text with a canonical header and the known columns stamped.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text

    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows

    index = {c.strip().lower(): i for i, c in enumerate(cols)}
    known = {
        "board_id": board_id,
        "grade": grade,
        "subject": subject,
        "unit": unit,
        "question_from": question_from,
    }
    width = len(cols)

    out: List[List[str]] = [list(cols)]
    for row in body:
        padded = (list(row) + [""] * width)[:width]
        for column, value in known.items():
            position = index.get(column)
            if position is not None and value:
                padded[position] = value
        out.append(padded)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _force_band_marks(tsv_text: str, band: Optional[str]) -> str:
    """Keep every row on the mark value this request was assigned.

    Models often tag 2-5 mark questions as 1-mark MCQs once options are
    required. The fan-out already asked for one band, so the mark is known.
    """
    if not band:
        return tsv_text
    match = re.match(r"(\d+)", band)
    if not match or match.group(1) not in _TYPE_BY_MARK:
        return tsv_text
    mark = match.group(1)
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    idx = {c.strip().lower(): i for i, c in enumerate(cols)}
    if "marks" not in idx:
        return tsv_text
    width = len(cols)
    out: List[List[str]] = [list(cols)]
    for row in body:
        padded = (list(row) + [""] * width)[:width]
        padded[idx["marks"]] = mark
        if "question_type" in idx:
            padded[idx["question_type"]] = _TYPE_BY_MARK[mark]
        _place_answer_columns(padded, idx, mark)
        out.append(padded)
    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(out)
    return buf.getvalue().rstrip("\n")


def _selected_mark_values(selection: str) -> List[str]:
    return {
        "Only 1 Mark": ["1"],
        "MCQs Only": ["1"],
        "Only 2-5 Marks": ["2", "3", "4", "5"],
        "Long Answers Only": ["4", "5"],
    }.get(selection or "All Questions", ["1", "2", "3", "4", "5"])


def _mark_counts(tsv_text: str) -> dict:
    rows = parse_tsv(tsv_text)
    if not rows:
        return {}
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    try:
        mark_at = [c.lower() for c in cols].index("marks")
    except ValueError:
        return {}
    counts: dict = {}
    for row in body:
        if len(row) <= mark_at:
            continue
        match = re.search(r"[1-5]", row[mark_at] or "")
        if not match:
            continue
        mark = match.group(0)
        counts[mark] = counts.get(mark, 0) + 1
    return counts


def _short_mark_quotas(tsv_text: str, max_questions: int, selection: str) -> List[tuple]:
    """How many extra rows each selected mark still needs for an even split."""
    marks = _selected_mark_values(selection)
    if not marks or max_questions <= 0:
        return []
    per_mark = max(1, max_questions // len(marks))
    counts = _mark_counts(tsv_text)
    short = []
    for mark in marks:
        need = per_mark - counts.get(mark, 0)
        if need > 0:
            short.append((mark, need))
    return short


def _limit_mark_share(tsv_text: str, max_questions: int, selection: str) -> str:
    """Keep as many unique questions as the cap allows.

    When over the cap, extra rows of an over-quota mark are dropped first so
    2/3/5 mark questions already in the set are preserved.
    """
    if max_questions <= 0:
        return tsv_text
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else list(TSV_COLUMNS)
    body = rows[1:] if has_header else rows
    if len(body) <= max_questions:
        return tsv_text
    try:
        mark_at = [c.lower() for c in cols].index("marks")
    except ValueError:
        return _deduplicate_and_limit(tsv_text, max_questions)

    preferred = _selected_mark_values(selection)
    per_mark = max(1, max_questions // max(1, len(preferred)))

    def _mark_of(row: List[str]) -> str:
        if len(row) <= mark_at:
            return ""
        match = re.search(r"[1-5]", row[mark_at] or "")
        return match.group(0) if match else ""

    kept: List[List[str]] = []
    seen: dict = {}
    overflow: List[List[str]] = []
    for row in body:
        mark = _mark_of(row)
        if mark in preferred and seen.get(mark, 0) >= per_mark:
            overflow.append(row)
            continue
        if mark:
            seen[mark] = seen.get(mark, 0) + 1
        kept.append(row)
        if len(kept) >= max_questions:
            break
    for row in overflow:
        if len(kept) >= max_questions:
            break
        kept.append(row)

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(
        [header if has_header else list(TSV_COLUMNS), *kept]
    )
    return buf.getvalue().rstrip("\n")


# Warning kinds. These are distinct problems with distinct remedies, so they
# must stay distinguishable all the way to the UI — telling someone to raise
# the token limit when the real issue is a model omitting option columns sends
# them to fix the wrong thing.
WARNING_TRUNCATED = "truncated"        # ran out of output tokens
WARNING_MISSING_OPTIONS = "missing_options"  # row has no options at all
WARNING_REQUEST_FAILED = "request_failed"    # a band or chapter errored out
WARNING_TARGET_SHORTFALL = "target_shortfall"  # source contains fewer than requested
WARNING_MALFORMED_SCHEMA = "malformed_schema"  # model returned shifted/ragged rows
WARNING_MARK_DISTRIBUTION = "mark_distribution"  # generated set omitted mark bands


@dataclass
class ExtractionWarning:
    kind: str
    message: str

    def as_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message}


@dataclass
class TsvExtraction:
    """The merged TSV plus anything the caller should know about the run."""

    tsv: str
    warnings: List[ExtractionWarning] = field(default_factory=list)
    requests_made: int = 0
    chapters: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _resolve_chapter_name(detected: str, user_supplied: str, chapter_count: int) -> str:
    """Decide what to call a chapter.

    ``split_textbook`` falls back to naming windows "Part 1", "Part 2" when a
    PDF has neither bookmarks nor recognisable chapter headings. For a
    single-chapter upload that label is just noise, and the user has already
    told us the real chapter name in the form — so prefer theirs.
    """
    detected = (detected or "").strip()
    user_supplied = (user_supplied or "").strip()
    if not user_supplied:
        return detected
    if chapter_count == 1:
        return user_supplied
    if _GENERIC_SEGMENT_RE.match(detected):
        return f"{user_supplied} ({detected})" if detected else user_supplied
    return detected


_GENERIC_SEGMENT_RE = re.compile(r"^Part\s+\d+(\s*\(part\s*\d+\))?$", re.IGNORECASE)


def _extract_units(
    clients,
    units: List[tuple],
    class_value: str,
    subject: str,
    question_selection: str,
    model: str,
    max_tokens: int,
    language: str,
    board_id: str,
    max_concurrency: int,
    min_questions: int = 0,
    max_questions: int = 0,
    split_by_mark: bool = True,
    generate_from_content: bool = False,
    correction_client=None,
    correction_model: str = "",
) -> TsvExtraction:
    """Extract a list of ``(chapter_name, chapter_text)`` units and merge them.

    Each unit is split further into one request per mark band. That split is
    what makes a realistic question count reachable at all: a fully enriched
    row costs roughly 1,000-1,500 output tokens (the prompt asks for an 800-2000
    character explanation and a 500-1200 character memory tip), while
    gpt-4o-mini caps a single response at 16,384 tokens. One request per unit
    therefore tops out around a dozen questions and then gets cut off
    mid-row. Five band requests give the same unit roughly five times the
    output budget.

    Every (unit, band) pair is an independent task, run with bounded
    concurrency. A truncated response is recorded as a warning rather than
    being silently accepted as complete.

    *clients* is a single OpenAI client or a list of them. When several are
    given (one per API key), tasks are handed out round-robin across the
    list — each key gets its own rate-limit budget, so N keys process roughly
    N times as many (unit, band) requests at once as one key alone could.
    """
    client_list = list(clients) if isinstance(clients, (list, tuple)) else [clients]
    rewrite_client = correction_client
    rewrite_model = (correction_model or "").strip() or "gpt-4o"
    copy_only = not generate_from_content

    bands = _BAND_PLAN.get(question_selection or "All Questions") if split_by_mark else None
    # Mark-band fan-out helps copy-only runs stay within token limits. In
    # Maximum mode it duplicates the same printed exercises across five bands,
    # then dedup collapses them to ~20 rows. One mixed-mark request per
    # chapter chunk produces far more unique questions.
    if generate_from_content:
        bands = None
    fan_out = bool(bands) and len(bands) >= 2

    tasks = []  # (unit_name, unit_text, band or None)
    for name, text in units:
        if fan_out:
            tasks.extend((name, text, band) for band in bands)
        else:
            tasks.append((name, text, None))

    per_section_target = (
        max(20, (max_questions + len(tasks) - 1) // len(tasks))
        if generate_from_content and max_questions > 0 and tasks else 0
    )
    per_section_min = (
        max(12, (min_questions + len(tasks) - 1) // len(tasks))
        if split_by_mark and min_questions > 0 and tasks else 0
    )
    # #region agent log
    try:
        import time as _t
        with open(Path(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
            _f.write(json.dumps({"sessionId":"56cf54","hypothesisId":"H4","location":"tsv_extractor.py:_extract_units","message":"extract units plan","data":{"language":language,"generate":generate_from_content,"split_by_mark":split_by_mark,"tasks":len(tasks),"per_section_target":per_section_target,"min_questions":min_questions,"max_questions":max_questions,"model":model,"units":len(units)},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
    except Exception:
        pass
    # #endregion

    def _one(client, name: str, text: str, band: Optional[str],
             evt: Optional[threading.Event] = None) -> tuple:
        """Extract one (unit, band), continuing past the output-token ceiling.

        A single response can only be so long, so hitting the ceiling is
        expected on question-dense chapters rather than exceptional. Instead of
        accepting the truncated result, we tell the model what it already
        produced and ask for the rest, repeating until it finishes or we hit
        MAX_CONTINUATIONS. This is what decouples the question count from the
        model's per-response limit.
        """
        # With fan-out the selection is pinned to "All Questions" so every band
        # renders a byte-identical prefix; the restriction is appended last so
        # OpenAI's automatic prompt caching can reuse everything before it.
        selection = "All Questions" if band else question_selection
        if language and language != "auto":
            effective_language = language
        else:
            effective_language = detect_source_language(text)
        base = render_prompt(
            text, class_value, subject, name, selection, effective_language, board_id,
        )
        if effective_language and effective_language != "auto":
            base += (
                "\n\nSOURCE SCRIPT CHECK: extract ONLY LANGUAGE="
                f"{effective_language} from this PDF. question_text_en, printed "
                "options, and printed answers MUST stay in that medium. Do not "
                "translate. Do not output the other medium. Latin digits, "
                "formulas, and SI units may appear inside a question; the stem "
                "itself must still be the selected medium. easy_explanation and "
                "memory_tip MUST also be written in LANGUAGE="
                f"{effective_language} (English prose is forbidden unless "
                "LANGUAGE=en)."
            )
        if band:
            base = f"{base}\n\n{_band_directive(band)}"
            if generate_from_content:
                base = f"{base}\n\n{_band_generation_directive(band, per_section_target)}"
        elif generate_from_content:
            base = f"{base}\n\n{_generation_directive(per_section_target, question_selection)}"
        else:
            base = f"{base}\n\n{_ANSWER_REQUIRED_DIRECTIVE}\n\n{_LBA_SEVENTEEN_COLUMN_DIRECTIVE}"

        label = f"{name}{f' [{band}]' if band else ''}"
        collected: List[str] = []
        captured: List[str] = []
        captured_identities = set()
        tokens = [0, 0]
        prompt = base
        truncated = False
        malformed_rows = 0
        empty_rounds = 0
        garbled_rejections = 0

        for attempt in range(MAX_CONTINUATIONS + 1):
            result = _stream_call(client, model, max_tokens, prompt, evt if attempt == 0 else None)
            tokens[0] += result.prompt_tokens
            tokens[1] += result.completion_tokens
            repaired_text = _repair_model_tsv(result.text)
            invalid = _invalid_schema_rows(repaired_text)
            if invalid > 5:
                corrected = _stream_call(
                    client, model, max_tokens,
                    f"{prompt}\n\n{_schema_retry_directive()}",
                )
                tokens[0] += corrected.prompt_tokens
                tokens[1] += corrected.completion_tokens
                corrected_text = _repair_model_tsv(corrected.text)
                corrected_invalid = _invalid_schema_rows(corrected_text)
                if corrected_invalid <= invalid:
                    result = corrected
                    repaired_text = corrected_text
                    invalid = corrected_invalid
            malformed_rows += invalid
            truncated = result.truncated

            piece = _drop_last_row(repaired_text) if truncated else repaired_text
            piece, script_rejections = filter_rows_to_source_script(
                piece, text, language=effective_language,
            )
            piece, stub_rejections = filter_answer_key_stub_rows(piece)
            piece, garbled_this = filter_garbled_question_rows(piece)
            garbled_rejections += garbled_this
            malformed_rows += script_rejections + stub_rejections + garbled_this
            if invalid:
                # Preserve every valid row but never allow a ragged row to
                # shift question text/options into neighboring columns.
                piece = _merge_tsv([piece])
            new_questions = _question_texts(piece)
            unique_new = []
            for question in new_questions:
                identity = re.sub(r"\s+", " ", question).strip().casefold()
                if identity and identity not in captured_identities:
                    captured_identities.add(identity)
                    unique_new.append(question)
            new_questions = unique_new
            section_min = _section_question_floor(text, per_section_min, copy_only=copy_only)
            still_short = (
                (generate_from_content and per_section_target > 0
                 and len(captured) + len(new_questions) < per_section_target)
                or (
                    not generate_from_content
                    and section_min > 0
                    and len(captured) + len(new_questions) < section_min
                )
            )
            max_empty = 16 if generate_from_content else 2
            if not new_questions:
                can_retry = (
                    still_short
                    and attempt < MAX_CONTINUATIONS
                    and empty_rounds < max_empty
                    and (generate_from_content or truncated or attempt > 0)
                )
                if can_retry:
                    empty_rounds += 1
                    if generate_from_content and empty_rounds >= 4:
                        prompt = (
                            f"{base}\n\n"
                            f"{_fresh_generation_directive(captured, per_section_target)}"
                        )
                    else:
                        prompt = (
                            f"{base}\n\n{_generation_continuation_directive(captured, per_section_target)}"
                            if generate_from_content else
                            f"{base}\n\n{_more_questions_directive(captured)}"
                        )
                    continue
                break

            collected.append(piece)
            captured.extend(new_questions)
            empty_rounds = 0

            stems_unclear = any(_looks_truncated_stem(q) for q in captured)
            generation_shortfall = generate_from_content and len(captured) < per_section_target
            extraction_shortfall = (
                not generate_from_content
                and section_min > 0
                and (len(captured) < section_min or stems_unclear)
            )
            if generate_from_content and stems_unclear and len(captured) < max(section_min, per_section_target):
                generation_shortfall = True
            # Never stop after the first short reply in Maximum mode.
            min_rounds = 6 if generate_from_content else 1
            if (
                not truncated
                and not generation_shortfall
                and not extraction_shortfall
                and attempt + 1 >= min_rounds
            ):
                break
            if attempt == MAX_CONTINUATIONS:
                break
            if generation_shortfall or (generate_from_content and attempt + 1 < min_rounds):
                prompt = f"{base}\n\n{_generation_continuation_directive(captured, per_section_target or 20)}"
            elif extraction_shortfall and not truncated:
                prompt = f"{base}\n\n{_more_questions_directive(captured)}"
            else:
                prompt = f"{base}\n\n{_continuation_directive(captured)}"

        merged = _merge_tsv(collected) if collected else ""
        missing_answers = _questions_missing_descriptive_answers(merged)
        if missing_answers:
            fill = _stream_call(
                client, model, max_tokens,
                f"{base}\n\n{_answer_fill_directive(missing_answers)}",
            )
            tokens[0] += fill.prompt_tokens
            tokens[1] += fill.completion_tokens
            merged = _overlay_answers(merged, fill.text)
            merged = _merge_tsv([merged])
        missing_options = _questions_missing_mcq_options(merged)
        if missing_options:
            fill = _stream_call(
                client, model, max_tokens,
                f"{base}\n\n{_options_fill_directive(missing_options)}",
            )
            tokens[0] += fill.prompt_tokens
            tokens[1] += fill.completion_tokens
            merged = _overlay_mcq_options(merged, fill.text)
            merged = _merge_tsv([merged])
        if merged.strip():
            merged = _ensure_options_for_all_rows(merged, synthesize_missing=generate_from_content)
        # In Maximum mode, do not spend this section's replies on Step A-E.
        # Long explanations cap each call at a handful of rows. Fill them
        # after the PDF has enough unique questions.
        if not generate_from_content:
            thin = _questions_with_thin_enrichment(merged)
            if thin:
                fill = _stream_call(
                    rewrite_client or client,
                    rewrite_model if rewrite_client else model,
                    max_tokens,
                    f"{base}\n\n{_enrichment_pattern_directive(thin)}",
                )
                tokens[0] += fill.prompt_tokens
                tokens[1] += fill.completion_tokens
                merged = _overlay_enrichment(merged, fill.text)
                merged = _merge_tsv([merged])
        wrong_enrichment = _questions_with_wrong_enrichment_script(merged, effective_language)
        # #region agent log
        try:
            import time as _t
            with open(Path(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
                _f.write(json.dumps({"sessionId":"56cf54","hypothesisId":"H5","location":"tsv_extractor.py:_one_done","message":"section result","data":{"label":label,"effective_language":effective_language,"captured":len(captured),"garbled_dropped":garbled_rejections,"wrong_enrichment":len(wrong_enrichment),"generate":generate_from_content,"target":per_section_target,"q0":(captured[0][:60] if captured else "")},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
        except Exception:
            pass
        # #endregion
        if wrong_enrichment:
            rewrite = _stream_call(
                rewrite_client or client,
                rewrite_model if rewrite_client else model,
                max_tokens,
                f"{base}\n\n{_enrichment_rewrite_directive(wrong_enrichment, effective_language)}",
            )
            tokens[0] += rewrite.prompt_tokens
            tokens[1] += rewrite.completion_tokens
            merged = _overlay_enrichment(merged, rewrite.text)
            merged = _merge_tsv([merged])
        if (effective_language or "").strip().lower() in {"kn", "ta", "te", "ml", "hi", "mr", "bn", "gu", "pa", "or"} and merged.strip():
            polish = _stream_call(
                rewrite_client or client,
                rewrite_model if rewrite_client else model,
                max_tokens,
                f"{base}\n\n{_script_polish_directive(effective_language, merged)}",
            )
            tokens[0] += polish.prompt_tokens
            tokens[1] += polish.completion_tokens
            polished = _merge_tsv([_repair_model_tsv(polish.text)])
            if _data_row_count(polished) > 0:
                merged = _overlay_script_polish(merged, polished)
        # Stamp each unit with its own name so that, once everything is merged,
        # every row still says which chapter it came from.
        stamped = stamp_known_columns(
            merged, board_id=board_id, grade=class_value, subject=subject, unit=name,
            question_from="LBA" if copy_only else "",
        )
        stamped = _force_band_marks(stamped, band)
        return stamped, (label if truncated else None), tokens, malformed_rows

    results: List[str] = []
    warnings: List[ExtractionWarning] = []
    errors: List[str] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    # Warm-first: let the very first request reach its first token before
    # releasing the rest, so they hit the now-cached prompt prefix instead of
    # each paying to re-process the whole chapter text.
    first_token_evt = threading.Event()
    workers = max(1, min(int(max_concurrency), len(tasks)))

    def _client_index_for(task: tuple, fallback_index: int) -> int:
        if task[2] in (bands or []):
            # Use the absolute mark number when all five key slots exist, so
            # even a subset such as "Only 2-5 Marks" keeps 2 Mark on key 2.
            mark_match = re.match(r"(\d+)", task[2])
            if mark_match and len(client_list) >= 5:
                return (int(mark_match.group(1)) - 1) % len(client_list)
            return (bands or []).index(task[2]) % len(client_list)
        return fallback_index % len(client_list)

    def _one_with_failover(primary_index: int, task: tuple,
                           evt: Optional[threading.Event] = None) -> tuple:
        """Try every configured key before declaring a bulk task failed."""
        failures = []
        for offset in range(len(client_list)):
            client_index = (primary_index + offset) % len(client_list)
            try:
                return _one(
                    client_list[client_index], *task,
                    evt if offset == 0 else None,
                )
            except Exception as exc:
                failures.append(f"key slot {client_index + 1}: {exc}")
        raise RuntimeError("all configured API keys failed; " + " | ".join(failures))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        head, *tail = tasks
        futures = {
            pool.submit(
                _one_with_failover, _client_index_for(head, 0), head, first_token_evt,
            ): head
        }
        first_token_evt.wait(timeout=300.0)
        for i, task in enumerate(tail, start=1):
            # With five keys and the five-band plan this is an exact mapping:
            # key 1 -> 1 Mark, key 2 -> 2 Mark, ... key 5 -> 5 Mark.  For
            # subsequent PDF chunks the same band stays on the same key.
            futures[
                pool.submit(_one_with_failover, _client_index_for(task, i), task)
            ] = task

        for future, task in futures.items():
            label = f"{task[0]}{f' [{task[2]}]' if task[2] else ''}"
            try:
                tsv, truncated_label, tokens, malformed_rows = future.result()
                results.append(tsv)
                total_prompt_tokens += tokens[0]
                total_completion_tokens += tokens[1]
                if truncated_label:
                    warnings.append(ExtractionWarning(
                        kind=WARNING_TRUNCATED,
                        message=(
                            f"{truncated_label}: still hitting the output limit after "
                            f"{MAX_CONTINUATIONS} continuation requests, so some "
                            "questions are still missing. Use a model with a larger "
                            "output ceiling, or split this chapter into smaller uploads."
                        ),
                    ))
                if malformed_rows:
                    warnings.append(ExtractionWarning(
                        kind=WARNING_MALFORMED_SCHEMA,
                        message=(
                            f"{label}: {malformed_rows} malformed row(s) still failed the "
                            "17-column check after an automatic retry and were excluded "
                            "to prevent shifted/mixed columns."
                        ),
                    ))
            except Exception as exc:
                errors.append(f"{label}: {exc}")

    if not results and errors:
        raise RuntimeError("Extraction failed — " + " | ".join(errors))
    if errors:
        warnings.extend(
            ExtractionWarning(
                kind=WARNING_REQUEST_FAILED,
                message=f"{e} (this portion is missing from the output)",
            )
            for e in errors
        )

    merged = normalize_mark_columns(
        _deduplicate_and_limit(_merge_tsv(results), max_questions)
    )
    if generate_from_content and min_questions > 0:
        merged, boost_pt, boost_ct = _top_up_generation_if_short(
            client_list[0], model, max_tokens, units, merged,
            min_questions=min_questions,
            max_questions=max_questions,
            class_value=class_value,
            subject=subject,
            question_selection=question_selection,
            language=language,
            board_id=board_id,
        )
        total_prompt_tokens += boost_pt
        total_completion_tokens += boost_ct
    # Diagnostic: if 0 questions were extracted, include a hint about what happened
    question_count_check = max(0, len(parse_tsv(merged)) - 1)
    if question_count_check == 0 and results:
        # Check what the raw results actually contained
        raw_sample = results[0][:500] if results[0] else "(empty response)"
        warnings.append(ExtractionWarning(
            kind="empty_extraction",
            message=(
                f"The model returned content but no valid TSV rows were parsed. "
                f"Raw response preview: {raw_sample}"
            ),
        ))
    # Textbook Maximum mode synthesizes A/B/C/D when the PDF omitted them.
    # LBA / Q&A copy mode keeps only printed options.
    merged = _ensure_options_for_all_rows(merged, synthesize_missing=generate_from_content)
    if units:
        combined_text = "\n\n".join(text for _, text in units)[:48_000]
        unit_name = units[0][0] if len(units) == 1 else "Full chapter"
        effective_language = language if language and language != "auto" else detect_source_language(combined_text)
        base = render_prompt(
            combined_text, class_value, subject, unit_name,
            question_selection, effective_language, board_id,
        )
        if copy_only:
            base = f"{base}\n\n{_LBA_SEVENTEEN_COLUMN_DIRECTIVE}"
        merged, enrich_pt, enrich_ct = _fill_thin_enrichment(
            rewrite_client or client_list[0],
            rewrite_model if rewrite_client else model,
            max_tokens,
            base,
            merged,
            synthesize_missing=generate_from_content,
        )
        total_prompt_tokens += enrich_pt
        total_completion_tokens += enrich_ct
    merged, rows_without_options = normalize_option_cells(merged)
    if rows_without_options:
        warnings.append(ExtractionWarning(
            kind=WARNING_MISSING_OPTIONS,
            message=(
                f"{rows_without_options} question(s) still have no A/B/C/D options. "
                "Re-run this PDF or edit those rows before export."
            ),
        ))

    question_count = max(0, len(parse_tsv(merged)) - 1)
    if generate_from_content and question_selection == "All Questions":
        parsed_rows = parse_tsv(merged)
        mark_at = TSV_COLUMNS.index("marks")
        present_marks = {
            row[mark_at].strip() for row in parsed_rows[1:]
            if len(row) > mark_at and row[mark_at].strip() in _TYPE_BY_MARK
        }
        missing_marks = [mark for mark in _TYPE_BY_MARK if mark not in present_marks]
        if missing_marks:
            warnings.append(ExtractionWarning(
                kind=WARNING_MARK_DISTRIBUTION,
                message=(
                    "The model omitted these requested mark bands: "
                    + ", ".join(f"{mark} Mark" for mark in missing_marks)
                    + ". Re-run the affected PDF; the output was not labelled as complete."
                ),
            ))
    if generate_from_content and min_questions > 0 and question_count < min_questions:
        warnings.append(ExtractionWarning(
            kind=WARNING_TARGET_SHORTFALL,
            message=(
                f"The PDF produced {question_count} unique questions; the target is "
                f"{min_questions}-{max_questions}. Some sections did not return their "
                "full generation quota; retry with a higher-output model or token limit."
            ),
        ))

    return TsvExtraction(
        tsv=merged,
        warnings=warnings,
        requests_made=len(tasks),
        chapters=len(units),
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
    )


def _deduplicate_and_limit(tsv_text: str, maximum: int) -> str:
    """Keep unique questions in source order and enforce the per-PDF maximum.

    Uses two dedup strategies:
    1. Exact match (after whitespace normalization + casefolding)
    2. Prefix match (first 140 chars after stripping question numbers/prefixes)
       to catch the same question re-extracted with slight formatting differences.
       The window is long enough that similar math stems with different numbers
       are kept as distinct questions.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    try:
        question_at = [c.lower() for c in header].index("question_text_en")
    except ValueError:
        return tsv_text

    # Strip common question prefixes: "1.", "1)", "Q1.", "Q.1", "a)", etc.
    _prefix_re = re.compile(r"^(?:q\.?\s*)?(?:\d+|[a-z])\s*[.):\-]\s*", re.IGNORECASE)

    kept, seen_exact, seen_prefix = [], set(), set()
    for row in rows[1:]:
        if len(row) <= question_at:
            continue
        identity = re.sub(r"\s+", " ", row[question_at]).strip().casefold()
        if not identity or identity in seen_exact:
            continue

        # Prefix dedup only for long, letter-heavy stems. Fill-in-the-blank
        # items often share "______ ..." and must not collapse to one row.
        stripped = _prefix_re.sub("", identity).strip()
        letters = sum(1 for char in stripped if char.isalpha())
        prefix_key = stripped[:140] if letters >= 40 else ""
        if prefix_key and prefix_key in seen_prefix:
            continue

        seen_exact.add(identity)
        if prefix_key:
            seen_prefix.add(prefix_key)
        kept.append(row)
        if maximum > 0 and len(kept) >= maximum:
            break

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows([header, *kept])
    return buf.getvalue().rstrip("\n")


def _compact_volume_rule(target: int) -> str:
    """Ask for many one-line TSV rows; Step A-E is filled in a later pass."""
    return (
        "VOLUME ROW FORMAT. Put every TSV row on ONE physical line. Never put a "
        "newline or tab inside a cell. Write easy_explanation as one short sentence "
        "(under 160 characters) and memory_tip as one short sentence (under 80 "
        "characters). Do NOT write Step A-E or Parts 1-5 in this reply; those are "
        "filled later. Return at least 15 NEW questions in this reply. "
        "The end-of-chapter exercise list is NOT enough. After copying printed "
        "items, you MUST invent additional questions from the chapter paragraphs, "
        f"definitions, examples, and diagrams until you reach {target} rows. "
        "Stopping at 1-10 printed exercises is a failure."
    )


def _band_generation_directive(band: str, target: int) -> str:
    return (
        f"MAXIMUM MODE FOR {band} ONLY. First copy every printed {band} question "
        f"and its printed answer from this section. Then GENERATE additional "
        f"distinct {band} questions grounded only in this section until you "
        f"output {target} rows. Do not include other mark values. marks MUST be "
        f"{band.split()[0] if band else ''} for every row. "
        "Copy full printed stems and printed options. Every row MUST include "
        "four options A/B/C/D in the options column. "
        "Write easy_explanation and memory_tip in the selected LANGUAGE script, "
        "never as English paragraphs when LANGUAGE is not en. "
        f"{_compact_volume_rule(target)} "
        "Output exactly one TSV row per question."
    )


def _generation_directive(target: int, selection: str = "All Questions") -> str:
    """Turn a PDF content section into a bounded, grounded question batch."""
    selected_marks = {
        "Only 1 Mark": [1], "MCQs Only": [1],
        "Only 2-5 Marks": [2, 3, 4, 5], "Long Answers Only": [4, 5],
    }.get(selection, [1, 2, 3, 4, 5])
    base, remainder = divmod(max(target, len(selected_marks)), len(selected_marks))
    quotas = [base + (1 if i < remainder else 0) for i in range(len(selected_marks))]
    quota_text = ", ".join(
        f"{mark} Mark: {quota}" for mark, quota in zip(selected_marks, quotas)
    )
    band_text = ", ".join(str(mark) for mark in selected_marks)
    return (
        "MAXIMUM QUESTION GENERATION MODE FOR THIS SECTION. First copy EVERY "
        "explicit question and its printed answer from this section, using the "
        "FULL printed stem and any printed options. Then GENERATE additional "
        f"distinct assessment questions grounded only in this section until you output {target} rows. "
        f"Use this balanced mark quota: {quota_text}. Include every selected mark band "
        f"({band_text}); do not turn the whole section into 1-mark MCQs unless MCQs "
        "were explicitly selected. Apply the required "
        "question_type mapping. For every row fill four options A/B/C/D in the "
        "options column. Copy printed choices when the PDF has them; otherwise "
        "create four grounded choices and put the correct answer as one letter. "
        "For fill-in-the-blank rows, copy the full sentence and the printed "
        "answer into correct_answer. For 2-5 mark rows put the exact printed answer "
        "in both correct_answer and two_to_five_correct_answer. "
        "Derive every answer strictly from facts stated in the section; never introduce "
        "outside facts. Mix the selected mark values where the material supports them. "
        f"{_compact_volume_rule(target)} "
        "Output exactly one TSV row per question. Never stop "
        f"at a sample — this section needs {target} rows."
    )


def _generation_continuation_directive(already_captured: List[str], target: int) -> str:
    listed = "\n".join(f"- {q[:110]}" for q in already_captured)
    remaining = max(0, target - len(already_captured))
    return (
        f"GENERATION CONTINUATION. You returned {len(already_captured)} of the "
        f"requested {target} rows. Generate {remaining} additional DISTINCT rows "
        "grounded in this PDF section. Every new row must be a different question. "
        "Do not repeat, rephrase, or number-shift a question listed below. "
        "Do not output only the printed exercise/questions already listed. Invent "
        "new questions from the chapter body. "
        "For every 1-mark MCQ copy all four printed options into options JSON. "
        "For 2-5 mark rows copy the full printed answer text into correct_answer "
        "and two_to_five_correct_answer — never only a letter. "
        "Keep the same marks value as this request; do not convert 2-5 mark "
        "questions into 1-mark MCQs. "
        f"{_compact_volume_rule(target or remaining or 15)} "
        "If the previous rows were unreadable OCR, still generate NEW readable "
        "questions from this section. Do not stop at 1 or 2 rows.\n\n"
        f"{listed}\n\nOutput the TSV header followed only by the new rows."
    )


def _fresh_generation_directive(already_captured: List[str], target: int) -> str:
    """Ask for wholly new questions when continuations keep repeating."""
    listed = "\n".join(f"- {q[:110]}" for q in already_captured[:80])
    remaining = max(15, target - len(already_captured))
    return (
        f"FRESH GENERATION REQUIRED. You already returned {len(already_captured)} "
        f"rows but need {target}. Your last replies repeated questions already "
        f"listed below. Ignore the exercise list for this reply. Read the chapter "
        f"theory, definitions, examples, and figure captions in this section and "
        f"invent {remaining} COMPLETELY NEW questions that are not listed below. "
        "Use mixed marks 1-5. Each stem must test a different fact or concept. "
        f"{_compact_volume_rule(target)} "
        "Output the TSV header followed only by the new rows.\n\n"
        f"{listed}"
    )


_MAX_TOP_UP_ROUNDS = 30


def _top_up_directive(existing_questions: List[str], needed: int, mark: str = "") -> str:
    listed = "\n".join(f"- {q[:110]}" for q in existing_questions[:120])
    if mark:
        focus = (
            f"ALL {needed} new rows MUST be {mark} Mark questions "
            f"(question_type {_TYPE_BY_MARK.get(mark, 'SA')}). "
            "Do not output 1-mark rows unless this request is for 1 Mark. "
        )
    else:
        focus = (
            "Mix marks 1, 2, 3, 4, and 5 evenly. Do not turn the whole batch "
            "into 1-mark MCQs. "
        )
    return (
        f"TOP-UP GENERATION. This PDF already produced {len(existing_questions)} "
        f"unique rows. Generate {needed} additional DISTINCT assessment questions "
        "grounded only in this PDF content. Do not repeat or rephrase any question "
        f"listed below. {focus}"
        "For 1-mark MCQs copy every printed option into options JSON and put "
        "A/B/C/D in correct_answer. For 2-5 mark rows put the full printed answer "
        "in both correct_answer and two_to_five_correct_answer, and still include "
        "four A/B/C/D options. "
        f"{_compact_volume_rule(needed)} "
        "Output the TSV header followed only by the new rows.\n\n"
        f"{listed}"
    )


def _top_up_generation_if_short(
    client,
    model: str,
    max_tokens: int,
    units: List[tuple],
    merged_tsv: str,
    *,
    min_questions: int,
    max_questions: int,
    class_value: str,
    subject: str,
    question_selection: str,
    language: str,
    board_id: str,
) -> tuple:
    """Run extra generation passes when Maximum mode is still below the target."""
    prompt_tokens = 0
    completion_tokens = 0
    merged = merged_tsv
    if min_questions <= 0 or max_questions <= 0:
        return merged, prompt_tokens, completion_tokens

    combined_text = "\n\n".join(text for _, text in units)[:48_000]
    if not combined_text.strip():
        return merged, prompt_tokens, completion_tokens

    unit_name = units[0][0] if len(units) == 1 else "Full chapter"
    effective_language = language if language and language != "auto" else detect_source_language(combined_text)

    empty_rounds = 0
    for _ in range(_MAX_TOP_UP_ROUNDS):
        if max_questions > 0:
            merged = _limit_mark_share(merged, max_questions, question_selection)
        count = max(0, len(parse_tsv(merged)) - 1)
        shorts = _short_mark_quotas(merged, max_questions, question_selection)
        if count >= min_questions and not shorts:
            break
        remaining = max_questions - count
        if remaining <= 0 and not shorts:
            break
        if shorts:
            mark, mark_need = shorts[0]
            needed = min(remaining if remaining > 0 else mark_need, mark_need, 30)
        else:
            mark = ""
            needed = min(remaining, max(25, min(min_questions - count, 30)))
        if needed <= 0:
            break

        existing = _question_texts(merged)
        base = render_prompt(
            combined_text, class_value, subject, unit_name,
            question_selection, effective_language, board_id,
        )
        result = _stream_call(
            client, model, max_tokens,
            f"{base}\n\n{_top_up_directive(existing, needed, mark)}",
        )
        prompt_tokens += result.prompt_tokens
        completion_tokens += result.completion_tokens
        piece = _merge_tsv([_repair_model_tsv(result.text)])
        if mark:
            piece = _force_band_marks(piece, f"{mark} Mark")
        before = count
        if _data_row_count(piece) > 0:
            merged = normalize_mark_columns(
                _deduplicate_and_limit(_merge_tsv([merged, piece]), max_questions)
            )
        after = max(0, len(parse_tsv(merged)) - 1)
        if after <= before:
            empty_rounds += 1
            if empty_rounds >= 12:
                break
            continue
        empty_rounds = 0

    return merged, prompt_tokens, completion_tokens


def _resolve_keys(api_key: str, api_keys: Optional[List[str]]) -> List[str]:
    """Merge the single-key and multi-key arguments into one clean list.

    *api_keys* (a list, one per account) takes priority when given;
    *api_key* remains as the single-key shape older callers already use.
    Blank entries are dropped so a partially-filled key pool degrades to
    however many real keys are actually configured.
    """
    keys = [k.strip() for k in (api_keys or []) if k and k.strip()]
    if not keys and api_key and api_key.strip():
        keys = [api_key.strip()]
    if not keys:
        raise RuntimeError(
            "An API key is required for Karnataka TSV extraction "
            "(the enrichment and answer-matching cannot be done offline). "
            "Set OPENAI_API_KEY in .env."
        )
    return keys


def _build_clients(
    keys: List[str],
    provider: str = "openai",
    anthropic_keys: Optional[List[str]] = None,
    azure_config: Optional[dict] = None,
) -> List:
    """Build LLM clients for the configured API keys.

    When provider is "azure", builds Azure clients directly (fastest path).
    When provider is "openai", builds OpenAI clients with Azure/Anthropic fallback.

    Fallback chain (openai mode): OpenAI → Azure OpenAI → Anthropic Claude.

    Args:
        keys:            API keys for the primary provider.
        provider:        "openai" (default) or "azure" (direct Azure, no fallback).
        anthropic_keys:  Optional Anthropic API keys for fallback (last resort).
        azure_config:    Optional Azure OpenAI config dict.

    Returns:
        A list of client objects compatible with ``client.chat.completions.create(...)``.
    """
    import openai  # lazy import

    if provider == "gemini":
        clients = [c for c in (_build_gemini_client(k) for k in keys) if c]
        if not clients:
            raise RuntimeError(
                "GEMINI_API_KEY is required for Kannada-medium extraction. "
                "Set it in the backend .env file."
            )
        return clients

    # --- AZURE DIRECT MODE (fastest — no fallback overhead) ---
    if provider == "azure" and azure_config:
        azure_client = _build_azure_client(azure_config)
        if azure_client:
            # Return multiple copies so round-robin concurrency works
            return [azure_client] * max(len(keys), 5)
        # Azure config invalid, fall through to OpenAI

    # --- OPENAI MODE (with optional fallback chain) ---
    openai_clients = [
        openai.OpenAI(
            api_key=k,
            base_url="https://api.openai.com/v1",
            timeout=600.0,
            max_retries=2,
        )
        for k in keys
    ]

    # Build Azure OpenAI fallback client (single shared instance)
    azure_client = _build_azure_client(azure_config)

    # Build Anthropic fallback clients
    anthropic_clients = _build_anthropic_clients(anthropic_keys) if anthropic_keys else []

    # No fallbacks configured — return plain OpenAI clients
    if not azure_client and not anthropic_clients:
        return openai_clients

    # Build the fallback chain: Azure first, then Anthropic
    if azure_client and anthropic_clients:
        fallback = _FallbackClient(
            primary=azure_client,
            fallback=anthropic_clients[0],
        )
    elif azure_client:
        fallback = azure_client
    else:
        fallback = anthropic_clients[0]

    # Pair each OpenAI client with the fallback chain
    return [
        _FallbackClient(primary=oc, fallback=fallback)
        for oc in openai_clients
    ]


def _build_azure_client(config: Optional[dict]) -> Optional[object]:
    """Build an Azure OpenAI client from config.

    Supports both:
    - Standard Azure OpenAI (*.openai.azure.com) — uses AzureOpenAI client
    - Azure AI Foundry (*.services.ai.azure.com) — uses standard OpenAI client
      with base_url pointed at the Foundry's OpenAI-compatible endpoint

    Args:
        config: Dict with api_key, endpoint, deployment, and optionally api_version.

    Returns:
        A client instance, or None if config is missing/incomplete.
    """
    if not config:
        return None

    api_key = (config.get("api_key") or "").strip()
    endpoint = (config.get("endpoint") or "").strip().rstrip("/")
    deployment = (config.get("deployment") or "").strip()
    api_version = (config.get("api_version") or "2024-10-21").strip()

    if not api_key or not endpoint:
        return None

    import openai  # lazy import

    # Azure AI Foundry uses a different URL pattern and the standard OpenAI
    # client with a custom base_url, not the AzureOpenAI client.
    if ".services.ai.azure.com" in endpoint:
        base_url = f"{endpoint}/openai/v1"
        raw_client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=600.0,
            max_retries=2,
        )
        # Wrap to override the model name with the deployment name
        return _AzureModelOverrideClient(raw_client, deployment) if deployment else raw_client

    # Standard Azure OpenAI (*.openai.azure.com)
    raw_client = openai.AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        azure_deployment=deployment or None,
        timeout=600.0,
        max_retries=2,
    )
    return raw_client


_GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _build_gemini_client(api_key: str):
    """Build an OpenAI-compatible client pointed at Gemini."""
    import openai  # lazy import

    key = (api_key or "").strip()
    if not key:
        return None
    return openai.OpenAI(
        api_key=key,
        base_url=_GEMINI_OPENAI_BASE,
        timeout=600.0,
        max_retries=2,
    )


class _AzureModelOverrideClient:
    """Wraps an Azure/Foundry client to always use the configured deployment name.

    When used as a fallback, the caller passes model='gpt-4o' (intended for
    OpenAI), but Azure needs the Foundry deployment name (gpt-4o).
    This wrapper transparently substitutes the model in every request.
    """

    def __init__(self, client, deployment: str):
        self._client = client
        self._deployment = deployment
        self.chat = self._Chat(client, deployment)

    class _Chat:
        def __init__(self, client, deployment: str):
            self._client = client
            self._deployment = deployment
            self.completions = self._Completions(client, deployment)

        class _Completions:
            def __init__(self, client, deployment: str):
                self._client = client
                self._deployment = deployment

            def create(self, **kwargs):
                """Override model with the Azure deployment name."""
                kwargs["model"] = self._deployment
                return self._client.chat.completions.create(**kwargs)


def _build_anthropic_clients(keys: List[str]) -> List:
    """Build Anthropic client wrappers that expose the OpenAI-compatible interface.

    Each wrapper adapts the Anthropic Messages API to the
    ``client.chat.completions.create(...)`` interface that ``_stream_call`` expects.
    """
    try:
        import anthropic  # lazy import
    except ImportError:
        return []

    return [_AnthropicAdapter(anthropic.Anthropic(api_key=k, timeout=600.0)) for k in keys if k]


class _AnthropicAdapter:
    """Wraps an Anthropic client to look like an OpenAI client for _stream_call.

    Exposes ``self.chat.completions.create(...)`` that internally calls the
    Anthropic Messages API and yields OpenAI-shaped streaming chunks.
    """

    def __init__(self, client):
        self._client = client
        self.chat = self._Chat(client)

    class _Chat:
        def __init__(self, client):
            self._client = client
            self.completions = self._Completions(client)

        class _Completions:
            def __init__(self, client):
                self._client = client

            def create(self, **kwargs):
                """Translate OpenAI kwargs to Anthropic and stream back."""
                import anthropic

                messages = kwargs.get("messages", [])
                system_content = ""
                user_messages = []
                for msg in messages:
                    if msg["role"] == "system":
                        system_content = msg["content"]
                    else:
                        user_messages.append(msg)

                model = kwargs.get("model", "claude-sonnet-4-20250514")
                # Map OpenAI model names to Claude equivalents
                if model.startswith("gpt-"):
                    model = "claude-sonnet-4-20250514"

                max_tokens = kwargs.get("max_completion_tokens") or kwargs.get("max_tokens") or 8192
                temperature = kwargs.get("temperature", 0.0)

                stream = kwargs.get("stream", False)

                if stream:
                    return self._stream_response(
                        system_content, user_messages, model, max_tokens, temperature
                    )
                else:
                    return self._sync_response(
                        system_content, user_messages, model, max_tokens, temperature
                    )

            def _stream_response(self, system, messages, model, max_tokens, temperature):
                """Yield OpenAI-shaped chunk objects from an Anthropic stream."""
                from types import SimpleNamespace

                with self._client.messages.stream(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=messages,
                ) as stream:
                    for text in stream.text_stream:
                        # Yield an OpenAI-compatible chunk
                        chunk = SimpleNamespace(
                            choices=[SimpleNamespace(
                                delta=SimpleNamespace(content=text),
                                finish_reason=None,
                            )],
                            usage=None,
                        )
                        yield chunk

                    # Final chunk with finish reason and usage
                    final_message = stream.get_final_message()
                    finish_reason = "stop"
                    if final_message.stop_reason == "max_tokens":
                        finish_reason = "length"

                    usage_obj = SimpleNamespace(
                        prompt_tokens=final_message.usage.input_tokens,
                        completion_tokens=final_message.usage.output_tokens,
                    )
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(
                            delta=SimpleNamespace(content=None),
                            finish_reason=finish_reason,
                        )],
                        usage=usage_obj,
                    )

            def _sync_response(self, system, messages, model, max_tokens, temperature):
                """Non-streaming response for simple calls."""
                from types import SimpleNamespace

                response = self._client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=messages,
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content=response.content[0].text),
                        finish_reason="stop" if response.stop_reason == "end_turn" else "length",
                    )],
                    usage=SimpleNamespace(
                        prompt_tokens=response.usage.input_tokens,
                        completion_tokens=response.usage.output_tokens,
                    ),
                )


class _FallbackClient:
    """A client that tries the primary first, falling back to the next in chain.

    Exposes the same ``client.chat.completions.create(...)`` interface.
    Fallback chain: OpenAI → Azure OpenAI → Anthropic Claude.
    Fallback triggers on: rate limits (429), server errors (500+), timeouts.
    """

    def __init__(self, primary, fallback):
        self._primary = primary
        self._fallback = fallback
        self.chat = self._Chat(primary, fallback)

    class _Chat:
        def __init__(self, primary, fallback):
            self._primary = primary
            self._fallback = fallback
            self.completions = self._Completions(primary, fallback)

        class _Completions:
            def __init__(self, primary, fallback):
                self._primary = primary
                self._fallback = fallback

            def create(self, **kwargs):
                """Try primary first; on transient failure, fall back to next provider."""
                import openai
                import logging

                logger = logging.getLogger("odee.api")

                try:
                    return self._primary.chat.completions.create(**kwargs)
                except (openai.RateLimitError, openai.APIConnectionError,
                        openai.InternalServerError) as exc:
                    logger.warning(
                        "Primary LLM request failed (%s: %s), falling back to next provider",
                        type(exc).__name__, str(exc)[:200],
                    )
                    return self._fallback.chat.completions.create(**kwargs)
                except openai.APIStatusError as exc:
                    # Fall back on: 404 (deployment/model not found), 429 (rate limit),
                    # 500+ (server errors), 502/503/504 (gateway issues)
                    if exc.status_code in (404, 429) or exc.status_code >= 500:
                        logger.warning(
                            "Primary LLM error (HTTP %d: %s), falling back to next provider",
                            exc.status_code, str(exc)[:200],
                        )
                        return self._fallback.chat.completions.create(**kwargs)
                    raise


def extract_tsv(
    pdf_text: str,
    class_value: str,
    subject: str,
    chapter_name: str,
    question_selection: str,
    api_key: str = "",
    model: str = "gpt-4o-mini",
    max_tokens: int = 16000,
    language: str = "auto",
    board_id: str = "KARNATAKA_STATE",
    max_concurrency: int = 5,
    api_keys: Optional[List[str]] = None,
    min_questions: int = 150,
    max_questions: int = 250,
    provider: str = "openai",
    anthropic_keys: Optional[List[str]] = None,
    azure_config: Optional[dict] = None,
) -> TsvExtraction:
    """Extract a single chapter, fanning out one request per mark band.

    *api_keys*, when given, spreads the mark-band requests round-robin across
    one client per key — each key carries its own rate limit, so several keys
    process bands in parallel that one key would have to queue.

    *anthropic_keys*, when given, enables automatic fallback to Anthropic Claude
    when OpenAI requests fail (rate limit, timeout, server error).

    Raises:
        RuntimeError: if no api_key/api_keys is provided.
        InputTooLargeError: if the text exceeds what one request can carry.
    """
    keys = _resolve_keys(api_key, api_keys)

    text_len = len(pdf_text or "")
    if text_len > MAX_INPUT_CHARS:
        raise InputTooLargeError(
            f"The PDF has ~{text_len:,} characters of text, which is too large for "
            f"a single request (limit ~{MAX_INPUT_CHARS:,}). This looks like a whole "
            "textbook — upload ONE chapter (or a smaller page range) that contains "
            "that chapter's questions and answers."
        )

    clients = _build_clients(keys, provider=provider, anthropic_keys=anthropic_keys, azure_config=azure_config)
    return _extract_units(
        clients, [(chapter_name, pdf_text)], class_value, subject, question_selection,
        model, max_tokens, language, board_id, max_concurrency,
        min_questions, max_questions,
    )


def extract_tsv_chapterwise(
    pdf_text: str,
    pdf_path: Optional[str],
    class_value: str,
    subject: str,
    question_selection: str,
    api_key: str = "",
    model: str = "gpt-4o-mini",
    max_tokens: int = 16000,
    language: str = "auto",
    board_id: str = "KARNATAKA_STATE",
    max_concurrency: int = 6,
    chapter_name: str = "",
    api_keys: Optional[List[str]] = None,
    min_questions: int = 150,
    max_questions: int = 250,
    provider: str = "openai",
    anthropic_keys: Optional[List[str]] = None,
    azure_config: Optional[dict] = None,
) -> TsvExtraction:
    """Extract chapter-by-chapter, with a per-mark-band fan-out inside each.

    A whole textbook is split into chapters (bookmarks → headings → windows);
    a single-chapter PDF becomes one unit. Each unit is then split by mark
    band so the output-token ceiling does not cap the question count — see
    :func:`_extract_units`.

    *api_keys*, when given, spreads every (chapter, band) request round-robin
    across one client per key, so a multi-chapter textbook processes
    roughly as many times faster as there are keys, instead of queuing every
    request behind a single account's rate limit.

    *anthropic_keys*, when given, enables automatic fallback to Anthropic Claude.

    Args:
        chapter_name: What the user typed in the form. Used when the PDF gives
                      us nothing better to go on.

    Raises:
        RuntimeError: if no api_key/api_keys is provided.
    """
    keys = _resolve_keys(api_key, api_keys)

    chapters = split_textbook(pdf_text, pdf_path, max_chars=MAX_INPUT_CHARS)
    if not chapters:
        chapters = [(chapter_name or class_value, pdf_text)]

    units = [
        (_resolve_chapter_name(name, chapter_name, len(chapters)), text)
        for name, text in chapters
    ]

    clients = _build_clients(keys, provider=provider, anthropic_keys=anthropic_keys, azure_config=azure_config)
    return _extract_units(
        clients, units, class_value, subject, question_selection,
        model, max_tokens, language, board_id, max_concurrency,
        min_questions, max_questions,
    )


def extract_tsv_sectionwise(
    sections: List[tuple[str, str]],
    class_value: str,
    subject: str,
    question_selection: str,
    api_keys: List[str],
    model: str = "gpt-4o-mini",
    max_tokens: int = 16000,
    language: str = "auto",
    board_id: str = "KARNATAKA_STATE",
    chapter_name: str = "",
    min_questions: int = 0,
    max_questions: int = 0,
    provider: str = "openai",
    anthropic_keys: Optional[List[str]] = None,
    azure_config: Optional[dict] = None,
    generate_from_content: bool = True,
    correction_client=None,
    correction_model: str = "",
) -> TsvExtraction:
    """Extract independent PDF page/text sections across the full key pool.

    Unlike mark-band fan-out, each section asks for every selected question in
    that part of the PDF. Sections are assigned round-robin to the configured
    keys, merged in source order, and deduplicated.

    When *generate_from_content* is true, printed questions are kept first,
    extra grounded questions are added up to *max_questions*, and each section
    is fanned out by mark band so one GPT-4o reply cannot cap the whole PDF
    at 5-6 rows.

    *anthropic_keys*, when given, enables automatic fallback to Anthropic Claude.
    """
    keys = _resolve_keys("", api_keys)
    clients = _build_clients(keys, provider=provider, anthropic_keys=anthropic_keys, azure_config=azure_config)
    named_sections = [
        (f"{chapter_name} - {label}" if chapter_name.strip() else label, text)
        for label, text in sections if text and text.strip()
    ]
    if not named_sections:
        raise RuntimeError("No readable PDF sections were available for extraction.")
    return _extract_units(
        clients, named_sections, class_value, subject, question_selection,
        model, max_tokens, language, board_id, len(clients),
        min_questions, max_questions, bool(generate_from_content), generate_from_content,
        correction_client, correction_model,
    )


def parse_tsv(tsv_text: str) -> List[List[str]]:
    """Parse TSV text (quoted, possibly multiline cells) into a list of rows."""
    reader = csv.reader(io.StringIO(tsv_text), delimiter="\t", quotechar='"')
    return [row for row in reader if any(cell.strip() for cell in row)]


def merge_tsv_parts(parts: List[str]) -> str:
    """Concatenate several chapters' TSV output, in order, into one TSV.

    Public wrapper around :func:`_merge_tsv` for callers combining a whole
    batch's per-chapter results (e.g. before writing a per-subject sheet) —
    order is preserved, so chapters stay grouped in upload order.
    """
    return _merge_tsv(parts)


def _tsv_text_to_dataframe(tsv_text: str) -> "pd.DataFrame":
    """Parse a TSV string into a cleaned DataFrame with the canonical header.

    Shared by :func:`tsv_to_workbook` and :func:`tsv_sheets_to_workbook` so a
    single-chapter export and a multi-subject batch export clean cells
    (illegal XLSX characters, ragged row widths) exactly the same way.
    """
    rows = parse_tsv(tsv_text)
    if not rows:
        return pd.DataFrame(columns=TSV_COLUMNS)

    header = [c.strip() for c in rows[0]]
    looks_like_header = header and header[0].lower() == "board_id"
    if looks_like_header:
        data = rows[1:]
        cols = header
    else:
        data = rows
        cols = TSV_COLUMNS
    # Normalise row widths to the header length.
    width = len(cols)
    norm = [(r + [""] * width)[:width] for r in data]
    cleaned = [[_ILLEGAL_XLSX_RE.sub("", c) if isinstance(c, str) else c for c in r] for r in norm]
    return pd.DataFrame(cleaned, columns=cols)


def tsv_to_workbook(tsv_text: str) -> bytes:
    """Convert the model's TSV into an .xlsx workbook (single 'Questions' sheet).

    Handles quoted multiline cells and strips characters openpyxl forbids. If the
    first row is not the expected header, the canonical header is prepended.
    """
    df = _tsv_text_to_dataframe(tsv_text)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Questions", index=False)
        _format_questions_sheet(writer.sheets["Questions"])
    return buffer.getvalue()


_SHEET_COLUMN_WIDTHS = {
    "board_id": 18, "grade": 8, "subject": 16, "topic": 22, "unit": 22,
    "question_type": 14, "question_from": 12, "marks": 8, "difficulty": 12,
    "cognitive_level": 18, "question_text_en": 70, "options": 42,
    "correct_answer": 42, "easy_explanation": 50, "memory_tip": 40,
    "two_to_five_options": 42, "two_to_five_correct_answer": 28,
    "diagram_url": 50,
}


def _format_questions_sheet(ws) -> None:
    """Widen columns and wrap cells so question stems are readable in Excel."""
    from openpyxl.styles import Alignment
    from openpyxl.utils import get_column_letter

    wrap = Alignment(wrap_text=True, vertical="top")
    header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1), [])]
    for idx, name in enumerate(header, start=1):
        letter = get_column_letter(idx)
        ws.column_dimensions[letter].width = _SHEET_COLUMN_WIDTHS.get(
            str(name or "").strip(), 16,
        )
        for cell in ws[letter]:
            cell.alignment = wrap
    ws.freeze_panes = "A2"
    if ws.dimensions:
        ws.auto_filter.ref = ws.dimensions


# Characters Excel forbids in a sheet name, plus Excel's 31-character cap.
_SHEET_NAME_UNSAFE_RE = re.compile(r"[\\/:*?\[\]]+")
_SHEET_NAME_MAX_LEN = 31


def _sanitize_sheet_name(name: str, used: set) -> str:
    """Turn a subject name into a valid, unique Excel sheet name.

    Excel forbids ``\\ / : * ? [ ]`` in a sheet name and caps it at 31
    characters; two subjects that collide after cleaning (or an unnamed one)
    get a "(2)", "(3)", ... suffix rather than one silently overwriting the
    other's rows.
    """
    cleaned = _SHEET_NAME_UNSAFE_RE.sub(" ", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()[:_SHEET_NAME_MAX_LEN] or "Sheet"

    candidate = cleaned
    n = 2
    while candidate.lower() in used:
        suffix = f" ({n})"
        candidate = cleaned[: _SHEET_NAME_MAX_LEN - len(suffix)] + suffix
        n += 1
    used.add(candidate.lower())
    return candidate


def tsv_sheets_to_workbook(sheets: List[tuple]) -> bytes:
    """Build one .xlsx with one sheet per ``(subject_name, tsv_text)`` pair.

    Used for a multi-PDF batch: every subject processed in the session gets
    its own sheet, with that subject's chapters already merged in upload
    order (see :func:`merge_tsv_parts`), so nothing from one subject or
    chapter ends up mixed into another's rows.

    An empty *sheets* list still produces a valid (empty) workbook rather
    than a corrupt zero-sheet one.
    """
    buffer = io.BytesIO()
    used_names: set = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        if not sheets:
            pd.DataFrame(columns=TSV_COLUMNS).to_excel(writer, sheet_name="Questions", index=False)
            _format_questions_sheet(writer.sheets["Questions"])
        for subject_name, tsv_text in sheets:
            df = _tsv_text_to_dataframe(tsv_text)
            sheet_name = _sanitize_sheet_name(subject_name, used_names)
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            _format_questions_sheet(writer.sheets[sheet_name])
    return buffer.getvalue()
