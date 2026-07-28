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
    r"அத்தியாயம்|இயல்|అధ్యాయం|పాఠం|باب|سبق)[ \t]*[-–—:.]?[ \t]*"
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
    "You extract and structure educational content into STRICT TSV exactly "
    "as instructed. Output ONLY the TSV (optionally in one code block), with "
    "the header row first and one question per row. No commentary. Preserve "
    "the source language and script of all questions and answers exactly — "
    "never translate or transliterate them."
)

_SCRIPT_RANGES = {
    "kn": ((0x0C80, 0x0CFF),),
    "hi": ((0x0900, 0x097F),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "ml": ((0x0D00, 0x0D7F),),
    "ur": ((0x0600, 0x06FF),),
}


def detect_source_language(text: str) -> str:
    """Return the dominant script in extracted PDF text.

    This is deliberately deterministic and local: the language selection is
    derived independently for every uploaded PDF, so no model response or
    previous batch can influence it.
    """
    counts = {code: 0 for code in _SCRIPT_RANGES}
    latin = 0
    for char in text or "":
        point = ord(char)
        if ("A" <= char <= "Z") or ("a" <= char <= "z"):
            latin += 1
        for code, ranges in _SCRIPT_RANGES.items():
            if any(start <= point <= end for start, end in ranges):
                counts[code] += 1
                break
    counts["en"] = latin
    code, amount = max(counts.items(), key=lambda item: item[1])
    return code if amount >= 20 else "auto"


def filter_rows_to_source_script(tsv_text: str, source_text: str) -> tuple[str, int]:
    """Drop model rows written in a script absent from this PDF section."""
    source_language = detect_source_language(source_text)
    if source_language == "auto":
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
        question_language = detect_source_language(
            row[question_at] if len(row) > question_at else ""
        )
        if question_language not in ("auto", source_language):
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


def _band_directive(band: str) -> str:
    return (
        f"FOR THIS REQUEST: extract ONLY the {band} questions from the content "
        "above, following every rule already given. Other requests handle the "
        "other mark bands, so do NOT include any question of a different mark "
        "value. If the chapter has no questions of this mark value, output only "
        "the header row."
    )


# Sampling settings. The extraction task is "copy what is in the document",
# which has one right answer, so there is nothing for sampling temperature to
# buy. Leaving it at the API default of 1.0 was why the same PDF returned 7
# questions on one run and 10 on the next. temperature=0 plus a fixed seed
# makes repeat runs of the same chapter reproducible.
_TEMPERATURE = 0.0
_SEED = 20240101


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


# How many follow-up requests a single band may make after being cut off.
# Each one costs another pass over the chapter text, so this is a ceiling on
# spend as much as on effort — but the loop already stops itself as soon as a
# response adds no new questions (see the fan-out loop below), so raising this
# mainly matters for genuinely question-dense chapters. At ~12-15 questions
# per response, 4 continuations (5 requests) topped out around 60-75
# questions per mark band even when a chapter had more to give; 12 gives a
# dense band roughly 3x the runway before the ceiling itself becomes the
# limiting factor.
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
    prompt_tokens = completion_tokens = 0

    try:
        parts: List[str] = []
        try:
            stream = client.chat.completions.create(**request)
        except openai.BadRequestError:
            # Some newer models reject temperature/seed. Fall back.
            request.pop("temperature", None)
            request.pop("seed", None)
            request.pop("stream_options", None)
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
                if len(row) == len(header):
                    merged.append([row[position] for position in positions])
                    accepted_rows += 1
                elif len(row) >= len(header) - 2 and len(row) <= len(header) + 2:
                    # Pad short rows or truncate slightly long ones
                    padded = (list(row) + [""] * len(header))[:len(header)]
                    merged.append([padded[position] for position in positions])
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
            elif len(row) >= width - 2 and len(row) <= width + 2:
                # Pad short rows or truncate slightly long ones
                padded = (list(row) + [""] * width)[:width]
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

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows(merged)
    return buf.getvalue().rstrip("\n")


def _invalid_schema_rows(tsv_text: str) -> int:
    """Count data rows that are too far from the 17-column contract."""
    rows = parse_tsv(tsv_text)
    if rows and rows[0] and rows[0][0].strip().lower() == "board_id":
        rows = rows[1:]
    width = len(TSV_COLUMNS)
    # Allow ±2 columns tolerance (padding/truncation handled in merge)
    return sum(len(row) < width - 2 or len(row) > width + 2 for row in rows)


def _schema_retry_directive() -> str:
    return (
        "SCHEMA CORRECTION: your previous TSV contained a row with a missing or "
        "extra field, which shifted data into the wrong columns. Regenerate the "
        f"complete response. Every data row MUST contain exactly {len(TSV_COLUMNS)} "
        "tab-separated fields in the header order. Empty fields still require "
        "their tab separators. Output only the corrected TSV."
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


_ANSWER_COLUMN_PAIRS = (
    ("options", "correct_answer"),
    ("two_to_five_options", "two_to_five_correct_answer"),
)

_TYPE_BY_MARK = {"1": "MCQ", "2": "SA", "3": "LA", "4": "VLA", "5": "Essay"}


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
            if mark == "1" and not row[index["options"]] and row[index["two_to_five_options"]]:
                row[index["options"]] = row[index["two_to_five_options"]]
                row[index["correct_answer"]] = row[index["two_to_five_correct_answer"]]
                row[index["two_to_five_options"]] = ""
                row[index["two_to_five_correct_answer"]] = ""
            elif mark != "1" and not row[index["two_to_five_options"]] and row[index["options"]]:
                row[index["two_to_five_options"]] = row[index["options"]]
                row[index["two_to_five_correct_answer"]] = row[index["correct_answer"]]
                row[index["options"]] = ""
                row[index["correct_answer"]] = ""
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

    bands = _BAND_PLAN.get(question_selection or "All Questions") if split_by_mark else None
    fan_out = bool(bands) and len(bands) >= 2

    tasks = []  # (unit_name, unit_text, band or None)
    for name, text in units:
        if fan_out:
            tasks.extend((name, text, band) for band in bands)
        else:
            tasks.append((name, text, None))

    per_section_target = (
        max(5, (max_questions + len(tasks) - 1) // len(tasks))
        if generate_from_content and max_questions > 0 and tasks else 0
    )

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
        detected_language = detect_source_language(text)
        effective_language = detected_language if detected_language != "auto" else language
        base = render_prompt(
            text, class_value, subject, name, selection, effective_language, board_id,
        )
        if detected_language != "auto":
            base += (
                "\n\nSOURCE SCRIPT CHECK: this PDF section was detected as "
                f"LANGUAGE={detected_language}. question_text_en, printed options, "
                "and answers MUST remain in that source script. Do not translate "
                "and do not output rows in another script."
            )
        if band:
            base = f"{base}\n\n{_band_directive(band)}"
        elif generate_from_content:
            base = f"{base}\n\n{_generation_directive(per_section_target, question_selection)}"

        label = f"{name}{f' [{band}]' if band else ''}"
        collected: List[str] = []
        captured: List[str] = []
        captured_identities = set()
        tokens = [0, 0]
        prompt = base
        truncated = False
        malformed_rows = 0

        for attempt in range(MAX_CONTINUATIONS + 1):
            result = _stream_call(client, model, max_tokens, prompt, evt if attempt == 0 else None)
            tokens[0] += result.prompt_tokens
            tokens[1] += result.completion_tokens
            invalid = _invalid_schema_rows(result.text)
            if invalid:
                corrected = _stream_call(
                    client, model, max_tokens,
                    f"{prompt}\n\n{_schema_retry_directive()}",
                )
                tokens[0] += corrected.prompt_tokens
                tokens[1] += corrected.completion_tokens
                corrected_invalid = _invalid_schema_rows(corrected.text)
                if corrected_invalid <= invalid:
                    result = corrected
                    invalid = corrected_invalid
            malformed_rows += invalid
            truncated = result.truncated

            piece = _drop_last_row(result.text) if truncated else result.text
            piece, script_rejections = filter_rows_to_source_script(piece, text)
            malformed_rows += script_rejections
            if invalid:
                # Preserve every valid row but never allow a ragged row to
                # shift Kannada text/options into neighboring columns.
                piece = _merge_tsv([piece])
            new_questions = _question_texts(piece)
            unique_new = []
            for question in new_questions:
                identity = re.sub(r"\s+", " ", question).strip().casefold()
                if identity and identity not in captured_identities:
                    captured_identities.add(identity)
                    unique_new.append(question)
            new_questions = unique_new
            if not new_questions and attempt > 0:
                break  # nothing further to gain; stop paying for empty rounds

            collected.append(piece)
            captured.extend(new_questions)

            generation_shortfall = generate_from_content and len(captured) < per_section_target
            if not truncated and not generation_shortfall:
                break
            if attempt == MAX_CONTINUATIONS:
                break
            if generation_shortfall:
                prompt = f"{base}\n\n{_generation_continuation_directive(captured, per_section_target)}"
            else:
                prompt = f"{base}\n\n{_continuation_directive(captured)}"

        merged = _merge_tsv(collected) if len(collected) > 1 else (collected[0] if collected else "")
        # Stamp each unit with its own name so that, once everything is merged,
        # every row still says which chapter it came from.
        stamped = stamp_known_columns(
            merged, board_id=board_id, grade=class_value, subject=subject, unit=name,
        )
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
    # Preserve option order and answer placement exactly as printed. Missing
    # options are valid for ordinary short/long-answer questions and must not
    # trigger generated distractors or a misleading warning.
    merged, _rows_without_options = normalize_option_cells(merged)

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
    """Keep unique questions in source order and enforce the per-PDF maximum."""
    rows = parse_tsv(tsv_text)
    if not rows:
        return tsv_text
    header = [c.strip() for c in rows[0]]
    try:
        question_at = [c.lower() for c in header].index("question_text_en")
    except ValueError:
        return tsv_text

    kept, seen = [], set()
    for row in rows[1:]:
        if len(row) <= question_at:
            continue
        identity = re.sub(r"\s+", " ", row[question_at]).strip().casefold()
        if not identity or identity in seen:
            continue
        seen.add(identity)
        kept.append(row)
        if maximum > 0 and len(kept) >= maximum:
            break

    buf = io.StringIO()
    csv.writer(buf, delimiter="\t", quotechar='"', lineterminator="\n").writerows([header, *kept])
    return buf.getvalue().rstrip("\n")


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
        "MAXIMUM QUESTION GENERATION MODE FOR THIS SECTION. This mode overrides "
        "the core rule against creating extra questions. First preserve any explicit "
        "questions and answers found here, then GENERATE additional distinct assessment "
        f"questions grounded only in this section until you output {target} rows. "
        f"Use this balanced mark quota: {quota_text}. Include every selected mark band "
        f"({band_text}); do not turn the whole section into 1-mark MCQs unless MCQs "
        "were explicitly selected. Apply the required "
        "question_type mapping and put 2-5 mark answers only in two_to_five_options / "
        "two_to_five_correct_answer. "
        "Derive every answer strictly from facts stated in the section; never introduce "
        "outside facts. Mix the selected mark values where the material supports them. "
        "To fit all rows, keep easy_explanation to 2-4 concise sentences and memory_tip "
        "to one concise sentence. Output exactly one TSV row per question."
    )


def _generation_continuation_directive(already_captured: List[str], target: int) -> str:
    listed = "\n".join(f"- {q[:110]}" for q in already_captured)
    remaining = max(0, target - len(already_captured))
    return (
        f"GENERATION CONTINUATION. You returned {len(already_captured)} of the "
        f"requested {target} rows. Generate {remaining} additional distinct rows. "
        "Do not repeat these questions:\n\n"
        f"{listed}\n\nOutput the TSV header followed only by the new rows."
    )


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


def _build_clients(keys: List[str], provider: str = "openai") -> List:
    """Build OpenAI clients for the configured API keys."""
    import openai  # lazy import

    return [openai.OpenAI(api_key=k, timeout=600.0, max_retries=2) for k in keys]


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
    min_questions: int = 70,
    max_questions: int = 80,
    provider: str = "openai",
) -> TsvExtraction:
    """Extract a single chapter, fanning out one request per mark band.

    *api_keys*, when given, spreads the mark-band requests round-robin across
    one client per key — each key carries its own rate limit, so several keys
    process bands in parallel that one key would have to queue.

    *provider* selects the LLM backend: "openai" (default).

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

    clients = _build_clients(keys, provider=provider)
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
    min_questions: int = 70,
    max_questions: int = 80,
    provider: str = "openai",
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

    clients = _build_clients(keys, provider=provider)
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
    min_questions: int = 70,
    max_questions: int = 80,
    provider: str = "openai",
) -> TsvExtraction:
    """Extract independent PDF page/text sections across the full key pool.

    Unlike mark-band fan-out, each section asks for every selected question in
    that part of the PDF. Sections are assigned round-robin to the configured
    keys, merged in source order, deduplicated, and capped once per PDF.
    """
    keys = _resolve_keys("", api_keys)
    clients = _build_clients(keys, provider=provider)
    named_sections = [
        (f"{chapter_name} - {label}" if chapter_name.strip() else label, text)
        for label, text in sections if text and text.strip()
    ]
    if not named_sections:
        raise RuntimeError("No readable PDF sections were available for extraction.")
    return _extract_units(
        clients, named_sections, class_value, subject, question_selection,
        model, max_tokens, language, board_id, len(clients),
        # Extract only questions and answers actually printed in this PDF.
        # Do not manufacture rows to satisfy the configured 70-80 target.
        min_questions, max_questions, False, False,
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
    return buffer.getvalue()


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
        for subject_name, tsv_text in sheets:
            df = _tsv_text_to_dataframe(tsv_text)
            sheet_name = _sanitize_sheet_name(subject_name, used_names)
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return buffer.getvalue()
