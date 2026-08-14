"""
pipeline/test_tsv_batch_export.py
----------------------------------
Tests for combining a multi-PDF batch into one workbook: one sheet per
subject, chapters merged in upload order within each sheet.

No network — these operate purely on TSV strings already produced by
extraction.
"""

from __future__ import annotations

import io

import openpyxl
import pytest

from pipeline.tsv_extractor import (
    TSV_COLUMNS,
    _sanitize_sheet_name,
    merge_tsv_parts,
    parse_tsv,
    tsv_sheets_to_workbook,
)

HEADER = "\t".join(TSV_COLUMNS)


def _row(question: str, unit: str) -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = question
    values["unit"] = unit
    return "\t".join(values[c] for c in TSV_COLUMNS)


def _chapter_tsv(unit: str, questions: list) -> str:
    rows = "\n".join(_row(q, unit) for q in questions)
    return f"{HEADER}\n{rows}"


# ---------------------------------------------------------------------------
# merge_tsv_parts — order preservation
# ---------------------------------------------------------------------------


def test_merge_preserves_chapter_upload_order():
    parts = [
        _chapter_tsv("Ch1", ["Q1", "Q2"]),
        _chapter_tsv("Ch2", ["Q3"]),
        _chapter_tsv("Ch3", ["Q4", "Q5"]),
    ]
    merged = merge_tsv_parts(parts)
    rows = parse_tsv(merged)
    units = [r[TSV_COLUMNS.index("unit")] for r in rows[1:]]
    assert units == ["Ch1", "Ch1", "Ch2", "Ch3", "Ch3"]


def test_merge_keeps_a_single_header():
    parts = [_chapter_tsv("Ch1", ["Q1"]), _chapter_tsv("Ch2", ["Q2"])]
    merged = merge_tsv_parts(parts)
    rows = parse_tsv(merged)
    assert rows[0][0].strip().lower() == "board_id"
    assert sum(1 for r in rows if r[0].strip().lower() == "board_id") == 1


# ---------------------------------------------------------------------------
# Sheet-name sanitization
# ---------------------------------------------------------------------------


def test_sanitize_strips_excel_forbidden_characters():
    used: set = set()
    assert _sanitize_sheet_name("Physics/Chemistry", used) == "Physics Chemistry"


def test_sanitize_truncates_to_31_chars():
    used: set = set()
    name = _sanitize_sheet_name("A" * 50, used)
    assert len(name) == 31


def test_sanitize_dedupes_colliding_names():
    used: set = set()
    first = _sanitize_sheet_name("Physics", used)
    second = _sanitize_sheet_name("Physics", used)
    assert first == "Physics"
    assert second == "Physics (2)"
    assert first != second


def test_sanitize_falls_back_when_name_is_blank():
    used: set = set()
    assert _sanitize_sheet_name("", used) == "Sheet"


# ---------------------------------------------------------------------------
# Multi-sheet workbook — the batch-export deliverable
# ---------------------------------------------------------------------------


def test_each_subject_gets_its_own_sheet_with_its_own_rows():
    """Chapters from one subject must never leak onto another subject's sheet."""
    physics = merge_tsv_parts([_chapter_tsv("Ch1", ["P-Q1"]), _chapter_tsv("Ch2", ["P-Q2"])])
    chemistry = merge_tsv_parts([_chapter_tsv("Ch1", ["C-Q1"])])

    xlsx = tsv_sheets_to_workbook([("Physics", physics), ("Chemistry", chemistry)])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))

    assert wb.sheetnames == ["Physics", "Chemistry"]

    q_col = TSV_COLUMNS.index("question_text_en") + 1  # openpyxl is 1-indexed
    physics_questions = [
        row[q_col - 1].value for row in wb["Physics"].iter_rows(min_row=2)
    ]
    chemistry_questions = [
        row[q_col - 1].value for row in wb["Chemistry"].iter_rows(min_row=2)
    ]
    assert physics_questions == ["P-Q1", "P-Q2"]
    assert chemistry_questions == ["C-Q1"]
    assert wb["Physics"].column_dimensions["K"].width >= 50
    assert wb["Physics"].cell(2, q_col).alignment.wrap_text is True


def test_empty_batch_still_produces_a_valid_workbook():
    xlsx = tsv_sheets_to_workbook([])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))
    assert wb.sheetnames == ["Questions"]


def test_colliding_subject_names_do_not_overwrite_each_other():
    a = merge_tsv_parts([_chapter_tsv("Ch1", ["A-Q1"])])
    b = merge_tsv_parts([_chapter_tsv("Ch1", ["B-Q1"])])
    xlsx = tsv_sheets_to_workbook([("Science", a), ("Science", b)])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx))
    assert wb.sheetnames == ["Science", "Science (2)"]
