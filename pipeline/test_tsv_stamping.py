"""
pipeline/test_tsv_stamping.py
-----------------------------
Tests for stamp_known_columns.

board_id, grade and subject are constants supplied with the request, and unit
has no rule in the prompt at all, so none of the four can be left to whatever
the model happens to emit. These tests pin the guarantee that they are correct
in the output regardless of what came back.
"""

from __future__ import annotations

from pipeline.tsv_extractor import TSV_COLUMNS, parse_tsv, stamp_known_columns

HEADER = "\t".join(TSV_COLUMNS)


def _row(**overrides) -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = "What is photosynthesis?"
    values["correct_answer"] = "The process by which plants make food."
    values.update(overrides)
    return "\t".join(values[c] for c in TSV_COLUMNS)


def _as_dicts(tsv: str):
    rows = parse_tsv(tsv)
    cols = [c.strip() for c in rows[0]]
    return [dict(zip(cols, r)) for r in rows[1:]]


def test_stamps_all_four_known_columns():
    tsv = f"{HEADER}\n{_row()}"
    out = _as_dicts(stamp_known_columns(
        tsv, board_id="KARNATAKA_PUC", grade="12", subject="Accountancy",
        unit="Company Accounts",
    ))
    assert out[0]["board_id"] == "KARNATAKA_PUC"
    assert out[0]["grade"] == "12"
    assert out[0]["subject"] == "Accountancy"
    assert out[0]["unit"] == "Company Accounts"


def test_overwrites_wrong_values_the_model_invented():
    """The whole point: the model's version of these columns does not win."""
    tsv = f"{HEADER}\n{_row(board_id='WRONG_BOARD', grade='9', subject='Biology', unit='Made Up')}"
    out = _as_dicts(stamp_known_columns(
        tsv, board_id="KARNATAKA_STATE", grade="10", subject="Science", unit="Light",
    ))
    assert out[0]["board_id"] == "KARNATAKA_STATE"
    assert out[0]["grade"] == "10"
    assert out[0]["subject"] == "Science"
    assert out[0]["unit"] == "Light"


def test_blank_arguments_leave_existing_values_alone():
    tsv = f"{HEADER}\n{_row(subject='Science', unit='Light')}"
    out = _as_dicts(stamp_known_columns(tsv, board_id="KARNATAKA_STATE"))
    assert out[0]["board_id"] == "KARNATAKA_STATE"
    assert out[0]["subject"] == "Science"   # untouched
    assert out[0]["unit"] == "Light"        # untouched


def test_content_columns_are_never_touched():
    tsv = f"{HEADER}\n{_row()}"
    out = _as_dicts(stamp_known_columns(
        tsv, board_id="B", grade="10", subject="Science", unit="Light",
    ))
    assert out[0]["question_text_en"] == "What is photosynthesis?"
    assert out[0]["correct_answer"] == "The process by which plants make food."


def test_handles_output_with_no_header_row():
    out = _as_dicts(stamp_known_columns(
        _row(), board_id="KARNATAKA_STATE", grade="10", subject="Science", unit="Light",
    ))
    assert out[0]["subject"] == "Science"
    assert out[0]["question_text_en"] == "What is photosynthesis?"


def test_stamps_every_row_not_just_the_first():
    tsv = "\n".join([HEADER, _row(), _row(), _row()])
    out = _as_dicts(stamp_known_columns(tsv, subject="Science", unit="Light"))
    assert len(out) == 3
    assert all(r["subject"] == "Science" and r["unit"] == "Light" for r in out)


def test_non_latin_chapter_names_survive():
    """Chapter names are frequently in Kannada or Devanagari script."""
    tsv = f"{HEADER}\n{_row()}"
    out = _as_dicts(stamp_known_columns(tsv, subject="ವಿಜ್ಞಾನ", unit="ಬೆಳಕು"))
    assert out[0]["subject"] == "ವಿಜ್ಞಾನ"
    assert out[0]["unit"] == "ಬೆಳಕು"


def test_multiline_answer_cells_are_preserved():
    """Enriched explanations are long and contain newlines; quoting must hold."""
    tsv = f"{HEADER}\n{_row(easy_explanation='line one')}".replace(
        "line one", '"first line\nsecond line"'
    )
    out = _as_dicts(stamp_known_columns(tsv, subject="Science"))
    assert "second line" in out[0]["easy_explanation"]


def test_empty_input_returns_unchanged():
    assert stamp_known_columns("", subject="Science") == ""
