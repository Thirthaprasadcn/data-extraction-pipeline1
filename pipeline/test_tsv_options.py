"""
pipeline/test_tsv_options.py
----------------------------
Tests for normalize_option_cells.

The prompt asks for options as JSON: {"A":"...","B":"..."}. Two things went
wrong with that in practice. When a question had no options the model wrote
"{}" rather than leaving the cell empty, which reads as noise in a spreadsheet.
And the embedded quotes made the cell fragile — a stray newline inside the
object split one option across several TSV cells.
"""

from __future__ import annotations

import pytest

from pipeline.tsv_extractor import TSV_COLUMNS, normalize_option_cells, parse_tsv

HEADER = "\t".join(TSV_COLUMNS)


def _row(options: str = "", two_to_five: str = "", question: str = "Q") -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = question
    values["options"] = options
    values["two_to_five_options"] = two_to_five
    return "\t".join(values[c] for c in TSV_COLUMNS)


def _first(tsv: str) -> dict:
    rows = parse_tsv(tsv)
    return dict(zip([c.strip() for c in rows[0]], rows[1]))


# ---------------------------------------------------------------------------
# Placeholder junk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("junk", ["{}", "{ }", "[]", "null", "NULL", "None", "n/a", "-", "--"])
def test_placeholder_values_become_genuinely_empty(junk):
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=junk)}")
    assert _first(tsv)["options"] == ""


def test_empty_object_in_both_columns_is_counted_as_missing():
    tsv, missing = normalize_option_cells(f"{HEADER}\n{_row(options='{}', two_to_five='{}')}")
    assert missing == 1
    assert _first(tsv)["options"] == ""
    assert _first(tsv)["two_to_five_options"] == ""


# ---------------------------------------------------------------------------
# JSON rendering
# ---------------------------------------------------------------------------


def test_four_option_mcq_becomes_readable():
    raw = '{"A":"Root","B":"Stem","C":"Leaf","D":"Flower"}'
    tsv, missing = normalize_option_cells(f"{HEADER}\n{_row(options=raw)}")
    assert _first(tsv)["options"] == "A) Root | B) Stem | C) Leaf | D) Flower"
    assert missing == 0


def test_two_option_descriptive_question_becomes_readable():
    raw = '{"A":"Displacement reaction","B":"Combination reaction"}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(two_to_five=raw)}")
    assert _first(tsv)["two_to_five_options"] == (
        "A) Displacement reaction | B) Combination reaction"
    )


def test_options_containing_chemical_equations_survive():
    """The reported failure involved an equation full of parentheses and arrows."""
    raw = '{"A":"BaCl2(aq) + Na2SO4(aq) -> BaSO4(s) + 2NaCl(aq)","B":"No reaction"}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=raw)}")
    options = _first(tsv)["options"]
    assert "BaCl2(aq) + Na2SO4(aq) -> BaSO4(s) + 2NaCl(aq)" in options
    assert "No reaction" in options


def test_non_latin_options_are_preserved():
    raw = '{"A":"ಬೆಳಕು","B":"ಶಬ್ದ"}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=raw)}")
    assert "ಬೆಳಕು" in _first(tsv)["options"]
    assert "ಶಬ್ದ" in _first(tsv)["options"]


def test_options_are_ordered_by_letter():
    raw = '{"C":"third","A":"first","B":"second"}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=raw)}")
    assert _first(tsv)["options"] == "A) first | B) second | C) third"


def test_blank_values_inside_the_object_are_dropped():
    raw = '{"A":"real","B":"   "}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=raw)}")
    assert _first(tsv)["options"] == "A) real"


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def test_unparseable_json_is_kept_not_discarded():
    """A value we cannot interpret is safer preserved than thrown away."""
    broken = '{"A":"missing closing quote, "B":"other"}'
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options=broken)}")
    assert _first(tsv)["options"] != ""


def test_already_readable_text_is_left_alone():
    tsv, _ = normalize_option_cells(f"{HEADER}\n{_row(options='A) Root | B) Stem')}")
    assert _first(tsv)["options"] == "A) Root | B) Stem"


def test_other_columns_are_never_modified():
    tsv, _ = normalize_option_cells(
        f"{HEADER}\n{_row(options='{}', question='Why clean magnesium ribbon?')}"
    )
    assert _first(tsv)["question_text_en"] == "Why clean magnesium ribbon?"


def test_counts_only_rows_missing_from_both_columns():
    body = "\n".join([
        _row(options='{"A":"x","B":"y"}'),   # has options
        _row(two_to_five='{"A":"x","B":"y"}'),  # has two_to_five
        _row(options="{}", two_to_five="{}"),   # has neither
    ])
    _, missing = normalize_option_cells(f"{HEADER}\n{body}")
    assert missing == 1


def test_empty_input_is_handled():
    tsv, missing = normalize_option_cells("")
    assert tsv == "" and missing == 0
