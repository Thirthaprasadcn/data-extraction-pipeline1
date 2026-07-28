"""
pipeline/test_validator.py
--------------------------
Unit and property-based tests for pipeline.validator.

Covers:
- Required-field validation (Task 8.1)
- Enum validation for difficulty / cognitive_level / question_type (Task 8.2)
- Pipe-free natural-key enforcement (Task 8.3)
- P7: Enum Constraint Enforcement (Task 8.4)
- P4 (VALIDATE portion): No silent drops (Task 8.5)

Feature: odee-content-extraction-pipeline
Validates: Requirements 3.2, 3.4, 3.5, 3.6, 9.2, 9.3
"""

from __future__ import annotations

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from pipeline.contracts import DraftQuestion
from pipeline.normalizer import normalize
from pipeline.pbt_strategies import (
    COGNITIVE_LEVEL,
    DIFFICULTY,
    QUESTION_TYPE,
    draft_questions,
)
from pipeline.validator import validate, validate_row


def _valid_row(**overrides):
    base = dict(
        board_id="CBSE", grade="10", subject="Math", curriculum_id="C1",
        unit="U", topic="T", question_type="MCQ", question_text_en="Q?",
        correct_answer="A", marks=1.0, difficulty="EASY",
        cognitive_level="REMEMBER", answer_explanation_en="x", source="tb",
        source_reference="SRC", question_number=1, language="en",
    )
    base.update(overrides)
    return normalize(DraftQuestion(**base))


# ---------------------------------------------------------------------------
# Required-field validation (Task 8.1)
# ---------------------------------------------------------------------------


class TestRequiredFields:
    def test_valid_row_passes(self):
        vr, errors = validate_row(_valid_row())
        assert vr is not None
        assert errors == []

    def test_missing_correct_answer_rejected(self):
        row = _valid_row()
        row.correct_answer = ""
        vr, errors = validate_row(row)
        assert vr is None
        assert len(errors) == 1
        assert errors[0].field_name == "correct_answer"
        assert errors[0].stage == "VALIDATE"

    def test_multiple_missing_fields_each_logged(self):
        row = _valid_row()
        row.correct_answer = ""
        row.question_text_en = "   "
        vr, errors = validate_row(row)
        assert vr is None
        fields = {e.field_name for e in errors}
        assert {"correct_answer", "question_text_en"} <= fields

    def test_marks_zero_is_valid(self):
        vr, errors = validate_row(_valid_row(marks=0.0))
        assert vr is not None, "marks=0 must be accepted (not treated as missing)"


# ---------------------------------------------------------------------------
# Enum validation (Task 8.2) + P7 (Task 8.4)
# ---------------------------------------------------------------------------


class TestEnumValidation:
    def test_bad_difficulty_rejected_with_field_and_value(self):
        row = _valid_row()
        row.difficulty = "VERY_HARD"
        vr, errors = validate_row(row)
        assert vr is None
        diff_errors = [e for e in errors if e.field_name == "difficulty"]
        assert len(diff_errors) == 1
        assert diff_errors[0].invalid_value == "VERY_HARD"

    def test_bad_cognitive_level_rejected(self):
        row = _valid_row()
        row.cognitive_level = "GUESS"
        vr, errors = validate_row(row)
        assert vr is None
        assert any(e.field_name == "cognitive_level" and e.invalid_value == "GUESS" for e in errors)

    def test_bad_question_type_rejected(self):
        row = _valid_row()
        row.question_type = "ESSAY"
        vr, errors = validate_row(row)
        assert vr is None
        assert any(e.field_name == "question_type" and e.invalid_value == "ESSAY" for e in errors)


_ENUM_FIELD_POOLS = {
    "difficulty": DIFFICULTY,
    "cognitive_level": COGNITIVE_LEVEL,
    "question_type": QUESTION_TYPE,
}


@settings(max_examples=100)
@given(
    draft=draft_questions(),
    which=st.sampled_from(["difficulty", "cognitive_level", "question_type"]),
    bad_value=st.text(min_size=1, max_size=20),
)
def test_p7_enum_constraint_enforcement(draft: DraftQuestion, which: str, bad_value: str):
    """Property 7: Enum Constraint Enforcement.

    For any row where difficulty, cognitive_level, or question_type is outside
    the allowed set, the Validator rejects it and logs an Error_Log entry with
    the offending field name and invalid value.

    Feature: odee-content-extraction-pipeline, Property 7: Enum Constraint Enforcement
    Validates: Requirements 3.4, 9.3
    """
    assume(bad_value not in _ENUM_FIELD_POOLS[which])
    assume(bad_value.strip() != "")  # blank would trip required-field, not enum

    row = normalize(draft)
    setattr(row, which, bad_value)

    validated, errors = validate_row(row)
    assert validated is None, "row with out-of-range enum must be rejected"
    matching = [e for e in errors if e.field_name == which]
    assert len(matching) == 1
    assert matching[0].invalid_value == bad_value
    assert matching[0].stage == "VALIDATE"


# ---------------------------------------------------------------------------
# Pipe-free natural key (Task 8.3)
# ---------------------------------------------------------------------------


class TestPipeFreeNaturalKey:
    def test_pipe_in_board_rejected(self):
        row = _valid_row()
        row.board_id = "CB|SE"
        vr, errors = validate_row(row)
        assert vr is None
        assert any(e.field_name == "board_id" for e in errors)

    def test_pipe_in_source_reference_rejected(self):
        row = _valid_row()
        row.source_reference = "SRC|2024"
        vr, errors = validate_row(row)
        assert vr is None
        assert any(e.field_name == "source_reference" for e in errors)


# ---------------------------------------------------------------------------
# P4 (VALIDATE portion): No silent drops (Task 8.5)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(draft=draft_questions())
def test_p4_validate_no_silent_drops(draft: DraftQuestion):
    """Property 4 (VALIDATE): a row failing a required-field check is dropped and
    produces exactly one Error_Log entry for that field; nothing passes on.

    Feature: odee-content-extraction-pipeline, Property 4: No Silent Drops
    Validates: Requirements 3.5, 3.6, 6.1, 6.2
    """
    row = normalize(draft)
    row.correct_answer = ""  # force a single required-field failure

    result = validate([row])
    assert result["rows"] == [], "failing row must not pass downstream"
    corr_errors = [e for e in result["errors"] if e.field_name == "correct_answer"]
    assert len(corr_errors) == 1
    assert corr_errors[0].source_reference
    assert corr_errors[0].stage == "VALIDATE"
    assert corr_errors[0].timestamp
