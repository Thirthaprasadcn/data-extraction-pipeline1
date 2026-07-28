"""
pipeline/test_identity.py
--------------------------
Unit tests and property-based tests for pipeline.identity.derive_question_id.

Feature: odee-content-extraction-pipeline
Property 1: question_id Determinism

Validates: Requirements 3.2, 5.1
"""

import re
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.identity import derive_question_id


# ---------------------------------------------------------------------------
# Helpers / strategies
# ---------------------------------------------------------------------------

# Text that may appear in board, grade, subject, source_reference.
# Pipe character (|) is explicitly excluded — it is the field delimiter and
# the Validator forbids it in these fields.
_safe_text = st.text(
    alphabet=st.characters(blacklist_characters="|", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=200,
)

_question_number = st.integers(min_value=0, max_value=10_000)


# ---------------------------------------------------------------------------
# Unit tests — specific, documented examples
# ---------------------------------------------------------------------------


class TestDeriveQuestionIdBasic:
    """Concrete examples that verify the exact algorithm."""

    def test_returns_64_hex_chars(self):
        result = derive_question_id("CBSE", "10", "Mathematics", "CBSE-Math-10-2023", 1)
        assert len(result) == 64
        assert re.fullmatch(r"[0-9a-f]{64}", result), "Must be lowercase hex"

    def test_known_digest(self):
        """Cross-check against a pre-computed reference value."""
        import hashlib

        board, grade, subject, src, qnum = "CBSE", "10", "Mathematics", "CBSE-Math-10-2023", 1
        expected = hashlib.sha256(
            f"{board}|{grade}|{subject}|{src}|{qnum}".encode("utf-8")
        ).hexdigest()
        assert derive_question_id(board, grade, subject, src, qnum) == expected

    def test_different_question_numbers_differ(self):
        a = derive_question_id("CBSE", "10", "Math", "src", 1)
        b = derive_question_id("CBSE", "10", "Math", "src", 2)
        assert a != b

    def test_different_boards_differ(self):
        a = derive_question_id("CBSE", "10", "Math", "src", 1)
        b = derive_question_id("KSEEB", "10", "Math", "src", 1)
        assert a != b

    def test_different_grades_differ(self):
        a = derive_question_id("CBSE", "9", "Math", "src", 1)
        b = derive_question_id("CBSE", "10", "Math", "src", 1)
        assert a != b

    def test_different_subjects_differ(self):
        a = derive_question_id("CBSE", "10", "Math", "src", 1)
        b = derive_question_id("CBSE", "10", "Science", "src", 1)
        assert a != b

    def test_different_source_references_differ(self):
        a = derive_question_id("CBSE", "10", "Math", "edition-2022", 1)
        b = derive_question_id("CBSE", "10", "Math", "edition-2023", 1)
        assert a != b

    def test_question_number_zero_is_valid(self):
        result = derive_question_id("CBSE", "10", "Math", "src", 0)
        assert len(result) == 64

    def test_unicode_fields_accepted(self):
        """Fields with non-ASCII characters must still hash consistently."""
        result = derive_question_id("बोर्ड", "१०", "गणित", "पाठ्यपुस्तक-2023", 1)
        assert len(result) == 64
        assert re.fullmatch(r"[0-9a-f]{64}", result)


# ---------------------------------------------------------------------------
# Property-based test — P1: question_id Determinism
#
# Feature: odee-content-extraction-pipeline, Property 1: question_id Determinism
# Validates: Requirements 3.2, 5.1
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    board=_safe_text,
    grade=_safe_text,
    subject=_safe_text,
    source_reference=_safe_text,
    question_number=_question_number,
)
def test_question_id_determinism(
    board: str,
    grade: str,
    subject: str,
    source_reference: str,
    question_number: int,
) -> None:
    """Property 1: question_id Determinism.

    For any (board, grade, subject, source_reference, question_number) tuple,
    calling derive_question_id twice with the same inputs SHALL always return
    the same value, regardless of when or how many times it is called.

    Feature: odee-content-extraction-pipeline, Property 1: question_id Determinism
    Validates: Requirements 3.2, 5.1
    """
    first_call = derive_question_id(board, grade, subject, source_reference, question_number)
    second_call = derive_question_id(board, grade, subject, source_reference, question_number)

    assert first_call == second_call, (
        f"derive_question_id is not deterministic for inputs "
        f"({board!r}, {grade!r}, {subject!r}, {source_reference!r}, {question_number}): "
        f"first={first_call!r}, second={second_call!r}"
    )
    # Also validate the output format every time
    assert len(first_call) == 64, "question_id must be a 64-char hex string"
    assert re.fullmatch(r"[0-9a-f]{64}", first_call), "question_id must be lowercase hex"
