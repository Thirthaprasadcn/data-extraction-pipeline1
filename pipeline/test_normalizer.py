"""
pipeline/test_normalizer.py
---------------------------
Unit tests for pipeline.normalizer.normalize.

Covers the pure field mapping, question_id derivation, PENDING assignment,
null review-stamp fields, and curriculum passthrough.

Feature: odee-content-extraction-pipeline
Validates: Requirements 3.1, 3.7, 7.4
"""

from __future__ import annotations

from hypothesis import given, settings

from pipeline.contracts import DraftQuestion
from pipeline.identity import derive_question_id
from pipeline.normalizer import normalize
from pipeline.pbt_strategies import draft_questions


def _draft(**overrides) -> DraftQuestion:
    base = dict(
        board_id="CBSE", grade="10", subject="Math", curriculum_id="C1",
        unit="Algebra", topic="Linear Equations", question_type="MCQ",
        question_text_en="Solve x+1=2", correct_answer="1", marks=2.0,
        difficulty="EASY", cognitive_level="APPLY",
        answer_explanation_en="x=1", source="textbook",
        source_reference="CBSE-Math-10", question_number=3, language="en",
    )
    base.update(overrides)
    return DraftQuestion(**base)


class TestNormalizeMapping:
    def test_all_content_fields_mapped(self):
        row = normalize(_draft(options=["1", "2"], riasec_tag="R"))
        assert row.board_id == "CBSE"
        assert row.grade == "10"
        assert row.subject == "Math"
        assert row.question_type == "MCQ"
        assert row.question_text_en == "Solve x+1=2"
        assert row.correct_answer == "1"
        assert row.marks == 2.0
        assert row.difficulty == "EASY"
        assert row.cognitive_level == "APPLY"
        assert row.options == ["1", "2"]
        assert row.riasec_tag == "R"
        assert row.source_reference == "CBSE-Math-10"

    def test_status_is_pending_and_stamps_null(self):
        row = normalize(_draft())
        assert row.validation_status == "PENDING"
        assert row.validated_at is None
        assert row.validated_by is None

    def test_curriculum_fields_preserved(self):
        row = normalize(_draft(curriculum_id="CID-9", unit="U9", topic="T9"))
        assert row.curriculum_id == "CID-9"
        assert row.unit == "U9"
        assert row.topic == "T9"

    def test_question_id_is_derived_and_language_scoped(self):
        row = normalize(_draft(language="en"))
        expected = derive_question_id("CBSE", "10", "Math", "CBSE-Math-10|en", 3)
        assert row.question_id == expected

    def test_language_changes_question_id(self):
        """Same natural key, different language ⇒ different question_id (P12)."""
        en = normalize(_draft(language="en"))
        kn = normalize(_draft(language="kn"))
        assert en.question_id != kn.question_id
        assert en.language == "en"
        assert kn.language == "kn"

    def test_stored_source_reference_has_no_pipe(self):
        row = normalize(_draft(language="en"))
        assert "|" not in row.source_reference


class TestNormalizeProperties:
    @settings(max_examples=100)
    @given(draft=draft_questions())
    def test_normalize_always_pending_with_derived_id(self, draft: DraftQuestion):
        """For any draft, normalize yields PENDING with a 64-hex question_id."""
        row = normalize(draft)
        assert row.validation_status == "PENDING"
        assert row.validated_at is None and row.validated_by is None
        assert len(row.question_id) == 64
        # curriculum fields preserved unchanged
        assert row.curriculum_id == draft.curriculum_id
        assert row.unit == draft.unit
        assert row.topic == draft.topic
