"""
pipeline/test_upserter.py
-------------------------
Unit and property-based tests for pipeline.upserter.

Covers:
- Core upsert logic: insert / update / skip-APPROVED (Task 10.1)
- P2: Upsert Idempotency — row count (Task 10.2)
- P3: APPROVED rows never overwritten (Task 10.3)
- P6: Round-trip data contract integrity (Task 10.4)

Feature: odee-content-extraction-pipeline
Validates: Requirements 5.1-5.6, 4.5, 9.1, 9.4
"""

from __future__ import annotations

import copy

from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.contracts import ValidatedRow
from pipeline.pbt_strategies import validated_rows
from pipeline.store import CONTENT_FIELDS, InMemoryQuestionStore, record_from_validated
from pipeline.upserter import UpsertConfig, upsert


def _cfg(n=100):
    return UpsertConfig(batch_size=n)


# ---------------------------------------------------------------------------
# Core upsert logic (Task 10.1)
# ---------------------------------------------------------------------------


class TestCoreUpsert:
    def test_new_row_inserted(self, ):
        store = InMemoryQuestionStore()
        row = _make_row("q1")
        result = upsert([row], _cfg(), store)
        assert result.inserted == 1
        assert result.updated == 0
        assert result.skipped == 0
        assert store.count() == 1

    def test_existing_pending_updated(self):
        store = InMemoryQuestionStore()
        row = _make_row("q1", correct_answer="A")
        upsert([row], _cfg(), store)
        row2 = _make_row("q1", correct_answer="B")
        result = upsert([row2], _cfg(), store)
        assert result.updated == 1
        assert result.inserted == 0
        assert store.get("q1")["correct_answer"] == "B"

    def test_existing_approved_skipped(self):
        store = InMemoryQuestionStore()
        approved = record_from_validated(_make_row("q1", correct_answer="ORIGINAL"))
        approved["validation_status"] = "APPROVED"
        approved["validated_at"] = "2026-01-01T00:00:00Z"
        approved["validated_by"] = "reviewer"
        store.seed_row(approved)

        incoming = _make_row("q1", correct_answer="CHANGED")
        result = upsert([incoming], _cfg(), store)
        assert result.skipped == 1
        assert result.updated == 0
        assert store.get("q1")["correct_answer"] == "ORIGINAL"

    def test_rejected_row_is_updated(self):
        store = InMemoryQuestionStore()
        rejected = record_from_validated(_make_row("q1", correct_answer="OLD"))
        rejected["validation_status"] = "REJECTED"
        rejected["validated_at"] = "2026-01-01T00:00:00Z"
        rejected["validated_by"] = "reviewer"
        store.seed_row(rejected)
        result = upsert([_make_row("q1", correct_answer="NEW")], _cfg(), store)
        assert result.updated == 1
        assert store.get("q1")["correct_answer"] == "NEW"

    def test_batch_size_respected_all_written(self):
        store = InMemoryQuestionStore()
        rows = [_make_row(f"q{i}") for i in range(25)]
        result = upsert(rows, _cfg(n=10), store)
        assert result.inserted == 25
        assert store.count() == 25


def _make_row(qid: str, **overrides) -> ValidatedRow:
    base = dict(
        question_id=qid, board_id="CBSE", grade="10", subject="Math", language="en",
        curriculum_id="C1", unit="U", topic="T", question_type="MCQ",
        question_text_en="Q?", options=None, correct_answer="A", marks=1.0,
        difficulty="EASY", cognitive_level="REMEMBER", riasec_tag=None,
        answer_explanation_en="x", easy_explanation=None, memory_tip=None,
        common_mistakes=None, source="tb", source_reference="SRC",
        validation_status="PENDING", validated_at=None, validated_by=None,
        curriculum_status="ACTIVE",
    )
    base.update(overrides)
    return ValidatedRow(**base)


# ---------------------------------------------------------------------------
# P2: Upsert idempotency — row count (Task 10.2)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(rows=st.lists(validated_rows(), max_size=12))
def test_p2_upsert_idempotency_row_count(rows):
    """Property 2: running upsert twice on the same batch yields the same final
    row count as running it once.

    Feature: odee-content-extraction-pipeline, Property 2: Upsert Idempotency — Row Count
    Validates: Requirements 5.5
    """
    store = InMemoryQuestionStore()
    upsert(rows, _cfg(), store)
    count_after_one = store.count()
    upsert(rows, _cfg(), store)
    count_after_two = store.count()
    assert count_after_one == count_after_two


# ---------------------------------------------------------------------------
# P3: APPROVED rows never overwritten (Task 10.3)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(row=validated_rows())
def test_p3_approved_never_overwritten(row: ValidatedRow):
    """Property 3: an APPROVED row is byte-for-byte unchanged when an incoming
    row with the same question_id is upserted.

    Feature: odee-content-extraction-pipeline, Property 3: APPROVED Rows Never Overwritten
    Validates: Requirements 4.5, 5.2
    """
    store = InMemoryQuestionStore()
    approved = record_from_validated(row)
    approved["validation_status"] = "APPROVED"
    approved["validated_at"] = "2026-01-01T00:00:00Z"
    approved["validated_by"] = "reviewer-x"
    store.seed_row(approved)
    original = copy.deepcopy(store.get(row.question_id))

    incoming = copy.deepcopy(row)
    incoming.correct_answer = (row.correct_answer or "") + "_MUTATED"
    incoming.question_text_en = (row.question_text_en or "") + "_MUTATED"
    result = upsert([incoming], _cfg(), store)

    assert result.skipped == 1
    after = store.get(row.question_id)
    for field_name in ("question_id", "correct_answer", "question_text_en",
                        "validation_status", "validated_at", "validated_by"):
        assert after[field_name] == original[field_name]


# ---------------------------------------------------------------------------
# P6: Round-trip data contract integrity (Task 10.4)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(row=validated_rows())
def test_p6_round_trip_integrity(row: ValidatedRow):
    """Property 6: a validated row upserted and read back has identical field
    values on every content field.

    Feature: odee-content-extraction-pipeline, Property 6: Round-Trip Data Contract Integrity
    Validates: Requirements 9.4, 9.1
    """
    store = InMemoryQuestionStore()
    upsert([row], _cfg(), store)
    read_back = store.get(row.question_id)
    source = record_from_validated(row)
    for field_name in CONTENT_FIELDS:
        assert read_back[field_name] == source[field_name], (
            f"field {field_name} mutated in round-trip"
        )
    assert read_back["question_id"] == row.question_id
    assert read_back["validation_status"] == "PENDING"
