"""
pipeline/test_integration.py
----------------------------
Integration tests for the full pipeline (Task 17).

17.1 Full run against a synthetic one-chapter input → PENDING row appears.
17.2 Re-run idempotency → row count unchanged.
17.3 Re-run with one new question → exactly one new row, existing rows updated.
17.4 Gate transition enforcement:
      - Application-layer guard rejects re-approving an APPROVED row (always run).
      - DB CHECK-constraint / guarded UPDATE enforcement (run only when
        DATABASE_URL is configured; otherwise skipped).

Feature: odee-content-extraction-pipeline
Validates: Requirements 1.6, 2.1, 3.1, 4.4, 5.3, 5.4, 5.5
"""

from __future__ import annotations

import json
import os

import pytest

from pipeline.extractor import load_extractor_config
from pipeline.gate import GateError, ReviewAction, apply_review_action
from pipeline.orchestrator import PipelineParams, run_pipeline
from pipeline.store import InMemoryQuestionStore, record_from_validated
from pipeline.test_ingester import _make_curriculum_conn, _make_image_only_pdf
from pipeline.test_upserter import _make_row
from pipeline.upserter import UpsertConfig

_HEADING = "Chapter 1"
_CURRICULUM = {_HEADING: {"curriculum_id": "C1", "unit": "U1", "topic": "T1"}}


def _author_for(question_numbers, source_reference):
    """Author that emits one conforming element per number in *question_numbers*."""

    def author(prompt: str) -> str:
        return json.dumps([
            {
                "board_id": "B", "grade": "G", "subject": "S", "curriculum_id": "C1",
                "unit": "U1", "topic": "T1", "question_type": "MCQ",
                "question_text_en": f"Question {n}", "correct_answer": "A", "marks": 1,
                "difficulty": "EASY", "cognitive_level": "REMEMBER",
                "answer_explanation_en": "x", "source": "tb",
                "source_reference": source_reference, "question_number": n,
            }
            for n in question_numbers
        ])

    return author


def _params(pdf, question_numbers, source_reference="SRC-INT"):
    return PipelineParams(
        board="B", grade="G", subject="S", language="en", pdf_path=pdf,
        source_reference=source_reference,
        author_fn=_author_for(question_numbers, source_reference),
        extractor_config=load_extractor_config(),
        upsert_config=UpsertConfig(batch_size=50),
        ocr_fn=lambda p: f"{_HEADING} text", toc_override=[_HEADING],
    )


def _run(store, params):
    cur_conn = _make_curriculum_conn(_CURRICULUM)
    return run_pipeline(params, store, curriculum_conn=cur_conn, emit_stdout=False)


# ---------------------------------------------------------------------------
# 17.1 Full run
# ---------------------------------------------------------------------------


def test_17_1_full_run_produces_pending_row():
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        _run(store, _params(pdf, [1]))
        assert store.count() == 1
        rows = store.list_pending("B", "G", "S")
        assert len(rows) == 1
        assert rows[0]["validation_status"] == "PENDING"
    finally:
        os.unlink(pdf)


# ---------------------------------------------------------------------------
# 17.2 Re-run idempotency
# ---------------------------------------------------------------------------


def test_17_2_rerun_idempotency():
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        _run(store, _params(pdf, [1, 2, 3]))
        count_first = store.count()
        _run(store, _params(pdf, [1, 2, 3]))
        assert store.count() == count_first, "re-run must not add duplicate rows"
    finally:
        os.unlink(pdf)


# ---------------------------------------------------------------------------
# 17.3 Re-run with one new question
# ---------------------------------------------------------------------------


def test_17_3_rerun_with_one_new_question():
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        _run(store, _params(pdf, [1, 2]))
        assert store.count() == 2
        summary = _run(store, _params(pdf, [1, 2, 3]))
        assert store.count() == 3, "exactly one new row should be inserted"
        assert summary.metrics.inserted == 1
        assert summary.metrics.updated == 2
    finally:
        os.unlink(pdf)


# ---------------------------------------------------------------------------
# 17.4 Gate transition enforcement — application-layer guard (always run)
# ---------------------------------------------------------------------------


def test_17_4_app_layer_guard_blocks_reapprove():
    store = InMemoryQuestionStore()
    rec = record_from_validated(_make_row("q1"))
    store.seed_row(rec)
    ok = apply_review_action(ReviewAction("q1", "APPROVE", "rev", "2026-07-21T00:00:00Z"), store)
    assert ok.ok
    again = apply_review_action(ReviewAction("q1", "APPROVE", "rev2", "2026-07-21T01:00:00Z"), store)
    assert not again.ok
    assert again.error == GateError.ALREADY_APPROVED


# ---------------------------------------------------------------------------
# 17.4 Gate transition enforcement — real Postgres CHECK / guard (DB required)
# ---------------------------------------------------------------------------

_DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.integration
@pytest.mark.skipif(not _DATABASE_URL, reason="DATABASE_URL not set — skipping live DB test")
def test_17_4_db_guarded_update_blocks_transition_from_approved():
    import psycopg2

    from pipeline.store import PostgresQuestionStore

    conn = psycopg2.connect(_DATABASE_URL)
    try:
        store = PostgresQuestionStore(conn)
        rec = record_from_validated(_make_row("integration-gate-q1"))
        store.insert(rec)
        conn.commit()

        assert store.transition_status(
            "integration-gate-q1", "APPROVED", "2026-07-21T00:00:00Z", "rev"
        ) is True
        conn.commit()

        # A second guarded transition must not apply (row is no longer PENDING).
        assert store.transition_status(
            "integration-gate-q1", "REJECTED", "2026-07-21T01:00:00Z", "rev2"
        ) is False
        conn.commit()

        row = store.get("integration-gate-q1")
        assert row["validation_status"] == "APPROVED"
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM questions WHERE question_id = %s", ("integration-gate-q1",))
        conn.commit()
        conn.close()
