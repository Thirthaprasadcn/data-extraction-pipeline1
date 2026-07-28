"""
pipeline/test_orchestrator.py
-----------------------------
Unit and property-based tests for pipeline.orchestrator.

Covers:
- End-to-end wiring + Run Summary Report (Task 14.1, 14.3)
- P10: Parameterization — no hardcoded values (Task 14.4)
- P12: Multi-language partition uniqueness (Task 14.5)

Feature: odee-content-extraction-pipeline
Validates: Requirements 6.3, 7.1, 7.2, 7.3, 7.4
"""

from __future__ import annotations

import json
import os

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pipeline.extractor import load_extractor_config
from pipeline.orchestrator import PipelineParams, run_pipeline
from pipeline.pbt_strategies import safe_text
from pipeline.store import InMemoryQuestionStore
from pipeline.test_ingester import _make_curriculum_conn, _make_image_only_pdf
from pipeline.upserter import UpsertConfig

_HEADING = "Chapter 1"


def _author_factory(board, grade, subject, source_reference):
    """Return an author_fn that emits one conforming draft echoing the params."""

    def author(prompt: str) -> str:
        return json.dumps([{
            "board_id": board, "grade": grade, "subject": subject,
            "curriculum_id": "C1", "unit": "U1", "topic": "T1",
            "question_type": "MCQ", "question_text_en": "Q?", "correct_answer": "A",
            "marks": 1, "difficulty": "EASY", "cognitive_level": "REMEMBER",
            "answer_explanation_en": "x", "source": "tb",
            "source_reference": source_reference, "question_number": 1,
        }])

    return author


def _run(store, board, grade, subject, language, source_reference, pdf, emit=False):
    params = PipelineParams(
        board=board, grade=grade, subject=subject, language=language,
        pdf_path=pdf, source_reference=source_reference,
        author_fn=_author_factory(board, grade, subject, source_reference),
        extractor_config=load_extractor_config(),
        upsert_config=UpsertConfig(batch_size=50),
        ocr_fn=lambda p: f"{_HEADING} text",
        toc_override=[_HEADING],
    )
    cur_conn = _make_curriculum_conn(
        {_HEADING: {"curriculum_id": "C1", "unit": "U1", "topic": "T1"}}
    )
    return run_pipeline(params, store, curriculum_conn=cur_conn, emit_stdout=emit)


# ---------------------------------------------------------------------------
# End-to-end wiring + report (Task 14.1 / 14.3)
# ---------------------------------------------------------------------------


class TestOrchestratorWiring:
    def test_full_run_produces_pending_row_and_metrics(self):
        pdf = _make_image_only_pdf()
        try:
            store = InMemoryQuestionStore(curriculum_ids={"C1"})
            summary = _run(store, "CBSE", "10", "Math", "en", "SRC-1", pdf)
            assert summary.metrics.chunks_produced == 1
            assert summary.metrics.drafts_produced == 1
            assert summary.metrics.rows_passed == 1
            assert summary.metrics.inserted == 1
            assert store.count() == 1
            row = next(iter(store.list_pending("CBSE", "10", "Math")))
            assert row["validation_status"] == "PENDING"
        finally:
            os.unlink(pdf)

    def test_report_dict_has_required_fields(self):
        pdf = _make_image_only_pdf()
        try:
            store = InMemoryQuestionStore(curriculum_ids={"C1"})
            summary = _run(store, "CBSE", "10", "Math", "en", "SRC-1", pdf)
            report = summary.to_report_dict()
            assert set(report.keys()) >= {
                "run_id", "params", "started_at", "completed_at", "stages",
                "total_errors_logged",
            }
            assert set(report["stages"].keys()) == {"ingest", "extract", "validate", "upsert"}
            # round-trips as JSON
            json.dumps(report)
        finally:
            os.unlink(pdf)


# ---------------------------------------------------------------------------
# P10: Parameterization — no hardcoded values (Task 14.4)
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    board=safe_text, grade=safe_text, subject=safe_text,
    language=st.sampled_from(["en", "kn", "hi", "ta"]),
    source_reference=safe_text,
)
def test_p10_parameterization_no_hardcoded(board, grade, subject, language, source_reference):
    """Property 10: for any runtime params, every stored output row carries
    exactly those board/grade/subject/language/source_reference values.

    Feature: odee-content-extraction-pipeline, Property 10: Parameterization — No Hardcoded Values
    Validates: Requirements 7.2, 7.3
    """
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        summary = _run(store, board, grade, subject, language, source_reference, pdf)
        assert summary.params["board"] == board
        assert summary.params["language"] == language
        for row in store.list_pending(board, grade, subject):
            assert row["board_id"] == board
            assert row["grade"] == grade
            assert row["subject"] == subject
            assert row["language"] == language
            assert row["source_reference"] == source_reference
    finally:
        os.unlink(pdf)


# ---------------------------------------------------------------------------
# P12: Multi-language partition uniqueness (Task 14.5)
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    board=safe_text, grade=safe_text, subject=safe_text,
    source_reference=safe_text,
    lang_a=st.sampled_from(["en", "kn", "hi"]),
    lang_b=st.sampled_from(["ta", "te", "mr"]),
)
def test_p12_multi_language_partition_uniqueness(
    board, grade, subject, source_reference, lang_a, lang_b
):
    """Property 12: two runs over the same natural key but different language
    produce two distinct rows, each carrying its own language, neither
    overwriting the other.

    Feature: odee-content-extraction-pipeline, Property 12: Multi-Language Partition Uniqueness
    Validates: Requirements 7.4
    """
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        _run(store, board, grade, subject, lang_a, source_reference, pdf)
        _run(store, board, grade, subject, lang_b, source_reference, pdf)

        assert store.count() == 2, "two language partitions must produce two rows"
        rows = store.list_pending(board, grade, subject)
        languages = {r["language"] for r in rows}
        ids = {r["question_id"] for r in rows}
        assert languages == {lang_a, lang_b}
        assert len(ids) == 2, "question_ids must differ by language"
    finally:
        os.unlink(pdf)
