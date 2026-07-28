"""
pipeline/test_checkpoints.py
----------------------------
Checkpoint smoke tests (Tasks 5, 9, 12, 15).

These are lightweight end-to-end assertions that the stages, once wired, behave
correctly against synthetic input — not new feature work.

Feature: odee-content-extraction-pipeline
"""

from __future__ import annotations

import json
import os

from pipeline.extractor import load_extractor_config
from pipeline.gate import GateError, ReviewAction, apply_review_action
from pipeline.normalizer import normalize
from pipeline.orchestrator import PipelineParams, run_pipeline
from pipeline.store import InMemoryQuestionStore
from pipeline.test_ingester import _make_curriculum_conn, _make_image_only_pdf
from pipeline.upserter import UpsertConfig, upsert
from pipeline.validator import validate
from pipeline.contracts import DraftQuestion

_HEADING = "Chapter 1"
_CURRICULUM = {_HEADING: {"curriculum_id": "C1", "unit": "U1", "topic": "T1"}}


def _author(source_reference="SRC", numbers=(1,)):
    def a(prompt):
        return json.dumps([{
            "board_id": "B", "grade": "G", "subject": "S", "curriculum_id": "C1",
            "unit": "U1", "topic": "T1", "question_type": "MCQ",
            "question_text_en": f"Q{n}", "correct_answer": "A", "marks": 1,
            "difficulty": "EASY", "cognitive_level": "REMEMBER",
            "answer_explanation_en": "x", "source": "tb",
            "source_reference": source_reference, "question_number": n,
        } for n in numbers])
    return a


def _params(pdf, language="en", source_reference="SRC"):
    return PipelineParams(
        board="B", grade="G", subject="S", language=language, pdf_path=pdf,
        source_reference=source_reference, author_fn=_author(source_reference),
        extractor_config=load_extractor_config(),
        upsert_config=UpsertConfig(batch_size=50),
        ocr_fn=lambda p: f"{_HEADING} text", toc_override=[_HEADING],
    )


# ---------------------------------------------------------------------------
# Checkpoint 5 — Ingester complete: chunk carries curriculum_id; unmatched → log
# ---------------------------------------------------------------------------


def test_checkpoint_5_ingester_smoke():
    from pipeline.ingester import IngestParams, ingest

    pdf = _make_image_only_pdf()
    try:
        params = IngestParams(
            pdf_path=pdf, board="B", grade="G", subject="S", language="en",
            source_reference="SRC", ocr_fn=lambda p: f"{_HEADING} text",
            conn=_make_curriculum_conn(_CURRICULUM), toc_override=[_HEADING, "Missing Ch"],
        )
        result = ingest(params)
        assert len(result["chunks"]) == 1
        assert result["chunks"][0].curriculum_id == "C1"
        assert len(result["errors"]) == 1
        assert result["errors"][0].stage == "INGEST"
    finally:
        os.unlink(pdf)


# ---------------------------------------------------------------------------
# Checkpoint 9 — Normalize → Validate: only valid rows pass; invalid rows logged
# ---------------------------------------------------------------------------


def test_checkpoint_9_normalize_validate_chain():
    def draft(**o):
        base = dict(
            board_id="B", grade="G", subject="S", curriculum_id="C1", unit="U",
            topic="T", question_type="MCQ", question_text_en="Q", correct_answer="A",
            marks=1, difficulty="EASY", cognitive_level="REMEMBER",
            answer_explanation_en="x", source="tb", source_reference="SRC",
            question_number=1, language="en",
        )
        base.update(o)
        return DraftQuestion(**base)

    valid = normalize(draft(question_number=1))
    missing = normalize(draft(question_number=2, correct_answer=""))
    bad_enum = normalize(draft(question_number=3, difficulty="INSANE"))

    result = validate([valid, missing, bad_enum])
    assert len(result["rows"]) == 1
    assert result["rows"][0].question_id == valid.question_id
    fields = {e.field_name for e in result["errors"]}
    assert "correct_answer" in fields
    assert "difficulty" in fields


# ---------------------------------------------------------------------------
# Checkpoint 12 — Upsert + Gate: approve one row, re-approve must fail
# ---------------------------------------------------------------------------


def test_checkpoint_12_upsert_gate_reapprove_fails():
    def draft(**o):
        base = dict(
            board_id="B", grade="G", subject="S", curriculum_id="C1", unit="U",
            topic="T", question_type="MCQ", question_text_en="Q", correct_answer="A",
            marks=1, difficulty="EASY", cognitive_level="REMEMBER",
            answer_explanation_en="x", source="tb", source_reference="SRC",
            question_number=1, language="en",
        )
        base.update(o)
        return DraftQuestion(**base)

    store = InMemoryQuestionStore(curriculum_ids={"C1"})
    result = validate([normalize(draft())])
    upsert(result["rows"], UpsertConfig(batch_size=10), store)
    qid = result["rows"][0].question_id

    first = apply_review_action(ReviewAction(qid, "APPROVE", "rev", "2026-07-21T00:00:00Z"), store)
    assert first.ok
    second = apply_review_action(ReviewAction(qid, "APPROVE", "rev2", "2026-07-21T01:00:00Z"), store)
    assert not second.ok
    assert second.error == GateError.ALREADY_APPROVED


# ---------------------------------------------------------------------------
# Checkpoint 15 — Full pipeline, two language partitions produce distinct rows
# ---------------------------------------------------------------------------


def test_checkpoint_15_full_pipeline_two_languages():
    pdf = _make_image_only_pdf()
    try:
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        s_en = run_pipeline(_params(pdf, language="en"), store,
                            curriculum_conn=_make_curriculum_conn(_CURRICULUM), emit_stdout=False)
        s_kn = run_pipeline(_params(pdf, language="kn"), store,
                            curriculum_conn=_make_curriculum_conn(_CURRICULUM), emit_stdout=False)
        assert store.count() == 2
        langs = {r["language"] for r in store.list_pending("B", "G", "S")}
        assert langs == {"en", "kn"}
        assert s_en.metrics.total_errors == 0
        assert s_kn.metrics.total_errors == 0
    finally:
        os.unlink(pdf)
