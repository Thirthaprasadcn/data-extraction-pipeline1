"""
pipeline/test_no_silent_drops.py
--------------------------------
Property 4 (full): No Silent Drops across all stages (Task 16.1).

Injects a failure at each stage independently — unmatched curriculum heading
(INGEST), malformed extraction output (EXTRACT), missing required field and
out-of-range enum (VALIDATE) — and asserts each failure yields exactly one
Error_Log entry carrying source_reference, stage, reason, and timestamp, with
nothing failing propagated downstream.

Feature: odee-content-extraction-pipeline, Property 4: No Silent Drops
Validates: Requirements 3.5, 3.6, 6.1, 6.2
"""

from __future__ import annotations

import json
import os

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pipeline.error_logger import VALID_STAGES
from pipeline.extractor import ExtractorRequest, extract, load_extractor_config
from pipeline.ingester import IngestParams, ingest
from pipeline.normalizer import normalize
from pipeline.pbt_strategies import draft_questions
from pipeline.test_ingester import _make_curriculum_conn, _make_image_only_pdf
from pipeline.validator import validate


def _assert_wellformed_error(entry, expected_stage):
    assert entry.stage == expected_stage
    assert entry.stage in VALID_STAGES
    assert entry.source_reference
    assert entry.reason
    assert entry.timestamp


class TestNoSilentDropsPerStage:
    def test_ingest_unmatched_heading(self):
        pdf = _make_image_only_pdf()
        try:
            params = IngestParams(
                pdf_path=pdf, board="B", grade="G", subject="S", language="en",
                source_reference="SRC", ocr_fn=lambda p: "Unmatched text",
                conn=_make_curriculum_conn({}),  # nothing matches
                toc_override=["Unmatched Chapter"],
            )
            result = ingest(params)
            assert result["chunks"] == [], "unmatched chapter must not produce a chunk"
            assert len(result["errors"]) == 1
            _assert_wellformed_error(result["errors"][0], "INGEST")
        finally:
            os.unlink(pdf)

    def test_extract_malformed(self):
        from pipeline.ingester import Chunk

        cfg = load_extractor_config()
        chunk = Chunk(
            chunk_id="c", curriculum_id="C1", unit="U", topic="T", board="B",
            grade="G", subject="S", language="en", source_reference="SRC",
            chunk_sequence=0, text="text",
        )
        result = extract(ExtractorRequest(chunk, cfg, lambda p: "garbage"))
        assert result["drafts"] == []
        assert len(result["errors"]) == 1
        _assert_wellformed_error(result["errors"][0], "EXTRACT")

    def test_validate_missing_field(self):
        from pipeline.contracts import DraftQuestion

        draft = DraftQuestion(
            board_id="B", grade="G", subject="S", curriculum_id="C1", unit="U",
            topic="T", question_type="MCQ", question_text_en="Q", correct_answer="",
            marks=1, difficulty="EASY", cognitive_level="REMEMBER",
            answer_explanation_en="x", source="tb", source_reference="SRC",
            question_number=1, language="en",
        )
        row = normalize(draft)
        result = validate([row])
        assert result["rows"] == []
        corr = [e for e in result["errors"] if e.field_name == "correct_answer"]
        assert len(corr) == 1
        _assert_wellformed_error(corr[0], "VALIDATE")


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(draft=draft_questions(), which=st.sampled_from(["difficulty", "question_type"]))
def test_p4_validate_bad_enum_single_entry(draft, which):
    """Any single injected bad-enum failure ⇒ exactly one VALIDATE entry, no pass-through."""
    row = normalize(draft)
    setattr(row, which, "TOTALLY_INVALID_VALUE")
    result = validate([row])
    assert result["rows"] == []
    matching = [e for e in result["errors"] if e.field_name == which]
    assert len(matching) == 1
    _assert_wellformed_error(matching[0], "VALIDATE")
