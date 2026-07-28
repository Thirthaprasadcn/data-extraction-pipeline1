"""
pipeline/test_extractor.py
--------------------------
Unit and property-based tests for pipeline.extractor.

Covers:
- Prompt rendering with all four anti-hallucination clauses, no hardcoded
  board/subject values (Task 6.1)
- Retry-on-malformed with a single Error_Log entry on exhaustion (Task 6.2)
- P4 (EXTRACT portion): No silent drops (Task 6.3)

Feature: odee-content-extraction-pipeline
Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 6.1, 6.2
"""

from __future__ import annotations

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.extractor import (
    REQUIRED_CLAUSES,
    ExtractorRequest,
    extract,
    load_extractor_config,
    render_prompt,
)
from pipeline.ingester import Chunk


def _chunk(**overrides) -> Chunk:
    base = dict(
        chunk_id="cid", curriculum_id="C1", unit="U", topic="T", board="CBSE",
        grade="10", subject="Math", language="en", source_reference="SRC",
        chunk_sequence=0, text="The sky is blue and water is wet.",
    )
    base.update(overrides)
    return Chunk(**base)


def _valid_element(**overrides) -> dict:
    base = dict(
        board_id="CBSE", grade="10", subject="Math", curriculum_id="C1",
        unit="U", topic="T", question_type="MCQ", question_text_en="Q?",
        correct_answer="A", marks=1, difficulty="EASY",
        cognitive_level="REMEMBER", answer_explanation_en="x", source="tb",
        source_reference="SRC", question_number=1,
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Prompt rendering (Task 6.1)
# ---------------------------------------------------------------------------


class TestPromptRendering:
    def test_all_four_clauses_present(self):
        cfg = load_extractor_config()
        prompt = render_prompt(_chunk(), cfg)
        for clause in REQUIRED_CLAUSES:
            assert clause in prompt, f"missing anti-hallucination clause: {clause}"

    def test_chunk_values_injected(self):
        cfg = load_extractor_config()
        prompt = render_prompt(
            _chunk(board="MYBOARD", subject="Biology", text="Cells divide."), cfg
        )
        assert "MYBOARD" in prompt
        assert "Biology" in prompt
        assert "Cells divide." in prompt

    def test_no_unfilled_named_placeholders(self):
        cfg = load_extractor_config()
        prompt = render_prompt(_chunk(), cfg)
        # None of the template's named placeholders should survive rendering.
        for token in ("{board}", "{grade}", "{subject}", "{chunk_text}", "{language}"):
            assert token not in prompt

    def test_braces_in_chunk_text_do_not_break_rendering(self):
        cfg = load_extractor_config()
        prompt = render_prompt(_chunk(text="use {curly} and {braces}"), cfg)
        assert "use {curly} and {braces}" in prompt


# ---------------------------------------------------------------------------
# Retry-on-malformed (Task 6.2)
# ---------------------------------------------------------------------------


class TestRetryOnMalformed:
    def test_valid_first_try_returns_drafts(self):
        cfg = load_extractor_config()
        author = lambda p: json.dumps([_valid_element()])
        result = extract(ExtractorRequest(_chunk(), cfg, author))
        assert len(result["drafts"]) == 1
        assert result["errors"] == []

    def test_retries_then_succeeds(self):
        cfg = load_extractor_config()
        calls = {"n": 0}

        def flaky(prompt):
            calls["n"] += 1
            if calls["n"] < cfg.max_retries:
                return "not json"
            return json.dumps([_valid_element()])

        result = extract(ExtractorRequest(_chunk(), cfg, flaky))
        assert len(result["drafts"]) == 1
        assert result["errors"] == []
        assert calls["n"] == cfg.max_retries

    def test_always_malformed_logs_one_error_after_maxretries(self):
        cfg = load_extractor_config()
        calls = {"n": 0}

        def bad(prompt):
            calls["n"] += 1
            return "definitely not json"

        result = extract(ExtractorRequest(_chunk(), cfg, bad))
        assert result["drafts"] == []
        assert len(result["errors"]) == 1
        err = result["errors"][0]
        assert err.stage == "EXTRACT"
        assert err.reason == "MALFORMED_OUTPUT"
        assert err.raw_output == "definitely not json"
        assert calls["n"] == cfg.max_retries

    def test_wrong_field_names_treated_as_malformed(self):
        cfg = load_extractor_config()
        author = lambda p: json.dumps([{"totally": "wrong", "shape": 1}])
        result = extract(ExtractorRequest(_chunk(), cfg, author))
        assert result["drafts"] == []
        assert len(result["errors"]) == 1

    def test_empty_array_is_valid_refusal(self):
        """The refusal clause: an empty array is valid, not malformed."""
        cfg = load_extractor_config()
        author = lambda p: "[]"
        result = extract(ExtractorRequest(_chunk(), cfg, author))
        assert result["drafts"] == []
        assert result["errors"] == []


# ---------------------------------------------------------------------------
# P4 (EXTRACT portion): No silent drops (Task 6.3)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(raw=st.text(max_size=50).filter(lambda s: True))
def test_p4_extract_no_silent_drops(raw: str):
    """Property 4 (EXTRACT): when the author always returns non-conforming output,
    the Extractor emits zero drafts and exactly one EXTRACT Error_Log entry with
    source_reference populated, passing nothing downstream.

    Feature: odee-content-extraction-pipeline, Property 4: No Silent Drops
    Validates: Requirements 2.4, 6.1, 6.2
    """
    cfg = load_extractor_config()

    def always_bad(prompt):
        # Guarantee non-conformance: return a JSON object (not a list) or junk.
        return "{" + raw + ":"  # never valid JSON array of contract elements

    chunk = _chunk(source_reference="SRC-PBT")
    result = extract(ExtractorRequest(chunk, cfg, always_bad))
    assert result["drafts"] == []
    assert len(result["errors"]) == 1
    err = result["errors"][0]
    assert err.stage == "EXTRACT"
    assert err.source_reference == "SRC-PBT"
    assert err.timestamp
