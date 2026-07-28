"""
pipeline/test_error_logger.py
------------------------------
Unit tests and property-based tests for pipeline.error_logger.

Covers:
- PipelineStage enum enforcement (all five values accepted, non-values rejected)
- Required-field validation (source_reference, reason)
- Timestamp auto-population
- DB insertion (integration test, skipped when DATABASE_URL is not set)

Feature: odee-content-extraction-pipeline
Validates: Requirements 6.1, 6.2
"""

import os
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.error_logger import (
    VALID_STAGES,
    ErrorLogEntry,
    PipelineStage,
    log_error,
    validate_entry,
)


# ---------------------------------------------------------------------------
# Helpers / strategies
# ---------------------------------------------------------------------------

_safe_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip())

_valid_stage = st.sampled_from(sorted(VALID_STAGES))

# Strings that are guaranteed NOT to be valid stage values
_invalid_stage = st.text(min_size=1, max_size=30).filter(
    lambda s: s not in VALID_STAGES
)


def _minimal_entry(**overrides) -> ErrorLogEntry:
    """Return a valid minimal ErrorLogEntry, with optional field overrides."""
    defaults = dict(
        source_reference="textbook-2024-ch1",
        stage="INGEST",
        reason="chapter heading not found in curriculum_master",
    )
    defaults.update(overrides)
    return ErrorLogEntry(**defaults)


# ---------------------------------------------------------------------------
# Unit tests — PipelineStage enum enforcement
# ---------------------------------------------------------------------------


class TestPipelineStageEnforcement:
    """All five valid stages pass; anything else raises ValueError."""

    @pytest.mark.parametrize(
        "stage",
        ["INGEST", "EXTRACT", "NORMALIZE", "VALIDATE", "UPSERT"],
    )
    def test_valid_stage_accepted(self, stage: str) -> None:
        entry = _minimal_entry(stage=stage)
        # validate_entry must not raise
        validate_entry(entry)

    def test_invalid_stage_raises(self) -> None:
        entry = _minimal_entry(stage="PUBLISH")
        with pytest.raises(ValueError, match="stage"):
            validate_entry(entry)

    def test_empty_stage_raises(self) -> None:
        entry = _minimal_entry(stage="")
        with pytest.raises(ValueError, match="stage"):
            validate_entry(entry)

    def test_lowercase_stage_raises(self) -> None:
        # Stage values must be upper-case exactly as defined
        entry = _minimal_entry(stage="ingest")
        with pytest.raises(ValueError, match="stage"):
            validate_entry(entry)

    def test_partial_stage_raises(self) -> None:
        entry = _minimal_entry(stage="INGES")
        with pytest.raises(ValueError, match="stage"):
            validate_entry(entry)

    def test_valid_stages_set_has_five_members(self) -> None:
        assert len(VALID_STAGES) == 5

    def test_valid_stages_matches_expected_values(self) -> None:
        assert VALID_STAGES == {"INGEST", "EXTRACT", "NORMALIZE", "VALIDATE", "UPSERT"}


# ---------------------------------------------------------------------------
# Unit tests — required field validation
# ---------------------------------------------------------------------------


class TestRequiredFields:
    """source_reference and reason must be non-empty strings."""

    def test_missing_source_reference_raises(self) -> None:
        entry = _minimal_entry(source_reference="")
        with pytest.raises(ValueError, match="source_reference"):
            validate_entry(entry)

    def test_whitespace_source_reference_raises(self) -> None:
        entry = _minimal_entry(source_reference="   ")
        with pytest.raises(ValueError, match="source_reference"):
            validate_entry(entry)

    def test_missing_reason_raises(self) -> None:
        entry = _minimal_entry(reason="")
        with pytest.raises(ValueError, match="reason"):
            validate_entry(entry)

    def test_whitespace_reason_raises(self) -> None:
        entry = _minimal_entry(reason="\t\n")
        with pytest.raises(ValueError, match="reason"):
            validate_entry(entry)

    def test_valid_entry_does_not_raise(self) -> None:
        entry = _minimal_entry()
        validate_entry(entry)  # must not raise


# ---------------------------------------------------------------------------
# Unit tests — timestamp auto-population
# ---------------------------------------------------------------------------


class TestTimestampAutoPopulation:
    """timestamp is filled in by log_error when not supplied by the caller."""

    def test_timestamp_none_gets_defaulted(self, monkeypatch) -> None:
        """Intercept the DB call to inspect the timestamp written."""
        captured = {}

        class _FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params):
                # timestamp is the 8th parameter (index 7)
                captured["timestamp"] = params[7]

            def fetchone(self):
                return (42,)

        class _FakeConn:
            def cursor(self):
                return _FakeCursor()

            def commit(self):
                pass

            def close(self):
                pass

        entry = _minimal_entry(timestamp=None)
        log_error(entry, conn=_FakeConn())

        ts = captured["timestamp"]
        assert ts is not None, "timestamp should have been auto-populated"
        # Must look like an ISO 8601 UTC string (ends with Z)
        assert ts.endswith("Z"), f"Expected UTC 'Z' suffix, got: {ts!r}"
        # Basic format check: YYYY-MM-DDTHH:MM:SS
        assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", ts), (
            f"Timestamp doesn't match ISO 8601 pattern: {ts!r}"
        )

    def test_explicit_timestamp_preserved(self, monkeypatch) -> None:
        """When the caller supplies a timestamp it must not be overwritten."""
        captured = {}

        class _FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params):
                captured["timestamp"] = params[7]

            def fetchone(self):
                return (99,)

        class _FakeConn:
            def cursor(self):
                return _FakeCursor()

            def commit(self):
                pass

            def close(self):
                pass

        supplied_ts = "2024-01-15T10:30:00.000000Z"
        entry = _minimal_entry(timestamp=supplied_ts)
        log_error(entry, conn=_FakeConn())

        assert captured["timestamp"] == supplied_ts


# ---------------------------------------------------------------------------
# Unit tests — log_error return value and DB interaction
# ---------------------------------------------------------------------------


class TestLogErrorReturnValue:
    """log_error must return the DB-assigned id."""

    def test_returns_assigned_id(self) -> None:
        class _FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params):
                pass

            def fetchone(self):
                return (1234,)

        class _FakeConn:
            def cursor(self):
                return _FakeCursor()

            def commit(self):
                pass

            def close(self):
                pass

        entry = _minimal_entry()
        result = log_error(entry, conn=_FakeConn())
        assert result == 1234


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(stage=_valid_stage, source=_safe_text, reason=_safe_text)
def test_all_valid_stages_accepted(stage: str, source: str, reason: str) -> None:
    """Property: every value in VALID_STAGES passes validate_entry without error.

    Validates: Requirements 6.1, 6.2
    """
    entry = ErrorLogEntry(source_reference=source, stage=stage, reason=reason)
    # Must not raise
    validate_entry(entry)


@settings(max_examples=100)
@given(stage=_invalid_stage, source=_safe_text, reason=_safe_text)
def test_invalid_stages_always_rejected(stage: str, source: str, reason: str) -> None:
    """Property: any stage string outside VALID_STAGES raises ValueError.

    Validates: Requirements 6.1, 6.2
    """
    entry = ErrorLogEntry(source_reference=source, stage=stage, reason=reason)
    with pytest.raises(ValueError):
        validate_entry(entry)


# ---------------------------------------------------------------------------
# Integration test (requires live DB via DATABASE_URL)
# ---------------------------------------------------------------------------

_DATABASE_URL = os.environ.get("DATABASE_URL")


@pytest.mark.integration
@pytest.mark.skipif(
    not _DATABASE_URL,
    reason="DATABASE_URL not set — skipping live DB integration test",
)
def test_log_error_inserts_row_and_returns_id() -> None:
    """Insert a real row into error_log and verify the returned id is positive."""
    import psycopg2

    conn = psycopg2.connect(_DATABASE_URL)
    try:
        entry = ErrorLogEntry(
            source_reference="integration-test-source",
            stage="VALIDATE",
            reason="integration test — required field missing",
            question_id=None,
            field_name="difficulty",
            invalid_value="VERY_HARD",
        )
        row_id = log_error(entry, conn=conn)
        conn.commit()
        assert isinstance(row_id, int)
        assert row_id > 0

        # Verify the row is actually in the table
        with conn.cursor() as cur:
            cur.execute("SELECT stage, reason FROM error_log WHERE id = %s", (row_id,))
            row = cur.fetchone()
        assert row is not None
        assert row[0] == "VALIDATE"
        assert row[1] == "integration test — required field missing"

        # Clean up the test row
        with conn.cursor() as cur:
            cur.execute("DELETE FROM error_log WHERE id = %s", (row_id,))
        conn.commit()
    finally:
        conn.close()
