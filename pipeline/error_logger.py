"""
pipeline/error_logger.py
------------------------
Uniform write interface for all pipeline stages.

Every stage that produces a failure calls log_error() with an ErrorLogEntry.
This module is the single authoritative place that writes to the error_log
table, ensuring the schema contract is enforced centrally.

Requirements: 6.1, 6.2
"""

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Optional

import psycopg2


# ---------------------------------------------------------------------------
# PipelineStage — used both as a type alias and for runtime validation
# ---------------------------------------------------------------------------

PipelineStage = Literal["INGEST", "EXTRACT", "NORMALIZE", "VALIDATE", "UPSERT"]

VALID_STAGES: frozenset[str] = frozenset(
    {"INGEST", "EXTRACT", "NORMALIZE", "VALIDATE", "UPSERT"}
)


# ---------------------------------------------------------------------------
# ErrorLogEntry dataclass
# ---------------------------------------------------------------------------


@dataclass
class ErrorLogEntry:
    """Represents a single row in the error_log table.

    Required fields (must be non-empty):
        source_reference: Identifies the textbook edition/chunk that failed.
        stage:            The pipeline stage where the failure occurred.
        reason:           Human-readable description of the failure.

    Optional fields:
        id:             Auto-generated BIGSERIAL; pass None to let the DB assign it.
        question_id:    Available at VALIDATE / UPSERT stages.
        raw_output:     Raw LLM response, captured at EXTRACT stage.
        field_name:     The offending field name, captured at VALIDATE stage.
        invalid_value:  The offending field value, captured at VALIDATE stage.
        timestamp:      ISO 8601 string; defaults to UTC now() when not supplied.
    """

    source_reference: str
    stage: PipelineStage
    reason: str
    id: Optional[int] = field(default=None)
    question_id: Optional[str] = field(default=None)
    raw_output: Optional[str] = field(default=None)
    field_name: Optional[str] = field(default=None)
    invalid_value: Optional[str] = field(default=None)
    timestamp: Optional[str] = field(default=None)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_entry(entry: ErrorLogEntry) -> None:
    """Raise ValueError if the entry violates the error_log contract.

    Checks:
    - source_reference must be a non-empty string.
    - stage must be one of the five recognised PipelineStage values.
    - reason must be a non-empty string.

    Args:
        entry: The ErrorLogEntry to validate.

    Raises:
        ValueError: If any required field is missing/empty or the stage is invalid.
    """
    if not entry.source_reference or not entry.source_reference.strip():
        raise ValueError(
            "ErrorLogEntry.source_reference must be a non-empty string; "
            f"got {entry.source_reference!r}"
        )

    if entry.stage not in VALID_STAGES:
        raise ValueError(
            f"ErrorLogEntry.stage must be one of {sorted(VALID_STAGES)}; "
            f"got {entry.stage!r}"
        )

    if not entry.reason or not entry.reason.strip():
        raise ValueError(
            "ErrorLogEntry.reason must be a non-empty string; "
            f"got {entry.reason!r}"
        )


# ---------------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------------


def log_error(entry: ErrorLogEntry, conn=None) -> int:
    """Validate and persist an ErrorLogEntry to the error_log table.

    If ``conn`` is None a new connection is opened using the ``DATABASE_URL``
    environment variable and closed after the insert.  Pass an existing
    psycopg2 connection (e.g. inside a transaction) to reuse it — in that
    case the caller is responsible for committing and closing.

    ``timestamp`` is defaulted to the current UTC time (ISO 8601 with trailing
    'Z') when the caller does not supply one.

    The database-assigned ``id`` (BIGSERIAL) is returned so callers can
    reference the new row without a follow-up query.

    Args:
        entry: The ErrorLogEntry to write.
        conn:  An open psycopg2 connection, or None to open a new one.

    Returns:
        The auto-generated integer id of the inserted error_log row.

    Raises:
        ValueError:  If the entry fails validation (see validate_entry).
        RuntimeError: If conn is None and DATABASE_URL is not set.
    """
    validate_entry(entry)

    # Default timestamp to UTC now when not provided
    timestamp = entry.timestamp
    if not timestamp:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"

    _own_conn = conn is None
    if _own_conn:
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL environment variable is not set; "
                "cannot open a database connection."
            )
        conn = psycopg2.connect(database_url)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO error_log
                    (source_reference, stage, question_id, reason,
                     raw_output, field_name, invalid_value, timestamp)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    entry.source_reference,
                    entry.stage,
                    entry.question_id,
                    entry.reason,
                    entry.raw_output,
                    entry.field_name,
                    entry.invalid_value,
                    timestamp,
                ),
            )
            row_id: int = cur.fetchone()[0]

        if _own_conn:
            conn.commit()

        return row_id
    finally:
        if _own_conn:
            conn.close()
