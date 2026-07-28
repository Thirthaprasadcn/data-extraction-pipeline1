"""
pipeline/upserter.py
--------------------
Upserter stage — idempotent writes to the ``questions`` table keyed on
``question_id``.

Per-row decision:
  * no existing row            → INSERT (new question).
  * existing row is APPROVED   → SKIP and count it (never overwrite reviewed
                                 content — the review gate is protected).
  * existing row is PENDING or
    REJECTED                   → UPDATE content fields.

Because ``question_id`` is deterministic, running the same batch twice leaves
the final row count unchanged (Property 2). ``batch_size`` is read from config;
no default is hardcoded here.

Requirements: 4.5, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from pipeline import config as pipeline_config
from pipeline.contracts import ValidatedRow
from pipeline.error_logger import ErrorLogEntry
from pipeline.store import QuestionStore, record_from_validated


@dataclass
class UpsertConfig:
    """Upserter configuration. ``batch_size`` must be supplied (no default)."""

    batch_size: int


@dataclass
class UpsertResult:
    """Outcome tallies for an upsert run."""

    inserted: int = 0
    updated: int = 0
    skipped: int = 0  # rows skipped because the existing row was APPROVED
    errors: List[ErrorLogEntry] = field(default_factory=list)


def load_upsert_config(config_path: Optional[str] = None) -> UpsertConfig:
    """Build an :class:`UpsertConfig` from the config files."""
    return UpsertConfig(batch_size=int(pipeline_config.upsert_config(config_path)["batch_size"]))


def _batched(rows: List[ValidatedRow], size: int):
    """Yield successive ``size``-length slices of *rows*."""
    step = max(1, int(size))
    for i in range(0, len(rows), step):
        yield rows[i : i + step]


def upsert(
    rows: List[ValidatedRow],
    config: UpsertConfig,
    store: QuestionStore,
) -> UpsertResult:
    """Idempotently upsert validated rows into the questions store.

    Args:
        rows:   The validated rows to persist.
        config: Upsert configuration (batch size).
        store:  The :class:`QuestionStore` implementation to write through.

    Returns:
        An :class:`UpsertResult` with inserted / updated / skipped counts and
        any :class:`ErrorLogEntry` objects raised during the run.
    """
    result = UpsertResult()

    for batch in _batched(rows, config.batch_size):
        for row in batch:
            record = record_from_validated(row)
            existing = store.get(row.question_id)

            if existing is None:
                store.insert(record)
                result.inserted += 1
            elif existing.get("validation_status") == "APPROVED":
                result.skipped += 1  # protected — never overwrite APPROVED
            else:
                store.update_content(row.question_id, record)
                result.updated += 1

    return result
