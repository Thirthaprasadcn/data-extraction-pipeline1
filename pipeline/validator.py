"""
pipeline/validator.py
---------------------
Validator stage — enforce schema rules before a row reaches the Gate.

A :class:`NormalizedRow` is accepted only if:
  1. Every required field (from config) is non-null and non-empty.
  2. ``difficulty``, ``cognitive_level`` and ``question_type`` are within their
     configured enum sets.
  3. The natural-key fields (``board_id``, ``grade``, ``subject``,
     ``source_reference``) contain no ``|`` character (the hash delimiter).

Every failing field produces exactly one :class:`ErrorLogEntry` (stage=VALIDATE)
and the row is dropped — nothing invalid passes downstream ("no silent drops").
Accepted rows become :class:`ValidatedRow` objects carrying ``PENDING`` status.

All enum sets and the required-field list are loaded from configuration, never
hardcoded here.

Requirements: 3.2, 3.4, 3.5, 3.6, 9.2, 9.3
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, List, Optional, Tuple

from pipeline import config
from pipeline.contracts import NormalizedRow, ValidatedRow
from pipeline.error_logger import ErrorLogEntry, log_error

# Enum fields validated against configured allowed sets.
_ENUM_FIELDS = ("difficulty", "cognitive_level", "question_type")


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string with a 'Z' suffix."""
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _is_missing(value: Any) -> bool:
    """Return True when *value* counts as null/empty for required-field checks.

    ``None`` is always missing. Strings are missing when blank after stripping.
    Numbers (including ``0`` / ``0.0``) are never missing. Empty collections are
    treated as missing.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _stringify(value: Any) -> str:
    """Best-effort string form of an invalid value for the error log."""
    return "" if value is None else str(value)


def validate_row(
    row: NormalizedRow,
    conn: Optional[Any] = None,
    config_path: Optional[str] = None,
) -> Tuple[Optional[ValidatedRow], List[ErrorLogEntry]]:
    """Validate a single :class:`NormalizedRow`.

    Args:
        row:         The normalized row to validate.
        conn:        Optional DB connection; when provided each error is also
                     persisted through :func:`log_error`. When *None* errors are
                     only returned (suitable for pure unit / property tests).
        config_path: Optional explicit config directory override.

    Returns:
        A tuple ``(validated_row, errors)``. ``validated_row`` is the accepted
        :class:`ValidatedRow` when the row passes every check, otherwise *None*.
        ``errors`` holds one :class:`ErrorLogEntry` per failing field.
    """
    required = config.required_fields(config_path)
    no_pipe_fields = config.natural_key_no_pipe_fields(config_path)

    row_dict = asdict(row)
    errors: List[ErrorLogEntry] = []
    timestamp = _now_iso()

    def _emit(field_name: str, invalid_value: Any, reason: str) -> None:
        errors.append(
            ErrorLogEntry(
                source_reference=row.source_reference or "UNKNOWN",
                stage="VALIDATE",
                question_id=row.question_id,
                reason=reason,
                field_name=field_name,
                invalid_value=_stringify(invalid_value),
                timestamp=timestamp,
            )
        )

    # 1. Required-field checks
    for field_name in required:
        if _is_missing(row_dict.get(field_name)):
            _emit(field_name, row_dict.get(field_name), "REQUIRED_FIELD_MISSING")

    # 2. Enum checks (only when the value is present)
    for field_name in _ENUM_FIELDS:
        value = row_dict.get(field_name)
        if _is_missing(value):
            continue  # already reported by required-field check if required
        allowed = config.allowed_enum(field_name, config_path)
        if value not in allowed:
            _emit(field_name, value, "INVALID_ENUM")

    # 3. Pipe-free natural-key checks
    for field_name in no_pipe_fields:
        value = row_dict.get(field_name)
        if isinstance(value, str) and "|" in value:
            _emit(field_name, value, "PIPE_CHARACTER_FORBIDDEN")

    if errors:
        if conn is not None:
            for entry in errors:
                try:
                    log_error(entry, conn=conn)
                except Exception:
                    pass  # best-effort persistence; never abort validation
        return None, errors

    validated = ValidatedRow(**row_dict)
    return validated, []


def validate(
    rows: List[NormalizedRow],
    conn: Optional[Any] = None,
    config_path: Optional[str] = None,
) -> dict:
    """Validate a batch of normalized rows.

    Args:
        rows:        The normalized rows to validate.
        conn:        Optional DB connection (see :func:`validate_row`).
        config_path: Optional explicit config directory override.

    Returns:
        A dict with:
          - ``"rows"``   — list of accepted :class:`ValidatedRow` objects.
          - ``"errors"`` — flat list of :class:`ErrorLogEntry` for all failures.
    """
    accepted: List[ValidatedRow] = []
    all_errors: List[ErrorLogEntry] = []
    for row in rows:
        validated, errors = validate_row(row, conn=conn, config_path=config_path)
        if validated is not None:
            accepted.append(validated)
        all_errors.extend(errors)
    return {"rows": accepted, "errors": all_errors}
