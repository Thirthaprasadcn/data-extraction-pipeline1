"""
pipeline/gate.py
----------------
Gate stage — the boundary between automated processing and human judgment.

Enforces the ``validation_status`` state machine: only ``PENDING → APPROVED``
and ``PENDING → REJECTED`` are legal. Every other transition is rejected with a
:class:`GateError`, leaving the row unchanged. On a legal transition the Gate
stamps ``validated_at`` and ``validated_by`` from the review action (for both
APPROVE and REJECT). Optional pre-approval content edits are honoured only while
the row is still PENDING.

The state-machine guard lives in the persistence layer (a guarded UPDATE that
only fires from PENDING, backed by the DB CHECK constraint) so it holds even if
the application layer is bypassed.

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pipeline.store import QuestionStore


class GateError(Enum):
    """Reasons a review action can be rejected."""

    NOT_FOUND = "NOT_FOUND"
    ALREADY_APPROVED = "ALREADY_APPROVED"
    ALREADY_REJECTED = "ALREADY_REJECTED"
    INVALID_ACTION = "INVALID_ACTION"
    INVALID_TRANSITION = "INVALID_TRANSITION"
    EDIT_NOT_ALLOWED = "EDIT_NOT_ALLOWED"


@dataclass
class ReviewAction:
    """A reviewer's decision on a single question.

    Args:
        question_id:    The row to act on.
        action:         ``"APPROVE"`` or ``"REJECT"``.
        reviewer_id:    Identity stamped into ``validated_by``.
        reviewed_at:    ISO 8601 timestamp stamped into ``validated_at``.
        edited_content: Optional content overrides applied before approval; only
                        permitted while the row is PENDING.
    """

    question_id: str
    action: str
    reviewer_id: str
    reviewed_at: str
    edited_content: Optional[Dict[str, Any]] = field(default=None)


@dataclass
class Result:
    """A tiny Result type: ``ok`` xor ``error``."""

    ok: bool
    error: Optional[GateError] = None

    @staticmethod
    def success() -> "Result":
        return Result(ok=True, error=None)

    @staticmethod
    def failure(err: GateError) -> "Result":
        return Result(ok=False, error=err)


_ACTION_TO_STATUS = {"APPROVE": "APPROVED", "REJECT": "REJECTED"}


def apply_review_action(action: ReviewAction, store: QuestionStore) -> Result:
    """Apply a review action under state-machine enforcement.

    Args:
        action: The reviewer's decision.
        store:  The :class:`QuestionStore` holding the row.

    Returns:
        :meth:`Result.success` when the transition applied, otherwise
        :meth:`Result.failure` with the specific :class:`GateError`. The row is
        left unchanged on every failure path.
    """
    if action.action not in _ACTION_TO_STATUS:
        return Result.failure(GateError.INVALID_ACTION)

    existing = store.get(action.question_id)
    if existing is None:
        return Result.failure(GateError.NOT_FOUND)

    current = existing.get("validation_status")
    if current == "APPROVED":
        return Result.failure(GateError.ALREADY_APPROVED)
    if current == "REJECTED":
        return Result.failure(GateError.ALREADY_REJECTED)
    if current != "PENDING":
        return Result.failure(GateError.INVALID_TRANSITION)

    # edited_content is only valid on a PENDING row (guaranteed here).
    to_status = _ACTION_TO_STATUS[action.action]
    changed = store.transition_status(
        action.question_id,
        to_status,
        action.reviewed_at,
        action.reviewer_id,
        edited_content=action.edited_content,
    )
    if not changed:
        # Lost a race — the row left PENDING between our read and write.
        return Result.failure(GateError.INVALID_TRANSITION)
    return Result.success()


def get_pending_batch(
    board: str,
    grade: str,
    subject: str,
    store: QuestionStore,
) -> List[Dict[str, Any]]:
    """Return all PENDING rows for the given ``(board, grade, subject)`` partition.

    Args:
        board:   Board identifier.
        grade:   Grade identifier.
        subject: Subject name.
        store:   The :class:`QuestionStore` to query.

    Returns:
        A list of row dicts, each with ``validation_status == "PENDING"``.
    """
    return store.list_pending(board, grade, subject)
