"""
pipeline/test_gate.py
---------------------
Unit and property-based tests for pipeline.gate.

Covers:
- applyReviewAction state-machine enforcement (Task 11.1)
- getPendingBatch query (Task 11.2)
- Optional pre-approval content edit (Task 11.3)
- P5: Validation status state machine integrity (Task 11.4)
- P11: Review action stamps reviewer identity and timestamp (Task 11.5)

Feature: odee-content-extraction-pipeline
Validates: Requirements 4.1-4.7
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.gate import GateError, ReviewAction, apply_review_action, get_pending_batch
from pipeline.store import InMemoryQuestionStore, record_from_validated
from pipeline.test_upserter import _make_row


def _seed(store, qid, status="PENDING", **overrides):
    rec = record_from_validated(_make_row(qid, **overrides))
    rec["validation_status"] = status
    if status in ("APPROVED", "REJECTED"):
        rec["validated_at"] = "2026-01-01T00:00:00Z"
        rec["validated_by"] = "prior-reviewer"
    store.seed_row(rec)


# ---------------------------------------------------------------------------
# applyReviewAction (Task 11.1)
# ---------------------------------------------------------------------------


class TestApplyReviewAction:
    def test_approve_pending_succeeds_and_stamps(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1")
        r = apply_review_action(
            ReviewAction("q1", "APPROVE", "rev-1", "2026-07-21T10:00:00Z"), store
        )
        assert r.ok
        row = store.get("q1")
        assert row["validation_status"] == "APPROVED"
        assert row["validated_by"] == "rev-1"
        assert row["validated_at"] == "2026-07-21T10:00:00Z"

    def test_reject_pending_succeeds_and_stamps(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1")
        r = apply_review_action(
            ReviewAction("q1", "REJECT", "rev-2", "2026-07-21T11:00:00Z"), store
        )
        assert r.ok
        row = store.get("q1")
        assert row["validation_status"] == "REJECTED"
        assert row["validated_by"] == "rev-2"

    def test_reapprove_approved_fails_unchanged(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1", status="APPROVED")
        before = dict(store.get("q1"))
        r = apply_review_action(
            ReviewAction("q1", "APPROVE", "rev-3", "2026-07-21T12:00:00Z"), store
        )
        assert not r.ok
        assert r.error == GateError.ALREADY_APPROVED
        assert store.get("q1") == before

    def test_action_on_rejected_fails(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1", status="REJECTED")
        r = apply_review_action(
            ReviewAction("q1", "APPROVE", "rev", "2026-07-21T12:00:00Z"), store
        )
        assert not r.ok
        assert r.error == GateError.ALREADY_REJECTED

    def test_unknown_question_not_found(self):
        store = InMemoryQuestionStore()
        r = apply_review_action(
            ReviewAction("nope", "APPROVE", "rev", "2026-07-21T12:00:00Z"), store
        )
        assert r.error == GateError.NOT_FOUND

    def test_invalid_action_rejected(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1")
        r = apply_review_action(
            ReviewAction("q1", "DELETE", "rev", "2026-07-21T12:00:00Z"), store
        )
        assert r.error == GateError.INVALID_ACTION


# ---------------------------------------------------------------------------
# getPendingBatch (Task 11.2)
# ---------------------------------------------------------------------------


class TestGetPendingBatch:
    def test_returns_only_pending_in_partition(self):
        store = InMemoryQuestionStore()
        _seed(store, "p1", status="PENDING")
        _seed(store, "p2", status="PENDING")
        _seed(store, "a1", status="APPROVED")
        _seed(store, "other", status="PENDING", board_id="OTHER")

        batch = get_pending_batch("CBSE", "10", "Math", store)
        ids = {r["question_id"] for r in batch}
        assert ids == {"p1", "p2"}

    def test_empty_when_no_pending(self):
        store = InMemoryQuestionStore()
        _seed(store, "a1", status="APPROVED")
        assert get_pending_batch("CBSE", "10", "Math", store) == []


# ---------------------------------------------------------------------------
# Pre-approval content edit (Task 11.3)
# ---------------------------------------------------------------------------


class TestPreApprovalEdit:
    def test_edit_applied_on_pending_approve(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1", correct_answer="OLD")
        r = apply_review_action(
            ReviewAction("q1", "APPROVE", "rev", "2026-07-21T10:00:00Z",
                         edited_content={"correct_answer": "NEW"}),
            store,
        )
        assert r.ok
        assert store.get("q1")["correct_answer"] == "NEW"

    def test_edit_rejected_on_approved_row(self):
        store = InMemoryQuestionStore()
        _seed(store, "q1", status="APPROVED", correct_answer="LOCKED")
        r = apply_review_action(
            ReviewAction("q1", "APPROVE", "rev", "2026-07-21T10:00:00Z",
                         edited_content={"correct_answer": "HACK"}),
            store,
        )
        assert not r.ok
        assert store.get("q1")["correct_answer"] == "LOCKED"


# ---------------------------------------------------------------------------
# P5: State machine integrity (Task 11.4)
# ---------------------------------------------------------------------------

_STATUSES = ["PENDING", "APPROVED", "REJECTED"]
_ACTIONS = ["APPROVE", "REJECT"]


@settings(max_examples=100)
@given(
    from_status=st.sampled_from(_STATUSES),
    action=st.sampled_from(_ACTIONS),
    reviewer=st.text(min_size=1, max_size=20).filter(lambda s: s.strip()),
)
def test_p5_state_machine_integrity(from_status: str, action: str, reviewer: str):
    """Property 5: only PENDING→APPROVED and PENDING→REJECTED succeed; every
    other transition is rejected and leaves the row unchanged.

    Feature: odee-content-extraction-pipeline, Property 5: Validation Status State Machine Integrity
    Validates: Requirements 4.4
    """
    store = InMemoryQuestionStore()
    _seed(store, "q1", status=from_status)
    before = dict(store.get("q1"))

    r = apply_review_action(
        ReviewAction("q1", action, reviewer, "2026-07-21T10:00:00Z"), store
    )

    if from_status == "PENDING":
        assert r.ok
        expected = "APPROVED" if action == "APPROVE" else "REJECTED"
        assert store.get("q1")["validation_status"] == expected
    else:
        assert not r.ok, f"transition {from_status} via {action} must fail"
        assert store.get("q1") == before, "failed transition must not mutate the row"


# ---------------------------------------------------------------------------
# P11: Review action stamps reviewer + timestamp (Task 11.5)
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(
    action=st.sampled_from(_ACTIONS),
    reviewer=st.text(min_size=1, max_size=30).filter(lambda s: s.strip()),
    ts=st.integers(min_value=0, max_value=10**9),
)
def test_p11_review_stamps_identity_and_timestamp(action: str, reviewer: str, ts: int):
    """Property 11: applying APPROVE or REJECT to a PENDING question sets
    validated_at (non-null) and validated_by (the supplied reviewer) for both.

    Feature: odee-content-extraction-pipeline, Property 11: Review Action Stamps Reviewer Identity and Timestamp
    Validates: Requirements 4.2, 4.3
    """
    reviewed_at = f"2026-07-21T00:00:{ts % 60:02d}Z"
    store = InMemoryQuestionStore()
    _seed(store, "q1", status="PENDING")

    r = apply_review_action(ReviewAction("q1", action, reviewer, reviewed_at), store)
    assert r.ok
    row = store.get("q1")
    assert row["validated_at"] is not None and row["validated_at"] == reviewed_at
    assert row["validated_by"] == reviewer
