"""
pipeline/test_orphan_detector.py
--------------------------------
Unit and property-based tests for pipeline.orphan_detector.

Covers:
- Orphan detection + ORPHAN flag, content/status untouched (Task 13)
- P9: Orphan detection completeness (Task 13.1)

Feature: odee-content-extraction-pipeline
Validates: Requirements 8.1, 8.2, 8.3, 8.4
"""

from __future__ import annotations

import copy

from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.orphan_detector import run_curriculum_audit
from pipeline.store import InMemoryQuestionStore, record_from_validated
from pipeline.test_upserter import _make_row


def _seed_approved(store, qid, curriculum_id):
    rec = record_from_validated(_make_row(qid, curriculum_id=curriculum_id))
    rec["validation_status"] = "APPROVED"
    rec["validated_at"] = "2026-01-01T00:00:00Z"
    rec["validated_by"] = "reviewer"
    store.seed_row(rec)


class TestOrphanDetection:
    def test_detached_approved_marked_orphan(self):
        store = InMemoryQuestionStore(curriculum_ids={"C1"})
        _seed_approved(store, "q1", "C1")
        _seed_approved(store, "q2", "C_GONE")

        before_q2 = copy.deepcopy(store.get("q2"))
        reports = run_curriculum_audit(store)

        assert len(reports) == 1
        rep = reports[0]
        assert rep.question_id == "q2"
        assert rep.curriculum_id == "C_GONE"
        assert rep.source_reference
        assert "curriculum_master" in rep.reason
        # q2 marked orphan, content + validation_status untouched
        after_q2 = store.get("q2")
        assert after_q2["curriculum_status"] == "ORPHAN"
        assert after_q2["validation_status"] == "APPROVED"
        assert after_q2["correct_answer"] == before_q2["correct_answer"]
        # q1 remains active, not reported
        assert store.get("q1")["curriculum_status"] == "ACTIVE"

    def test_pending_row_not_audited(self):
        store = InMemoryQuestionStore(curriculum_ids=set())
        rec = record_from_validated(_make_row("p1", curriculum_id="C_GONE"))
        store.seed_row(rec)  # PENDING by default
        reports = run_curriculum_audit(store)
        assert reports == []  # only APPROVED rows are audited


@settings(max_examples=100)
@given(
    ids=st.lists(st.integers(min_value=0, max_value=20), min_size=1, max_size=15, unique=True),
    removed=st.sets(st.integers(min_value=0, max_value=20)),
)
def test_p9_orphan_detection_completeness(ids, removed):
    """Property 9: every APPROVED question whose curriculum_id was removed from
    the master appears in the report and is marked ORPHAN, with validation_status
    and content unchanged.

    Feature: odee-content-extraction-pipeline, Property 9: Orphan Detection Completeness
    Validates: Requirements 8.2, 8.3
    """
    remaining = {f"C{i}" for i in ids if i not in removed}
    store = InMemoryQuestionStore(curriculum_ids=remaining)

    originals = {}
    for i in ids:
        qid = f"q{i}"
        _seed_approved(store, qid, f"C{i}")
        originals[qid] = copy.deepcopy(store.get(qid))

    reports = run_curriculum_audit(store)
    reported_ids = {r.question_id for r in reports}

    expected_orphans = {f"q{i}" for i in ids if f"C{i}" not in remaining}
    assert reported_ids == expected_orphans

    for qid in expected_orphans:
        row = store.get(qid)
        assert row["curriculum_status"] == "ORPHAN"
        assert row["validation_status"] == "APPROVED"
        assert row["correct_answer"] == originals[qid]["correct_answer"]
        assert row["question_text_en"] == originals[qid]["question_text_en"]

    for qid in {f"q{i}" for i in ids} - expected_orphans:
        assert store.get(qid)["curriculum_status"] == "ACTIVE"
