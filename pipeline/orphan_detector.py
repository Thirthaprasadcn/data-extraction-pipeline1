"""
pipeline/orphan_detector.py
---------------------------
Orphan Detector — curriculum audit pass.

After ``curriculum_master`` changes, APPROVED questions whose ``curriculum_id``
no longer exists in the current master are "orphans". For each such question the
detector sets ``curriculum_status = 'ORPHAN'`` (a flag only — ``validation_status``
and every content field are left untouched) and adds it to the returned report
for reviewer disposition.

Requirements: 8.1, 8.2, 8.3, 8.4
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List

from pipeline.store import QuestionStore

_ORPHAN_REASON = "curriculum_id not found in current curriculum_master"


@dataclass
class OrphanReport:
    """One detached-question entry in the orphan report."""

    question_id: str
    source_reference: str
    curriculum_id: str
    reason: str
    detected_at: str


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def run_curriculum_audit(store: QuestionStore) -> List[OrphanReport]:
    """Flag APPROVED questions whose curriculum_id is no longer in the master.

    Args:
        store: The :class:`QuestionStore` to audit.

    Returns:
        A list of :class:`OrphanReport` entries, one per detached question. Each
        such question is also updated in-place to ``curriculum_status = 'ORPHAN'``
        without any change to ``validation_status`` or content.
    """
    valid_ids = store.curriculum_ids()
    reports: List[OrphanReport] = []
    detected_at = _now_iso()

    for row in store.list_approved():
        if row.get("curriculum_id") not in valid_ids:
            store.set_curriculum_status(row["question_id"], "ORPHAN")
            reports.append(
                OrphanReport(
                    question_id=row["question_id"],
                    source_reference=row.get("source_reference", ""),
                    curriculum_id=row.get("curriculum_id", ""),
                    reason=_ORPHAN_REASON,
                    detected_at=detected_at,
                )
            )

    return reports
