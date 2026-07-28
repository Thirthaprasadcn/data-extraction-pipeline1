"""
pipeline/store.py
-----------------
Persistence abstraction for the ``questions`` table.

The Upserter, Gate and Orphan Detector operate against the :class:`QuestionStore`
interface rather than raw SQL. Two implementations are provided:

  * :class:`InMemoryQuestionStore` — a dict-backed store used by unit and
    property tests, so the full pipeline runs with no external database.
  * :class:`PostgresQuestionStore` — a psycopg2-backed store used in production
    and in integration tests (when ``DATABASE_URL`` is configured).

Both implementations honour the same invariants the DB schema encodes:
the ``question_id`` primary key, the ``validation_status`` state machine, and
the ``curriculum_status`` flag.

Requirements: 4.x, 5.x, 8.x, 9.1, 9.4
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol

from pipeline.contracts import ValidatedRow

# Columns that carry question content (everything except identity, the review
# stamp, and the curriculum-audit flag). An UPDATE from the Upserter overwrites
# these; it never touches validation_status / validated_at / validated_by.
CONTENT_FIELDS = (
    "board_id",
    "grade",
    "subject",
    "language",
    "curriculum_id",
    "unit",
    "topic",
    "question_type",
    "question_text_en",
    "options",
    "correct_answer",
    "marks",
    "difficulty",
    "cognitive_level",
    "riasec_tag",
    "answer_explanation_en",
    "easy_explanation",
    "memory_tip",
    "common_mistakes",
    "source",
    "source_reference",
)


def record_from_validated(row: ValidatedRow) -> Dict[str, Any]:
    """Convert a :class:`ValidatedRow` to a plain dict record for storage."""
    return asdict(row)


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


class QuestionStore(Protocol):
    """Interface the DB-touching stages depend on."""

    def get(self, question_id: str) -> Optional[Dict[str, Any]]:
        ...

    def insert(self, record: Dict[str, Any]) -> None:
        ...

    def update_content(self, question_id: str, record: Dict[str, Any]) -> None:
        ...

    def count(self) -> int:
        ...

    def list_pending(self, board_id: str, grade: str, subject: str) -> List[Dict[str, Any]]:
        ...

    def list_approved(self) -> List[Dict[str, Any]]:
        ...

    def transition_status(
        self,
        question_id: str,
        to_status: str,
        validated_at: str,
        validated_by: str,
        edited_content: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Move a row from PENDING to *to_status*. Returns True iff it changed."""
        ...

    def set_curriculum_status(self, question_id: str, status: str) -> None:
        ...

    def curriculum_ids(self) -> set:
        ...


# ---------------------------------------------------------------------------
# In-memory implementation
# ---------------------------------------------------------------------------


class InMemoryQuestionStore:
    """Dict-backed :class:`QuestionStore` for tests and local runs.

    Args:
        curriculum_ids: Optional iterable of curriculum_id values considered to
                        exist in the current ``curriculum_master`` (used by the
                        Orphan Detector). Defaults to an empty set.
    """

    def __init__(self, curriculum_ids: Optional[set] = None) -> None:
        self._rows: Dict[str, Dict[str, Any]] = {}
        self._curriculum_ids: set = set(curriculum_ids or set())

    # -- basic access ------------------------------------------------------
    def get(self, question_id: str) -> Optional[Dict[str, Any]]:
        row = self._rows.get(question_id)
        return dict(row) if row is not None else None

    def insert(self, record: Dict[str, Any]) -> None:
        qid = record["question_id"]
        stored = dict(record)
        stored.setdefault("curriculum_status", "ACTIVE")
        stored["created_at"] = _now_iso()
        stored["updated_at"] = stored["created_at"]
        self._rows[qid] = stored

    def update_content(self, question_id: str, record: Dict[str, Any]) -> None:
        existing = self._rows[question_id]
        for col in CONTENT_FIELDS:
            if col in record:
                existing[col] = record[col]
        existing["updated_at"] = _now_iso()

    def count(self) -> int:
        return len(self._rows)

    # -- gate queries ------------------------------------------------------
    def list_pending(self, board_id: str, grade: str, subject: str) -> List[Dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows.values()
            if r.get("validation_status") == "PENDING"
            and r.get("board_id") == board_id
            and r.get("grade") == grade
            and r.get("subject") == subject
        ]

    def list_approved(self) -> List[Dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows.values()
            if r.get("validation_status") == "APPROVED"
        ]

    # -- state machine -----------------------------------------------------
    def transition_status(
        self,
        question_id: str,
        to_status: str,
        validated_at: str,
        validated_by: str,
        edited_content: Optional[Dict[str, Any]] = None,
    ) -> bool:
        row = self._rows.get(question_id)
        if row is None:
            return False
        if row.get("validation_status") != "PENDING":
            return False  # only PENDING is a legal source state
        if edited_content:
            for col in CONTENT_FIELDS:
                if col in edited_content:
                    row[col] = edited_content[col]
        row["validation_status"] = to_status
        row["validated_at"] = validated_at
        row["validated_by"] = validated_by
        row["updated_at"] = _now_iso()
        return True

    # -- curriculum audit --------------------------------------------------
    def set_curriculum_status(self, question_id: str, status: str) -> None:
        self._rows[question_id]["curriculum_status"] = status
        self._rows[question_id]["updated_at"] = _now_iso()

    def curriculum_ids(self) -> set:
        return set(self._curriculum_ids)

    # -- test helpers ------------------------------------------------------
    def set_curriculum_ids(self, ids: set) -> None:
        self._curriculum_ids = set(ids)

    def seed_row(self, record: Dict[str, Any]) -> None:
        """Insert a fully-formed record verbatim (bypasses timestamp reset)."""
        stored = dict(record)
        stored.setdefault("curriculum_status", "ACTIVE")
        stored.setdefault("created_at", _now_iso())
        stored.setdefault("updated_at", stored["created_at"])
        self._rows[record["question_id"]] = stored


# ---------------------------------------------------------------------------
# Postgres implementation
# ---------------------------------------------------------------------------


class PostgresQuestionStore:
    """psycopg2-backed :class:`QuestionStore` for production / integration.

    The connection is owned by the caller (commit/rollback and close are the
    caller's responsibility) so several stages can share one transaction.
    ``options`` is stored as JSONB via :class:`psycopg2.extras.Json`.
    """

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def _json(self, value: Any) -> Any:
        from psycopg2.extras import Json  # lazy import

        return Json(value) if value is not None else None

    def get(self, question_id: str) -> Optional[Dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM questions WHERE question_id = %s", (question_id,)
            )
            row = cur.fetchone()
            if row is None:
                return None
            cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))

    def insert(self, record: Dict[str, Any]) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO questions (
                    question_id, board_id, grade, subject, language, curriculum_id,
                    unit, topic, question_type, question_text_en, options,
                    correct_answer, marks, difficulty, cognitive_level, riasec_tag,
                    answer_explanation_en, easy_explanation, memory_tip,
                    common_mistakes, source, source_reference, validation_status,
                    validated_at, validated_by, curriculum_status
                ) VALUES (
                    %(question_id)s, %(board_id)s, %(grade)s, %(subject)s,
                    %(language)s, %(curriculum_id)s, %(unit)s, %(topic)s,
                    %(question_type)s, %(question_text_en)s, %(options)s,
                    %(correct_answer)s, %(marks)s, %(difficulty)s,
                    %(cognitive_level)s, %(riasec_tag)s, %(answer_explanation_en)s,
                    %(easy_explanation)s, %(memory_tip)s, %(common_mistakes)s,
                    %(source)s, %(source_reference)s, %(validation_status)s,
                    %(validated_at)s, %(validated_by)s,
                    COALESCE(%(curriculum_status)s, 'ACTIVE')
                )
                """,
                {**record, "options": self._json(record.get("options"))},
            )

    def update_content(self, question_id: str, record: Dict[str, Any]) -> None:
        set_clause = ", ".join(f"{col} = %({col})s" for col in CONTENT_FIELDS)
        params = {col: record.get(col) for col in CONTENT_FIELDS}
        params["options"] = self._json(record.get("options"))
        params["question_id"] = question_id
        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE questions SET {set_clause}, updated_at = NOW() "
                f"WHERE question_id = %(question_id)s",
                params,
            )

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM questions")
            return int(cur.fetchone()[0])

    def list_pending(self, board_id: str, grade: str, subject: str) -> List[Dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM questions
                WHERE board_id = %s AND grade = %s AND subject = %s
                  AND validation_status = 'PENDING'
                """,
                (board_id, grade, subject),
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def list_approved(self) -> List[Dict[str, Any]]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT * FROM questions WHERE validation_status = 'APPROVED'")
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def transition_status(
        self,
        question_id: str,
        to_status: str,
        validated_at: str,
        validated_by: str,
        edited_content: Optional[Dict[str, Any]] = None,
    ) -> bool:
        # A single guarded UPDATE enforces the PENDING-only source state at the
        # persistence layer; rowcount tells us whether the transition applied.
        assignments = [
            "validation_status = %(to_status)s",
            "validated_at = %(validated_at)s",
            "validated_by = %(validated_by)s",
            "updated_at = NOW()",
        ]
        params: Dict[str, Any] = {
            "to_status": to_status,
            "validated_at": validated_at,
            "validated_by": validated_by,
            "question_id": question_id,
        }
        if edited_content:
            for col in CONTENT_FIELDS:
                if col in edited_content:
                    value = edited_content[col]
                    params[col] = self._json(value) if col == "options" else value
                    assignments.append(f"{col} = %({col})s")
        with self._conn.cursor() as cur:
            cur.execute(
                f"UPDATE questions SET {', '.join(assignments)} "
                f"WHERE question_id = %(question_id)s "
                f"AND validation_status = 'PENDING'",
                params,
            )
            return cur.rowcount == 1

    def set_curriculum_status(self, question_id: str, status: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                "UPDATE questions SET curriculum_status = %s, updated_at = NOW() "
                "WHERE question_id = %s",
                (status, question_id),
            )

    def curriculum_ids(self) -> set:
        with self._conn.cursor() as cur:
            cur.execute("SELECT curriculum_id FROM curriculum_master WHERE is_active = TRUE")
            return {r[0] for r in cur.fetchall()}
