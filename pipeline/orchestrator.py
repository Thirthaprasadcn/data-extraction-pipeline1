"""
pipeline/orchestrator.py
------------------------
Pipeline Orchestrator — wire all stages and produce a Run Summary Report.

For one ``(board, grade, subject, language, source_reference)`` partition the
orchestrator runs:

    Ingester → Extractor (per chunk) → Normalizer (per draft)
             → Validator (per row) → Upserter (batched)

It accumulates stage metrics throughout the run, builds the Run Summary Report,
optionally persists it to the ``pipeline_runs`` table, and emits it as a single
JSON-lines record to stdout. No board / grade / subject / language value is
hardcoded; every value arrives through :class:`PipelineParams`.

Requirements: 6.3, 7.1, 7.2, 7.3, 7.4
"""

from __future__ import annotations

import json
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from pipeline.error_logger import ErrorLogEntry
from pipeline.extractor import ExtractorConfig, ExtractorRequest, extract
from pipeline.ingester import IngestParams, ingest
from pipeline.normalizer import normalize
from pipeline.store import QuestionStore
from pipeline.upserter import UpsertConfig, upsert
from pipeline.validator import validate


@dataclass
class PipelineParams:
    """All runtime inputs for one orchestrated pipeline run."""

    board: str
    grade: str
    subject: str
    language: str
    pdf_path: str
    source_reference: str
    author_fn: Callable[[str], str]
    extractor_config: ExtractorConfig
    upsert_config: UpsertConfig
    ocr_fn: Optional[Callable[[str], str]] = field(default=None)
    toc_override: Optional[List[str]] = field(default=None)


@dataclass
class StageMetrics:
    """Per-stage counters accumulated across a run."""

    chunks_produced: int = 0
    drafts_produced: int = 0
    rows_passed: int = 0
    rows_rejected: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_approved: int = 0
    total_errors: int = 0


@dataclass
class RunSummary:
    """The Run Summary Report returned (and persisted) for a run."""

    run_id: str
    params: Dict[str, str]
    started_at: str
    completed_at: str
    metrics: StageMetrics
    errors: List[ErrorLogEntry] = field(default_factory=list)

    def to_report_dict(self) -> Dict[str, Any]:
        """Return the JSON-serialisable Run Summary Report structure."""
        m = self.metrics
        return {
            "run_id": self.run_id,
            "params": self.params,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "stages": {
                "ingest": {"chunks_produced": m.chunks_produced},
                "extract": {"drafts_produced": m.drafts_produced},
                "validate": {
                    "rows_passed": m.rows_passed,
                    "rows_rejected": m.rows_rejected,
                },
                "upsert": {
                    "inserted": m.inserted,
                    "updated": m.updated,
                    "skipped_approved": m.skipped_approved,
                },
            },
            "total_errors_logged": m.total_errors,
        }


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _persist_run(summary: RunSummary, run_conn: Any) -> None:
    """Insert the Run Summary Report into ``pipeline_runs`` (best-effort)."""
    report = summary.to_report_dict()
    m = summary.metrics
    p = summary.params
    try:
        from psycopg2.extras import Json  # lazy import

        with run_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pipeline_runs (
                    run_id, board_id, grade, subject, language, source_reference,
                    started_at, completed_at, chunks_produced, drafts_produced,
                    rows_passed, rows_rejected, inserted, updated,
                    skipped_approved, total_errors, report
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    summary.run_id, p["board"], p["grade"], p["subject"],
                    p["language"], p["source_reference"], summary.started_at,
                    summary.completed_at, m.chunks_produced, m.drafts_produced,
                    m.rows_passed, m.rows_rejected, m.inserted, m.updated,
                    m.skipped_approved, m.total_errors, Json(report),
                ),
            )
        run_conn.commit()
    except Exception:
        pass  # persistence is best-effort; the report is still returned + logged


def run_pipeline(
    params: PipelineParams,
    store: QuestionStore,
    curriculum_conn: Optional[Any] = None,
    run_conn: Optional[Any] = None,
    config_path: Optional[str] = None,
    emit_stdout: bool = True,
) -> RunSummary:
    """Run the full pipeline for one partition and return the Run Summary Report.

    Args:
        params:          Runtime inputs (see :class:`PipelineParams`).
        store:           :class:`QuestionStore` the Upserter writes through.
        curriculum_conn: Connection used by the Ingester for ``curriculum_master``
                         lookups and INGEST-stage error logging. May be a stub in
                         tests; *None* means every heading is treated as unmatched.
        run_conn:        Connection used to persist the Run Summary Report to
                         ``pipeline_runs``. *None* skips DB persistence.
        config_path:     Optional explicit config directory override.
        emit_stdout:     When True, emit the report as a JSON line to stdout.

    Returns:
        The :class:`RunSummary` for this run.
    """
    run_id = str(uuid.uuid4())
    started_at = _now_iso()
    metrics = StageMetrics()
    all_errors: List[ErrorLogEntry] = []

    # ---- Stage 1: Ingest ------------------------------------------------
    ingest_params = IngestParams(
        pdf_path=params.pdf_path,
        board=params.board,
        grade=params.grade,
        subject=params.subject,
        language=params.language,
        source_reference=params.source_reference,
        ocr_fn=params.ocr_fn,
        conn=curriculum_conn,
        toc_override=params.toc_override,
    )
    ingest_result = ingest(ingest_params)
    chunks = ingest_result["chunks"]
    metrics.chunks_produced = len(chunks)
    all_errors.extend(ingest_result["errors"])

    # ---- Stage 2 + 3: Extract per chunk, Normalize per draft ------------
    normalized_rows = []
    for chunk in chunks:
        req = ExtractorRequest(
            chunk=chunk,
            config=params.extractor_config,
            author_fn=params.author_fn,
        )
        extract_result = extract(req, conn=curriculum_conn, config_path=config_path)
        drafts = extract_result["drafts"]
        metrics.drafts_produced += len(drafts)
        all_errors.extend(extract_result["errors"])
        for draft in drafts:
            normalized_rows.append(normalize(draft))

    # ---- Stage 4: Validate ---------------------------------------------
    validate_result = validate(normalized_rows, conn=curriculum_conn, config_path=config_path)
    validated_rows = validate_result["rows"]
    metrics.rows_passed = len(validated_rows)
    metrics.rows_rejected = len(normalized_rows) - len(validated_rows)
    all_errors.extend(validate_result["errors"])

    # ---- Stage 5: Upsert (batched) -------------------------------------
    upsert_result = upsert(validated_rows, params.upsert_config, store)
    metrics.inserted = upsert_result.inserted
    metrics.updated = upsert_result.updated
    metrics.skipped_approved = upsert_result.skipped
    all_errors.extend(upsert_result.errors)

    metrics.total_errors = len(all_errors)
    completed_at = _now_iso()

    summary = RunSummary(
        run_id=run_id,
        params={
            "board": params.board,
            "grade": params.grade,
            "subject": params.subject,
            "language": params.language,
            "source_reference": params.source_reference,
        },
        started_at=started_at,
        completed_at=completed_at,
        metrics=metrics,
        errors=all_errors,
    )

    if run_conn is not None:
        _persist_run(summary, run_conn)

    if emit_stdout:
        sys.stdout.write(json.dumps(summary.to_report_dict()) + "\n")

    return summary
