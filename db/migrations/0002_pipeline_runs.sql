-- =============================================================================
-- Migration: 0002_pipeline_runs
-- Description: Persist one Run Summary Report per pipeline run. Referenced by
--              the Orchestrator (Task 14.3). Stage metrics are kept as JSONB so
--              the report shape can evolve without a schema change.
-- =============================================================================

CREATE TABLE pipeline_runs (
    run_id           UUID          NOT NULL,
    board_id         VARCHAR(50)   NOT NULL,
    grade            VARCHAR(20)   NOT NULL,
    subject          VARCHAR(100)  NOT NULL,
    language         VARCHAR(20)   NOT NULL,
    source_reference VARCHAR(500)  NOT NULL,
    started_at       TIMESTAMPTZ   NOT NULL,
    completed_at     TIMESTAMPTZ   NOT NULL,

    -- Stage metrics
    chunks_produced   INTEGER      NOT NULL DEFAULT 0,
    drafts_produced   INTEGER      NOT NULL DEFAULT 0,
    rows_passed       INTEGER      NOT NULL DEFAULT 0,
    rows_rejected     INTEGER      NOT NULL DEFAULT 0,
    inserted          INTEGER      NOT NULL DEFAULT 0,
    updated           INTEGER      NOT NULL DEFAULT 0,
    skipped_approved  INTEGER      NOT NULL DEFAULT 0,
    total_errors      INTEGER      NOT NULL DEFAULT 0,

    -- Full report document (superset of the columns above)
    report           JSONB         NOT NULL,

    created_at       TIMESTAMPTZ   NOT NULL DEFAULT NOW(),

    CONSTRAINT pipeline_runs_pkey PRIMARY KEY (run_id)
);

-- Look up all runs for a given textbook edition
CREATE INDEX idx_pipeline_runs_source ON pipeline_runs (source_reference);
