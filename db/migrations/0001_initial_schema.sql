-- =============================================================================
-- Migration: 0001_initial_schema
-- Description: Create curriculum_master, questions, and error_log tables
--              with all constraints and indexes for the ODEE pipeline.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. curriculum_master
--    Authoritative curriculum reference. Must exist before questions because
--    questions.curriculum_id is a logical FK to this table.
-- -----------------------------------------------------------------------------
CREATE TABLE curriculum_master (
    curriculum_id   VARCHAR(100)  NOT NULL,
    board_id        VARCHAR(50)   NOT NULL,
    grade           VARCHAR(20)   NOT NULL,
    subject         VARCHAR(100)  NOT NULL,
    chapter_heading VARCHAR(500)  NOT NULL,   -- canonical heading used for ToC matching
    unit            VARCHAR(200),
    topic           VARCHAR(200),
    language        VARCHAR(20)   NOT NULL,
    is_active       BOOLEAN       NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW(),

    CONSTRAINT curriculum_master_pkey PRIMARY KEY (curriculum_id)
);

-- Partition lookup: resolve curriculum_id for a given (board, grade, subject, language)
CREATE INDEX idx_curriculum_partition
    ON curriculum_master (board_id, grade, subject, language);

-- ToC matching: look up a chapter heading within a (board, grade, subject)
CREATE INDEX idx_curriculum_heading
    ON curriculum_master (board_id, grade, subject, chapter_heading);


-- -----------------------------------------------------------------------------
-- 2. questions
--    Canonical question store. Every row conforms to the data contract.
--    validation_status drives the Gate workflow; curriculum_status tracks orphans.
-- -----------------------------------------------------------------------------
CREATE TABLE questions (
    -- Identity
    question_id             VARCHAR(64)   NOT NULL,   -- SHA-256 hex of natural key

    -- Curriculum dimensions
    board_id                VARCHAR(50)   NOT NULL,
    grade                   VARCHAR(20)   NOT NULL,
    subject                 VARCHAR(100)  NOT NULL,
    language                VARCHAR(20)   NOT NULL,   -- partition dimension for multi-language support
    curriculum_id           VARCHAR(100)  NOT NULL,   -- logical FK → curriculum_master
    unit                    VARCHAR(200),
    topic                   VARCHAR(200),

    -- Question content
    question_type           VARCHAR(50)   NOT NULL,   -- enum enforced by CHECK below
    question_text_en        TEXT          NOT NULL,
    options                 JSONB,                    -- array of option strings for MCQ
    correct_answer          TEXT          NOT NULL,
    marks                   DECIMAL(5,2)  NOT NULL,
    difficulty              VARCHAR(20)   NOT NULL,   -- enum enforced by CHECK below
    cognitive_level         VARCHAR(30)   NOT NULL,   -- enum enforced by CHECK below
    riasec_tag              VARCHAR(50),

    -- Explanatory content (optional)
    answer_explanation_en   TEXT,
    easy_explanation        TEXT,
    memory_tip              TEXT,
    common_mistakes         TEXT,

    -- Provenance
    source                  VARCHAR(200),
    source_reference        VARCHAR(500)  NOT NULL,   -- identifies the textbook edition/chapter

    -- Review Gate lifecycle
    validation_status       VARCHAR(20)   NOT NULL
                                DEFAULT 'PENDING'
                                CHECK (validation_status IN ('PENDING', 'APPROVED', 'REJECTED')),
    validated_at            TIMESTAMPTZ,
    validated_by            VARCHAR(200),

    -- Curriculum audit flag
    curriculum_status       VARCHAR(20)   NOT NULL
                                DEFAULT 'ACTIVE'
                                CHECK (curriculum_status IN ('ACTIVE', 'ORPHAN')),

    -- Row timestamps
    created_at              TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ   NOT NULL DEFAULT NOW(),

    CONSTRAINT questions_pkey PRIMARY KEY (question_id),

    -- Enum constraints
    CONSTRAINT chk_question_type
        CHECK (question_type IN ('MCQ', 'SHORT_ANSWER', 'LONG_ANSWER', 'TRUE_FALSE', 'FILL_IN_THE_BLANK')),

    CONSTRAINT chk_difficulty
        CHECK (difficulty IN ('EASY', 'MEDIUM', 'HARD')),

    CONSTRAINT chk_cognitive_level
        CHECK (cognitive_level IN ('REMEMBER', 'UNDERSTAND', 'APPLY', 'ANALYZE', 'EVALUATE', 'CREATE')),

    -- Gate state-machine: reviewed rows must carry reviewer identity and timestamp
    CONSTRAINT chk_review_stamp
        CHECK (
            validation_status = 'PENDING'
            OR (validation_status IN ('APPROVED', 'REJECTED')
                AND validated_at  IS NOT NULL
                AND validated_by  IS NOT NULL)
        ),

    -- Natural key fields must not contain the '|' delimiter used in question_id derivation
    CONSTRAINT chk_board_no_pipe        CHECK (board_id         NOT LIKE '%|%'),
    CONSTRAINT chk_grade_no_pipe        CHECK (grade            NOT LIKE '%|%'),
    CONSTRAINT chk_subject_no_pipe      CHECK (subject          NOT LIKE '%|%'),
    CONSTRAINT chk_source_ref_no_pipe   CHECK (source_reference NOT LIKE '%|%')
);

-- Gate batch query: fetch PENDING rows for a (board, grade, subject, language) partition
CREATE INDEX idx_questions_partition
    ON questions (board_id, grade, subject, language, validation_status);

-- Source traceability: look up all questions from a given textbook edition
CREATE INDEX idx_questions_source
    ON questions (source_reference);


-- -----------------------------------------------------------------------------
-- 3. error_log
--    Persistent record of every pipeline failure. Never deleted by the pipeline;
--    supports targeted re-processing queries by source_reference and stage.
-- -----------------------------------------------------------------------------
CREATE TABLE error_log (
    id               BIGSERIAL     NOT NULL,
    source_reference VARCHAR(500)  NOT NULL,
    stage            VARCHAR(20)   NOT NULL
                         CHECK (stage IN ('INGEST', 'EXTRACT', 'NORMALIZE', 'VALIDATE', 'UPSERT')),
    question_id      VARCHAR(64),              -- available at VALIDATE / UPSERT stages
    reason           TEXT          NOT NULL,
    raw_output       TEXT,                     -- raw LLM response at EXTRACT stage
    field_name       VARCHAR(100),             -- offending field at VALIDATE stage
    invalid_value    TEXT,                     -- offending value at VALIDATE stage
    timestamp        TIMESTAMPTZ   NOT NULL DEFAULT NOW(),

    CONSTRAINT error_log_pkey PRIMARY KEY (id)
);

-- Targeted re-processing: find all errors for a specific textbook edition
CREATE INDEX idx_error_log_source
    ON error_log (source_reference);

-- Targeted re-processing: find all errors at a specific pipeline stage
CREATE INDEX idx_error_log_stage
    ON error_log (stage);
