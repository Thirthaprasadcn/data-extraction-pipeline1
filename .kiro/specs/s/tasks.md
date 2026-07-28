# Implementation Plan: ODEE Content Extraction Pipeline

## Overview

Implement the five-stage, re-runnable content extraction pipeline in sequential layers. Each layer is independently testable before the next is wired in. The build sequence goes from the database foundation upward through identity, error capture, each processing stage, orchestration, and finally test coverage.

All implementation tasks assume the design document, requirements document, and this task list are available as context. Property-based tests use **fast-check** (TypeScript) or **hypothesis** (Python), matching whichever language is chosen for implementation.

---

## Tasks

- [x] 1. Database schema — create all three tables with constraints and indexes
  - Create migration file (or schema script) that defines the `questions` table with all columns, CHECK constraints (`validation_status IN ('PENDING','APPROVED','REJECTED')`, `curriculum_status IN ('ACTIVE','ORPHAN')`), and NOT NULL constraints listed in the data contract.
  - Create `error_log` table with all columns and CHECK constraint on `stage IN ('INGEST','EXTRACT','NORMALIZE','VALIDATE','UPSERT')`.
  - Create `curriculum_master` table with all columns, PRIMARY KEY, and NOT NULL constraints.
  - Add all six indexes: `idx_questions_partition`, `idx_questions_source`, `idx_error_log_source`, `idx_error_log_stage`, `idx_curriculum_partition`, `idx_curriculum_heading`.
  - Done when: migration runs without errors against a fresh database and all tables, constraints, and indexes are verifiable via schema inspection.
  - _Requirements: 9.1, 9.2, 9.3_

- [x] 2. question_id derivation — implement and expose the deterministic SHA-256 function
  - Implement `derive_question_id(board, grade, subject, source_reference, question_number)` that concatenates fields with `|` as delimiter, encodes as UTF-8, and returns the hex SHA-256 digest.
  - Export the function as the single canonical source of `question_id` generation; no other code path may compute `question_id` independently.
  - Done when: the function is callable from other modules and returns the same string for identical inputs.
  - _Requirements: 3.2, 5.1_

  - [x] 2.1 Write property test for question_id determinism (P1)
    - **Property 1: question_id Determinism** — for any `(board, grade, subject, source_reference, question_number)` tuple, calling `derive_question_id` twice returns the same value.
    - Generate random 5-tuples; assert `derive_question_id(t) === derive_question_id(t)` for every generated tuple (minimum 100 iterations).
    - **Validates: Requirements 3.2, 5.1**

- [x] 3. Error Logger — implement the uniform write interface for all pipeline stages
  - Implement `logError(entry: ErrorLogEntry): void` that validates the entry against the `ErrorLogEntry` interface (required fields: `source_reference`, `stage`, `reason`, `timestamp`) and writes it to the `error_log` table.
  - Enforce the `PipelineStage` enum at the interface boundary so a caller cannot pass an unrecognized stage value.
  - Auto-generate `id` and default `timestamp` to `now()` when the caller does not supply one.
  - Done when: all five stage values are accepted and non-stage values are rejected at compile/runtime.
  - _Requirements: 6.1, 6.2_

- [x] 4. Ingester — PDF ingestion, OCR fallback, ToC segmentation, curriculum mapping, and re-run replacement
  - [x] 4.1 Implement PDF text-layer detection and direct extraction
    - Probe the PDF for a machine-readable text layer; if present, extract text directly without invoking OCR.
    - _Requirements: 1.4_

  - [x] 4.2 Implement OCR fallback
    - When no machine-readable text layer is detected, invoke the configured OCR engine and produce a text representation before segmentation.
    - _Requirements: 1.5_

  - [x] 4.3 Implement ToC-based segmentation and curriculum_master mapping
    - Parse the textbook's printed table of contents to produce chapter/section boundaries.
    - For each heading, query `curriculum_master` with `(board, grade, subject, chapter_heading)` to resolve `curriculum_id`, `unit`, and `topic`.
    - If a heading cannot be matched, call `logError` with `stage=INGEST` containing the unmatched heading, `source_reference`, and timestamp; exclude that chapter from the output `Chunk` list.
    - Done when: matched chapters produce `Chunk` objects with populated `curriculum_id`, `unit`, and `topic`; unmatched chapters produce exactly one `Error_Log` entry each and no `Chunk`.
    - _Requirements: 1.1, 1.2, 1.3_

  - [x] 4.4 Implement re-run replacement (atomic delete + insert)
    - On ingestion, delete all existing chunks for the given `source_reference` within a transaction before inserting the new chunk set.
    - Done when: re-running with the same `source_reference` produces the same number of chunks as the first run with no duplicates.
    - _Requirements: 1.6_

  - [x] 4.5 Wire Ingester with runtime parameterization
    - Accept `board`, `grade`, `subject`, `language`, `pdfPath`, and `sourceReference` as runtime inputs; no board-, language-, or subject-specific logic may be hardcoded anywhere in the Ingester module.
    - Implement `ingest(params: IngestParams): { chunks: Chunk[]; errors: ErrorLogEntry[] }` as the exported interface.
    - Done when: passing different `(board, grade, subject, language)` values produces output carrying exactly those parameter values.
    - _Requirements: 1.7_

  - [x]* 4.6 Write property test for chunk replacement idempotency (P8)
    - **Property 8: Chunk Replacement Idempotency** — for any `source_reference`, running `ingest` twice with the same input produces a chunk set of identical size and content to the first run.
    - Use synthetic PDF metadata (no real PDF required); assert chunk count and chunk IDs are identical on second run.
    - **Validates: Requirements 1.6**

- [x] 5. Checkpoint — Ingester complete
  - Ensure `ingest` function is callable end-to-end against a synthetic one-chapter input, all chunks carry valid `curriculum_id`, and all unmatched headings appear in `error_log`. Ask the user if questions arise.

- [x] 6. Extractor — LLM interface, anti-hallucination prompt, retry-on-malformed, configurable params
  - [x] 6.1 Implement the Extractor interface and prompt rendering
    - Implement `extract(req: ExtractorRequest): { drafts: DraftQuestion[]; errors: ErrorLogEntry[] }`.
    - Load `promptTemplate` from configuration (not source code); render it with the chunk text and all four anti-hallucination clauses (grounding, evidence, refusal, format) as defined in the design.
    - Done when: prompt rendered for any chunk contains all four required clauses with no hardcoded board/subject values.
    - _Requirements: 2.1, 2.2, 2.5, 2.6_

  - [x] 6.2 Implement retry-on-malformed with Error_Log on exhaustion
    - After receiving an author response, validate it is syntactically valid JSON and its field names conform to the `DraftQuestion` contract.
    - If invalid, retry up to `maxRetries` (read from `ExtractorConfig`); on exhaustion call `logError` with `stage=EXTRACT`, `source_reference`, the raw output, and reason code `MALFORMED_OUTPUT`.
    - Done when: a simulated always-invalid author triggers exactly one `Error_Log` entry after `maxRetries` attempts and returns an empty drafts array.
    - _Requirements: 2.3, 2.4_

  - [x]* 6.3 Write property test for no-silent-drops at EXTRACT stage (P4 — EXTRACT portion)
    - **Property 4 (EXTRACT): No silent drops** — for any chunk where the author always returns malformed output, the Extractor produces zero drafts, exactly one `Error_Log` entry with `stage=EXTRACT` and `source_reference` populated, and passes nothing downstream.
    - **Validates: Requirements 2.4, 6.1, 6.2**

- [x] 7. Normalizer — pure field-mapping transform
  - Implement `normalize(draft: DraftQuestion): NormalizedRow` as a pure function with no I/O.
  - Map every `DraftQuestion` field to its corresponding `NormalizedRow` column as specified in the design data contract.
  - Call `derive_question_id` (from Task 2) to populate `question_id`.
  - Set `validation_status` to `"PENDING"`, `validated_at` to `null`, and `validated_by` to `null` on every output row.
  - Preserve `curriculum_id`, `unit`, and `topic` from the input draft unchanged.
  - Done when: `normalize(draft)` returns a `NormalizedRow` with all required fields populated and `validation_status === "PENDING"`.
  - _Requirements: 3.1, 3.7_

- [x] 8. Validator — required-field checks, enum validation, PENDING assignment, Error_Log on reject
  - [x] 8.1 Implement required-field validation
    - For each of the 13 required non-null fields listed in the design, check that the field is non-null and non-empty; on failure call `logError` with `stage=VALIDATE`, `question_id` (if derivable), `source_reference`, `field_name`, `invalid_value`, and timestamp.
    - Done when: a row with any required field null or empty produces exactly one `Error_Log` entry per failing field and does not pass downstream.
    - _Requirements: 3.5, 3.6, 9.2_

  - [x] 8.2 Implement enum validation for difficulty, cognitive_level, and question_type
    - Load allowed enum sets from configuration (not hardcoded); validate each field; reject rows with out-of-range values and call `logError` with the offending `field_name` and `invalid_value`.
    - Done when: a row with `difficulty = "VERY_HARD"` produces an `Error_Log` entry containing `field_name = "difficulty"` and `invalid_value = "VERY_HARD"`.
    - _Requirements: 3.4, 9.3_

  - [x] 8.3 Enforce `|`-free values in natural key fields
    - Reject any row where `board`, `grade`, `subject`, or `source_reference` contains the `|` character (used as the SHA-256 delimiter), logging the violation with `stage=VALIDATE`.
    - _Requirements: 3.2_

  - [x]* 8.4 Write property test for enum constraint enforcement (P7)
    - **Property 7: Enum Constraint Enforcement** — for any row where `difficulty`, `cognitive_level`, or `question_type` is outside the allowed set, the Validator rejects it and produces an `Error_Log` entry containing the offending field name and invalid value.
    - Generate rows with random out-of-range enum values; assert rejection + log entry with correct `field_name` and `invalid_value`.
    - **Validates: Requirements 3.4, 9.3**

  - [x]* 8.5 Write property test for no-silent-drops at VALIDATE stage (P4 — VALIDATE portion)
    - **Property 4 (VALIDATE): No silent drops** — for any row failing required-field or enum checks, exactly one `Error_Log` entry is written per failing field and the row does not appear downstream.
    - **Validates: Requirements 3.5, 3.6, 6.1, 6.2**

- [x] 9. Checkpoint — Normalizer + Validator complete
  - Run the Normalize → Validate chain against a synthetic set of draft questions (valid, missing required fields, bad enum values). Verify that only valid rows emerge and every invalid row has a corresponding `error_log` entry. Ask the user if questions arise.

- [x] 10. Upserter — idempotent upsert, APPROVED protection, batch config
  - [x] 10.1 Implement core upsert logic
    - Implement `upsert(rows: ValidatedRow[], config: UpsertConfig): UpsertResult`.
    - For each row: if no existing row matches `question_id` → INSERT; if existing row has `validation_status = APPROVED` → skip and increment `skipped` count; if existing row has `validation_status = PENDING` or `REJECTED` → UPDATE content.
    - Accept `batchSize` from `UpsertConfig`; no default may be hardcoded.
    - Done when: `UpsertResult` fields (`inserted`, `updated`, `skipped`, `errors`) are correctly populated for each case.
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.6_

  - [x]* 10.2 Write property test for upsert idempotency — row count (P2)
    - **Property 2: Upsert Idempotency — Row Count** — for any batch of validated rows, running the Upserter twice on the same batch produces the same final row count in the questions table as running it once.
    - Generate random sets of `ValidatedRow` objects; run upsert twice; assert `SELECT COUNT(*)` is identical after both runs.
    - **Validates: Requirements 5.5**

  - [x]* 10.3 Write property test for APPROVED rows never overwritten (P3)
    - **Property 3: APPROVED Rows Never Overwritten** — for any row in the questions table with `validation_status = APPROVED`, applying the Upserter with any incoming row sharing the same `question_id` leaves the existing row's `question_id`, content fields, `validation_status`, `validated_at`, and `validated_by` all unchanged.
    - Generate an APPROVED row, persist it, then upsert a modified incoming row with the same `question_id`; assert the DB row is byte-for-byte identical to the original.
    - **Validates: Requirements 4.5, 5.2**

  - [x]* 10.4 Write property test for round-trip data contract integrity (P6)
    - **Property 6: Round-Trip Data Contract Integrity** — for any draft question that passes Normalize → Validate → Upsert, the row read back from the `questions` table has field values identical to the `ValidatedRow` produced by the Validator.
    - Generate random valid `DraftQuestion` instances; pipe through the full chain; assert field equality between the `ValidatedRow` and the DB row on read-back.
    - **Validates: Requirements 9.4, 9.1**

- [x] 11. Gate — state machine enforcement at DB layer, reviewer stamping, batch query endpoint
  - [x] 11.1 Implement `applyReviewAction` with state machine enforcement
    - Implement `applyReviewAction(action: ReviewAction): Result<void, GateError>`.
    - Enforce valid transitions at the persistence layer (DB CHECK constraint + application guard): only `PENDING → APPROVED` and `PENDING → REJECTED` are permitted.
    - On `APPROVED` or `REJECTED` transition, set `validated_at` to `action.reviewedAt` and `validated_by` to `action.reviewerId`.
    - If the existing row is already `APPROVED`, return `GateError.ALREADY_APPROVED` and leave the row unchanged.
    - If the existing row is `REJECTED` or if any transition not on the state machine is attempted, return an appropriate `GateError` and leave the row unchanged.
    - Done when: all valid transitions succeed, all invalid transitions return errors without mutating the DB row.
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [x] 11.2 Implement `getPendingBatch` query endpoint
    - Implement `getPendingBatch(board, grade, subject): PendingQuestion[]` using the `idx_questions_partition` index.
    - Return only rows where `validation_status = PENDING` for the given `(board, grade, subject)` partition.
    - Done when: seeded test data with mixed statuses returns only PENDING rows for the correct partition.
    - _Requirements: 4.7_

  - [x] 11.3 Implement optional pre-approval content edit
    - Allow a reviewer to supply `editedContent` in a `ReviewAction` only when the row's current `validation_status` is `PENDING`; reject edits on APPROVED or REJECTED rows.
    - _Requirements: 4.6_

  - [x]* 11.4 Write property test for state machine integrity (P5)
    - **Property 5: Validation Status State Machine Integrity** — for any question row and any attempted `validation_status` transition, only `PENDING → APPROVED` and `PENDING → REJECTED` succeed; all other transitions are rejected with an error and leave the row unchanged.
    - Enumerate all `(from_status, to_status)` pairs via generator; assert only the two valid transitions succeed and all others return an error with the row unmodified.
    - **Validates: Requirements 4.4**

  - [x]* 11.5 Write property test for reviewer stamp on APPROVE and REJECT (P11)
    - **Property 11: Review Action Stamps Reviewer Identity and Timestamp** — for any PENDING question, when a reviewer applies APPROVE or REJECT, the resulting row has `validated_at` set to a non-null timestamp and `validated_by` set to the reviewer identity supplied in the action, for both transitions.
    - Generate random reviewer IDs and PENDING rows; apply both APPROVE and REJECT actions; assert `validated_at != null` and `validated_by === reviewerId` in both cases.
    - **Validates: Requirements 4.2, 4.3**

- [x] 12. Checkpoint — Upserter + Gate complete
  - Run end-to-end against synthetic data: Normalize → Validate → Upsert → Gate approve one row → Gate attempt to re-approve same row (must fail). Verify row counts and `error_log` contents. Ask the user if questions arise.

- [x] 13. Orphan Detector — curriculum audit pass, ORPHAN flag, orphan report
  - Implement `runCurriculumAudit(): OrphanReport[]`.
  - Query all rows with `validation_status = APPROVED` whose `curriculum_id` does not exist in the current `curriculum_master` (left-join query or equivalent).
  - For each such row, set `curriculum_status = 'ORPHAN'` (UPDATE — do NOT touch `validation_status` or any content field).
  - Populate an `OrphanReport` entry with `questionId`, `sourceReference`, `curriculumId`, and `reason = "curriculum_id not found in current curriculum_master"`.
  - Done when: a synthetic test with one APPROVED question whose `curriculum_id` is deleted from `curriculum_master` appears in the report with `curriculum_status = ORPHAN` and all content fields unchanged.
  - _Requirements: 8.1, 8.2, 8.3, 8.4_

  - [x]* 13.1 Write property test for orphan detection completeness (P9)
    - **Property 9: Orphan Detection Completeness** — for any set of APPROVED questions where some `curriculum_id` values have been removed from `curriculum_master`, every detached question appears in the orphan report with `question_id`, `source_reference`, `curriculum_id`, and `reason` populated, is marked `curriculum_status = ORPHAN`, and has its `validation_status` and all content fields unchanged.
    - Generate random approved question sets with randomly removed curriculum entries; assert completeness of the report and immutability of non-status fields.
    - **Validates: Requirements 8.2, 8.3**

- [x] 14. Pipeline Orchestrator — wire all stages, runtime params, run summary report
  - [x] 14.1 Implement the orchestrator entry point
    - Implement `runPipeline(params: { board, grade, subject, language, pdfPath, sourceReference, extractorConfig, upsertConfig })` that calls each stage in sequence: Ingester → Extractor (per chunk) → Normalizer (per draft) → Validator (per normalized row) → Upserter (batched).
    - Accumulate stage metrics (`chunks_produced`, `drafts_produced`, `rows_passed`, `rows_rejected`, `inserted`, `updated`, `skipped_approved`) throughout the run.
    - Done when: a full synthetic run completes without exception and returns stage metrics.
    - _Requirements: 7.1_

  - [x] 14.2 Enforce no hardcoded board/grade/subject/language values
    - Audit all modules: no string literal for a specific board (e.g., "KSEEB"), grade, subject, or language may appear outside of test fixtures and configuration files.
    - Done when: a grep/linter check for known board/subject literals in source files (excluding test fixtures) returns zero matches.
    - _Requirements: 7.2, 7.3_

  - [x] 14.3 Implement and persist the Run Summary Report
    - At the end of each `runPipeline` call, construct the Run Summary Report JSON (as specified in the design's Error Handling section) and persist it to a `pipeline_runs` table (one row per run, with `run_id`, params, timestamps, and stage metrics).
    - Emit the report as a structured JSON-lines log line to stdout.
    - Done when: the persisted row is queryable and the stdout log contains all required fields.
    - _Requirements: 6.3_

  - [x]* 14.4 Write property test for parameterization — no hardcoded values (P10)
    - **Property 10: Parameterization — No Hardcoded Values** — for any `(board, grade, subject, language)` combination supplied as runtime parameters, all stage outputs (chunks, draft questions, validated rows, error log entries) carry exactly those parameter values and no output references board, grade, subject, or language values not present in the runtime parameters.
    - Generate random parameter tuples; run the orchestrator with synthetic inputs; inspect all output objects and assert no unexpected board/grade/subject/language literals appear.
    - **Validates: Requirements 7.2, 7.3**

  - [x]* 14.5 Write property test for multi-language partition uniqueness (P12)
    - **Property 12: Multi-Language Partition Uniqueness** — for any two pipeline runs over the same `(board, grade, subject, source_reference, question_number)` but with different `language` values, the system produces two distinct rows in the `questions` table, each carrying its own `language` field value, with no row overwriting the other.
    - Generate identical natural keys with differing `language`; run both; assert two rows exist with distinct `language` values and different `question_id` hashes.
    - **Validates: Requirements 7.4**

- [x] 15. Checkpoint — Full pipeline wired
  - Run the orchestrator end-to-end against a synthetic one-chapter input with at least two distinct `(board, grade, subject, language)` combinations. Verify the Run Summary Report is correct, all `error_log` entries are as expected, and both language partitions have distinct rows. Ask the user if questions arise.

- [x] 16. Property-based tests — implement remaining PBT properties
  - [x]* 16.1 Write property test for no-silent-drops — all stages combined (P4 — full)
    - **Property 4: No Silent Drops** — for any row or chunk that fails at any pipeline stage (missing required field, invalid enum value, unmatched curriculum heading, malformed extraction output), the responsible stage writes exactly one `Error_Log` entry containing `source_reference`, `stage`, `reason`, and `timestamp`, and does NOT pass the failing item downstream.
    - Inject failures at each stage independently; assert exactly one log entry per failure and zero downstream propagation.
    - **Validates: Requirements 3.5, 3.6, 6.1, 6.2**

- [x] 17. Integration tests — full pipeline, re-run idempotency, Gate DB constraint enforcement
  - [x]* 17.1 Write integration test: full pipeline run against synthetic one-chapter input
    - Run `runPipeline` with a synthetic one-chapter PDF (or equivalent synthetic chunk source); assert the resulting question row appears in the `questions` table with `validation_status = PENDING`.
    - _Requirements: 2.1, 3.1, 5.4_

  - [x]* 17.2 Write integration test: re-run idempotency
    - Run `runPipeline` twice with the same input; assert that the `questions` table row count after the second run equals the row count after the first run (no duplicates inserted).
    - _Requirements: 5.5, 1.6_

  - [x]* 17.3 Write integration test: re-run with one new question
    - Run `runPipeline` with an input that produces N questions, then run again with an input that produces N+1 questions (one additional); assert exactly one new row is inserted and the existing N rows are updated (not duplicated).
    - _Requirements: 5.3, 5.5_

  - [x]* 17.4 Write integration test: Gate DB CHECK constraint enforcement
    - Attempt a direct SQL UPDATE setting `validation_status = 'APPROVED'` on an already-APPROVED row (bypassing the Gate application layer); assert the DB CHECK constraint or trigger prevents the transition or that the Gate's application-layer guard returns `GateError.ALREADY_APPROVED`.
    - Attempt setting `validation_status = 'PENDING'` on an APPROVED row; assert rejection.
    - _Requirements: 4.4_

- [x] 18. Final checkpoint — all tests pass
  - Run the full test suite (unit + property + integration). All tests must pass. Resolve any failures before considering the implementation complete. Ask the user if questions arise.

---

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP delivery; they validate correctness properties and integration scenarios but do not block the pipeline from running.
- Each task references specific requirements for traceability.
- Checkpoints (Tasks 5, 9, 12, 15, 18) are lightweight integration smoke tests, not new feature work.
- Property tests (P1–P12) map directly to the Correctness Properties section of the design document and must be tagged with `Feature: odee-content-extraction-pipeline, Property {N}: {property_text}`.
- All configuration values (enum sets, batch sizes, retry counts, prompt templates, extractor params) must be loaded from config files — never hardcoded in source.
