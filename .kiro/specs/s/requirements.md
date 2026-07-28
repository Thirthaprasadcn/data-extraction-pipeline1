# Requirements Document

## Introduction

The ODEE Content Extraction Pipeline is an automated system that extracts questions from subject textbooks and upserts them into a questions database. The pipeline is designed to be re-runnable (idempotent), parameterized across subjects, grades, boards, and languages, and gated so that no unreviewed content reaches students. It covers five sequential stages: Ingest, Extract, Normalize+Validate, Gate, and Upsert. A fixed data contract and a review gate are the invariants; the extraction engine is swappable.

## Glossary

- **Pipeline**: The full automated system from textbook input to approved questions in the database.
- **Ingester**: The component that converts a textbook PDF into structured, segmented text.
- **Extractor**: The component that generates draft questions from ingested text chunks using an LLM or equivalent author.
- **Normalizer**: The component that maps draft question fields to the canonical data contract schema.
- **Validator**: The component that enforces schema rules, enum constraints, and required-field checks on normalized rows.
- **Gate**: The review workflow through which a human reviewer promotes questions from PENDING to APPROVED or REJECTED.
- **Upserter**: The component that writes gate-eligible rows into the questions database idempotently.
- **curriculum_master**: The authoritative curriculum reference table mapping chapter/topic identifiers to board, grade, and subject.
- **question_id**: A deterministic identifier derived from the natural key (board, grade, subject, source_reference, question_number).
- **validation_status**: The lifecycle state of a question row: PENDING, APPROVED, or REJECTED.
- **Board**: An educational board (e.g., KSEEB, CBSE) that defines the curriculum for a given region.
- **source_reference**: A structured reference identifying the origin of a question within a textbook (e.g., book title, chapter, page).
- **Error_Log**: A persistent table recording failed extractions and validation rejections with source_reference, reason, and timestamp.
- **Orphan**: An existing approved question whose curriculum_id no longer maps to a valid entry in curriculum_master after a textbook update.
- **Chunk**: A segment of ingested textbook text corresponding to a chapter, section, or topic, used as the unit of extraction.

---

## Requirements

### Requirement 1: Textbook Ingestion

**User Story:** As a pipeline operator, I want to ingest a textbook PDF into structured, curriculum-aligned text chunks, so that the Extractor has clean, traceable input grounded in the real table of contents.

#### Acceptance Criteria

1. WHEN a textbook PDF is provided to the Ingester, THE Ingester SHALL produce a list of text chunks each carrying a valid `curriculum_id`, `unit`, and `topic` resolved against `curriculum_master`.
2. IF a chapter in the PDF cannot be mapped to a `curriculum_id` in `curriculum_master`, THEN THE Ingester SHALL write a record to the Error_Log with the unmatched chapter heading, `source_reference`, and timestamp, and SHALL exclude that chapter from the output chunk list.
3. THE Ingester SHALL segment text using the textbook's printed table of contents as the authoritative chapter boundary definition.
4. WHEN the PDF contains a machine-readable text layer, THE Ingester SHALL extract text directly from that layer without invoking OCR.
5. WHEN the PDF does not contain a machine-readable text layer, THE Ingester SHALL invoke an OCR process to produce text before segmentation.
6. WHEN ingestion of a previously ingested textbook is re-run, THE Ingester SHALL replace the prior chunk set for that `source_reference` rather than creating duplicate chunks.
7. THE Ingester SHALL be parameterized by `board`, `grade`, `subject`, and `language` such that no board-specific or language-specific logic is hardcoded.

---

### Requirement 2: Question Extraction

**User Story:** As a pipeline operator, I want the Extractor to produce draft questions from each text chunk in a structured format, so that downstream stages receive only grounded, well-formed question data.

#### Acceptance Criteria

1. WHEN a text chunk is provided to the Extractor, THE Extractor SHALL produce one or more draft questions as a JSON array conforming to the data contract field names defined in the Glossary.
2. THE Extractor SHALL use a prompt that explicitly instructs the author to generate only questions grounded in the provided chunk text, forbidding the invention of facts not present in that text.
3. IF the author returns output that is not valid JSON or does not conform to the contract's field names, THEN THE Extractor SHALL retry the request up to a configurable maximum number of attempts before writing a failure record to the Error_Log.
4. IF the author returns output that fails JSON validation after all retry attempts are exhausted, THEN THE Extractor SHALL write a record to the Error_Log with the `source_reference`, the raw output, and a reason code, and SHALL NOT pass the malformed output to the Normalizer.
5. THE Extractor SHALL be parameterized by chunk granularity and questions-per-chunk, configurable per subject without code changes.
6. THE Extractor SHALL be replaceable: the interface between the Extractor and the Normalizer is the JSON data contract, and no downstream stage SHALL depend on implementation details of any specific author.

---

### Requirement 3: Normalization and Validation

**User Story:** As a pipeline operator, I want draft questions normalized to the canonical schema and validated against defined rules, so that only schema-valid rows reach the database and no invalid data is silently dropped.

#### Acceptance Criteria

1. WHEN a draft question is received by the Normalizer, THE Normalizer SHALL map all draft fields to the canonical `questions` table columns as defined in the data contract.
2. THE Validator SHALL assign a deterministic `question_id` derived from the natural key `(board, grade, subject, source_reference, question_number)` to every normalized row.
3. THE Validator SHALL set `validation_status` to `PENDING` on every newly normalized row.
4. THE Validator SHALL validate the `difficulty`, `cognitive_level`, and `question_type` fields against their respective allowed enum sets and SHALL reject any row whose value falls outside the allowed set.
5. IF a row fails validation for any required field or enum constraint, THEN THE Validator SHALL write a record to the Error_Log with the `question_id` (if derivable), `source_reference`, the failing field name, the invalid value, and a timestamp, and SHALL NOT pass the row to the Gate or the Upserter.
6. THE Validator SHALL treat every rejected row as an explicit, logged failure — no row may be silently discarded.
7. THE Normalizer SHALL preserve the `curriculum_id`, `unit`, and `topic` values from the originating chunk on every output row.

---

### Requirement 4: Review Gate

**User Story:** As a curriculum reviewer, I want a workflow to review PENDING questions and approve or reject them, so that only reviewed content is ever served to students.

#### Acceptance Criteria

1. THE Gate SHALL enforce that only questions with `validation_status = APPROVED` are eligible to be served to students.
2. WHEN a reviewer sets a question's `validation_status` to `APPROVED`, THE Gate SHALL record the `validated_at` timestamp and the `validated_by` reviewer identity on that row.
3. WHEN a reviewer sets a question's `validation_status` to `REJECTED`, THE Gate SHALL record the `validated_at` timestamp and the `validated_by` reviewer identity on that row.
4. THE Gate SHALL permit `validation_status` transitions only along the defined state machine: `PENDING → APPROVED` and `PENDING → REJECTED`. No other transitions SHALL be permitted by the system.
5. WHILE a question's `validation_status` is `APPROVED`, THE Gate SHALL prevent the Pipeline from overwriting or modifying that row's content.
6. THE Gate SHALL allow a reviewer to edit a question's content before approving it, provided the question's current `validation_status` is `PENDING`.
7. THE Gate SHALL expose the set of PENDING questions for a given `(board, grade, subject)` partition as a reviewable batch, filterable by those parameters.

---

### Requirement 5: Idempotent Upsert

**User Story:** As a pipeline operator, I want the Upserter to write approved-eligible rows to the questions database without creating duplicates or overwriting approved content, so that re-running the pipeline on an updated textbook is safe.

#### Acceptance Criteria

1. WHEN the Upserter writes a row to the questions database, THE Upserter SHALL use the deterministic `question_id` as the upsert key to match existing rows.
2. WHEN a row to be upserted matches an existing row by `question_id` and that existing row has `validation_status = APPROVED`, THE Upserter SHALL leave that row unchanged.
3. WHEN a row to be upserted matches an existing row by `question_id` and that existing row has `validation_status = PENDING` or `REJECTED`, THE Upserter SHALL update the existing row's content with the incoming data.
4. WHEN a row to be upserted does not match any existing row by `question_id`, THE Upserter SHALL insert the row as a new record.
5. WHEN the same textbook is processed by the Upserter more than once, THE Upserter SHALL produce the same row count as the first run, not a higher row count.
6. THE Upserter SHALL be parameterized by batch size, configurable without code changes.

---

### Requirement 6: Error Capture and Observability

**User Story:** As a pipeline operator, I want all failures at every stage to be captured in a structured error log, so that no extraction failure is silently lost and every error is traceable to its source.

#### Acceptance Criteria

1. THE Error_Log SHALL record the following fields for every failure: `source_reference`, `stage` (INGEST, EXTRACT, NORMALIZE, VALIDATE), `reason`, and `timestamp`.
2. THE Pipeline SHALL write to the Error_Log at every stage where a failure occurs, including ingestion mapping failures, extraction malformed-output failures, and validation rejection failures.
3. WHEN a pipeline run completes, THE Pipeline SHALL emit a summary report stating the total questions extracted, total rows written to the database, total rows skipped (APPROVED protection), and total errors logged.
4. THE Error_Log SHALL be queryable by `source_reference` and `stage` to support targeted re-processing.

---

### Requirement 7: Multi-Language and Multi-Board Parameterization

**User Story:** As a platform administrator, I want the pipeline to be fully parameterized by board, grade, subject, and language, so that adding a new educational board or language requires only configuration, not code changes.

#### Acceptance Criteria

1. THE Pipeline SHALL accept `board`, `grade`, `subject`, and `language` as runtime parameters that control all stage behavior.
2. THE Pipeline SHALL NOT contain hardcoded references to any specific board (e.g., KSEEB), grade value, subject name, or language code.
3. WHEN a new board is added, THE Pipeline SHALL process that board's textbooks by supplying the board's `curriculum_master` entries and runtime parameters, without requiring source code changes.
4. WHERE a subject has content in multiple languages, THE Pipeline SHALL treat each `(board, grade, subject, language)` combination as a distinct partition, storing each language as separate rows with the appropriate `language` field value.

---

### Requirement 8: Existing Content Audit

**User Story:** As a platform administrator, I want the pipeline to identify approved questions that no longer map to valid curriculum entries after a textbook update, so that orphaned content can be flagged for review rather than silently left in the database.

#### Acceptance Criteria

1. WHEN the curriculum_master is updated, THE Pipeline SHALL run a re-map pass that checks every existing approved question's `curriculum_id` against the current `curriculum_master`.
2. IF an existing approved question's `curriculum_id` does not exist in the current `curriculum_master`, THEN THE Pipeline SHALL mark that question as an Orphan by setting a `curriculum_status` flag and SHALL NOT delete or modify the question's content or `validation_status`.
3. THE Pipeline SHALL produce a report listing all Orphans identified in the re-map pass, including `question_id`, `source_reference`, `curriculum_id`, and the reason the mapping was not found.
4. THE Pipeline SHALL NOT automatically re-approve, reject, or delete Orphan questions; disposition of Orphans SHALL require explicit reviewer action through the Gate.

---

### Requirement 9: Data Contract Integrity

**User Story:** As a data engineer, I want every question row to conform to the canonical data contract at all times, so that downstream systems can rely on a stable schema.

#### Acceptance Criteria

1. THE questions table SHALL contain the following fields for every row: `question_id`, `board_id`, `grade`, `subject`, `curriculum_id`, `unit`, `topic`, `question_type`, `question_text_en`, `options`, `correct_answer`, `marks`, `difficulty`, `cognitive_level`, `riasec_tag`, `answer_explanation_en`, `easy_explanation`, `memory_tip`, `common_mistakes`, `source`, `source_reference`, `validation_status`, `validated_at`, `validated_by`.
2. THE Validator SHALL enforce that `question_id`, `board_id`, `grade`, `subject`, `curriculum_id`, `question_type`, `question_text_en`, `correct_answer`, `marks`, `difficulty`, `cognitive_level`, `validation_status`, and `source_reference` are non-null for every row before it is written to the database.
3. THE Validator SHALL enforce that `validation_status` contains only one of the values: `PENDING`, `APPROVED`, or `REJECTED`.
4. FOR ALL questions that complete a round-trip through Extract → Normalize → Validate → Upsert, THE Upserter SHALL produce rows whose field values are identical to the validated contract rows passed to it (round-trip integrity property).
