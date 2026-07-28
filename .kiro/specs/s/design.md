# Design Document: ODEE Content Extraction Pipeline

## Overview

The ODEE Content Extraction Pipeline is a five-stage, re-runnable automated system that converts subject textbook PDFs into reviewed, schema-validated questions and upserts them into a questions database. The pipeline is fully parameterized by `board`, `grade`, `subject`, and `language` — no hardcoded curriculum values exist anywhere in the codebase.

The two invariants that govern the entire system are:

1. **Fixed data contract**: Every question row always conforms to the canonical schema. The extraction engine can be swapped; the contract cannot.
2. **Review gate**: No unreviewed (non-APPROVED) question is ever served to students.

### Design Philosophy

- **Deterministic identity**: `question_id` is a SHA-256 hash of the natural key, making every run idempotent.
- **Fail loud, fail traceable**: No stage silently discards work. Every failure writes to `Error_Log`.
- **Swappable extractor**: The boundary between the Extractor and the rest of the pipeline is the JSON data contract. Any LLM or rule-based author can be plugged in.
- **Partitioned by (board, grade, subject, language)**: Each combination is treated as an independent data namespace.

---

## Architecture

### Pipeline Stage Diagram

```mermaid
flowchart TD
    A[Textbook PDF] --> B[INGEST\nIngester]
    B -->|text chunks with curriculum_id| C[EXTRACT\nExtractor]
    C -->|draft questions JSON array| D[NORMALIZE\nNormalizer]
    D -->|canonical rows| E[VALIDATE\nValidator]
    E -->|PENDING rows| F[GATE\nHuman Review UI]
    F -->|APPROVED rows| G[UPSERT\nUpserter]
    G --> H[(Questions DB)]

    B -- failure --> EL[(Error_Log)]
    C -- failure --> EL
    E -- failure --> EL
    G -- metrics --> R[Run Summary Report]
```

### Component Responsibilities

| Stage | Component | Input | Output |
|---|---|---|---|
| 1 | Ingester | PDF + runtime params | Chunk list (with `curriculum_id`) |
| 2 | Extractor | Chunk + prompt config | Draft question JSON array |
| 3 | Normalizer | Draft JSON | Canonical row (pre-validation) |
| 4 | Validator | Canonical row | PENDING row or Error_Log entry |
| 5 | Gate | PENDING rows | APPROVED / REJECTED rows |
| 6 | Upserter | APPROVED-eligible rows | Idempotent DB write |

### Deployment Topology

The pipeline can be deployed as:
- A batch job (triggered per `(board, grade, subject, language)` partition)
- A streaming pipeline where each stage is a worker consuming from a queue
- A local CLI for development and one-off runs

The stage interfaces are defined as pure data contracts (JSON), so the deployment topology is independent of the business logic.

---

## Components and Interfaces

### 1. Ingester

**Responsibility**: Produce a list of `Chunk` objects from a textbook PDF, with each chunk resolved against `curriculum_master`.

**Interface**:

```typescript
interface IngestParams {
  pdfPath: string;
  board: string;
  grade: string;
  subject: string;
  language: string;
  sourceReference: string; // identifies the textbook edition
}

interface Chunk {
  chunkId: string;           // deterministic: SHA of (sourceReference + chunkSequence)
  curriculumId: string;      // FK → curriculum_master
  unit: string;
  topic: string;
  board: string;
  grade: string;
  subject: string;
  language: string;
  sourceReference: string;
  chunkSequence: number;
  text: string;
}

function ingest(params: IngestParams): { chunks: Chunk[]; errors: ErrorLogEntry[] }
```

**Text extraction strategy**:
1. Probe the PDF for a machine-readable text layer.
2. If present → direct text extraction.
3. If absent → invoke OCR engine, then segment.

**Re-run behaviour**: On re-run with the same `sourceReference`, all prior chunks for that reference are replaced atomically (delete + insert in a transaction). This prevents duplicate chunks without requiring idempotency keys at the chunk level.

**Curriculum mapping**: The table of contents is parsed to produce chapter headings. Each heading is matched against `curriculum_master (board, grade, subject, chapter_heading)`. Unmatched headings are written to `Error_Log` with `stage = INGEST` and excluded from the output.

---

### 2. Extractor

**Responsibility**: Generate draft question JSON arrays from individual chunks. The Extractor is intentionally isolated behind a pure interface so any implementation (OpenAI, local model, rule-based system) can be swapped without touching downstream stages.

**Interface**:

```typescript
interface ExtractorConfig {
  maxRetries: number;        // configurable, no default hardcoded
  questionsPerChunk: number; // configurable per subject
  chunkGranularity: string;  // e.g., "section" | "paragraph"
  promptTemplate: string;    // parameterized, loaded from config
}

interface ExtractorRequest {
  chunk: Chunk;
  config: ExtractorConfig;
}

interface DraftQuestion {
  question_id?: string;          // optional at draft stage
  board_id: string;
  grade: string;
  subject: string;
  curriculum_id: string;
  unit: string;
  topic: string;
  question_type: string;
  question_text_en: string;
  options?: string[];
  correct_answer: string;
  marks: number;
  difficulty: string;
  cognitive_level: string;
  riasec_tag?: string;
  answer_explanation_en: string;
  easy_explanation?: string;
  memory_tip?: string;
  common_mistakes?: string;
  source: string;
  source_reference: string;
  question_number: number;       // sequential within chunk, used for question_id derivation
}

function extract(req: ExtractorRequest): { drafts: DraftQuestion[]; errors: ErrorLogEntry[] }
```

**Anti-hallucination strategy**:

The prompt template MUST include the following instructions (parameterized, not hardcoded):

1. **Grounding clause**: "Generate questions only from the text provided below. Do not introduce any facts, figures, or concepts not explicitly stated in this text."
2. **Evidence clause**: "For each question, the answer must be directly derivable from the provided text."
3. **Refusal clause**: "If you cannot generate a question grounded in this text, return an empty array rather than inventing content."
4. **Format clause**: Strict JSON schema with field names matching the data contract.

The prompt template is stored in configuration, not in source code, enabling per-subject customization without code changes.

**Retry and failure handling**:

```
for attempt in 1..maxRetries:
    response = callAuthor(prompt)
    if isValidJSON(response) and conformsToContract(response):
        return parseQuestions(response)
    else:
        log retry attempt

write ErrorLogEntry(stage=EXTRACT, reason=MALFORMED_OUTPUT, rawOutput=response)
return empty
```

---

### 3. Normalizer

**Responsibility**: Map draft question fields to the canonical `questions` table schema. The Normalizer is a pure transformation with no I/O — it takes a `DraftQuestion` and returns a `NormalizedRow`.

**Interface**:

```typescript
interface NormalizedRow {
  // All fields of the questions table, pre-validation
  question_id: string;          // derived by Normalizer
  board_id: string;
  grade: string;
  subject: string;
  curriculum_id: string;
  unit: string;
  topic: string;
  question_type: string;
  question_text_en: string;
  options: string[] | null;
  correct_answer: string;
  marks: number;
  difficulty: string;
  cognitive_level: string;
  riasec_tag: string | null;
  answer_explanation_en: string;
  easy_explanation: string | null;
  memory_tip: string | null;
  common_mistakes: string | null;
  source: string;
  source_reference: string;
  validation_status: "PENDING";  // always PENDING at normalization time
  validated_at: null;
  validated_by: null;
}

function normalize(draft: DraftQuestion): NormalizedRow
```

**`question_id` derivation**:

```
question_id = SHA256(
  board + "|" + grade + "|" + subject + "|" + source_reference + "|" + question_number
)
```

This is deterministic: the same natural key always produces the same `question_id` regardless of when or how many times the pipeline runs.

---

### 4. Validator

**Responsibility**: Enforce schema rules, enum constraints, and required-field checks. Validated rows are assigned `validation_status = PENDING`. Invalid rows are written to `Error_Log` and dropped.

**Allowed enum sets** (loaded from configuration, not hardcoded):

```typescript
const ALLOWED_DIFFICULTY = ["EASY", "MEDIUM", "HARD"];
const ALLOWED_COGNITIVE_LEVEL = ["REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE"];
const ALLOWED_QUESTION_TYPE = ["MCQ", "SHORT_ANSWER", "LONG_ANSWER", "TRUE_FALSE", "FILL_IN_THE_BLANK"];
const ALLOWED_VALIDATION_STATUS = ["PENDING", "APPROVED", "REJECTED"];
```

**Required non-null fields**:
`question_id`, `board_id`, `grade`, `subject`, `curriculum_id`, `question_type`, `question_text_en`, `correct_answer`, `marks`, `difficulty`, `cognitive_level`, `validation_status`, `source_reference`

**Validation logic**:

```
for each normalizedRow:
    errors = []
    for each requiredField:
        if row[requiredField] is null or empty:
            errors.append(FieldError(field, "REQUIRED_FIELD_MISSING"))
    if row.difficulty not in ALLOWED_DIFFICULTY:
        errors.append(FieldError("difficulty", "INVALID_ENUM"))
    if row.cognitive_level not in ALLOWED_COGNITIVE_LEVEL:
        errors.append(FieldError("cognitive_level", "INVALID_ENUM"))
    if row.question_type not in ALLOWED_QUESTION_TYPE:
        errors.append(FieldError("question_type", "INVALID_ENUM"))
    
    if errors is empty:
        emit row as ValidatedRow
    else:
        for each error:
            write ErrorLogEntry(question_id, source_reference, field, value, timestamp, stage=VALIDATE)
```

---

### 5. Gate (Review Workflow)

**Responsibility**: Expose PENDING questions for human review and enforce valid state transitions. The Gate is the boundary between automated processing and human judgment.

**State machine**:

```mermaid
stateDiagram-v2
    [*] --> PENDING : Validator assigns
    PENDING --> APPROVED : Reviewer approves
    PENDING --> REJECTED : Reviewer rejects
    APPROVED --> [*] : Terminal (protected)
    REJECTED --> [*] : Terminal
```

Only two transitions are valid: `PENDING → APPROVED` and `PENDING → REJECTED`. The system MUST enforce this at the persistence layer (not just UI), using a database check constraint or equivalent guard.

**Gate Interface**:

```typescript
interface ReviewAction {
  questionId: string;
  action: "APPROVE" | "REJECT";
  reviewerId: string;
  reviewedAt: string; // ISO 8601 timestamp
  editedContent?: Partial<NormalizedRow>; // optional pre-approval edits (PENDING only)
}

function applyReviewAction(action: ReviewAction): Result<void, GateError>
```

**Protection rule**: When `action = APPROVE`, the Gate sets `validated_at` and `validated_by`. When the row is already `APPROVED`, the Gate rejects the action with `GateError.ALREADY_APPROVED`.

**Batch query**:

```typescript
function getPendingBatch(board: string, grade: string, subject: string): PendingQuestion[]
```

---

### 6. Upserter

**Responsibility**: Write rows to the `questions` table idempotently using `question_id` as the upsert key.

**Upsert logic**:

```
for each row in batch:
    existing = db.findById(row.question_id)
    
    if existing is null:
        db.insert(row)                    // new row
    else if existing.validation_status == "APPROVED":
        skip(row)                         // never overwrite APPROVED
        incrementSkipCount()
    else:
        db.update(existing.id, row)       // overwrite PENDING or REJECTED
```

**Interface**:

```typescript
interface UpsertConfig {
  batchSize: number;  // configurable, no default hardcoded
}

interface UpsertResult {
  inserted: number;
  updated: number;
  skipped: number;    // rows skipped because existing row was APPROVED
  errors: ErrorLogEntry[];
}

function upsert(rows: ValidatedRow[], config: UpsertConfig): UpsertResult
```

---

### 7. Orphan Detector (Curriculum Audit)

**Responsibility**: After a `curriculum_master` update, identify APPROVED questions whose `curriculum_id` no longer exists in the current master table.

**Interface**:

```typescript
interface OrphanReport {
  questionId: string;
  sourceReference: string;
  curriculumId: string;
  reason: string;      // e.g., "curriculum_id not found in current curriculum_master"
  detectedAt: string;  // ISO 8601 timestamp
}

function runCurriculumAudit(): OrphanReport[]
```

**Orphan handling rules**:
- Mark question with `curriculum_status = ORPHAN` (a separate flag, not touching `validation_status`)
- Do NOT delete, modify content, or change `validation_status`
- Produce the orphan report for reviewer action
- Disposition (re-approve, reject, delete) requires explicit reviewer action through the Gate

---

### 8. Error Logger

**Responsibility**: Provide a uniform write interface for all stages. All failures pass through this interface so the `Error_Log` schema is enforced centrally.

**Interface**:

```typescript
type PipelineStage = "INGEST" | "EXTRACT" | "NORMALIZE" | "VALIDATE" | "UPSERT";

interface ErrorLogEntry {
  id: string;              // auto-generated
  source_reference: string;
  stage: PipelineStage;
  question_id?: string;    // derivable at VALIDATE and UPSERT stages
  reason: string;
  raw_output?: string;     // captured at EXTRACT stage for malformed JSON
  field_name?: string;     // captured at VALIDATE stage
  invalid_value?: string;  // captured at VALIDATE stage
  timestamp: string;       // ISO 8601
}
```

---

## Data Models

### questions Table

```sql
CREATE TABLE questions (
  question_id          VARCHAR(64)   PRIMARY KEY,   -- SHA-256 hex
  board_id             VARCHAR(50)   NOT NULL,
  grade                VARCHAR(20)   NOT NULL,
  subject              VARCHAR(100)  NOT NULL,
  curriculum_id        VARCHAR(100)  NOT NULL,       -- FK → curriculum_master
  unit                 VARCHAR(200),
  topic                VARCHAR(200),
  question_type        VARCHAR(50)   NOT NULL,       -- enum: MCQ, SHORT_ANSWER, etc.
  question_text_en     TEXT          NOT NULL,
  options              JSONB,                        -- array for MCQ
  correct_answer       TEXT          NOT NULL,
  marks                DECIMAL(5,2)  NOT NULL,
  difficulty           VARCHAR(20)   NOT NULL,       -- enum: EASY, MEDIUM, HARD
  cognitive_level      VARCHAR(30)   NOT NULL,       -- enum: Bloom's taxonomy levels
  riasec_tag           VARCHAR(50),
  answer_explanation_en TEXT,
  easy_explanation     TEXT,
  memory_tip           TEXT,
  common_mistakes      TEXT,
  source               VARCHAR(200),
  source_reference     VARCHAR(500)  NOT NULL,
  validation_status    VARCHAR(20)   NOT NULL        -- enum: PENDING, APPROVED, REJECTED
                         CHECK (validation_status IN ('PENDING', 'APPROVED', 'REJECTED')),
  validated_at         TIMESTAMPTZ,
  validated_by         VARCHAR(200),
  curriculum_status    VARCHAR(20)   DEFAULT 'ACTIVE'  -- ACTIVE | ORPHAN
                         CHECK (curriculum_status IN ('ACTIVE', 'ORPHAN')),
  created_at           TIMESTAMPTZ   NOT NULL DEFAULT now(),
  updated_at           TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- Partition index for Gate batch queries
CREATE INDEX idx_questions_partition ON questions (board_id, grade, subject, validation_status);
-- Source traceability index
CREATE INDEX idx_questions_source ON questions (source_reference);
```

### error_log Table

```sql
CREATE TABLE error_log (
  id               BIGSERIAL     PRIMARY KEY,
  source_reference VARCHAR(500)  NOT NULL,
  stage            VARCHAR(20)   NOT NULL
                     CHECK (stage IN ('INGEST', 'EXTRACT', 'NORMALIZE', 'VALIDATE', 'UPSERT')),
  question_id      VARCHAR(64),
  reason           TEXT          NOT NULL,
  raw_output       TEXT,
  field_name       VARCHAR(100),
  invalid_value    TEXT,
  timestamp        TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- Query indexes for targeted re-processing
CREATE INDEX idx_error_log_source ON error_log (source_reference);
CREATE INDEX idx_error_log_stage  ON error_log (stage);
```

### curriculum_master Table

```sql
CREATE TABLE curriculum_master (
  curriculum_id    VARCHAR(100)  PRIMARY KEY,
  board_id         VARCHAR(50)   NOT NULL,
  grade            VARCHAR(20)   NOT NULL,
  subject          VARCHAR(100)  NOT NULL,
  chapter_heading  VARCHAR(500)  NOT NULL,   -- canonical chapter name for ToC matching
  unit             VARCHAR(200),
  topic            VARCHAR(200),
  language         VARCHAR(20)   NOT NULL,
  is_active        BOOLEAN       NOT NULL DEFAULT true,
  created_at       TIMESTAMPTZ   NOT NULL DEFAULT now(),
  updated_at       TIMESTAMPTZ   NOT NULL DEFAULT now()
);

CREATE INDEX idx_curriculum_partition ON curriculum_master (board_id, grade, subject, language);
CREATE INDEX idx_curriculum_heading   ON curriculum_master (board_id, grade, subject, chapter_heading);
```

### question_id Derivation (Normative)

```python
import hashlib

def derive_question_id(board: str, grade: str, subject: str,
                       source_reference: str, question_number: int) -> str:
    natural_key = f"{board}|{grade}|{subject}|{source_reference}|{question_number}"
    return hashlib.sha256(natural_key.encode("utf-8")).hexdigest()
```

The delimiter `|` is chosen because none of the field values may contain `|` (enforced at validation). The encoding is always UTF-8.

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: question_id Determinism

*For any* combination of `(board, grade, subject, source_reference, question_number)`, calling `derive_question_id` twice with the same inputs SHALL always produce the same output, regardless of when or how many times it is called.

**Validates: Requirements 3.2, 5.1**

---

### Property 2: Upsert idempotency — row count

*For any* batch of validated rows, running the Upserter twice on the same batch SHALL produce the same final row count in the questions table as running it once.

**Validates: Requirements 5.5**

---

### Property 3: APPROVED rows are never overwritten

*For any* row in the questions table with `validation_status = APPROVED`, applying the Upserter with any incoming row that shares the same `question_id` SHALL leave the existing row's `question_id`, content fields, `validation_status`, `validated_at`, and `validated_by` all unchanged.

**Validates: Requirements 4.5, 5.2**

---

### Property 4: No silent drops — all failures produce Error_Log entries

*For any* row that fails at any pipeline stage (missing required field, invalid enum value, unmatched curriculum heading, malformed extraction output), the responsible stage SHALL write exactly one `Error_Log` entry containing `source_reference`, `stage`, `reason`, and `timestamp`, and SHALL NOT pass the failing item downstream.

**Validates: Requirements 3.5, 3.6, 6.1, 6.2**

---

### Property 5: Validation status state machine integrity

*For any* question row and any attempted `validation_status` transition, only `PENDING → APPROVED` and `PENDING → REJECTED` SHALL succeed. All other transitions (`APPROVED → PENDING`, `REJECTED → APPROVED`, `APPROVED → REJECTED`, `REJECTED → PENDING`, etc.) SHALL be rejected by the Gate with an error, leaving the row unchanged.

**Validates: Requirements 4.4**

---

### Property 6: Round-trip data contract integrity

*For any* draft question that passes Normalize → Validate → Upsert, the row read back from the `questions` table by the Upserter SHALL have field values identical to the `ValidatedRow` produced by the Validator — no field may be lost, truncated, or mutated in transit.

**Validates: Requirements 9.4, 9.1**

---

### Property 7: Enum constraint enforcement

*For any* draft question where `difficulty`, `cognitive_level`, or `question_type` contains a value outside the allowed enum set, the Validator SHALL reject that row and write an `Error_Log` entry containing the offending field name and the invalid value.

**Validates: Requirements 3.4, 9.3**

---

### Property 8: Chunk replacement idempotency

*For any* textbook identified by `source_reference`, re-running the Ingester with the same input SHALL produce a chunk set of identical size and content to the first run, not a set with duplicate chunks appended.

**Validates: Requirements 1.6**

---

### Property 9: Orphan detection completeness

*For any* approved question whose `curriculum_id` does not exist in the current `curriculum_master`, the Orphan Detector SHALL include that question in the orphan report (with `question_id`, `source_reference`, `curriculum_id`, and `reason` populated) and SHALL mark it `curriculum_status = ORPHAN`, without modifying `validation_status` or any content field.

**Validates: Requirements 8.2, 8.3**

---

### Property 10: Parameterization — no hardcoded values

*For any* `(board, grade, subject, language)` combination supplied as runtime parameters, all stage outputs (chunks, draft questions, validated rows, error log entries) SHALL carry exactly those parameter values and no stage SHALL produce output referencing board, grade, subject, or language values not present in the runtime parameters.

**Validates: Requirements 7.2, 7.3**

---

### Property 11: Review action stamps both reviewer identity and timestamp

*For any* PENDING question, when a reviewer applies either an APPROVE or REJECT action, the resulting row SHALL have `validated_at` set to a non-null timestamp and `validated_by` set to the reviewer's identity supplied in the action — for both approval and rejection transitions.

**Validates: Requirements 4.2, 4.3**

---

### Property 12: Multi-language partition uniqueness

*For any* two pipeline runs over the same `(board, grade, subject, source_reference, question_number)` but with different `language` values, the system SHALL produce two distinct rows in the `questions` table, each carrying its own `language` field value, with no row overwriting the other.

**Validates: Requirements 7.4**

---

## Error Handling

### Error Classification

| Class | Examples | Recovery |
|---|---|---|
| **INGEST_MAPPING** | Chapter heading not in `curriculum_master` | Log + skip chapter; rest of textbook continues |
| **EXTRACT_MALFORMED** | LLM returns non-JSON or wrong field names | Retry up to `maxRetries`; if exhausted, log + skip chunk |
| **VALIDATE_REQUIRED** | Required field is null | Log with field name; row is dropped |
| **VALIDATE_ENUM** | `difficulty = "VERY_HARD"` | Log with field name + invalid value; row is dropped |
| **UPSERT_DB** | Database write failure | Log + rollback batch; re-run is safe due to idempotency |
| **GATE_INVALID_TRANSITION** | Attempt to approve an APPROVED row | Return error to UI; do not write |

### Failure Isolation

Each stage runs independently. A failure in one chunk does not stop processing of subsequent chunks. The pipeline accumulates all errors into `Error_Log` and continues. The Run Summary Report at the end surfaces the total error count so operators know where to look.

### Run Summary Report

Emitted at the end of every pipeline run:

```json
{
  "run_id": "uuid",
  "params": { "board": "...", "grade": "...", "subject": "...", "language": "..." },
  "started_at": "ISO8601",
  "completed_at": "ISO8601",
  "stages": {
    "ingest": { "chunks_produced": 42, "errors": 1 },
    "extract": { "drafts_produced": 380, "errors": 2 },
    "validate": { "rows_passed": 375, "rows_rejected": 5 },
    "upsert": { "inserted": 200, "updated": 170, "skipped_approved": 5, "errors": 0 }
  },
  "total_errors_logged": 8
}
```

### Observability

- Every `ErrorLogEntry` is queryable by `source_reference` and `stage` (indexed).
- The Run Summary Report is persisted as a `pipeline_runs` table entry (one row per run).
- Structured logging (JSON lines) emitted to stdout at each stage boundary for log aggregation.

---

## Testing Strategy

### Dual Testing Approach

Unit tests cover specific examples, edge cases, and error conditions. Property-based tests cover universal properties across the full input space. Together they provide comprehensive coverage.

### Property-Based Testing

The feature has well-defined pure functions (ID derivation, normalization, validation, upsert logic) that are excellent candidates for property-based testing.

**Library**: [fast-check](https://github.com/dubzzz/fast-check) (TypeScript/JavaScript) or [hypothesis](https://hypothesis.readthedocs.io/) (Python), depending on implementation language. Do NOT implement PBT from scratch.

**Minimum iterations per property**: 100

**Tag format**: `Feature: odee-content-extraction-pipeline, Property {N}: {property_text}`

#### Properties to implement as PBT:

| Property | Test pattern |
|---|---|
| P1: question_id Determinism | Generate random natural key tuples; assert same output on two calls |
| P2: Upsert idempotency | Generate random validated row sets; run upsert twice; assert row count identical |
| P3: APPROVED rows never overwritten | Generate APPROVED row + incoming row with same ID; assert DB row unchanged |
| P4: No silent drops | Generate rows with injected field errors at each stage; assert every failure has exactly one `Error_Log` entry and nothing passes downstream |
| P5: State machine integrity | Generate all possible (from_status, to_status) pairs; assert only PENDING→APPROVED and PENDING→REJECTED succeed |
| P6: Round-trip data integrity | Generate random valid draft questions; pipe through Normalize→Validate→Upsert→DB read; assert field equality |
| P7: Enum enforcement | Generate rows with out-of-range enum values for difficulty, cognitive_level, question_type; assert rejection + log entry with correct field |
| P8: Chunk replacement idempotency | Generate synthetic PDF metadata; ingest twice; assert chunk count unchanged |
| P9: Orphan detection completeness | Generate approved questions + curriculum_master with some IDs removed; assert all detached questions appear in report with `ORPHAN` status and unchanged content/validation_status |
| P10: Parameterization | Generate random (board, grade, subject, language) params; assert no stage output contains values not derivable from input params |
| P11: Review action stamps | Generate random reviewer IDs and PENDING questions; apply APPROVE and REJECT; assert validated_at and validated_by set for both transitions |
| P12: Multi-language partition uniqueness | Run pipeline twice with same natural key but different language; assert two distinct rows in DB, neither overwriting the other |

### Unit Tests

- Specific normalization mappings (field aliasing, null defaulting)
- Prompt template rendering with edge-case parameters
- OCR/text-layer detection branching
- Gate batch query filtering
- Run summary report aggregation
- Error log query by stage and source_reference

### Integration Tests

- Full pipeline run against a synthetic one-chapter PDF: assert row appears in `questions` table
- Re-run with same PDF: assert row count unchanged
- Re-run with modified PDF (one new question): assert only new question is inserted
- Gate transition enforcement at the database layer (check constraint test)

### Test Data Strategy

Property generators should produce:
- Valid `DraftQuestion` instances (all required fields populated with valid enum values)
- Invalid instances with one or more fields mutated to violate constraints
- Boundary inputs: empty strings, maximum-length strings, Unicode in `question_text_en`
- Edge-case natural keys: same `source_reference` with different `question_number`s
