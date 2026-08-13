# ODEE Data Extraction Pipeline — End-to-End Architecture

## High-Level Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ODEE EXTRACTION PIPELINE                            │
│                                                                             │
│  PDF Upload ──→ Text Extraction ──→ LLM Processing ──→ Validation ──→ Excel │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 1. USER INPUT

```
┌─────────────────────────────────────────────────┐
│                 FRONTEND (Next.js)               │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │         Upload PDF File                   │  │
│  │  • Single chapter / full textbook         │  │
│  │  • Up to 30 MB                            │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │         Select Parameters                 │  │
│  │  • Class (5-12 / PUC 1-2)                │  │
│  │  • Subject (Science, Maths, English...)   │  │
│  │  • Chapter Name                           │  │
│  │  • Question Selection (All/1M/2-5M/MCQ)   │  │
│  │  • Language (auto/en/kn/hi/ta...)         │  │
│  │  • Model (gpt-4o-mini/gpt-4o/gpt-4.1)    │  │
│  │  • Mode (Complete/Fast)                   │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
│              ▼ POST /api/extract_tsv            │
└─────────────────────────────────────────────────┘
```

---

## 2. BACKEND API (FastAPI)

```
┌─────────────────────────────────────────────────┐
│              BACKEND (FastAPI)                   │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌─────────────────────────────────────┐        │
│  │  Authentication                     │        │
│  │  • APP_PASSWORD check               │        │
│  │  • CORS validation                  │        │
│  └──────────────┬──────────────────────┘        │
│                 ▼                                │
│  ┌─────────────────────────────────────┐        │
│  │  File Upload Handling               │        │
│  │  • Stream in 1MB chunks             │        │
│  │  • Enforce MAX_UPLOAD_MB limit      │        │
│  │  • Save to temp file                │        │
│  └──────────────┬──────────────────────┘        │
│                 ▼                                │
│  ┌─────────────────────────────────────┐        │
│  │  Auto-detect Metadata               │        │
│  │  • Board (Karnataka State/PUC)      │        │
│  │  • Grade (from text patterns)       │        │
│  │  • Subject (keyword matching)       │        │
│  │  • Chapter name (heading regex)     │        │
│  └──────────────┬──────────────────────┘        │
│                 ▼                                │
│  ┌─────────────────────────────────────┐        │
│  │  API Key Resolution                 │        │
│  │  • Caller-supplied key (priority)   │        │
│  │  • Server pool (OPENAI_API_KEY 1-6) │        │
│  └──────────────┬──────────────────────┘        │
│                 ▼                                │
│         [ PIPELINE ENGINE ]                     │
└─────────────────────────────────────────────────┘
```

---

## 3. PDF TEXT EXTRACTION

```
┌─────────────────────────────────────────────────┐
│           PDF TEXT EXTRACTION                    │
├─────────────────────────────────────────────────┤
│                                                 │
│  PDF File                                       │
│      │                                          │
│      ▼                                          │
│  ┌────────────────────┐                         │
│  │  pypdf (Fast)      │── ≥200 chars? ──→ DONE  │
│  │  • Text-layer PDFs │                         │
│  │  • Page-by-page    │                         │
│  └────────┬───────────┘                         │
│           │ (empty/sparse)                      │
│           ▼                                     │
│  ┌────────────────────┐                         │
│  │  pdfminer (Slower) │── has text? ──→ DONE    │
│  │  • Layout-aware    │                         │
│  │  • Better spacing  │                         │
│  └────────┬───────────┘                         │
│           │ (no text layer)                     │
│           ▼                                     │
│  ┌────────────────────┐                         │
│  │  OCR Fallback      │──────────────→ DONE     │
│  │  • Tesseract       │                         │
│  │  • pdf2image       │                         │
│  │  • Multi-language  │                         │
│  │  • DPI: 240        │                         │
│  │  • Parallel pages  │                         │
│  └────────────────────┘                         │
│                                                 │
│  Supported Scripts:                             │
│  eng, kan, hin, tam, tel, mar, urd, san,        │
│  mal, ben, guj, pan, ori, asm                   │
└─────────────────────────────────────────────────┘
```

---

## 4. SMART SPLITTING & MODE SELECTION

```
┌─────────────────────────────────────────────────┐
│         EXTRACTION MODE SELECTION               │
├─────────────────────────────────────────────────┤
│                                                 │
│  PDF Text (extracted)                           │
│      │                                          │
│      ▼                                          │
│  ┌─────────────────────────────────────┐        │
│  │  Is text ≤ 48,000 chars?            │        │
│  │  (Most single-chapter PDFs)         │        │
│  └──────┬──────────────┬───────────────┘        │
│         │ YES          │ NO (large PDF)         │
│         ▼              ▼                        │
│  ┌──────────────┐  ┌──────────────────────┐     │
│  │  FAST MODE   │  │  COMPLETE MODE       │     │
│  │  (Mark-band  │  │  (Page-section       │     │
│  │   parallel)  │  │   parallel)          │     │
│  │              │  │                      │     │
│  │  5 parallel  │  │  Split into 5-10     │     │
│  │  requests:   │  │  page-range sections │     │
│  │  • 1 Mark    │  │                      │     │
│  │  • 2 Mark    │  │  Q&A-aware:          │     │
│  │  • 3 Mark    │  │  Keeps answers with  │     │
│  │  • 4 Mark    │  │  their questions     │     │
│  │  • 5 Mark    │  │                      │     │
│  └──────┬───────┘  └──────────┬───────────┘     │
│         │                     │                 │
│         └──────────┬──────────┘                 │
│                    ▼                            │
│         [ LLM PROCESSING ]                      │
└─────────────────────────────────────────────────┘
```

---

## 5. LLM PROCESSING (with Fallback Chain)

```
┌─────────────────────────────────────────────────────────────────────┐
│                    LLM PROVIDER FALLBACK CHAIN                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Request ──→ ┌──────────────────────────────┐                       │
│              │  OPENAI (Primary)             │                       │
│              │  • gpt-4o-mini / gpt-4o       │                       │
│              │  • Up to 6 keys (parallel)    │                       │
│              │  • api.openai.com/v1          │                       │
│              └──────────┬───────────────────┘                        │
│                         │                                           │
│              ┌──────────┴───────────────────┐                       │
│              │ Success?                      │                       │
│              ├── YES ──→ Return result       │                       │
│              ├── 429 (rate limit)            │                       │
│              ├── 404 (model not found) ──────┼──┐                   │
│              ├── 500+ (server error)         │  │                   │
│              └── Timeout ────────────────────┘  │                   │
│                                                 ▼                   │
│              ┌──────────────────────────────────────┐               │
│              │  AZURE AI FOUNDRY (1st Fallback)     │               │
│              │  • DeepSeek-V4-Pro                   │               │
│              │  • odee-ai-foundry.services.ai.azure │               │
│              │  • Auto model-name override          │               │
│              └──────────┬───────────────────────────┘               │
│                         │                                           │
│              ┌──────────┴───────────────────┐                       │
│              │ Success?                      │                       │
│              ├── YES ──→ Return result       │                       │
│              └── FAIL ───────────────────────┼──┐                   │
│                                              │  │                   │
│                                              │  ▼                   │
│              ┌───────────────────────────────────────┐              │
│              │  ANTHROPIC CLAUDE (2nd Fallback)      │              │
│              │  • claude-sonnet-4                    │              │
│              │  • console.anthropic.com              │              │
│              │  • OpenAI-compatible adapter          │              │
│              └──────────┬────────────────────────────┘              │
│                         │                                           │
│              ┌──────────┴───────────────────┐                       │
│              ├── YES ──→ Return result       │                       │
│              └── FAIL ──→ RuntimeError       │                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 6. PROMPT & EXTRACTION LOGIC

```
┌─────────────────────────────────────────────────┐
│           PROMPT RENDERING & CALL               │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │  Prompt Template                          │  │
│  │  (config/karnataka_tsv_prompt.txt)        │  │
│  │                                           │  │
│  │  Injected values:                         │  │
│  │  • {{CLASS}} = grade                      │  │
│  │  • {{SUBJECT}} = subject                  │  │
│  │  • {{CHAPTER_NAME}} = chapter             │  │
│  │  • {{CONTENT}} = PDF text                 │  │
│  │  • {{LANGUAGE}} = output language         │  │
│  │  • {{BOARD_ID}} = board                   │  │
│  │  • {{QUESTION_SELECTION}} = filter        │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  Streaming API Call                       │  │
│  │  • temperature = 0.0 (deterministic)      │  │
│  │  • seed = 20240101 (reproducible)         │  │
│  │  • stream = True (avoid timeouts)         │  │
│  │  • max_tokens = 16000                     │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  Continuation Loop (if truncated)         │  │
│  │  • Up to 12 follow-up requests            │  │
│  │  • Lists already-captured questions       │  │
│  │  • Asks for remaining ones only           │  │
│  │  • Stops when no new questions returned   │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  Schema Validation & Retry                │  │
│  │  • Check 17-column compliance             │  │
│  │  • Detect column-shifted rows             │  │
│  │  • Auto-retry with correction directive   │  │
│  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

---

## 7. POST-PROCESSING & VALIDATION

```
┌─────────────────────────────────────────────────┐
│           POST-PROCESSING PIPELINE              │
├─────────────────────────────────────────────────┤
│                                                 │
│  Raw TSV from LLM                               │
│      │                                          │
│      ▼                                          │
│  ┌────────────────────────────────────┐         │
│  │ 1. MERGE TSV Parts                 │         │
│  │    • Combine per-band results      │         │
│  │    • Remap reordered columns       │         │
│  │    • Require exact 17 columns      │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 2. ROW VALIDATION & AUTO-FIX      │         │
│  │    • marks: must be 1-5            │         │
│  │    • question_type: MCQ/SA/LA/VLA  │         │
│  │    • difficulty: Easy/Medium/Hard  │         │
│  │    • cognitive_level: valid enum   │         │
│  │    • question_text: not empty      │         │
│  │    • Fix option column placement   │         │
│  │    • Drop unfixable rows           │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 3. DEDUPLICATION                   │         │
│  │    • Exact match (case-insensitive)│         │
│  │    • Prefix match (first 80 chars) │         │
│  │    • Strip question numbering      │         │
│  │    • Enforce max_questions cap     │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 4. NORMALIZE MARKS & TYPES        │         │
│  │    • Enforce mark → type mapping   │         │
│  │    • Move options to correct cols  │         │
│  │    • 1M: options + correct_answer  │         │
│  │    • 2-5M: two_to_five_* columns   │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 5. SOURCE SCRIPT FILTERING        │         │
│  │    • Detect PDF's script (Kannada, │         │
│  │      Hindi, English, etc.)         │         │
│  │    • Drop rows in wrong script     │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 6. STAMP KNOWN COLUMNS            │         │
│  │    • board_id = from config        │         │
│  │    • grade = from form             │         │
│  │    • subject = from form           │         │
│  │    • unit = chapter name           │         │
│  └────────────────┬───────────────────┘         │
│                   ▼                             │
│  ┌────────────────────────────────────┐         │
│  │ 7. FORMAT OPTIONS                  │         │
│  │    • JSON → "A) ... | B) ..."      │         │
│  │    • Shuffle answer positions      │         │
│  └────────────────────────────────────┘         │
│                                                 │
└─────────────────────────────────────────────────┘
```

---

## 8. OUTPUT FORMAT (17 Columns)

```
┌─────────────────────────────────────────────────────────────────────┐
│                     OUTPUT: 17-COLUMN TSV                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─── METADATA ────────────────────────────────────────────────┐    │
│  │ 1.  board_id          │ KARNATAKA_STATE / KARNATAKA_PUC     │    │
│  │ 2.  grade             │ 5-12                                │    │
│  │ 3.  subject           │ Science, Maths, English...          │    │
│  │ 4.  topic             │ Specific concept (Photosynthesis)   │    │
│  │ 5.  unit              │ Chapter name                        │    │
│  └────────────────────────────────────────────────────────────-┘    │
│                                                                     │
│  ┌─── CLASSIFICATION ─────────────────────────────────────────-┐    │
│  │ 6.  question_type     │ MCQ / SA / LA / VLA / Essay         │    │
│  │ 7.  question_from     │ LBA                                 │    │
│  │ 8.  marks             │ 1 / 2 / 3 / 4 / 5                  │    │
│  │ 9.  difficulty        │ Easy / Medium / Hard                │    │
│  │ 10. cognitive_level   │ Remembering / Understanding /       │    │
│  │                       │ Applying / Analyzing                │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  ┌─── QUESTION & ANSWER (1-Mark MCQ) ─────────────────────────┐    │
│  │ 11. question_text_en  │ The full question text              │    │
│  │ 12. options           │ {"A":"...","B":"...","C":"..."}     │    │
│  │ 13. correct_answer    │ A / B / C / D                       │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  ┌─── ENRICHMENT (Generated) ─────────────────────────────────┐    │
│  │ 14. easy_explanation  │ 2-4 sentence explanation            │    │
│  │ 15. memory_tip        │ Mnemonic / memory aid               │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  ┌─── QUESTION & ANSWER (2-5 Mark) ───────────────────────────┐    │
│  │ 16. two_to_five_options         │ Options (if printed)      │    │
│  │ 17. two_to_five_correct_answer  │ Full answer text          │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 9. FINAL DELIVERY

```
┌─────────────────────────────────────────────────┐
│              OUTPUT & EXPORT                     │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │  JSON Response (to frontend)              │  │
│  │  • tsv: raw TSV string                    │  │
│  │  • rows: parsed array of row objects      │  │
│  │  • columns: TSV_COLUMNS list              │  │
│  │  • count: number of questions             │  │
│  │  • warnings: extraction issues            │  │
│  │  • requests: API calls made               │  │
│  │  • tokens: prompt + completion usage      │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  Frontend Preview                         │  │
│  │  • Scrollable table view                  │  │
│  │  • Per-row data with all 17 columns       │  │
│  │  • Warnings displayed                     │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  POST /api/export_tsv                     │  │
│  │  • TSV → .xlsx (openpyxl + pandas)        │  │
│  │  • Multi-subject batch export             │  │
│  │  • One sheet per subject                  │  │
│  └──────────────┬────────────────────────────┘  │
│                 ▼                                │
│  ┌───────────────────────────────────────────┐  │
│  │  📥 Download .xlsx                        │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
└─────────────────────────────────────────────────┘
```

---

## 10. DATABASE (Persistent Storage)

```
┌─────────────────────────────────────────────────┐
│           DATABASE (PostgreSQL)                  │
├─────────────────────────────────────────────────┤
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │  curriculum_master                        │  │
│  │  • curriculum_id (PK)                     │  │
│  │  • board_id, grade, subject               │  │
│  │  • chapter_heading, unit, topic           │  │
│  │  • language, is_active                    │  │
│  │  • Indexes: partition, heading            │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │  questions                                │  │
│  │  • question_id (PK, SHA-256)              │  │
│  │  • All 17 TSV columns                     │  │
│  │  • validation_status (PENDING/APPROVED)   │  │
│  │  • curriculum_status (ACTIVE/ORPHAN)      │  │
│  │  • CHECK constraints on all enums         │  │
│  │  • Indexes: partition, source             │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │  error_log                                │  │
│  │  • id (PK, BIGSERIAL)                     │  │
│  │  • source_reference, stage                │  │
│  │  • reason, raw_output                     │  │
│  │  • Stages: INGEST/EXTRACT/NORMALIZE/      │  │
│  │            VALIDATE/UPSERT                │  │
│  │  • Indexes: source, stage                 │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
└─────────────────────────────────────────────────┘
```

---

## COMPLETE END-TO-END FLOW SUMMARY

```
┌──────────┐    ┌──────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────┐
│  USER    │    │ BACKEND  │    │   PIPELINE   │    │    LLM     │    │  OUTPUT  │
│          │    │ (FastAPI) │    │   ENGINE     │    │  PROVIDER  │    │          │
└────┬─────┘    └────┬─────┘    └──────┬───────┘    └─────┬──────┘    └────┬─────┘
     │               │                 │                   │               │
     │ Upload PDF    │                 │                   │               │
     │──────────────>│                 │                   │               │
     │               │ Extract Text    │                   │               │
     │               │────────────────>│                   │               │
     │               │                 │                   │               │
     │               │                 │ pypdf/pdfminer/   │               │
     │               │                 │ OCR               │               │
     │               │                 │                   │               │
     │               │                 │ Render Prompt     │               │
     │               │                 │ (5 parallel by    │               │
     │               │                 │  mark band)       │               │
     │               │                 │                   │               │
     │               │                 │ Stream Request ──>│               │
     │               │                 │                   │ OpenAI        │
     │               │                 │                   │ (or Azure     │
     │               │                 │                   │  or Claude)   │
     │               │                 │<── TSV Response ──│               │
     │               │                 │                   │               │
     │               │                 │ Post-Process:     │               │
     │               │                 │ • Validate        │               │
     │               │                 │ • Deduplicate     │               │
     │               │                 │ • Normalize       │               │
     │               │                 │ • Stamp           │               │
     │               │                 │                   │               │
     │               │<────────────────│                   │               │
     │               │  17-col TSV     │                   │               │
     │               │                 │                   │               │
     │<──────────────│                 │                   │               │
     │  JSON + Table │                 │                   │               │
     │               │                 │                   │               │
     │ Export .xlsx   │                 │                   │               │
     │──────────────>│                 │                   │               │
     │<──────────────│                 │                   │  ┌───────────┐│
     │  Download     │                 │                   │  │  .xlsx    ││
     │               │                 │                   │  │  file     ││
     │               │                 │                   │  └───────────┘│
```

---

## TECHNOLOGY STACK

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Next.js + React | Web UI |
| Backend | FastAPI + Uvicorn | REST API |
| PDF (text) | pypdf + pdfminer | Text extraction |
| PDF (scanned) | Tesseract + pdf2image | OCR |
| LLM Primary | OpenAI (gpt-4o-mini) | Question extraction |
| LLM Fallback 1 | Azure AI Foundry (DeepSeek-V4-Pro) | Auto-fallback |
| LLM Fallback 2 | Anthropic (Claude Sonnet 4) | Last-resort fallback |
| Export | pandas + openpyxl | Excel generation |
| Database | PostgreSQL | Persistent storage |
| Container | Docker + docker-compose | Deployment |

---

## ENVIRONMENT VARIABLES

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` (1-6) | Primary LLM keys (round-robin) |
| `AZURE_OPENAI_API_KEY` | Azure fallback key |
| `AZURE_OPENAI_ENDPOINT` | Azure resource URL |
| `AZURE_OPENAI_DEPLOYMENT` | Azure model deployment name |
| `ANTHROPIC_API_KEY` (1-3) | Claude fallback keys |
| `APP_PASSWORD` | API access gate |
| `ALLOWED_ORIGINS` | CORS whitelist |
| `TESSERACT_CMD` | OCR binary path |
| `POPPLER_PATH` | PDF renderer path |
| `OCR_LANG` | Tesseract language packs |
