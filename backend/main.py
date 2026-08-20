"""
backend/main.py
---------------
FastAPI backend for the ODEE PDF → Questions → Excel extractor.

Drives the Karnataka-Board TSV extraction path (pipeline/tsv_extractor.py). The
Next.js frontend calls these endpoints:

  GET  /api/health      — liveness probe (open, for platform health checks).
  GET  /api/config      — level/subject/model presets for the UI form (open).
  POST /api/extract_tsv — multipart PDF upload + params → TSV rows JSON (gated).
  POST /api/export_tsv  — TSV string → .xlsx download (gated).

Configuration is entirely environment-driven — see .env.example:

  OPENAI_API_KEY   server-side key, so users never supply their own
  APP_PASSWORD     shared password for the gated endpoints (blank ⇒ gate off)
  ALLOWED_ORIGINS  comma-separated CORS allowlist (blank ⇒ all origins)
  MAX_UPLOAD_MB    upload size cap in megabytes (default 30)
  LOG_JSON         set to 1 to emit one JSON object per log line

Run:  uvicorn backend.main:app --port 8000  (from the repo root)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the repo root is importable when run as `uvicorn backend.main:app`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import logging
import os
import re
import secrets
import tempfile
import time
import urllib.parse
import uuid
from typing import List

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from pipeline.pdf_extract import (
    _fast_text_pypdf,
    extract_pdf_text,
    needs_visual_read,
    resolve_pdf_source_type,
    sanitize_extracted_text,
    split_pdf_into_sections,
)
from pipeline.page_transcribe import (
    extraction_deployment_name,
    transcribe_pdf_pages,
    vision_client_for,
)
from pipeline.pdf_images import (
    DIAGRAM_COLUMN,
    attach_diagram_links,
    diagram_dir,
    extract_pdf_images,
    is_safe_diagram_name,
)
from pipeline.ingester import _extract_text_layer
from pipeline.tsv_extractor import (
    TSV_COLUMNS,
    DEFAULT_GEMINI_MODEL,
    InputTooLargeError,
    extract_tsv,
    extract_tsv_chapterwise,
    extract_tsv_sectionwise,
    is_kannada_medium,
    merge_tsv_parts,
    parse_tsv,
    tsv_sheets_to_workbook,
    tsv_to_workbook,
    _build_azure_client,
    _build_gemini_client,
)

# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

# Load a local .env for development convenience. Real deployments inject env
# vars directly, so a missing file is normal and never an error. override=False
# means an explicitly-exported variable always wins over the file.
#
# ODEE_SKIP_DOTENV exists for the tests: they reimport this module under a
# patched environment, and without the opt-out a developer's local .env would
# leak back in and make results depend on an untracked file.
if not os.environ.get("ODEE_SKIP_DOTENV"):
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    except ImportError:  # python-dotenv absent — env must come from the process
        pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


# Accept OPENAI_API_KEY_1 as an intuitive alias for the first pool slot.
OPENAI_API_KEY = _env("OPENAI_API_KEY") or _env("OPENAI_API_KEY_1")

# Extra keys let the extractor round-robin chapter/mark-band requests across
# several OpenAI accounts instead of queuing them all behind one key's rate
# limit — see pipeline/tsv_extractor._extract_units. Blank slots are ignored,
# so operators can fill in as few or as many (up to 6) as they have.
OPENAI_API_KEYS = [
    k for k in (
        OPENAI_API_KEY,
        _env("OPENAI_API_KEY_2"), _env("OPENAI_API_KEY_3"), _env("OPENAI_API_KEY_4"),
        _env("OPENAI_API_KEY_5"), _env("OPENAI_API_KEY_6"),
    ) if k
]

# Anthropic API keys — used as automatic fallback when OpenAI fails (rate
# limit, timeout, 5xx). When set, each OpenAI client is paired with a Claude
# client so a transient OpenAI failure still produces results.
ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY")
ANTHROPIC_API_KEYS = [
    k for k in (
        ANTHROPIC_API_KEY,
        _env("ANTHROPIC_API_KEY_2"), _env("ANTHROPIC_API_KEY_3"),
    ) if k
]

# Azure OpenAI — used as the FIRST fallback before Anthropic.
# Chain: OpenAI (primary) → Azure OpenAI → Anthropic Claude.
AZURE_OPENAI_CONFIG = None
_azure_key = _env("AZURE_OPENAI_API_KEY")
_azure_endpoint = _env("AZURE_OPENAI_ENDPOINT")
if _azure_key and _azure_endpoint:
    AZURE_OPENAI_CONFIG = {
        "api_key": _azure_key,
        "endpoint": _azure_endpoint,
        "deployment": _env("AZURE_OPENAI_DEPLOYMENT"),
        "api_version": _env("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    }

GEMINI_MODEL = _env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
GEMINI_API_KEYS = [
    k for k in (
        _env("GEMINI_API_KEY") or _env("GEMINI_API_KEY_1"),
        _env("GEMINI_API_KEY_2"), _env("GEMINI_API_KEY_3"),
        _env("GEMINI_API_KEY_4"), _env("GEMINI_API_KEY_5"),
    ) if k
]

APP_PASSWORD = _env("APP_PASSWORD")
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 30)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MIN_QUESTIONS_PER_PDF = _env_int("MIN_QUESTIONS_PER_PDF", 80)
MAX_QUESTIONS_PER_PDF = _env_int("MAX_QUESTIONS_PER_PDF", 100)
_ALLOWED_ORIGINS_RAW = _env("ALLOWED_ORIGINS")
ALLOWED_ORIGINS = [o.strip() for o in _ALLOWED_ORIGINS_RAW.split(",") if o.strip()]

# --- Smart provider selection ---
# If Azure is configured and OpenAI has no working keys (or no credits),
# use Azure directly as primary to avoid wasted fallback latency.
USE_AZURE_AS_PRIMARY = bool(AZURE_OPENAI_CONFIG) and not OPENAI_API_KEYS

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("odee.api")
logging.basicConfig(
    level=getattr(logging, _env("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
_LOG_JSON = _env("LOG_JSON", "0") == "1"


# #region agent log
def _agent_dbg(hypothesis_id: str, location: str, message: str, data: dict | None = None) -> None:
    try:
        payload = {
            "sessionId": "56cf54",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": int(time.time() * 1000),
        }
        with open(Path(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        pass
# #endregion


def log_event(event: str, **fields) -> None:
    """Emit one structured log line.

    Never pass an API key or any other secret in *fields* — these lines go to
    the platform's log aggregator.
    """
    if _LOG_JSON:
        safe = {
            k: sanitize_extracted_text(v) if isinstance(v, str) else v
            for k, v in fields.items()
        }
        logger.info(json.dumps({"event": event, **safe}, default=str))
    else:
        logger.info("%s %s", event, " ".join(f"{k}={v}" for k, v in fields.items()))


app = FastAPI(title="ODEE Extraction API", version="1.1.0")

# An empty ALLOWED_ORIGINS means "any origin" — convenient locally, wrong in
# production, so it is called out loudly at boot rather than failing silently.
if ALLOWED_ORIGINS:
    _cors_origins = ALLOWED_ORIGINS
else:
    _cors_origins = ["*"]
    logger.warning(
        "ALLOWED_ORIGINS is unset — accepting requests from ANY origin. "
        "Set it to your frontend URL before exposing this publicly."
    )

if not APP_PASSWORD:
    logger.warning(
        "APP_PASSWORD is unset — /api/extract_tsv and /api/export_tsv are "
        "UNAUTHENTICATED. Set it before exposing this publicly."
    )
if not OPENAI_API_KEYS and not AZURE_OPENAI_CONFIG and not ANTHROPIC_API_KEYS and not GEMINI_API_KEYS:
    logger.warning(
        "No LLM API key configured — extraction will fail. Set OPENAI_API_KEY, "
        "AZURE_OPENAI_API_KEY, or GEMINI_API_KEY in the backend .env file."
    )
elif not OPENAI_API_KEYS and AZURE_OPENAI_CONFIG:
    logger.info("OPENAI_API_KEY is unset — using Azure OpenAI as the primary provider.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------


def require_access(x_access_password: str = Header(default="")) -> None:
    """Gate an endpoint behind the shared password.

    A blank APP_PASSWORD disables the check entirely so local development needs
    no setup. compare_digest keeps the comparison constant-time.
    """
    if not APP_PASSWORD:
        return
    if not secrets.compare_digest(x_access_password or "", APP_PASSWORD):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing access password.",
        )


def _resolve_api_key(supplied: str) -> str:
    """Prefer a caller-supplied key, else fall back to the server's own."""
    key = (supplied or "").strip() or (OPENAI_API_KEYS[0] if OPENAI_API_KEYS else "")
    if not key and AZURE_OPENAI_CONFIG:
        key = AZURE_OPENAI_CONFIG["api_key"]
    if not key:
        raise HTTPException(
            status_code=503,
            detail=(
                "The server has no API key configured. Set OPENAI_API_KEY or "
                "AZURE_OPENAI_API_KEY in the backend environment."
            ),
        )
    return key


def _resolve_api_keys(supplied: str) -> tuple[list[str], str]:
    """Return (keys, provider) — picks the best available provider.

    Priority:
    1. Caller-supplied key (their account)
    2. Server's OpenAI key pool (if configured)
    3. Azure key (if configured — used as a dummy key since Azure client is
       built separately; the key just needs to be non-empty to pass validation)

    The actual Azure/fallback routing happens in _build_clients.
    """
    supplied = (supplied or "").strip()
    if supplied:
        return [supplied], "openai"

    if OPENAI_API_KEYS:
        return OPENAI_API_KEYS, "openai"

    # No OpenAI keys — if Azure is configured, use a placeholder key so the
    # pipeline starts. The _build_clients function will build Azure clients
    # directly when it sees azure_config is set and primary keys are dummy.
    if AZURE_OPENAI_CONFIG:
        return [AZURE_OPENAI_CONFIG["api_key"]], "azure"

    raise HTTPException(
        status_code=503,
        detail=(
            "No API key configured. Set OPENAI_API_KEY or AZURE_OPENAI_API_KEY "
            "in the backend environment (.env file)."
        ),
    )


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, aborting once it exceeds *max_bytes*.

    Streaming in chunks matters: a plain ``await upload.read()`` buffers the
    whole file into memory first, so an oversized upload would already have
    done the damage by the time any size check ran.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"File is larger than the {max_bytes // (1024 * 1024)} MB limit. "
                    "Upload a single chapter rather than a whole textbook."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Open endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict:
    """Liveness probe. Intentionally unauthenticated and free of config detail."""
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict:
    """Presets the UI form is built from. Safe to call unauthenticated."""
    return {
        "tsv_languages": [
            "auto", "en", "kn", "hi", "ta", "te", "mr", "ur", "sa", "ml", "bn", "gu", "pa", "or", "as",
        ],
        "question_selections": QUESTION_SELECTIONS,
        "tsv_columns": TSV_COLUMNS,
        "tsv_models": TSV_MODELS,
        "levels": LEVELS,
        "extraction_modes": [
            {"id": "complete", "label": "Maximum — keep generating until about 100 questions"},
        ],
        "pdf_source_types": [
            {"id": "auto", "label": "Auto-detect (textbook vs LBA / Q&A booklet)"},
            {"id": "textbook", "label": "Textbook chapter — generate up to ~100 questions"},
            {"id": "lba", "label": "LBA / Q&A booklet — copy printed questions & answers only"},
        ],
        # Lets the UI show a password field only when the gate is actually on,
        # and skip asking for an API key when the server already has one.
        "auth_required": bool(APP_PASSWORD),
        "server_key_configured": bool(
            OPENAI_API_KEYS or AZURE_OPENAI_CONFIG or ANTHROPIC_API_KEYS or GEMINI_API_KEYS
        ),
        # How many API key slots are filled in — lets the UI say
        # "extracting with N keys in parallel" instead of just yes/no.
        "server_key_count": len(OPENAI_API_KEYS) if OPENAI_API_KEYS else (
            len(GEMINI_API_KEYS) if GEMINI_API_KEYS else (
                1 if AZURE_OPENAI_CONFIG or ANTHROPIC_API_KEYS else 0
            )
        ),
        "fallback_configured": bool(AZURE_OPENAI_CONFIG or ANTHROPIC_API_KEYS),
        "llm_provider": "azure" if USE_AZURE_AS_PRIMARY else "openai",
        "kannada_extraction_model": GEMINI_MODEL,
        "kannada_correction_model": "gpt-4o",
        "gemini_configured": bool(GEMINI_API_KEYS),
        "question_target": {
            "minimum": MIN_QUESTIONS_PER_PDF,
            "maximum": MAX_QUESTIONS_PER_PDF,
        },
        "max_upload_mb": MAX_UPLOAD_MB,
    }


# ---------------------------------------------------------------------------
# Karnataka-Board LBA → strict TSV mode
# ---------------------------------------------------------------------------

QUESTION_SELECTIONS = [
    "All Questions", "Only 1 Mark", "Only 2-5 Marks", "MCQs Only", "Long Answers Only",
]

# Model presets. The field is a free-text combo box, so this is a shortlist.
TSV_MODELS = [
    "gemini-2.5-flash",  # default for Kannada-medium extraction
    "gpt-4o",            # English extraction + Kannada wording correction
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4.1",
]

# Subject lists by level. Every school subject is offered in both English
# medium and Kannada medium — medium is chosen separately in the UI.
_SCHOOL_SUBJECTS = [
    "Kannada", "English", "Hindi", "Mathematics", "Science", "Social Science",
    "Sanskrit",
]
_PUC_SUBJECTS = [
    "Physics", "Chemistry", "Mathematics", "Biology", "Electronics",
    "Computer Science", "Statistics", "Accountancy", "Business Studies",
    "Economics", "History", "Political Science", "Sociology", "Psychology",
    "Geography", "Kannada", "English", "Hindi", "Sanskrit",
]

# Level presets — from 5th standard to 2nd PUC.
LEVELS = [
    {"id": "CLASS5", "label": "Class 5", "board_id": "KARNATAKA_STATE",
     "grade": "5", "subjects": _SCHOOL_SUBJECTS},
    {"id": "CLASS6", "label": "Class 6", "board_id": "KARNATAKA_STATE",
     "grade": "6", "subjects": _SCHOOL_SUBJECTS},
    {"id": "CLASS7", "label": "Class 7", "board_id": "KARNATAKA_STATE",
     "grade": "7", "subjects": _SCHOOL_SUBJECTS},
    {"id": "CLASS8", "label": "Class 8", "board_id": "KARNATAKA_STATE",
     "grade": "8", "subjects": _SCHOOL_SUBJECTS},
    {"id": "CLASS9", "label": "Class 9", "board_id": "KARNATAKA_STATE",
     "grade": "9", "subjects": _SCHOOL_SUBJECTS},
    {"id": "SSLC", "label": "SSLC — Class 10", "board_id": "KARNATAKA_STATE",
     "grade": "10", "subjects": _SCHOOL_SUBJECTS},
    {"id": "PUC1", "label": "1st PUC — Class 11", "board_id": "KARNATAKA_PUC",
     "grade": "11", "subjects": _PUC_SUBJECTS},
    {"id": "PUC2", "label": "2nd PUC — Class 12", "board_id": "KARNATAKA_PUC",
     "grade": "12", "subjects": _PUC_SUBJECTS},
]


# Raised by pdf2image / pytesseract when the OCR toolchain is absent. These
# mean "this machine cannot read scans", never "this file is broken".
_OCR_DEPENDENCY_ERRORS = {
    "PDFInfoNotInstalledError",
    "PDFPageCountError",
    "PDFPopplerTimeoutError",
    "TesseractNotFoundError",
    "TesseractError",
}

_OCR_MISSING_DETAIL = (
    "This PDF is a scan with no text layer, so it needs OCR — but the OCR "
    "tools are not installed on the server. The PDF itself is fine. "
    "Install poppler and tesseract (with the language pack matching the PDF's "
    "script), or run the backend via the provided Dockerfile, which includes "
    "them. On Windows: install poppler and Tesseract-OCR, then set "
    "POPPLER_PATH, TESSERACT_CMD and OCR_LANG in .env."
)

_OCR_RUNTIME_DETAIL = (
    "This PDF is a scan, so it needs OCR. The file itself is fine, but "
    "Tesseract could not read it. Check TESSERACT_CMD, TESSDATA_PREFIX, and "
    "that the language pack for this textbook is installed (for example kan "
    "for Kannada-medium books)."
)


def _is_ocr_failure(exc: BaseException) -> bool:
    seen = []
    current = exc
    while current is not None and current not in seen:
        seen.append(current)
        name = type(current).__name__
        if name in _OCR_DEPENDENCY_ERRORS:
            return True
        lowered = f"{name} {current}".lower()
        if "tesseract" in lowered or "traineddata" in lowered or "poppler" in lowered:
            return True
        current = current.__cause__ or current.__context__
    return False


# ---------------------------------------------------------------------------
# PDF metadata auto-detection (heuristic, no LLM)
# ---------------------------------------------------------------------------


def detect_metadata_from_text(text: str) -> dict:
    """Detect board, grade, subject, and chapter from PDF text (first few pages)."""
    text_lower = text.lower()
    first_2000 = text[:2000]  # Focus on cover/title page

    # --- Board & Grade detection ---
    board_id = ""
    grade = ""
    level_id = ""

    # PUC patterns (check first — more specific)
    if any(p in text_lower for p in ["2nd puc", "ii puc", "second puc", "class 12", "class xii", "class-12", "12th"]):
        board_id = "KARNATAKA_PUC"
        grade = "12"
        level_id = "PUC2"
    elif any(p in text_lower for p in ["1st puc", "i puc", "first puc", "class 11", "class xi", "class-11", "11th"]):
        board_id = "KARNATAKA_PUC"
        grade = "11"
        level_id = "PUC1"
    elif any(p in text_lower for p in ["sslc", "class 10", "class x ", "class-10", "10th standard", "10th std", "10th"]):
        board_id = "KARNATAKA_STATE"
        grade = "10"
        level_id = "SSLC"
    elif any(p in text_lower for p in ["class 9", "class ix", "class-9", "9th standard", "9th std", "9th"]):
        board_id = "KARNATAKA_STATE"
        grade = "9"
        level_id = "CLASS9"
    elif any(p in text_lower for p in ["class 8", "class viii", "class-8", "8th standard", "8th std", "8th"]):
        board_id = "KARNATAKA_STATE"
        grade = "8"
        level_id = "CLASS8"
    elif any(p in text_lower for p in ["class 7", "class vii", "class-7", "7th standard", "7th std", "7th"]):
        board_id = "KARNATAKA_STATE"
        grade = "7"
        level_id = "CLASS7"
    elif any(p in text_lower for p in ["class 6", "class vi", "class-6", "6th standard", "6th std", "6th"]):
        board_id = "KARNATAKA_STATE"
        grade = "6"
        level_id = "CLASS6"
    elif any(p in text_lower for p in ["class 5", "class v ", "class-5", "5th standard", "5th std", "5th"]):
        board_id = "KARNATAKA_STATE"
        grade = "5"
        level_id = "CLASS5"

    # Fallback: try to detect grade from common filename patterns in text
    if not grade:
        grade_match = re.search(r'\b(\d{1,2})(?:th|st|nd|rd)\b', text_lower[:500])
        if grade_match:
            g = grade_match.group(1)
            if 5 <= int(g) <= 12:
                grade = g
                board_id = "KARNATAKA_PUC" if int(g) >= 11 else "KARNATAKA_STATE"
                level_id = {"5": "CLASS5", "6": "CLASS6", "7": "CLASS7", "8": "CLASS8",
                           "9": "CLASS9", "10": "SSLC", "11": "PUC1", "12": "PUC2"}.get(g, "")

    # --- Subject detection ---
    subject = ""
    SUBJECT_PATTERNS = [
        (r'\bphysics\b', 'Physics'),
        (r'\bchemistry\b', 'Chemistry'),
        (r'\bmathematics\b|\bmaths\b|\u0c97\u0ca3\u0cbf\u0ca4', 'Mathematics'),
        (r'\bbiology\b', 'Biology'),
        (r'\bscience\b(?!\s+(?:social|political))|\u0cb5\u0cbf\u0c9c\u0ccd\u0c9e\u0cbe\u0ca8', 'Science'),
        (r'\bsocial\s+science\b|\bsocial\b|\u0cb8\u0cae\u0cbe\u0c9c', 'Social Science'),
        (r'\baccountancy\b', 'Accountancy'),
        (r'\bbusiness\s+studies\b', 'Business Studies'),
        (r'\beconomics\b', 'Economics'),
        (r'\bcomputer\s+science\b', 'Computer Science'),
        (r'\bstatistics\b', 'Statistics'),
        (r'\bhistory\b', 'History'),
        (r'\bpolitical\s+science\b', 'Political Science'),
        (r'\bsociology\b', 'Sociology'),
        (r'\bpsychology\b', 'Psychology'),
        (r'\bgeography\b', 'Geography'),
        (r'\belectronics\b', 'Electronics'),
        (r'\bkannada\b|\u0c95\u0ca8\u0ccd\u0ca8\u0ca1', 'Kannada'),
        (r'\bhindi\b|\u0939\u093f\u0928\u094d\u0926\u0940|\u0939\u093f\u0902\u0926\u0940', 'Hindi'),
        (r'\benglish\b', 'English'),
        (r'\bsanskrit\b|\u0938\u0902\u0938\u094d\u0915\u0943\u0924', 'Sanskrit'),
    ]

    for pattern, subj_name in SUBJECT_PATTERNS:
        if re.search(pattern, text_lower if 'kannada' not in pattern.lower() else text[:3000]):
            subject = subj_name
            break

    # --- Chapter detection ---
    chapter_name = ""
    # Try "Chapter N: Title" or "Chapter N - Title" patterns
    ch_match = re.search(
        r'chapter\s*[\-:.]?\s*\d+\s*[\-:.]\s*(.+?)(?:\n|$)',
        first_2000, re.IGNORECASE
    )
    if ch_match:
        chapter_name = ch_match.group(1).strip()[:80]

    # Confidence
    detected_count = sum(1 for v in [board_id, grade, subject] if v)
    confidence = "high" if detected_count == 3 else "medium" if detected_count >= 2 else "low"

    return {
        "board_id": board_id,
        "grade": grade,
        "subject": subject,
        "chapter_name": chapter_name,
        "level_id": level_id,
        "confidence": confidence,
    }


@app.post("/api/detect_metadata", dependencies=[Depends(require_access)])
async def detect_metadata_endpoint(
    file: UploadFile = File(...),
) -> dict:
    """Auto-detect board, class, subject, and chapter from PDF cover pages."""
    data = await _read_capped(file, MAX_UPLOAD_BYTES)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file was empty.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        try:
            text = _fast_text_pypdf(tmp_path)
            if not text or len(text.strip()) < 50:
                text = _extract_text_layer(tmp_path)
        except Exception:
            text = ""

        if not text:
            return {
                "board_id": "", "grade": "", "subject": "",
                "chapter_name": "", "level_id": "", "confidence": "low",
            }

        return detect_metadata_from_text(text)
    finally:
        os.unlink(tmp_path)


@app.post("/api/extract_tsv", dependencies=[Depends(require_access)])
async def extract_tsv_endpoint(
    request: Request,
    file: UploadFile = File(...),
    class_value: str = Form("10"),
    subject: str = Form("Science"),
    chapter_name: str = Form(""),
    question_selection: str = Form("All Questions"),
    language: str = Form("auto"),
    board_id: str = Form("KARNATAKA_STATE"),
    model: str = Form("gpt-4o"),
    api_key: str = Form(""),
    max_tokens: int = Form(16000),
    mode: str = Form("complete"),
    pdf_source_type: str = Form("auto"),
) -> dict:
    run_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    kannada = is_kannada_medium(language)
    if kannada:
        if not GEMINI_API_KEYS:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Kannada-medium extraction uses Gemini 2.5 Flash. "
                    "Set GEMINI_API_KEY in the backend .env file."
                ),
            )
        resolved_keys, provider = GEMINI_API_KEYS, "gemini"
        model = GEMINI_MODEL
    else:
        resolved_keys, provider = _resolve_api_keys(api_key)

    data = await _read_capped(file, MAX_UPLOAD_BYTES)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file was empty.")

    log_event(
        "extract.start",
        run_id=run_id,
        filename=file.filename or "upload.pdf",
        bytes=len(data),
        mode=mode,
        model=model,
        provider=provider,
        api_keys=len(resolved_keys),
        subject=subject,
        class_value=class_value,
        selection=question_selection,
        language=language,
    )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    diagram_files = []
    try:
        # extract_pdf_text falls back pypdf → pdfminer → OCR, but pdfminer
        # raises on a corrupt or non-PDF payload rather than returning empty.
        # Without this guard that surfaces as an unhandled 500 + stack trace.
        try:
            transcribe_fn = None
            extract_azure = dict(AZURE_OPENAI_CONFIG or {})
            gpt4o = extraction_deployment_name(AZURE_OPENAI_CONFIG) or "gpt-4o"
            if extract_azure:
                extract_azure["deployment"] = gpt4o
            correction_client = None
            correction_model = ""
            vision_model = ""
            if kannada:
                gemini_client = _build_gemini_client(resolved_keys[0])
                if not gemini_client:
                    raise HTTPException(
                        status_code=503,
                        detail="GEMINI_API_KEY is set but a Gemini client could not be created.",
                    )
                vision_model = GEMINI_MODEL
                def transcribe_fn(path, _client=gemini_client, _model=GEMINI_MODEL, _lang=language):
                    return transcribe_pdf_pages(path, _client, _model, _lang, azure_config=None)
                if AZURE_OPENAI_CONFIG:
                    correction_client = _build_azure_client(extract_azure)
                    correction_model = gpt4o
                log_event("extract.vision_read", run_id=run_id, model=vision_model, provider="gemini")
            else:
                if USE_AZURE_AS_PRIMARY:
                    model = gpt4o
                vision_client, vision_model = vision_client_for(
                    AZURE_OPENAI_CONFIG, deployment=gpt4o,
                )
                if language.strip().lower() != "en" and vision_client and vision_model:
                    def transcribe_fn(path, _client=vision_client, _model=vision_model, _lang=language, _cfg=extract_azure):
                        return transcribe_pdf_pages(path, _client, _model, _lang, azure_config=_cfg)
                    log_event("extract.vision_read", run_id=run_id, model=vision_model)
                elif language.strip().lower() not in ("", "en"):
                    log_event("extract.vision_skipped", run_id=run_id)
            # #region agent log
            _agent_dbg("H1", "backend/main.py:extract_start", "extract config", {
                "run_id": run_id, "language": language, "mode": mode, "model": model,
                "gpt4o": gpt4o, "azure_deployment": (extract_azure or {}).get("deployment"),
                "vision_attached": transcribe_fn is not None, "vision_model": vision_model or "",
                "want_en": language.strip().lower() == "en",
                "provider": provider, "kannada": kannada,
                "correction_model": correction_model,
            })
            # #endregion
            pdf_text = extract_pdf_text(
                tmp_path, language=language, transcribe_fn=transcribe_fn,
            )
        except HTTPException:
            raise
        except Exception as exc:
            name = type(exc).__name__
            if _is_ocr_failure(exc):
                # The PDF is fine — it is a scan, and OCR failed or is missing.
                log_event("extract.ocr_missing", run_id=run_id, error=str(exc)[:200])
                detail = (
                    _OCR_RUNTIME_DETAIL
                    if "tesseract" in f"{name} {exc}".lower()
                    else _OCR_MISSING_DETAIL
                )
                raise HTTPException(status_code=503, detail=detail)
            lowered = str(exc).lower()
            if "deployment" in lowered or "vision" in lowered or "image_url" in lowered:
                log_event("extract.vision_failed", run_id=run_id, error=str(exc)[:300])
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Could not read the textbook pages. For Kannada medium set "
                        "GEMINI_API_KEY. For other media set AZURE_VISION_DEPLOYMENT "
                        "in .env to the GPT-4o deployment name in Azure AI Foundry."
                    ),
                )
            log_event("extract.unreadable", run_id=run_id, error=str(exc)[:200])
            raise HTTPException(
                status_code=400,
                detail=(
                    "The file could not be read as a PDF. Check that it is a "
                    f"valid, uncorrupted PDF document. ({name})"
                ),
            )

        if not (pdf_text and pdf_text.strip()):
            log_event("extract.no_text", run_id=run_id)
            raise HTTPException(
                status_code=422,
                detail=(
                    "No extractable text. The PDF appears to be scanned, and OCR "
                    "either is not installed or could not read it. If the scan is "
                    "in a script this server's OCR doesn't have a language pack "
                    "for, install the matching tesseract-ocr-<lang> package."
                ),
            )

        log_event(
            "extract.text_extracted",
            run_id=run_id,
            text_length=len(pdf_text),
            first_200=pdf_text[:200].replace('\n', ' '),
        )

        try:
            resolved_source = resolve_pdf_source_type(pdf_text, pdf_source_type)
            textbook_mode = resolved_source == "textbook"
            log_event(
                "extract.source_type",
                run_id=run_id,
                requested=pdf_source_type,
                resolved=resolved_source,
            )
            if textbook_mode:
                # Textbook: full chapter parts + generate grounded questions.
                sections = split_pdf_into_sections(
                    tmp_path, pdf_text,
                    desired_sections=6,
                    max_pages=40,
                    max_chars=48_000,
                    volume_mode=True,
                    source_type="textbook",
                )
                generate_from_content = True
                min_questions = MIN_QUESTIONS_PER_PDF
                max_questions = MAX_QUESTIONS_PER_PDF
            else:
                # LBA / Q&A booklet: only the printed question paper + answers.
                sections = split_pdf_into_sections(
                    tmp_path, pdf_text,
                    desired_sections=4,
                    max_pages=40,
                    max_chars=48_000,
                    volume_mode=False,
                    source_type="lba",
                )
                generate_from_content = False
                min_questions = 0
                max_questions = 0
            if not sections:
                sections = [("Full chapter", pdf_text)]
            outcome = extract_tsv_sectionwise(
                sections, class_value, subject, question_selection,
                api_keys=resolved_keys, model=model, max_tokens=min(int(max_tokens), 16384),
                language=language, board_id=board_id, chapter_name=chapter_name,
                min_questions=min_questions,
                max_questions=max_questions,
                provider=provider,
                anthropic_keys=None if kannada else (ANTHROPIC_API_KEYS or None),
                azure_config=None if kannada else extract_azure,
                generate_from_content=generate_from_content,
                correction_client=correction_client if kannada else None,
                correction_model=correction_model if kannada else "",
            )
            tsv = outcome.tsv
            try:
                diagram_files = extract_pdf_images(
                    tmp_path, str(diagram_dir(run_id)),
                )
                log_event(
                    "extract.diagrams",
                    run_id=run_id,
                    count=len(diagram_files),
                )
            except Exception as exc:
                log_event("extract.diagrams_failed", run_id=run_id, error=str(exc)[:200])
                diagram_files = []
        except InputTooLargeError as exc:
            log_event("extract.too_large", run_id=run_id, chars=len(pdf_text))
            raise HTTPException(status_code=413, detail=str(exc))
        except HTTPException:
            raise
        except Exception as exc:
            log_event("extract.llm_failed", run_id=run_id, error=str(exc)[:300])
            raise HTTPException(status_code=502, detail=f"LLM extraction failed: {exc}")
    finally:
        os.unlink(tmp_path)

    parsed = parse_tsv(tsv)
    header = [c.strip() for c in parsed[0]] if parsed else TSV_COLUMNS
    has_header = bool(header) and header[0].lower() == "board_id"
    cols = header if has_header else TSV_COLUMNS
    body = parsed[1:] if has_header else parsed
    width = len(cols)
    rows = [dict(zip(cols, (r + [""] * width)[:width])) for r in body]
    public_base = str(request.base_url).rstrip("/")
    rows = attach_diagram_links(rows, diagram_files, public_base, run_id)
    if DIAGRAM_COLUMN not in cols and (
        diagram_files or any(row.get(DIAGRAM_COLUMN) for row in rows)
    ):
        cols = list(cols) + [DIAGRAM_COLUMN]

    if len(rows) == 0:
        log_event(
            "extract.zero_rows",
            run_id=run_id,
            tsv_length=len(tsv),
            tsv_preview=tsv[:300].replace('\n', '\\n') if tsv else "(empty)",
            outcome_warnings=len(outcome.warnings),
        )

    log_event(
        "extract.done",
        run_id=run_id,
        rows=len(rows),
        chapters=outcome.chapters,
        requests=outcome.requests_made,
        warnings=len(outcome.warnings),
        prompt_tokens=outcome.prompt_tokens,
        completion_tokens=outcome.completion_tokens,
        pdf_chars=len(pdf_text),
        duration_s=round(time.monotonic() - started, 1),
    )
    # #region agent log
    first_q = (rows[0].get("question_text_en") if rows else "") or ""
    first_expl = (rows[0].get("easy_explanation") if rows else "") or ""
    first_tip = (rows[0].get("memory_tip") if rows else "") or ""
    _agent_dbg("H4", "backend/main.py:extract_done", "extract result", {
        "run_id": run_id, "rows": len(rows), "requests": outcome.requests_made,
        "warnings": [getattr(w, "kind", "") for w in outcome.warnings][:8],
        "q_preview": first_q[:80], "q_spaces": first_q.count(" "),
        "expl_latin": sum(1 for c in first_expl if "A" <= c <= "Z" or "a" <= c <= "z"),
        "expl_nonlatin": sum(1 for c in first_expl if ord(c) > 127),
        "tip_latin": sum(1 for c in first_tip if "A" <= c <= "Z" or "a" <= c <= "z"),
        "tip_nonlatin": sum(1 for c in first_tip if ord(c) > 127),
        "pdf_chars": len(pdf_text), "pdf_preview": (pdf_text or "")[:80].replace("\n", " "),
    })
    # #endregion
    return {
        "tsv": tsv,
        "columns": cols,
        "rows": rows,
        "count": len(rows),
        "chapters": outcome.chapters,
        "requests": outcome.requests_made,
        # Non-fatal problems the user should see, each tagged with its kind
        # (truncated / missing_options / request_failed) so the UI can show
        # an accurate message instead of lumping every problem under one
        # "cut off" heading.
        "warnings": [w.as_dict() for w in outcome.warnings],
        # Lets the operator track a daily token allowance without guessing.
        "tokens": {
            "prompt": outcome.prompt_tokens,
            "completion": outcome.completion_tokens,
            "total": outcome.total_tokens,
        },
        "diagrams": [
            {"filename": img["filename"], "url": f"{public_base}/api/diagrams/{run_id}/{img['filename']}"}
            for img in diagram_files if img.get("filename")
        ],
        "pdf_source_type": resolved_source,
    }


@app.get("/api/diagrams/{run_id}/{filename}")
def get_diagram(run_id: str, filename: str):
    """Return a generated PNG/JPEG for a printed figure from this extract run."""
    if not is_safe_diagram_name(run_id) or not is_safe_diagram_name(filename):
        raise HTTPException(status_code=404, detail="Diagram not found.")
    path = diagram_dir(run_id, create=False) / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Diagram not found.")
    media = "image/png" if path.suffix.lower() == ".png" else "application/octet-stream"
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        media = "image/jpeg"
    return FileResponse(path, media_type=media, filename=filename)


class TsvPayload(BaseModel):
    tsv: str = ""
    # Used to name the download. Optional so older callers keep working.
    subject: str = ""
    chapter: str = ""
    class_value: str = ""


# Deny only what is genuinely unsafe: path separators, the characters Windows
# forbids in a filename, and control codes. An allowlist such as [\w.-] would
# be wrong here — \w covers letters and digits but not combining marks, so it
# quietly destroys Indic script (the vowel signs and virama in "ವಿಜ್ಞಾನ" are
# category Mn, not letters).
_FILENAME_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]+')


def _clean_filename_part(part: str) -> str:
    cleaned = _FILENAME_UNSAFE.sub("", part)
    # Collapse repeatedly so "....." cannot leave a ".." behind.
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "")
    cleaned = re.sub(r"\s+", "-", cleaned.strip())
    return cleaned.strip("._-")


def build_export_filename(subject: str, chapter: str, class_value: str) -> str:
    """Compose a descriptive .xlsx filename from the run's own values.

    A fixed name means every download lands as "karnataka_questions (1).xlsx",
    "(2)", and so on — indistinguishable once they are in a downloads folder.
    Naming the file after what it contains makes the export self-describing.

    Falls back to a generic name only when nothing useful was supplied.
    """
    parts = [p.strip() for p in (subject, chapter) if p and p.strip()]
    if class_value and class_value.strip():
        parts.append(f"Class{class_value.strip()}")

    stem = "_".join(filter(None, (_clean_filename_part(p) for p in parts)))
    stem = re.sub(r"_{2,}", "_", stem).strip("._-")
    return f"{stem[:120]}.xlsx" if stem else "karnataka_questions.xlsx"


def _content_disposition(filename: str) -> str:
    """Build a Content-Disposition that survives non-ASCII filenames.

    Chapter names are often in Kannada or Devanagari script, which cannot go in
    a bare filename= parameter. RFC 5987's filename*= carries the real name for
    modern clients while the ASCII filename= stays as a fallback.
    """
    ascii_name = filename.encode("ascii", "ignore").decode("ascii").strip("_-") or "questions.xlsx"
    if not ascii_name.endswith(".xlsx"):
        ascii_name += ".xlsx"
    quoted = urllib.parse.quote(filename, safe="")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quoted}"


@app.post("/api/export_tsv", dependencies=[Depends(require_access)])
def export_tsv_endpoint(payload: TsvPayload):
    xlsx = tsv_to_workbook(payload.tsv)
    filename = build_export_filename(payload.subject, payload.chapter, payload.class_value)
    return Response(
        content=xlsx,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": _content_disposition(filename),
            "Cache-Control": "no-store",
        },
    )


class BatchSubjectSheet(BaseModel):
    subject: str = ""
    # One TSV string per chapter/PDF, already in upload order — merged into
    # one sheet server-side so chapters never mix across subjects.
    tsvs: List[str] = []


class BatchExportPayload(BaseModel):
    sheets: List[BatchSubjectSheet] = []
    class_value: str = ""


@app.post("/api/export_tsv_batch", dependencies=[Depends(require_access)])
def export_tsv_batch_endpoint(payload: BatchExportPayload):
    """Combine every subject processed in a multi-PDF batch into one workbook.

    Each subject becomes its own sheet, its chapters merged in the order they
    were uploaded (:func:`merge_tsv_parts`) — the frontend accumulates results
    per subject across sequential single-file /api/extract_tsv calls and
    posts the whole set here in one go.
    """
    sheets = [
        (s.subject or "Sheet", merge_tsv_parts(s.tsvs))
        for s in payload.sheets if s.tsvs
    ]
    xlsx = tsv_sheets_to_workbook(sheets)
    subjects_label = "+".join(s.subject for s in payload.sheets if s.subject.strip()) or "combined"
    filename = build_export_filename(subjects_label, "", payload.class_value)
    return Response(
        content=xlsx,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": _content_disposition(filename),
            "Cache-Control": "no-store",
        },
    )
