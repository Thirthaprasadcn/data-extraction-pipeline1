# =============================================================================
# ODEE Extraction API — backend container
# =============================================================================
# Build:  docker build -t odee-api .
# Run:    docker run -p 8000:8000 --env-file .env odee-api
# =============================================================================

FROM python:3.12-slim AS base

# --- System dependencies --------------------------------------------------
# tesseract-ocr + poppler-utils are what make scanned (image-only) PDFs work.
# Without them pipeline/pdf_extract.extract_pdf_text returns empty and the API
# answers 422 "No extractable text".
#
# The language packs matter as much as the engine: tesseract defaults to
# English and renders non-Latin scripts as garbage without the matching
# traineddata. This installs one pack per language the UI's "Content
# language" dropdown offers (backend/main.py's tsv_languages), so a scanned
# Kannada, Hindi, Tamil, Telugu, Marathi, Urdu, Sanskrit, Malayalam, Bengali,
# Gujarati, Punjabi, Odia or Assamese textbook OCRs correctly — the request's
# language field picks the matching pack at runtime
# (pipeline/pdf_extract.LANGUAGE_TO_TESSERACT); OCR_LANG below is only the
# fallback for calls that don't specify one.
RUN apt-get update && apt-get install --no-install-recommends -y \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-kan \
        tesseract-ocr-hin \
        tesseract-ocr-tam \
        tesseract-ocr-tel \
        tesseract-ocr-mar \
        tesseract-ocr-san \
        tesseract-ocr-urd \
        tesseract-ocr-mal \
        tesseract-ocr-ben \
        tesseract-ocr-guj \
        tesseract-ocr-pan \
        tesseract-ocr-ori \
        tesseract-ocr-asm \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OCR_DPI=240 \
    OCR_WORKERS=4 \
    OCR_LANG=eng+kan+hin+tam+tel+mar+san+urd+mal+ben+guj+pan+ori+asm

WORKDIR /app

# --- Python dependencies (own layer, so code edits don't reinstall) -------
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# --- Application code -----------------------------------------------------
# Only what the API needs at runtime. The frontend, tests, db/ migrations and
# the .kiro specs are excluded via .dockerignore.
COPY backend/ ./backend/
COPY pipeline/ ./pipeline/
COPY config/ ./config/

# --- Run as a non-root user ----------------------------------------------
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status==200 else 1)"

# --timeout-keep-alive must exceed the OpenAI client timeout in
# pipeline/tsv_extractor.py (600s) or long chapter extractions get cut off.
# Single worker: extraction is I/O-bound on the OpenAI call and already fans
# out with its own thread pool, so extra workers just multiply peak memory.
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-keep-alive 650 --workers 1"]
