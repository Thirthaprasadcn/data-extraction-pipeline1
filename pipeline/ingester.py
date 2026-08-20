"""
pipeline/ingester.py
--------------------
Ingester stage of the ODEE Content Extraction Pipeline.

Responsibilities:
  1. Probe the PDF for a machine-readable text layer; extract directly if present.
  2. Fall back to OCR (via injectable ``ocr_fn``) when no text layer is detected.
  3. Parse the table of contents to produce chapter boundaries.
  4. Map each chapter heading against ``curriculum_master`` to resolve
     ``curriculum_id``, ``unit``, and ``topic``.
  5. Log unmatched headings via ``error_logger.log_error`` and exclude them.
  6. Return a fresh ``Chunk`` list on every run (re-run replacement is pure
     in-memory; ``clear_chunks_for_source`` handles the DB side).
  7. Accept all runtime parameters via ``IngestParams``; nothing board-, grade-,
     subject-, or language-specific is hardcoded here.

Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional

from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams

from pipeline.error_logger import ErrorLogEntry, log_error


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


@dataclass
class IngestParams:
    """Runtime parameters for a single Ingester invocation.

    No board-, grade-, subject-, or language-specific logic may be hardcoded
    in the Ingester module.  All variable values come through this dataclass.

    Args:
        pdf_path:         File-system path to the textbook PDF.
        board:            Educational board identifier (e.g. "<board>").
        grade:            Grade or class identifier (e.g. "<grade>").
        subject:          Subject name (e.g. "<subject>").
        language:         Language code (e.g. "en").
        source_reference: Identifies the textbook edition (e.g. "<edition-id>").
        ocr_fn:           Optional injectable OCR function with signature
                          ``(pdf_path: str) -> str``.  When *None* the module
                          imports ``pytesseract`` + ``pdf2image`` at call-time.
        conn:             Optional open DB connection for curriculum_master queries
                          and error logging.  When *None* those operations are
                          performed without DB persistence (suitable for unit tests
                          that supply an in-memory stub).
        toc_override:     Optional explicit list of chapter headings, used when the
                          PDF has no embedded outline/bookmarks (or in tests).
    """

    pdf_path: str
    board: str
    grade: str
    subject: str
    language: str
    source_reference: str
    ocr_fn: Optional[Callable[[str], str]] = field(default=None)
    conn: Optional[Any] = field(default=None)
    toc_override: Optional[List[str]] = field(default=None)


@dataclass
class Chunk:
    """A curriculum-resolved text segment produced by the Ingester.

    Args:
        chunk_id:        SHA-256 of ``"{source_reference}|{chunk_sequence}"``.
        curriculum_id:   FK → curriculum_master.
        unit:            Unit name from curriculum_master.
        topic:           Topic name from curriculum_master.
        board:           Board identifier (mirrors IngestParams.board).
        grade:           Grade identifier (mirrors IngestParams.grade).
        subject:         Subject name (mirrors IngestParams.subject).
        language:        Language code (mirrors IngestParams.language).
        source_reference: Textbook edition identifier.
        chunk_sequence:  Zero-based integer position within the source.
        text:            Extracted or OCR'd chapter text.
    """

    chunk_id: str
    curriculum_id: str
    unit: str
    topic: str
    board: str
    grade: str
    subject: str
    language: str
    source_reference: str
    chunk_sequence: int
    text: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _derive_chunk_id(source_reference: str, chunk_sequence: int) -> str:
    """Return SHA-256 hex digest of ``"{source_reference}|{chunk_sequence}"``.

    Args:
        source_reference: Textbook edition identifier.
        chunk_sequence:   Integer sequence index for this chunk.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    raw = f"{source_reference}|{chunk_sequence}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _has_text_layer(pdf_path: str) -> bool:
    """Return *True* if the PDF contains a machine-readable text layer.

    Strategy: extract the PDF's text layer with ``pdfminer`` and check whether
    any non-whitespace characters come back.  A PDF whose pages are scanned
    images yields no extractable text and is routed to the OCR fallback.

    Args:
        pdf_path: File-system path to the PDF.

    Returns:
        ``True`` when the PDF has extractable non-whitespace text.
    """
    try:
        text = _extract_text_layer(pdf_path)
        return bool(text and text.strip())
    except Exception:
        return False


def _extract_text_layer(pdf_path: str) -> str:
    """Extract all text from the PDF text layer using ``pdfminer``.

    Args:
        pdf_path: File-system path to the PDF.

    Returns:
        The full extracted text as a single string.
    """
    buf = io.StringIO()
    with open(pdf_path, "rb") as fh:
        extract_text_to_fp(fh, buf, laparams=LAParams(), output_type="text", codec="utf-8")
    return buf.getvalue()


_TESSERACT_LOCK = threading.Lock()
_REPARSE_POINT = 0x400


def _clean_env_path(name: str) -> str:
    return os.environ.get(name, "").strip().strip('"').strip("'")


def _repo_ocr_data() -> Path:
    return Path(__file__).resolve().parent.parent / ".ocr-data"


def _is_reparse_point(path: Path) -> bool:
    try:
        attrs = getattr(path.stat(), "st_file_attributes", 0)
        return bool(attrs & _REPARSE_POINT)
    except OSError:
        return False


def _traineddata_files(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.traineddata"))


def _available_tess_langs(tessdata_dir: str = "") -> set:
    """Return traineddata stems found next to TESSDATA_PREFIX or tessdata/."""
    found = set()
    folders = []
    if tessdata_dir:
        folders.append(tessdata_dir)
        folders.append(os.path.join(tessdata_dir, "tessdata"))
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            if name.endswith(".traineddata"):
                found.add(name[: -len(".traineddata")])
    return found


def _source_tessdata_dir() -> str:
    """Folder that actually contains traineddata packs."""
    candidates = []
    env_dir = _clean_env_path("TESSDATA_PREFIX")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_repo_ocr_data())
    tesseract_cmd = _clean_env_path("TESSERACT_CMD")
    if tesseract_cmd:
        candidates.append(Path(tesseract_cmd).resolve().parent / "tessdata")
    for candidate in candidates:
        if _available_tess_langs(str(candidate)):
            return str(candidate)
    return env_dir


def _local_tessdata_cache() -> Path:
    root = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(root) / "odee-ocr-data"


def _is_cloud_path(path: Path) -> bool:
    lowered = str(path).replace("\\", "/").lower()
    return "onedrive" in lowered or _is_reparse_point(path)


def _materialize_tessdata(source: str) -> str:
    """Copy packs off cloud placeholders so Tesseract can open them."""
    src = Path(source)
    files = _traineddata_files(src) + _traineddata_files(src / "tessdata")
    real = [path for path in files if path.stat().st_size >= 100_000]
    if not real:
        return source
    if not (_is_cloud_path(src) or any(_is_cloud_path(path) for path in real)):
        return source
    dest = _local_tessdata_cache()
    nested = dest / "tessdata"
    dest.mkdir(parents=True, exist_ok=True)
    nested.mkdir(parents=True, exist_ok=True)
    for path in real:
        payload = path.read_bytes()
        for target in (dest / path.name, nested / path.name):
            if target.is_file() and target.stat().st_size == len(payload):
                continue
            target.write_bytes(payload)
    return str(dest)


def _tessdata_dir() -> str:
    source = _source_tessdata_dir()
    if not source:
        return ""
    return _materialize_tessdata(source)


_ACCURATE_PACK_MIN_BYTES = 6_000_000
_ACCURATE_PACK_URL = (
    "https://github.com/tesseract-ocr/tessdata_best/raw/main/{pack}.traineddata"
)


def _ensure_accurate_pack(pack: str) -> None:
    """Replace the small fast pack with the accurate LSTM model when needed."""
    pack = (pack or "").strip()
    if not pack or pack in {"eng", "osd"}:
        return
    dest_dir = Path(_tessdata_dir() or _local_tessdata_cache())
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{pack}.traineddata"
    size = dest.stat().st_size if dest.is_file() else 0
    if size >= _ACCURATE_PACK_MIN_BYTES:
        return
    if 0 < size < 100_000:
        return
    url = _ACCURATE_PACK_URL.format(pack=pack)
    tmp = dest.with_suffix(".traineddata.download")
    try:
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < _ACCURATE_PACK_MIN_BYTES:
            tmp.unlink(missing_ok=True)
            return
        tmp.replace(dest)
        nested = dest_dir / "tessdata" / dest.name
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(dest.read_bytes())
        os.environ["TESSDATA_PREFIX"] = str(dest_dir)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _filter_ocr_lang(lang: str) -> str:
    """Drop packs that are not installed so Tesseract does not abort the page."""
    requested = [part.strip() for part in (lang or "").split("+") if part.strip()]
    if not requested:
        return "eng"
    available = _available_tess_langs(_tessdata_dir())
    if not available:
        return "eng"
    kept = [part for part in requested if part in available or part == "osd"]
    return "+".join(kept) if kept else "eng"


def _broken_indic_text(text: str) -> bool:
    """True when combining marks were split off their consonants.

    Fast OCR often emits a dotted circle or a vowel sign after a space.
    Real textbook prose attaches those marks to a letter, so this stays false.
    """
    if not text:
        return False
    if text.count("\u25cc") >= 2:
        return True
    combining = 0
    orphan = 0
    prev = ""
    for char in text:
        if unicodedata.category(char) == "Mn":
            combining += 1
            if (not prev) or prev.isspace() or prev == "\u25cc" or unicodedata.category(prev).startswith("P"):
                orphan += 1
        prev = char
    if combining >= 8 and orphan / combining >= 0.2:
        return True
    tokens = [
        token for token in text.split()
        if any(ord(char) > 127 for char in token)
    ]
    if len(tokens) >= 8:
        dead_end = sum(
            1 for token in tokens
            if token.endswith("\u0ccd") or token.endswith("\u094d") or token.endswith("\u0bcd")
        )
        if dead_end / len(tokens) >= 0.35:
            return True
    return False


def _prepare_ocr_image(image, lang: str = "eng"):
    """Grayscale, contrast, and upscale so conjuncts stay readable."""
    gray = image.convert("L")
    min_side = min(gray.size)
    target = 2400 if lang and lang != "eng" else 1800
    if min_side < target:
        scale = target / min_side
        try:
            from PIL import Image as PILImage
            resample = PILImage.Resampling.LANCZOS
        except Exception:
            resample = 1
        gray = gray.resize(
            (max(1, int(gray.width * scale)), max(1, int(gray.height * scale))),
            resample,
        )
    try:
        from PIL import ImageOps
        gray = ImageOps.autocontrast(gray)
    except Exception:
        pass
    return gray


def _ocr_image(image, lang: str, config: str) -> str:
    import pytesseract  # noqa: PLC0415

    prepared = _prepare_ocr_image(image, lang)
    try:
        if lang == "eng":
            return _tesseract_string(prepared, lang, config)
        candidates = [
            _tesseract_string(prepared, lang, "--oem 1 --psm 4"),
            _tesseract_string(prepared, lang, "--oem 1 --psm 6"),
        ]
        return _prefer_ocr_candidate(candidates)
    finally:
        if prepared is not image:
            try:
                prepared.close()
            except Exception:
                pass


def _prefer_ocr_candidate(texts: List[str]) -> str:
    nonempty = [text for text in texts if (text or "").strip()]
    if not nonempty:
        return texts[0] if texts else ""
    return max(nonempty, key=_ocr_quality)


def _ocr_quality(text: str) -> tuple:
    letters = sum(1 for char in text if char.isalpha())
    dotted = text.count("\u25cc")
    broken = 1 if _broken_indic_text(text) else 0
    return (letters - dotted * 80 - broken * 200, letters)


def _is_tesseract_failure(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "tesseract" in name or "traineddata" in msg or "tessdata" in msg


def _tesseract_string(image, lang: str, config: str) -> str:
    import pytesseract  # noqa: PLC0415

    with _TESSERACT_LOCK:
        try:
            return pytesseract.image_to_string(image, lang=lang, config=config)
        except Exception as exc:
            if _is_tesseract_failure(exc):
                return ""
            raise


def _default_ocr_fn(pdf_path: str, lang: Optional[str] = None) -> str:
    """Default OCR implementation using ``pytesseract`` + ``pdf2image``.

    Imported lazily so the module can be imported without tesseract being
    installed (tests inject a fake ``ocr_fn``).

    Honours four environment variables, all optional:

    ``TESSERACT_CMD``
        Path to the tesseract binary. Needed on Windows, where it is not on
        PATH; unnecessary in the Linux container.
    ``POPPLER_PATH``
        Poppler ``bin`` directory, required by pdf2image on Windows.
    ``OCR_DPI``
        Rasterisation DPI (default 300). Higher is more accurate and slower.
    ``OCR_WORKERS``
        Number of pages OCRed concurrently (default 4, capped at 8).
    ``OCR_LANG``
        Tesseract language codes, ``+``-joined (default ``eng``). Used only
        when *lang* is not passed in. Must be set to match the source script
        — non-Latin scans OCR as garbage against the English-only default.
        The codes are tesseract's own (see the traineddata packs installed in
        the Dockerfile), so no language is named in this module.

    Args:
        pdf_path: File-system path to the PDF.
        lang: Tesseract language code(s), ``+``-joined, overriding
              ``OCR_LANG`` for this call. Callers that know the textbook's
              language (or want every installed script tried) pass it here
              instead of relying on the single process-wide env var.

    Returns:
        OCR'd text for all pages concatenated with newlines.
    """
    import pytesseract  # noqa: PLC0415 (lazy import by design)
    from pdf2image import convert_from_path  # noqa: PLC0415

    tesseract_cmd = _clean_env_path("TESSERACT_CMD")
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        dpi = int(os.environ.get("OCR_DPI", "300"))
    except ValueError:
        dpi = 300
    try:
        workers = max(1, min(8, int(os.environ.get("OCR_WORKERS", "4"))))
    except ValueError:
        workers = 4
    tessdata = _tessdata_dir()
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    lang = _filter_ocr_lang(
        (lang or "").strip() or os.environ.get("OCR_LANG", "").strip() or "eng"
    )
    for pack in lang.split("+"):
        _ensure_accurate_pack(pack)
    if lang != "eng":
        dpi = max(dpi, 400)
        config = "--oem 1 --psm 4"
    else:
        config = "--oem 3 --psm 6 -c preserve_interword_spaces=1"

    convert_kwargs = {"dpi": dpi, "thread_count": workers}
    poppler_path = _clean_env_path("POPPLER_PATH")
    if poppler_path:
        convert_kwargs["poppler_path"] = poppler_path

    # Render and OCR bounded page batches. The previous implementation first
    # rendered the whole textbook and then ran Tesseract serially; on a large
    # scan that was both slow and capable of retaining gigabytes of images.
    from pdf2image import pdfinfo_from_path  # noqa: PLC0415

    info_kwargs = {}
    if poppler_path:
        info_kwargs["poppler_path"] = poppler_path
    try:
        page_count = int(pdfinfo_from_path(pdf_path, **info_kwargs).get("Pages", 0))
    except Exception:
        return ""
    if page_count <= 0:
        return ""

    parts = []
    batch_size = max(workers, workers * 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first_page in range(1, page_count + 1, batch_size):
            last_page = min(page_count, first_page + batch_size - 1)
            try:
                pages = convert_from_path(
                    pdf_path, first_page=first_page, last_page=last_page,
                    **convert_kwargs,
                )
            except Exception:
                continue
            try:
                parts.extend(pool.map(
                    lambda image, _lang=lang, _cfg=config: _ocr_image(image, _lang, _cfg),
                    pages,
                ))
            except Exception:
                pass
            finally:
                for image in pages:
                    try:
                        image.close()
                    except Exception:
                        pass
    return "\n".join(parts)


def _extract_toc_from_pdf(pdf_path: str) -> List[str]:
    """Extract chapter headings from the PDF's embedded bookmarks/outline.

    Uses ``pypdf`` to read the PDF outline (bookmarks).  Returns a flat list of
    top-level title strings.  Returns an empty list when no outline is found.

    Args:
        pdf_path: File-system path to the PDF.

    Returns:
        List of chapter heading strings (may be empty).
    """
    try:
        import pypdf  # noqa: PLC0415 (optional dependency)

        reader = pypdf.PdfReader(pdf_path)
        outline = reader.outline
        headings: List[str] = []
        for item in outline:
            # pypdf returns Destination objects or nested lists for sub-bookmarks
            if isinstance(item, list):
                # nested bookmark level — take the first entry title
                if item and hasattr(item[0], "title"):
                    headings.append(item[0].title)
            elif hasattr(item, "title"):
                headings.append(item.title)
        return headings
    except Exception:
        return []


def _query_curriculum_master(
    conn: Any,
    board: str,
    grade: str,
    subject: str,
    chapter_heading: str,
) -> Optional[dict]:
    """Query ``curriculum_master`` for a single chapter heading.

    Args:
        conn:            Open DB connection (psycopg2 or compatible).
        board:           Board identifier.
        grade:           Grade identifier.
        subject:         Subject name.
        chapter_heading: Chapter heading string to match.

    Returns:
        A dict with keys ``curriculum_id``, ``unit``, ``topic`` when matched,
        or *None* when no row is found.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT curriculum_id, unit, topic
            FROM curriculum_master
            WHERE board_id = %s
              AND grade    = %s
              AND subject  = %s
              AND chapter_heading = %s
              AND is_active = TRUE
            LIMIT 1
            """,
            (board, grade, subject, chapter_heading),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return {"curriculum_id": row[0], "unit": row[1] or "", "topic": row[2] or ""}


# ---------------------------------------------------------------------------
# Re-run replacement utility (DB side)
# ---------------------------------------------------------------------------


def clear_chunks_for_source(source_reference: str, conn: Any) -> None:
    """Delete all ``questions`` rows for *source_reference* within a transaction.

    This is the DB-side half of re-run replacement.  The Ingester itself always
    returns a fresh in-memory chunk set; this utility is called by the pipeline
    orchestrator before inserting new questions so that no duplicates accumulate
    in the database.

    Args:
        source_reference: The textbook edition identifier whose rows to delete.
        conn:             Open DB connection.  The caller is responsible for
                          committing or rolling back the enclosing transaction.
    """
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM questions WHERE source_reference = %s",
            (source_reference,),
        )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def ingest(params: IngestParams) -> dict:
    """Ingest a textbook PDF and return a list of curriculum-resolved ``Chunk`` objects.

    Steps:
    1. Detect whether the PDF has a machine-readable text layer.
    2. Extract text (direct or OCR).
    3. Parse the table of contents to obtain chapter headings.
    4. Map each heading against ``curriculum_master`` (or the stub provided by the
       caller via ``params.conn``).
    5. Emit an ``ErrorLogEntry`` for every unmatched heading and skip that chapter.
    6. Build ``Chunk`` objects for every matched heading.

    Args:
        params: Runtime parameters for this ingestion run.

    Returns:
        A dict with two keys:

        - ``"chunks"`` — a list of :class:`Chunk` objects.
        - ``"errors"`` — a list of :class:`ErrorLogEntry` objects for chapters
          that could not be mapped to ``curriculum_master``.
    """
    errors: List[ErrorLogEntry] = []
    chunks: List[Chunk] = []

    # ------------------------------------------------------------------
    # 1 + 2. Text extraction (text layer → direct; otherwise → OCR)
    # A single parse: extract the text layer once and fall back to OCR only when
    # it comes back empty (scanned/image PDF). Avoids parsing the PDF twice.
    # ------------------------------------------------------------------
    full_text = _extract_text_layer(params.pdf_path)
    if not (full_text and full_text.strip()):
        ocr_fn = params.ocr_fn if params.ocr_fn is not None else _default_ocr_fn
        full_text = ocr_fn(params.pdf_path)

    # ------------------------------------------------------------------
    # 3. Table of contents extraction
    # ------------------------------------------------------------------
    if params.toc_override is not None:
        headings = list(params.toc_override)
    else:
        headings = _extract_toc_from_pdf(params.pdf_path)

    # If no headings were found at all, treat the entire extracted text as a
    # single un-titled chapter so the ingester still produces output.
    if not headings:
        headings = [""]

    # ------------------------------------------------------------------
    # 4 + 5 + 6. Curriculum mapping and Chunk construction
    # ------------------------------------------------------------------
    chunk_sequence = 0

    # Split full_text into per-heading segments where possible.
    # When heading is empty or only one heading exists, assign all text to it.
    heading_texts = _split_text_by_headings(full_text, headings)

    timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"

    for heading, chapter_text in zip(headings, heading_texts):
        curriculum_row = _resolve_curriculum(params, heading)

        if curriculum_row is None:
            # Unmatched heading → log error and skip this chapter
            entry = ErrorLogEntry(
                source_reference=params.source_reference,
                stage="INGEST",
                reason=(
                    f"Chapter heading not found in curriculum_master: {heading!r}"
                ),
                timestamp=timestamp,
            )
            errors.append(entry)
            if params.conn is not None:
                try:
                    log_error(entry, conn=params.conn)
                except Exception:
                    pass  # best-effort; do not abort ingestion
            continue

        chunk = Chunk(
            chunk_id=_derive_chunk_id(params.source_reference, chunk_sequence),
            curriculum_id=curriculum_row["curriculum_id"],
            unit=curriculum_row["unit"],
            topic=curriculum_row["topic"],
            board=params.board,
            grade=params.grade,
            subject=params.subject,
            language=params.language,
            source_reference=params.source_reference,
            chunk_sequence=chunk_sequence,
            text=chapter_text,
        )
        chunks.append(chunk)
        chunk_sequence += 1

    return {"chunks": chunks, "errors": errors}


# ---------------------------------------------------------------------------
# Internal helpers (not part of the public interface)
# ---------------------------------------------------------------------------


def _resolve_curriculum(
    params: IngestParams,
    heading: str,
) -> Optional[dict]:
    """Resolve a chapter heading against ``curriculum_master``.

    When ``params.conn`` is *None* (unit-test mode without a DB), returns *None*
    for every heading, which means the caller must provide a ``conn`` or
    ``toc_override`` with a stub ``conn`` to get matched results.

    In practice the caller (pipeline orchestrator or test fixture) provides a
    real or stubbed DB connection.

    Args:
        params:  IngestParams for the current run.
        heading: Chapter heading to resolve.

    Returns:
        A dict with ``curriculum_id``, ``unit``, ``topic`` on match, else *None*.
    """
    if params.conn is None:
        return None
    return _query_curriculum_master(
        params.conn,
        params.board,
        params.grade,
        params.subject,
        heading,
    )


def _split_text_by_headings(full_text: str, headings: List[str]) -> List[str]:
    """Split *full_text* into one segment per heading.

    Attempts to find each heading string within the full text and slice out the
    corresponding section.  Falls back to distributing the full text evenly when
    headings cannot be located in the text.

    Args:
        full_text: The complete extracted text.
        headings:  Ordered list of chapter heading strings.

    Returns:
        A list of the same length as *headings*, each entry being the text
        attributed to that chapter.
    """
    if not headings:
        return []

    if len(headings) == 1:
        return [full_text]

    # Try to locate heading positions within the text
    positions: List[int] = []
    for heading in headings:
        if heading:
            pos = full_text.find(heading)
        else:
            pos = -1
        positions.append(pos)

    # If any heading was not found, distribute text evenly
    if any(p == -1 for p in positions):
        n = len(headings)
        chunk_size = max(1, len(full_text) // n) if full_text else 0
        segments = []
        for i in range(n):
            start = i * chunk_size
            end = start + chunk_size if i < n - 1 else len(full_text)
            segments.append(full_text[start:end])
        return segments

    # Sort by position to handle out-of-order headings gracefully
    indexed = sorted(enumerate(positions), key=lambda x: x[1])
    segments_by_orig: dict = {}
    for rank, (orig_idx, start_pos) in enumerate(indexed):
        if rank + 1 < len(indexed):
            end_pos = indexed[rank + 1][1]
        else:
            end_pos = len(full_text)
        segments_by_orig[orig_idx] = full_text[start_pos:end_pos]

    return [segments_by_orig[i] for i in range(len(headings))]
