"""
pipeline/test_ingester.py
--------------------------
Unit tests for pipeline.ingester.

Covers:
1. Text-layer PDF → direct extraction used, no OCR called.
2. Non-text-layer PDF → OCR fallback invoked (mock ocr_fn injected).
3. ToC with all headings matched → all chapters produce Chunk objects.
4. ToC with one unmatched heading → that chapter produces ErrorLogEntry
   with stage="INGEST"; matched chapters still produce chunks.
5. Re-run with same source_reference → chunk list size is the same.
6. Parameterization: board, grade, subject, language flow through to Chunk.

Feature: odee-content-extraction-pipeline
Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7
"""

from __future__ import annotations

import io
import os
import struct
import tempfile
import zlib
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.ingester import (
    Chunk,
    IngestParams,
    _derive_chunk_id,
    _has_text_layer,
    _split_text_by_headings,
    clear_chunks_for_source,
    ingest,
)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_curriculum_conn(mapping: Dict[str, dict]) -> Any:
    """Return a fake DB connection whose cursor resolves headings from *mapping*.

    ``mapping`` keys are chapter heading strings; values are dicts with
    ``curriculum_id``, ``unit``, and ``topic``.
    """

    class _FakeCursor:
        def __init__(self):
            self._row: Optional[tuple] = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql: str, params: tuple) -> None:
            # params order matches query: (board, grade, subject, chapter_heading)
            heading = params[3]
            hit = mapping.get(heading)
            if hit:
                self._row = (hit["curriculum_id"], hit.get("unit", ""), hit.get("topic", ""))
            else:
                self._row = None

        def fetchone(self) -> Optional[tuple]:
            return self._row

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        def commit(self):
            pass

        def close(self):
            pass

    return _FakeConn()


def _make_minimal_params(
    pdf_path: str,
    toc: List[str],
    curriculum_map: Dict[str, dict],
    *,
    board: str = "TESTBOARD",
    grade: str = "10",
    subject: str = "Science",
    language: str = "en",
    source_reference: str = "TB-2024",
    ocr_fn=None,
) -> IngestParams:
    return IngestParams(
        pdf_path=pdf_path,
        board=board,
        grade=grade,
        subject=subject,
        language=language,
        source_reference=source_reference,
        ocr_fn=ocr_fn,
        conn=_make_curriculum_conn(curriculum_map),
        toc_override=toc,
    )


# ---------------------------------------------------------------------------
# Minimal valid PDF builders (no external files needed)
# ---------------------------------------------------------------------------

def _make_text_pdf(content: str = "Hello world from chapter one.") -> str:
    """Write a minimal PDF with a real text stream to a temp file; return path."""
    # Build a minimal syntactically-valid PDF with one page containing text.
    # We use a very small hand-crafted structure so pdfminer can parse it.
    stream_content = (
        f"BT\n/F1 12 Tf\n72 720 Td\n({content}) Tj\nET\n"
    ).encode("latin-1")
    compressed = zlib.compress(stream_content)
    stream_len = len(compressed)

    objects = []

    # Object 1: catalog
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    # Object 2: pages dict (1 page)
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")

    # Object 3: page
    objects.append(
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R\n"
        b"   /MediaBox [0 0 612 792]\n"
        b"   /Contents 4 0 R\n"
        b"   /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
    )

    # Object 4: content stream (compressed)
    obj4 = (
        f"4 0 obj\n<< /Length {stream_len} /Filter /FlateDecode >>\nstream\n"
    ).encode("latin-1") + compressed + b"\nendstream\nendobj\n"
    objects.append(obj4)

    # Object 5: font resource (minimal Type1 font reference)
    objects.append(
        b"5 0 obj\n"
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        b"endobj\n"
    )

    # Build xref
    header = b"%PDF-1.4\n"
    body = b""
    offsets = []
    pos = len(header)
    for obj in objects:
        offsets.append(pos)
        body += obj
        pos += len(obj)

    xref_pos = len(header) + len(body)
    xref = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n"
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )

    pdf_bytes = header + body + xref.encode("latin-1") + trailer.encode("latin-1")

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.write(pdf_bytes)
    tmp.close()
    return tmp.name


def _make_image_only_pdf() -> str:
    """Write a minimal PDF with NO text content stream; return path."""
    # Page has no /Contents, so no text layer.
    objects = []
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objects.append(
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\n"
        b"endobj\n"
    )

    header = b"%PDF-1.4\n"
    body = b""
    offsets = []
    pos = len(header)
    for obj in objects:
        offsets.append(pos)
        body += obj
        pos += len(obj)

    xref_pos = len(header) + len(body)
    xref = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n"
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )

    pdf_bytes = header + body + xref.encode("latin-1") + trailer.encode("latin-1")
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.write(pdf_bytes)
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# Test 1: Text-layer PDF → direct extraction, no OCR called
# ---------------------------------------------------------------------------

class TestTextLayerDetection:
    """When the PDF has a text layer, OCR must not be invoked."""

    def test_text_pdf_does_not_invoke_ocr(self):
        """ingest() on a text-layer PDF must never call ocr_fn."""
        pdf_path = _make_text_pdf("Chapter One content here.")
        try:
            ocr_called = {"count": 0}

            def fake_ocr(path: str) -> str:
                ocr_called["count"] += 1
                return "OCR text"

            curriculum_map = {"Chapter One": {"curriculum_id": "CID-001", "unit": "U1", "topic": "T1"}}
            params = _make_minimal_params(pdf_path, ["Chapter One"], curriculum_map, ocr_fn=fake_ocr)
            ingest(params)

            assert ocr_called["count"] == 0, (
                "OCR must NOT be called when a text layer is present"
            )
        finally:
            os.unlink(pdf_path)

    def test_has_text_layer_returns_true_for_text_pdf(self):
        pdf_path = _make_text_pdf("Some text content.")
        try:
            assert _has_text_layer(pdf_path) is True
        finally:
            os.unlink(pdf_path)

    def test_has_text_layer_returns_false_for_image_pdf(self):
        pdf_path = _make_image_only_pdf()
        try:
            assert _has_text_layer(pdf_path) is False
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Test 2: Non-text-layer PDF → OCR fallback invoked
# ---------------------------------------------------------------------------

class TestOCRFallback:
    """When no text layer is found, the injectable ocr_fn must be called."""

    def test_image_pdf_invokes_ocr_fn(self):
        """ingest() on an image-only PDF must delegate to ocr_fn."""
        pdf_path = _make_image_only_pdf()
        try:
            ocr_called = {"count": 0, "path": None}

            def fake_ocr(path: str) -> str:
                ocr_called["count"] += 1
                ocr_called["path"] = path
                return "Chapter A\nSome OCR text for chapter A."

            curriculum_map = {"Chapter A": {"curriculum_id": "CID-A", "unit": "UA", "topic": "TA"}}
            params = _make_minimal_params(pdf_path, ["Chapter A"], curriculum_map, ocr_fn=fake_ocr)
            result = ingest(params)

            assert ocr_called["count"] == 1, "OCR must be called exactly once"
            assert ocr_called["path"] == pdf_path
        finally:
            os.unlink(pdf_path)

    def test_ocr_text_appears_in_chunk(self):
        """Text returned by ocr_fn must make it into the Chunk.text field."""
        pdf_path = _make_image_only_pdf()
        try:
            def fake_ocr(path: str) -> str:
                return "Chapter B\nocr content here"

            curriculum_map = {"Chapter B": {"curriculum_id": "CID-B", "unit": "UB", "topic": "TB"}}
            params = _make_minimal_params(pdf_path, ["Chapter B"], curriculum_map, ocr_fn=fake_ocr)
            result = ingest(params)

            assert len(result["chunks"]) == 1
            assert "ocr content here" in result["chunks"][0].text or "Chapter B" in result["chunks"][0].text
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Test 3: ToC with all headings matched → all chapters produce Chunk objects
# ---------------------------------------------------------------------------

class TestToCAllMatched:
    """All ToC headings resolve → one Chunk per chapter with correct fields."""

    def test_all_matched_headings_produce_chunks(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter 1", "Chapter 2", "Chapter 3"]
            curriculum_map = {
                "Chapter 1": {"curriculum_id": "C1", "unit": "Unit1", "topic": "Topic1"},
                "Chapter 2": {"curriculum_id": "C2", "unit": "Unit2", "topic": "Topic2"},
                "Chapter 3": {"curriculum_id": "C3", "unit": "Unit3", "topic": "Topic3"},
            }
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                ocr_fn=lambda p: "Chapter 1 text\nChapter 2 text\nChapter 3 text",
            )
            result = ingest(params)

            assert len(result["chunks"]) == 3
            assert len(result["errors"]) == 0
        finally:
            os.unlink(pdf_path)

    def test_chunk_curriculum_fields_are_correct(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Heat and Temperature"]
            curriculum_map = {
                "Heat and Temperature": {
                    "curriculum_id": "CUR-99",
                    "unit": "Thermal Physics",
                    "topic": "Conduction",
                },
            }
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                ocr_fn=lambda p: "Heat and Temperature content here",
            )
            result = ingest(params)

            assert len(result["chunks"]) == 1
            chunk = result["chunks"][0]
            assert chunk.curriculum_id == "CUR-99"
            assert chunk.unit == "Thermal Physics"
            assert chunk.topic == "Conduction"
        finally:
            os.unlink(pdf_path)

    def test_chunk_id_is_sha256_of_source_and_sequence(self):
        import hashlib
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter X"]
            curriculum_map = {"Chapter X": {"curriculum_id": "CX", "unit": "U", "topic": "T"}}
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                source_reference="SRC-001",
                ocr_fn=lambda p: "some text",
            )
            result = ingest(params)

            expected_id = hashlib.sha256(b"SRC-001|0").hexdigest()
            assert result["chunks"][0].chunk_id == expected_id
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Test 4: ToC with one unmatched heading → ErrorLogEntry, no Chunk for it
# ---------------------------------------------------------------------------

class TestToCUnmatchedHeading:
    """Unmatched chapters produce exactly one ErrorLogEntry and no Chunk."""

    def test_unmatched_heading_produces_error_entry(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Matched Chapter", "Unmatched Chapter"]
            curriculum_map = {
                "Matched Chapter": {"curriculum_id": "M1", "unit": "U1", "topic": "T1"},
                # "Unmatched Chapter" is intentionally absent
            }
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                ocr_fn=lambda p: "Matched Chapter text\nUnmatched Chapter text",
            )
            result = ingest(params)

            assert len(result["errors"]) == 1
            err = result["errors"][0]
            assert err.stage == "INGEST"
            assert err.source_reference == "TB-2024"
            assert "Unmatched Chapter" in err.reason
        finally:
            os.unlink(pdf_path)

    def test_matched_chapters_still_produce_chunks(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Good Chapter", "Bad Chapter", "Also Good"]
            curriculum_map = {
                "Good Chapter": {"curriculum_id": "G1", "unit": "U1", "topic": "T1"},
                "Also Good": {"curriculum_id": "G2", "unit": "U2", "topic": "T2"},
            }
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                ocr_fn=lambda p: "Good Chapter\nBad Chapter\nAlso Good",
            )
            result = ingest(params)

            assert len(result["chunks"]) == 2
            assert len(result["errors"]) == 1
            curriculum_ids = {c.curriculum_id for c in result["chunks"]}
            assert curriculum_ids == {"G1", "G2"}
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Test 5: Re-run with same source_reference → no duplicates
# ---------------------------------------------------------------------------

class TestReRunReplacement:
    """Re-running ingest with the same source_reference yields same chunk count."""

    def test_rerun_same_source_same_chunk_count(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter 1", "Chapter 2"]
            curriculum_map = {
                "Chapter 1": {"curriculum_id": "C1", "unit": "U1", "topic": "T1"},
                "Chapter 2": {"curriculum_id": "C2", "unit": "U2", "topic": "T2"},
            }

            def build_params():
                return _make_minimal_params(
                    pdf_path, toc, curriculum_map,
                    ocr_fn=lambda p: "Chapter 1 text\nChapter 2 text",
                    source_reference="SRC-RERUN",
                )

            result1 = ingest(build_params())
            result2 = ingest(build_params())

            assert len(result1["chunks"]) == len(result2["chunks"]), (
                "Re-run must produce the same number of chunks as the first run"
            )
        finally:
            os.unlink(pdf_path)

    def test_rerun_chunk_ids_are_identical(self):
        """Chunk IDs on second run must match those from the first run."""
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter Alpha"]
            curriculum_map = {
                "Chapter Alpha": {"curriculum_id": "CA", "unit": "UA", "topic": "TA"},
            }

            def build_params():
                return _make_minimal_params(
                    pdf_path, toc, curriculum_map,
                    ocr_fn=lambda p: "Chapter Alpha text",
                    source_reference="SRC-IDEMPOTENT",
                )

            ids1 = {c.chunk_id for c in ingest(build_params())["chunks"]}
            ids2 = {c.chunk_id for c in ingest(build_params())["chunks"]}

            assert ids1 == ids2, "Chunk IDs must be deterministic across runs"
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Test 6: Parameterization — board/grade/subject/language flow through
# ---------------------------------------------------------------------------

class TestParameterization:
    """All IngestParams values must appear verbatim on every output Chunk."""

    def test_board_grade_subject_language_on_chunks(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter Param"]
            curriculum_map = {
                "Chapter Param": {"curriculum_id": "CP1", "unit": "UP", "topic": "TP"},
            }
            params = _make_minimal_params(
                pdf_path, toc, curriculum_map,
                ocr_fn=lambda p: "Chapter Param content",
                board="MYBOARD",
                grade="9",
                subject="History",
                language="kn",
                source_reference="HIS-KN-9-2024",
            )
            result = ingest(params)

            assert len(result["chunks"]) == 1
            chunk = result["chunks"][0]
            assert chunk.board == "MYBOARD"
            assert chunk.grade == "9"
            assert chunk.subject == "History"
            assert chunk.language == "kn"
            assert chunk.source_reference == "HIS-KN-9-2024"
        finally:
            os.unlink(pdf_path)

    def test_different_params_produce_different_source_references(self):
        pdf_path = _make_image_only_pdf()
        try:
            toc = ["Chapter P"]
            cm = {"Chapter P": {"curriculum_id": "CP", "unit": "UP", "topic": "TP"}}
            ocr = lambda p: "Chapter P content"

            p1 = _make_minimal_params(pdf_path, toc, cm, ocr_fn=ocr,
                                       source_reference="SRC-A", board="BOARD-A")
            p2 = _make_minimal_params(pdf_path, toc, cm, ocr_fn=ocr,
                                       source_reference="SRC-B", board="BOARD-B")

            r1 = ingest(p1)
            r2 = ingest(p2)

            assert r1["chunks"][0].board == "BOARD-A"
            assert r2["chunks"][0].board == "BOARD-B"
            assert r1["chunks"][0].source_reference == "SRC-A"
            assert r2["chunks"][0].source_reference == "SRC-B"
        finally:
            os.unlink(pdf_path)


# ---------------------------------------------------------------------------
# Unit tests for internal helpers
# ---------------------------------------------------------------------------

class TestDeriveChunkId:
    def test_deterministic(self):
        id1 = _derive_chunk_id("SRC-001", 0)
        id2 = _derive_chunk_id("SRC-001", 0)
        assert id1 == id2

    def test_different_sequence_different_id(self):
        assert _derive_chunk_id("SRC-001", 0) != _derive_chunk_id("SRC-001", 1)

    def test_different_source_different_id(self):
        assert _derive_chunk_id("SRC-001", 0) != _derive_chunk_id("SRC-002", 0)

    def test_known_value(self):
        import hashlib
        expected = hashlib.sha256(b"X|3").hexdigest()
        assert _derive_chunk_id("X", 3) == expected


class TestSplitTextByHeadings:
    def test_single_heading_gets_all_text(self):
        parts = _split_text_by_headings("all the text", ["only heading"])
        assert len(parts) == 1
        assert parts[0] == "all the text"

    def test_empty_headings_returns_empty(self):
        parts = _split_text_by_headings("text", [])
        assert parts == []

    def test_found_headings_split_text(self):
        text = "AAA some text BBB more text"
        parts = _split_text_by_headings(text, ["AAA", "BBB"])
        assert len(parts) == 2
        assert "AAA" in parts[0]
        assert "BBB" in parts[1]


# ---------------------------------------------------------------------------
# Property-based test: P8 — Chunk replacement idempotency
# ---------------------------------------------------------------------------

_safe_id = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="-_",
    ),
    min_size=1,
    max_size=40,
).filter(lambda s: "|" not in s and s.strip())

_heading_text = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"),
                           whitelist_characters=" "),
    min_size=3,
    max_size=50,
).filter(lambda s: s.strip())


@settings(max_examples=100)
@given(
    source_reference=_safe_id,
    board=_safe_id,
    grade=_safe_id,
    subject=_safe_id,
    language=_safe_id,
    heading=_heading_text,
)
def test_chunk_replacement_idempotency(
    source_reference: str,
    board: str,
    grade: str,
    subject: str,
    language: str,
    heading: str,
) -> None:
    """Property 8: Chunk Replacement Idempotency.

    For any source_reference, running ingest twice with the same input
    produces a chunk set of identical size and content to the first run.

    Validates: Requirements 1.6
    Feature: odee-content-extraction-pipeline, Property 8: Chunk Replacement Idempotency
    """
    pdf_path = _make_image_only_pdf()
    try:
        curriculum_map = {
            heading: {"curriculum_id": "CID-1", "unit": "U1", "topic": "T1"}
        }

        def build_params():
            return IngestParams(
                pdf_path=pdf_path,
                board=board,
                grade=grade,
                subject=subject,
                language=language,
                source_reference=source_reference,
                ocr_fn=lambda p: f"{heading} some text content",
                conn=_make_curriculum_conn(curriculum_map),
                toc_override=[heading],
            )

        result1 = ingest(build_params())
        result2 = ingest(build_params())

        # Same number of chunks
        assert len(result1["chunks"]) == len(result2["chunks"])

        # Same chunk IDs (deterministic)
        ids1 = [c.chunk_id for c in result1["chunks"]]
        ids2 = [c.chunk_id for c in result2["chunks"]]
        assert ids1 == ids2
    finally:
        os.unlink(pdf_path)
