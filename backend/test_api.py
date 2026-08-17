"""
backend/test_api.py
-------------------
Tests for the API's security surface: the shared-password gate, the server-side
key fallback, and the upload size cap.

These endpoints are the only ones exposed publicly, so the gate is the single
control standing between the internet and paid OpenAI calls. Each test reloads
``backend.main`` under a patched environment, because the module reads its
configuration once at import time.
"""

from __future__ import annotations

import importlib
import io
import sys

import pytest
from fastapi.testclient import TestClient


def _load_app(monkeypatch, **env):
    """Import backend.main fresh with *env* applied.

    Stops the module loading a developer's local .env, which would otherwise
    override the values under test and make the suite machine-dependent.
    """
    monkeypatch.setenv("ODEE_SKIP_DOTENV", "1")
    for key in (
        "OPENAI_API_KEY", "OPENAI_API_KEY_2", "OPENAI_API_KEY_3", "OPENAI_API_KEY_4",
        "OPENAI_API_KEY_5", "OPENAI_API_KEY_6",
        "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_API_VERSION",
        "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY_2", "ANTHROPIC_API_KEY_3",
        "APP_PASSWORD", "ALLOWED_ORIGINS", "MAX_UPLOAD_MB", "LOG_JSON",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    sys.modules.pop("backend.main", None)
    return importlib.import_module("backend.main")


def _pdf_upload(size_bytes: int = 1024):
    """A dummy multipart file payload of the requested size."""
    return {"file": ("chapter.pdf", io.BytesIO(b"x" * size_bytes), "application/pdf")}


# ---------------------------------------------------------------------------
# Open endpoints
# ---------------------------------------------------------------------------


def test_health_is_open_without_password(monkeypatch):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2")
    client = TestClient(main.app)
    assert client.get("/api/health").status_code == 200


def test_config_is_open_and_advertises_gate_state(monkeypatch):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2", OPENAI_API_KEY="sk-test")
    client = TestClient(main.app)
    body = client.get("/api/config").json()
    assert body["auth_required"] is True
    assert body["server_key_configured"] is True


def test_config_reports_gate_off_when_password_unset(monkeypatch):
    main = _load_app(monkeypatch)
    body = TestClient(main.app).get("/api/config").json()
    assert body["auth_required"] is False
    assert body["server_key_configured"] is False


def test_config_never_leaks_secret_values(monkeypatch):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2", OPENAI_API_KEY="sk-secret-value")
    raw = TestClient(main.app).get("/api/config").text
    assert "hunter2" not in raw
    assert "sk-secret-value" not in raw


# ---------------------------------------------------------------------------
# The password gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/extract_tsv", "/api/export_tsv"])
def test_gated_endpoints_reject_missing_password(monkeypatch, path):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2", OPENAI_API_KEY="sk-test")
    client = TestClient(main.app)
    response = client.post(path, files=_pdf_upload(), data={"tsv": ""})
    assert response.status_code == 401


@pytest.mark.parametrize("path", ["/api/extract_tsv", "/api/export_tsv"])
def test_gated_endpoints_reject_wrong_password(monkeypatch, path):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2", OPENAI_API_KEY="sk-test")
    client = TestClient(main.app)
    response = client.post(
        path, files=_pdf_upload(), data={"tsv": ""},
        headers={"X-Access-Password": "wrong"},
    )
    assert response.status_code == 401


def test_export_accepts_correct_password(monkeypatch):
    main = _load_app(monkeypatch, APP_PASSWORD="hunter2")
    client = TestClient(main.app)
    response = client.post(
        "/api/export_tsv",
        json={"tsv": "board_id\tgrade\nKARNATAKA_STATE\t10"},
        headers={"X-Access-Password": "hunter2"},
    )
    assert response.status_code == 200
    # An .xlsx is a zip archive — check the magic bytes rather than the header.
    assert response.content[:2] == b"PK"


def test_blank_password_disables_the_gate(monkeypatch):
    """Local development runs with no APP_PASSWORD and must stay usable."""
    main = _load_app(monkeypatch, APP_PASSWORD="")
    client = TestClient(main.app)
    response = client.post("/api/export_tsv", json={"tsv": "board_id\n"})
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Key resolution and upload limits
# ---------------------------------------------------------------------------


def test_missing_server_key_returns_503_not_400(monkeypatch):
    """With no key anywhere, this is a server misconfiguration, not user error."""
    main = _load_app(monkeypatch)
    client = TestClient(main.app)
    response = client.post("/api/extract_tsv", files=_pdf_upload())
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "OPENAI_API_KEY" in detail or "AZURE_OPENAI_API_KEY" in detail


def test_azure_only_counts_as_a_configured_server_key(monkeypatch):
    main = _load_app(
        monkeypatch,
        AZURE_OPENAI_API_KEY="azure-key",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com/",
        AZURE_OPENAI_DEPLOYMENT="gpt-4o",
    )
    body = TestClient(main.app).get("/api/config").json()
    assert body["server_key_configured"] is True
    assert body["llm_provider"] == "azure"
    assert body["fallback_configured"] is True
    keys, provider = main._resolve_api_keys("")
    assert provider == "azure"
    assert keys == ["azure-key"]


def test_caller_key_overrides_server_key(monkeypatch):
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-server")
    assert main._resolve_api_key("sk-caller") == "sk-caller"
    assert main._resolve_api_key("") == "sk-server"
    assert main._resolve_api_key("   ") == "sk-server"


def test_resolve_api_keys_uses_only_the_caller_key_when_supplied(monkeypatch):
    """A key typed into the form must not also draw on the server's pool."""
    main = _load_app(
        monkeypatch, OPENAI_API_KEY="sk-1", OPENAI_API_KEY_2="sk-2", OPENAI_API_KEY_3="sk-3",
    )
    keys, provider = main._resolve_api_keys("sk-caller")
    assert keys == ["sk-caller"]
    assert provider == "openai"


def test_resolve_api_keys_fans_out_across_the_server_pool(monkeypatch):
    main = _load_app(
        monkeypatch, OPENAI_API_KEY="sk-1", OPENAI_API_KEY_2="sk-2", OPENAI_API_KEY_5="sk-5",
    )
    keys, provider = main._resolve_api_keys("")
    assert keys == ["sk-1", "sk-2", "sk-5"]
    assert provider == "openai"


def test_secondary_keys_are_a_valid_pool_without_slot_one(monkeypatch):
    """Slots 2-6 alone must not produce the contradictory no-key UI warning."""
    main = _load_app(monkeypatch, OPENAI_API_KEY_2="sk-2", OPENAI_API_KEY_4="sk-4")
    keys, provider = main._resolve_api_keys("")
    assert keys == ["sk-2", "sk-4"]
    assert provider == "openai"
    assert main._resolve_api_key("") == "sk-2"
    assert main.get_config()["server_key_configured"] is True
    assert main.get_config()["server_key_count"] == 2


def test_resolve_api_keys_raises_503_when_no_keys_configured(monkeypatch):
    main = _load_app(monkeypatch)
    with pytest.raises(main.HTTPException) as exc_info:
        main._resolve_api_keys("")
    assert exc_info.value.status_code == 503


def test_oversized_upload_is_rejected_with_413(monkeypatch):
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test", MAX_UPLOAD_MB="1")
    client = TestClient(main.app)
    response = client.post("/api/extract_tsv", files=_pdf_upload(2 * 1024 * 1024))
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]


def test_upload_at_the_limit_is_accepted(monkeypatch):
    """A file exactly at the cap must pass — the check is >, not >=."""
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test", MAX_UPLOAD_MB="1")
    client = TestClient(main.app)
    # 1 MB of non-PDF bytes gets past the size gate and fails later at text
    # extraction, which is exactly what proves the cap did not fire.
    response = client.post("/api/extract_tsv", files=_pdf_upload(1024 * 1024))
    assert response.status_code != 413


def test_empty_upload_is_rejected(monkeypatch):
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test")
    client = TestClient(main.app)
    response = client.post("/api/extract_tsv", files=_pdf_upload(0))
    assert response.status_code == 400



# ---------------------------------------------------------------------------
# Export filename
# ---------------------------------------------------------------------------


def test_filename_describes_subject_chapter_and_class(monkeypatch):
    main = _load_app(monkeypatch)
    assert main.build_export_filename("Science", "Light", "10") == "Science_Light_Class10.xlsx"


def test_filename_collapses_spaces_in_chapter_names(monkeypatch):
    main = _load_app(monkeypatch)
    name = main.build_export_filename("Accountancy", "Company Accounts", "12")
    assert name == "Accountancy_Company-Accounts_Class12.xlsx"


def test_filename_falls_back_when_nothing_supplied(monkeypatch):
    main = _load_app(monkeypatch)
    assert main.build_export_filename("", "", "") == "karnataka_questions.xlsx"


def test_filename_keeps_non_latin_script(monkeypatch):
    """Chapter names are often Kannada; they must not be stripped to nothing."""
    main = _load_app(monkeypatch)
    name = main.build_export_filename("ವಿಜ್ಞಾನ", "ಬೆಳಕು", "10")
    assert "ವಿಜ್ಞಾನ" in name and name.endswith(".xlsx")


def test_filename_strips_path_separators(monkeypatch):
    """A chapter name must never be able to steer where the file lands."""
    main = _load_app(monkeypatch)
    name = main.build_export_filename("Science", "../../etc/passwd", "10")
    assert "/" not in name and "\\" not in name and ".." not in name


def test_content_disposition_carries_both_ascii_and_utf8(monkeypatch):
    main = _load_app(monkeypatch)
    header = main._content_disposition("ವಿಜ್ಞಾನ_ಬೆಳಕು.xlsx")
    assert 'filename="' in header          # ASCII fallback for old clients
    assert "filename*=UTF-8''" in header   # real name for modern ones
    header.encode("ascii")                 # must be a legal HTTP header value


def test_export_response_uses_the_descriptive_filename(monkeypatch):
    main = _load_app(monkeypatch)
    client = TestClient(main.app)
    response = client.post("/api/export_tsv", json={
        "tsv": "board_id\tgrade\nKARNATAKA_STATE\t10",
        "subject": "Science", "chapter": "Light", "class_value": "10",
    })
    assert response.status_code == 200
    assert "Science_Light_Class10.xlsx" in response.headers["content-disposition"]


def test_export_without_names_still_works(monkeypatch):
    """Older callers that post only { tsv } must keep working."""
    main = _load_app(monkeypatch)
    client = TestClient(main.app)
    response = client.post("/api/export_tsv", json={"tsv": "board_id\n"})
    assert response.status_code == 200
    assert "karnataka_questions.xlsx" in response.headers["content-disposition"]


def test_tesseract_error_is_not_reported_as_corrupt_pdf(monkeypatch):
    """A scan that fails OCR is still a valid PDF — do not call it corrupt."""
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test")

    class TesseractError(Exception):
        pass

    def boom(*_args, **_kwargs):
        raise TesseractError("Error opening data file kan.traineddata")

    monkeypatch.setattr(main, "extract_pdf_text", boom)
    response = TestClient(main.app).post("/api/extract_tsv", files=_pdf_upload(4096))
    assert response.status_code == 503
    assert "could not be read as a PDF" not in response.json()["detail"]
    assert "OCR" in response.json()["detail"]


def test_wrapped_tesseract_error_is_not_reported_as_corrupt_pdf(monkeypatch):
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test")

    class TesseractError(Exception):
        pass

    def boom(*_args, **_kwargs):
        try:
            raise TesseractError("Error opening data file kan.traineddata")
        except TesseractError as exc:
            raise RuntimeError("OCR failed") from exc

    monkeypatch.setattr(main, "extract_pdf_text", boom)
    response = TestClient(main.app).post("/api/extract_tsv", files=_pdf_upload(4096))
    assert response.status_code == 503
    assert "could not be read as a PDF" not in response.json()["detail"]


def test_corrupt_pdf_returns_400_not_500(monkeypatch):
    """A non-PDF payload must fail cleanly, not as an unhandled server error.

    pdfminer raises PDFSyntaxError rather than returning empty text, so without
    an explicit guard this surfaced as a 500 with a stack trace.
    """
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test")
    client = TestClient(main.app)
    response = client.post("/api/extract_tsv", files=_pdf_upload(4096))
    assert response.status_code == 400
    assert "could not be read as a PDF" in response.json()["detail"]


def test_diagram_endpoint_serves_generated_png(monkeypatch):
    main = _load_app(monkeypatch)
    dest = main.diagram_dir("abc123def456")
    png = dest / "page_01.png"
    png.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    client = TestClient(main.app)
    response = client.get("/api/diagrams/abc123def456/page_01.png")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert client.get("/api/diagrams/abc123def456/../secret.png").status_code == 404
    assert client.get("/api/diagrams/missing/page_01.png").status_code == 404


def test_extract_attaches_a_diagram_url_and_image_link(monkeypatch):
    main = _load_app(monkeypatch, OPENAI_API_KEY="sk-test")
    from pipeline.tsv_extractor import TSV_COLUMNS, TsvExtraction

    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = "Draw the triangle ABC"
    values["correct_answer"] = "[DIAGRAM] sides labelled"
    tsv = "\t".join(TSV_COLUMNS) + "\n" + "\t".join(values[c] for c in TSV_COLUMNS)

    monkeypatch.setattr(main, "extract_pdf_text", lambda *_a, **_k: "Draw the triangle ABC")
    monkeypatch.setattr(
        main, "split_pdf_into_sections",
        lambda *_a, **_k: [("Chapter", "Draw the triangle ABC")],
    )
    monkeypatch.setattr(
        main, "extract_tsv_sectionwise",
        lambda *_a, **_k: TsvExtraction(tsv=tsv, requests_made=1, chapters=1),
    )
    monkeypatch.setattr(
        main, "extract_pdf_images",
        lambda *_a, **_k: [{"filename": "p01_01.png"}],
    )

    response = TestClient(main.app).post("/api/extract_tsv", files=_pdf_upload(4096))
    assert response.status_code == 200
    body = response.json()
    assert "diagram_url" in body["columns"]
    row = body["rows"][0]
    assert row["diagram_url"].endswith("/api/diagrams/") or "/api/diagrams/" in row["diagram_url"]
    assert row["diagram_url"].endswith("p01_01.png")
    assert "p01_01.png" in row["correct_answer"]
    assert body["diagrams"][0]["filename"] == "p01_01.png"
    assert body["diagrams"][0]["url"].endswith("p01_01.png")
