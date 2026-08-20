from pipeline.page_transcribe import extraction_deployment_name, vision_deployment_name
from pipeline.pdf_extract import extract_pdf_text, needs_visual_read


def test_non_english_medium_needs_visual_read():
    assert needs_visual_read("kn") is True
    assert needs_visual_read("en") is False
    assert needs_visual_read("auto", "This is an English textbook. " * 4) is False
    assert needs_visual_read("auto", "ಇದು ಕನ್ನಡ ಪಠ್ಯ " * 8) is True


def test_foundry_defaults_to_a_visual_deployment(monkeypatch):
    monkeypatch.delenv("AZURE_VISION_DEPLOYMENT", raising=False)
    name = vision_deployment_name({
        "endpoint": "https://example.services.ai.azure.com",
        "deployment": "DeepSeek-V4-Pro",
        "api_key": "x",
    })
    assert name == "gpt-4o"


def test_explicit_vision_deployment_wins(monkeypatch):
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "gpt-4.1")
    name = vision_deployment_name({
        "endpoint": "https://example.openai.azure.com",
        "deployment": "DeepSeek-V4-Pro",
        "api_key": "x",
    })
    assert name == "gpt-4.1"


def test_text_only_chat_models_are_never_used_for_extraction(monkeypatch):
    monkeypatch.delenv("AZURE_VISION_DEPLOYMENT", raising=False)
    name = extraction_deployment_name({
        "endpoint": "https://example.services.ai.azure.com",
        "deployment": "DeepSeek-V4-Pro",
        "api_key": "x",
    })
    assert name == "gpt-4o"
    assert "deepseek" not in name.lower()


def test_vision_env_is_used_for_extraction(monkeypatch):
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "gpt-4o")
    name = extraction_deployment_name({
        "endpoint": "https://example.services.ai.azure.com",
        "deployment": "DeepSeek-V4-Pro",
        "api_key": "x",
    })
    assert name == "gpt-4o"


def test_kannada_medium_does_not_trust_a_lookalike_text_layer(monkeypatch):
    from pipeline import pdf_extract as pe

    garbage = ("ಸಾಂತಂಗ್ ಆಗಯಂಗ್ ಸಾಕ್ಷ್ಯಯಂಗ್ ಅಥರ್ವಧಿವಂಗ್ ಸಾಂಹ್ಯವಕ್ " * 20)
    printed = "ಧನಾತ್ಮಕ ಸಂಖ್ಯೆ ಎಂದರೇನು " * 6
    monkeypatch.setattr(pe, "_pypdf_text_and_pages", lambda _p: (garbage, 1))
    monkeypatch.setattr(pe, "_extract_text_layer", lambda _p: garbage)
    monkeypatch.setattr(pe, "_default_ocr_fn", lambda *_a, **_k: "tesseract junk")
    text = pe.extract_pdf_text(
        "chapter.pdf", language="kn", transcribe_fn=lambda _p: printed,
    )
    assert "ಧನಾತ್ಮಕ" in text
    assert "ಸಾಂತಂಗ್" not in text
    assert "tesseract junk" not in text


def test_non_english_does_not_fall_back_to_tesseract(monkeypatch):
    from pipeline import pdf_extract as pe

    monkeypatch.setattr(pe, "_pypdf_text_and_pages", lambda _p: ("Header", 1))
    monkeypatch.setattr(pe, "_extract_text_layer", lambda _p: "Header")
    monkeypatch.setattr(pe, "_default_ocr_fn", lambda *_a, **_k: "tesseract junk " * 40)
    text = pe.extract_pdf_text(
        "chapter.pdf", language="kn", transcribe_fn=lambda _p: "",
    )
    assert "tesseract junk" not in text

