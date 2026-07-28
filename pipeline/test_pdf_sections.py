from pipeline.pdf_extract import split_pdf_into_sections


def test_scanned_pdf_fallback_is_balanced_across_five_keys():
    text = "word " * 20_000
    sections = split_pdf_into_sections("missing.pdf", text, desired_sections=5)
    assert len(sections) == 5
    assert all(label.startswith("Section ") for label, _ in sections)
    assert sum(len(section) for _, section in sections) >= len(text.strip()) - 10
