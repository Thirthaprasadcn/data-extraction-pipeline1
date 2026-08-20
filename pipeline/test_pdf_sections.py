from pipeline.ingester import _filter_ocr_lang
from pipeline.pdf_extract import (
    _find_answer_section_start,
    _looks_like_textbook,
    _prefer_fallback_text,
    _prepare_question_and_answer_text,
    _tesseract_lang,
    _thin_scan_text_layer,
    _usable_extracted_text,
    detect_pdf_source_type,
    resolve_pdf_source_type,
    sanitize_extracted_text,
    split_pdf_into_sections,
)


def test_scanned_pdf_fallback_is_balanced_across_five_keys():
    text = "word " * 20_000
    sections = split_pdf_into_sections("missing.pdf", text, desired_sections=5)
    assert len(sections) >= 5
    assert all(label.startswith("Section ") for label, _ in sections)
    assert all(len(section) <= 21_000 for _, section in sections)
    lost_at_splits = max(0, len(sections) - 1)
    assert sum(len(section) for _, section in sections) >= len(text.strip()) - lost_at_splits - 10


def test_medium_chapter_is_split_across_several_sections():
    text = "question body " * 2_000
    sections = split_pdf_into_sections("missing.pdf", text, desired_sections=5)
    assert len(sections) >= 4


def test_answer_heading_is_detected_and_question_heading_is_not():
    questions = "Q. 1 What is light?\nQ. 2 What is sound?\n" + ("question text " * 40)
    with_key = questions + "\nAnswers\n1. Energy that makes things visible.\n2. A vibration."
    assert _find_answer_section_start(with_key) is not None
    assert _find_answer_section_start(questions + "\nAnswer the following\n1. Define force.") is None


def test_split_appends_answer_key_to_every_question_window():
    questions = "1. What is X?\n2. What is Y?\n" + ("question body " * 1_200)
    answers = "Answers\n1. X is a thing.\n2. Y is another thing.\n" + ("point " * 20)
    text = questions + "\n" + answers
    sections = split_pdf_into_sections(
        "missing.pdf", text, desired_sections=2, max_chars=800,
    )
    assert len(sections) >= 2
    assert all("Answers" in body or "ANSWERS" in body for _, body in sections)
    assert all("What is X?" in body or "question body" in body for _, body in sections)
    assert all("Do NOT copy these numbered answer-key lines" in body for _, body in sections)


def test_qa_pdf_is_not_treated_as_a_textbook():
    paper = "1. What is light?\n2. What is sound?\n3. Define force.\n" + ("item " * 200)
    paper += "\nAnswers\n1. Energy.\n2. Vibration.\n3. A push or pull."
    assert _looks_like_textbook(paper) is False
    questions, answers = _prepare_question_and_answer_text(paper)
    assert "What is light?" in questions
    assert answers and "Energy." in answers


def test_textbook_volume_mode_keeps_theory_for_generation():
    theory = "Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 80
    exercises = (
        "Exercises\n"
        "1. What is photosynthesis?\n"
        "2. Name the pigment in leaves.\n"
    )
    answers = "Answers\n1. Making food using sunlight.\n2. Chlorophyll."
    text = theory + "\n" + exercises + "\n" + answers
    sections = split_pdf_into_sections(
        "missing.pdf", text, desired_sections=4, volume_mode=True,
    )
    assert len(sections) >= 2
    assert "Photosynthesis is how plants make food" in sections[0][1]
    assert "What is photosynthesis?" in sections[-1][1]
    assert all("Chlorophyll." in body or "ANSWERS" in body for _, body in sections)


def test_textbook_skips_theory_and_keeps_end_exercises_plus_answers():
    theory = "Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 80
    exercises = (
        "Exercises\n"
        "1. What is photosynthesis?\n"
        "2. Name the pigment in leaves.\n"
        "3. Where does photosynthesis occur?\n"
    )
    answers = "Answers\n1. Making food using sunlight.\n2. Chlorophyll.\n3. In the leaf."
    text = theory + "\n" + exercises + "\n" + answers
    assert _looks_like_textbook(text) is True
    questions, answer_block = _prepare_question_and_answer_text(text)
    assert "What is photosynthesis?" in questions
    assert "Exercises" in questions
    assert questions.find("What is photosynthesis?") < 400
    assert answer_block and "Chlorophyll." in answer_block

    sections = split_pdf_into_sections("missing.pdf", text, desired_sections=2)
    assert sections
    joined = "\n".join(body for _, body in sections)
    assert "What is photosynthesis?" in joined
    assert "ANSWERS" in joined or "Answers" in joined
    assert all("Chlorophyll." in body or "ANSWERS" in body or "Answers" in body for _, body in sections)


def test_devanagari_exercise_heading_is_detected_in_a_textbook():
    theory = "प्रकाश संश्लेषण पौधों की भोजन बनाने की प्रक्रिया है। " * 80
    exercises = (
        "प्रश्नावली\n"
        "1. प्रकाश संश्लेषण क्या है?\n"
        "2. पत्तियों में कौन सा वर्णक होता है?\n"
    )
    answers = "उत्तरमाला\n1. सूर्य के प्रकाश से भोजन बनाना।\n2. क्लोरोफिल।"
    text = theory + "\n" + exercises + "\n" + answers
    assert _looks_like_textbook(text) is True
    questions, answer_block = _prepare_question_and_answer_text(text)
    assert "प्रकाश संश्लेषण क्या है?" in questions
    assert answer_block and "क्लोरोफिल" in answer_block


def test_header_only_text_layer_is_not_usable():
    headers = "KARNATAKA TEXTBOOK SOCIETY  CLASS 7  SCIENCE  PAGE 12\n" * 4
    assert _usable_extracted_text(headers, language="auto", page_count=8) is False
    dense = ("Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 20)
    assert _usable_extracted_text(dense, language="auto", page_count=1) is True


def test_requested_script_must_be_present_to_skip_ocr():
    english_only = ("Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 20)
    assert _usable_extracted_text(english_only, language="kn", page_count=1) is False
    mixed = english_only + ("ಧನಾತ್ಮಕ ಸಂಖ್ಯೆಗಳು ಮತ್ತು ಋಣಾತ್ಮಕ ಸಂಖ್ಯೆಗಳು " * 4)
    assert _usable_extracted_text(mixed, language="kn", page_count=1) is True


def test_unspaced_script_dump_is_not_usable():
    dump = "ಕೋಟೇಶವರ್ಕಲ್ತಾಂಗಳ್ಸಿಗಳಿತಾವಕರ್ತಅರಸಬೆವರಕಾತಶಿಶ್ವಕೃಗವಯಕತಪದಸದಾಂ" * 8
    assert _usable_extracted_text(dump, language="kn", page_count=1) is False


def test_spaced_script_prose_is_still_usable():
    prose = ("ಧನಾತ್ಮಕ ಸಂಖ್ಯೆಗಳು ಮತ್ತು ಋಣಾತ್ಮಕ ಸಂಖ್ಯೆಗಳು ಗಣಿತದಲ್ಲಿ ಬಳಸಲಾಗುತ್ತದೆ. " * 10)
    assert _usable_extracted_text(prose, language="kn", page_count=1) is True


def test_orphan_vowel_signs_are_not_usable():
    garbage = (
        "a. 2 \u25cc\u0cbe \u0cad\u0ccd\u0caf\u0cbe\u0caf (\u0cb8\u0ccd\u0c9f\u0cbe\u0c82\u0c95) "
        "\u25cc\u0cbe \u0cad\u0ccd\u0caf\u0cbe\u0caf " * 6
    )
    assert _usable_extracted_text(garbage, language="kn", page_count=1) is False


def test_large_pdf_with_thin_text_layer_needs_ocr():
    thin = "ಅಧ್ಯಾಯ ೭ ಭಿನ್ನರಾಶಿಗಳು " * 40
    assert _thin_scan_text_layer("unused.pdf", thin, file_size=1_200_000) is True
    dense = ("Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 400)
    assert _thin_scan_text_layer("unused.pdf", dense, file_size=1_200_000) is False
    assert _thin_scan_text_layer("unused.pdf", thin, file_size=80_000) is False


def test_ocr_fallback_is_preferred_when_much_longer_than_text_layer():
    thin_pages = ["header footer " * 20]
    ocr = "full question body " * 400
    assert _prefer_fallback_text(thin_pages, ocr) is True
    assert _prefer_fallback_text([ocr], ocr) is False


def test_auto_ocr_uses_one_pack_per_medium():
    assert _tesseract_lang("kn") == "kan"
    assert _tesseract_lang("en") == "eng"
    assert _tesseract_lang("auto") == "eng"
    assert _tesseract_lang("auto", "ಇದು ಕನ್ನಡ ಪಠ್ಯ " * 8) == "kan"
    assert _tesseract_lang("auto", "This is an English textbook. " * 4) == "eng"


def test_missing_ocr_packs_are_dropped(tmp_path, monkeypatch):
    (tmp_path / "eng.traineddata").write_bytes(b"")
    (tmp_path / "kan.traineddata").write_bytes(b"")
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    assert _filter_ocr_lang("eng+kan+hin") == "eng+kan"


def test_quoted_tessdata_prefix_is_stripped(tmp_path, monkeypatch):
    (tmp_path / "eng.traineddata").write_bytes(b"")
    monkeypatch.setenv("TESSDATA_PREFIX", f'"{tmp_path}"')
    from pipeline.ingester import _tessdata_dir
    resolved = _tessdata_dir()
    assert '"' not in resolved
    assert _filter_ocr_lang("eng+missing") == "eng"


def test_unavailable_ocr_pack_does_not_keep_kan(tmp_path, monkeypatch):
    (tmp_path / "eng.traineddata").write_bytes(b"")
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    assert _filter_ocr_lang("eng+kan") == "eng"


def test_ocr_exception_falls_back_to_existing_text(monkeypatch):
    from pipeline import pdf_extract as pe

    class TesseractError(Exception):
        pass

    monkeypatch.setattr(pe, "_pypdf_text_and_pages", lambda _p: ("Header only", 1))
    monkeypatch.setattr(pe, "_extract_text_layer", lambda _p: "Header only from miner")
    monkeypatch.setattr(pe, "_usable_extracted_text", lambda *_a, **_k: False)
    monkeypatch.setattr(pe, "_thin_scan_text_layer", lambda *_a, **_k: True)

    def boom(*_a, **_k):
        raise TesseractError("Error opening data file kan.traineddata")

    monkeypatch.setattr(pe, "_default_ocr_fn", boom)
    assert pe.extract_pdf_text("chapter.pdf") == "Header only from miner"


def test_math_surrogates_are_repaired_to_utf8():
    paired = "x = " + "\ud835\udc00" + " + 1"
    repaired = sanitize_extracted_text(paired)
    repaired.encode("utf-8")
    assert "\ud835" not in repaired
    lone = "value " + "\ud835" + " leftover"
    cleaned = sanitize_extracted_text(lone)
    cleaned.encode("utf-8")
    assert "\ud835" not in cleaned


def test_kannada_exercise_heading_is_detected_in_a_textbook():
    theory = "ಸಸ್ಯಗಳು ಸೂರ್ಯನ ಬೆಳಕಿನಿಂದ ಆಹಾರ ತಯಾರಿಸುತ್ತವೆ. " * 120
    exercises = (
        "ಅಭ್ಯಾಸ\n"
        "1. ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು?\n"
        "2. ಎಲೆಗಳಲ್ಲಿರುವ ವರ್ಣದ್ರವ್ಯ ಯಾವುದು?\n"
    )
    answers = "ಉತ್ತರಗಳು\n1. ಸೂರ್ಯನ ಬೆಳಕಿನಿಂದ ಆಹಾರ ತಯಾರಿಸುವುದು.\n2. ಕ್ಲೋರೋಫಿಲ್."
    text = theory + "\n" + exercises + "\n" + answers
    assert _looks_like_textbook(text) is True
    questions, answer_block = _prepare_question_and_answer_text(text)
    assert "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು?" in questions
    assert answer_block and "ಕ್ಲೋರೋಫಿಲ್" in answer_block


def test_detect_pdf_source_type_textbook_vs_lba():
    theory = "Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 80
    exercises = "Exercises\n1. What is photosynthesis?\n2. Name the pigment.\n"
    answers = "Answers\n1. Making food.\n2. Chlorophyll."
    textbook = theory + "\n" + exercises + "\n" + answers
    assert detect_pdf_source_type(textbook) == "textbook"

    lba = "1. What is light?\n2. What is sound?\n3. Define force.\n" + ("item " * 200)
    lba += "\nAnswers\n1. Energy.\n2. Vibration.\n3. A push or pull."
    assert detect_pdf_source_type(lba) == "lba"


def test_resolve_pdf_source_type_honors_explicit_choice():
    theory = "Photosynthesis is how plants make food. " * 80
    exercises = "Exercises\n1. What is photosynthesis?\n"
    answers = "Answers\n1. Making food."
    textbook = theory + "\n" + exercises + "\n" + answers
    lba = "1. What is light?\n2. What is sound?\nAnswers\n1. Energy.\n2. Vibration.\n"

    assert resolve_pdf_source_type(textbook, "textbook") == "textbook"
    assert resolve_pdf_source_type(lba, "lba") == "lba"
    assert resolve_pdf_source_type(textbook, "lba") == "lba"
    assert resolve_pdf_source_type(lba, "auto") == "lba"


def test_lba_source_type_skips_volume_mode_theory_split():
    theory = "Photosynthesis is how plants make food. Chlorophyll is a pigment. " * 80
    exercises = (
        "Exercises\n"
        "1. What is photosynthesis?\n"
        "2. Name the pigment in leaves.\n"
    )
    answers = "Answers\n1. Making food using sunlight.\n2. Chlorophyll."
    text = theory + "\n" + exercises + "\n" + answers
    lba_sections = split_pdf_into_sections(
        "missing.pdf", text, desired_sections=4, volume_mode=True, source_type="lba",
    )
    joined = "\n".join(body for _, body in lba_sections)
    assert "Photosynthesis is how plants make food" not in joined
    assert "What is photosynthesis?" in joined
    assert "Chlorophyll." in joined or "ANSWERS" in joined
