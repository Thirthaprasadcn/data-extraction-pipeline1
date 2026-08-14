from pipeline.tsv_extractor import (
    TSV_COLUMNS,
    detect_present_scripts,
    detect_source_language,
    filter_rows_to_source_script,
    parse_tsv,
)


def _tsv(*questions: str) -> str:
    lines = ["\t".join(TSV_COLUMNS)]
    for question in questions:
        row = [""] * len(TSV_COLUMNS)
        row[TSV_COLUMNS.index("question_text_en")] = question
        lines.append("\t".join(row))
    return "\n".join(lines)


def test_detects_each_script_independently():
    assert detect_source_language("This is an English textbook question and answer." * 3) == "en"
    assert detect_source_language("ಇದು ಕನ್ನಡ ಪಠ್ಯಪುಸ್ತಕದ ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರವಾಗಿದೆ." * 3) == "kn"
    assert detect_source_language("यह हिंदी पाठ्यपुस्तक का प्रश्न और उत्तर है।" * 3) == "hi"
    assert detect_source_language("இது ஒரு பாடநூல் கேள்வி மற்றும் பதில் ஆகும்." * 3) == "ta"
    assert detect_source_language("ఇది ఒక పాఠ్యపుస్తకం ప్రశ్న మరియు సమాధానం." * 3) == "te"
    assert detect_source_language("এটি একটি পাঠ্যবইয়ের প্রশ্ন এবং উত্তর।" * 3) == "bn"


def test_bilingual_source_reports_every_printed_script():
    source = (
        "This is an English textbook question and answer. " * 3
        + "ಇದು ಕನ್ನಡ ಪಠ್ಯಪುಸ್ತಕದ ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರವಾಗಿದೆ।" * 3
    )
    assert detect_present_scripts(source, min_chars=20) == {"en", "kn"}


def test_bilingual_pdf_keeps_every_printed_script():
    source = (
        "This is an English textbook question and answer. " * 3
        + "ಇದು ಕನ್ನಡ ಪಠ್ಯಪುಸ್ತಕದ ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರವಾಗಿದೆ।" * 3
    )
    output, rejected = filter_rows_to_source_script(
        _tsv("What should you always do?", "ನೀವು ಯಾವಾಗಲೂ ಏನು ಮಾಡಬೇಕು?"),
        source,
    )
    assert rejected == 0
    rows = parse_tsv(output)
    assert len(rows) == 3
    questions = {row[TSV_COLUMNS.index("question_text_en")] for row in rows[1:]}
    assert "What should you always do?" in questions
    assert "ನೀವು ಯಾವಾಗಲೂ ಏನು ಮಾಡಬೇಕು?" in questions


def test_absent_script_row_is_rejected():
    output, rejected = filter_rows_to_source_script(
        _tsv("ನೀವು ಯಾವಾಗಲೂ ಏನು ಮಾಡಬೇಕು?"),
        "This English PDF contains questions and answers for the lesson. " * 3,
    )
    assert rejected == 1
    assert parse_tsv(output) == [TSV_COLUMNS]


def test_english_model_row_is_kept_for_english_pdf():
    output, rejected = filter_rows_to_source_script(
        _tsv("What should you always do?"),
        "This English PDF contains questions and answers for the lesson. " * 3,
    )
    assert rejected == 0
    assert len(parse_tsv(output)) == 2


def test_devanagari_row_is_kept_for_devanagari_pdf():
    output, rejected = filter_rows_to_source_script(
        _tsv("प्रकाश संश्लेषण क्या है?"),
        "यह हिंदी पाठ्यपुस्तक का प्रश्न और उत्तर है। प्रकाश संश्लेषण पौधों में होता है।" * 3,
    )
    assert rejected == 0
    assert len(parse_tsv(output)) == 2
