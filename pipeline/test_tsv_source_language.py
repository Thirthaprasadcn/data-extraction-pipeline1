from pipeline.tsv_extractor import (
    TSV_COLUMNS,
    detect_source_language,
    filter_rows_to_source_script,
    parse_tsv,
)


def _tsv(question: str) -> str:
    row = [""] * len(TSV_COLUMNS)
    row[TSV_COLUMNS.index("question_text_en")] = question
    return "\t".join(TSV_COLUMNS) + "\n" + "\t".join(row)


def test_detects_english_and_kannada_independently():
    assert detect_source_language("This is an English textbook question and answer." * 3) == "en"
    assert detect_source_language("ಇದು ಕನ್ನಡ ಪಠ್ಯಪುಸ್ತಕದ ಪ್ರಶ್ನೆ ಮತ್ತು ಉತ್ತರವಾಗಿದೆ." * 3) == "kn"


def test_kannada_model_row_is_rejected_for_english_pdf():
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
