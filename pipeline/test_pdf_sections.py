from pipeline.pdf_extract import (
    _find_answer_section_start,
    split_pdf_into_sections,
)


def test_scanned_pdf_fallback_is_balanced_across_five_keys():
    text = "word " * 20_000
    sections = split_pdf_into_sections("missing.pdf", text, desired_sections=5)
    assert len(sections) == 5
    assert all(label.startswith("Section ") for label, _ in sections)
    assert sum(len(section) for _, section in sections) >= len(text.strip()) - 10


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


def test_answer_heading_is_detected_and_question_heading_is_not():
    questions = "Q. 1 What is light?\nQ. 2 What is sound?\n" + ("question text " * 40)
    with_key = questions + "\nAnswers\n1. Energy that makes things visible.\n2. A vibration."
    assert _find_answer_section_start(with_key) is not None
    assert _find_answer_section_start(questions + "\nAnswer the following\n1. Define force.") is None


def test_split_appends_answer_key_to_every_question_window():
    questions = "1. What is X?\n2. What is Y?\n" + ("question body " * 400)
    answers = "Answers\n1. X is a thing.\n2. Y is another thing.\n" + ("point " * 20)
    text = questions + "\n" + answers
    sections = split_pdf_into_sections(
        "missing.pdf", text, desired_sections=2, max_chars=800,
    )
    assert sections
    assert all("Answers" in body or "ANSWERS" in body for _, body in sections)
    assert all("What is X?" in body or "question body" in body for _, body in sections)
