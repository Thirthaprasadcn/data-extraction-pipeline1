from pipeline.pdf_extract import (
    _find_answer_section_start,
    _looks_like_textbook,
    _prepare_question_and_answer_text,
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
    assert all("Do NOT copy these numbered answer-key lines" in body for _, body in sections)


def test_qa_pdf_is_not_treated_as_a_textbook():
    paper = "1. What is light?\n2. What is sound?\n3. Define force.\n" + ("item " * 200)
    paper += "\nAnswers\n1. Energy.\n2. Vibration.\n3. A push or pull."
    assert _looks_like_textbook(paper) is False
    questions, answers = _prepare_question_and_answer_text(paper)
    assert "What is light?" in questions
    assert answers and "Energy." in answers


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
