from pipeline.pdf_images import (
    attach_diagram_links, row_needs_diagram, _is_useful_raster,
)


def test_diagram_hint_rows_are_detected():
    assert row_needs_diagram({"question_text_en": "Draw the triangle ABC", "correct_answer": ""})
    assert row_needs_diagram({"question_text_en": "Q", "correct_answer": "[DIAGRAM] labelled sides"})
    assert row_needs_diagram({"question_text_en": "ಈ ಚಿತ್ರವನ್ನು ನೋಡಿ", "correct_answer": ""})
    assert not row_needs_diagram({"question_text_en": "What is 2+2?", "correct_answer": "4"})


def test_attach_diagram_links_assigns_one_url_per_figure_row():
    rows = [
        {"question_text_en": "Draw figure A", "correct_answer": "[DIAGRAM]"},
        {"question_text_en": "What is 2+2?", "correct_answer": "4"},
        {"question_text_en": "See the figure", "correct_answer": "isosceles"},
    ]
    images = [{"filename": "p01_01.png"}, {"filename": "page_02.png"}]
    out = attach_diagram_links(rows, images, "http://127.0.0.1:8000", "run1")
    assert out[0]["diagram_url"].endswith("/api/diagrams/run1/p01_01.png")
    assert "p01_01.png" in out[0]["correct_answer"]
    assert out[1]["diagram_url"] == ""
    assert out[1]["correct_answer"] == "4"
    assert out[2]["diagram_url"].endswith("/api/diagrams/run1/page_02.png")


def test_attach_diagram_links_does_not_reuse_the_last_image():
    rows = [
        {"question_text_en": "Draw figure A", "correct_answer": ""},
        {"question_text_en": "Draw figure B", "correct_answer": ""},
    ]
    out = attach_diagram_links(
        rows, [{"filename": "only.png"}], "http://127.0.0.1:8000", "run1",
    )
    assert out[0]["diagram_url"].endswith("/api/diagrams/run1/only.png")
    assert out[1]["diagram_url"] == ""
    assert "only.png" not in (out[1].get("correct_answer") or "")


def test_blank_and_tiny_rasters_are_rejected():
    from PIL import Image
    blank = Image.new("RGB", (200, 200), color=(255, 255, 255))
    tiny = Image.new("RGB", (20, 20), color=(12, 80, 200))
    useful = Image.new("RGB", (160, 160), color=(240, 240, 240))
    for x in range(160):
        for y in range(160):
            useful.putpixel((x, y), ((x * 3) % 256, (y * 5) % 256, (x + y) % 256))
    assert not _is_useful_raster(blank)
    assert not _is_useful_raster(tiny)
    assert _is_useful_raster(useful)
