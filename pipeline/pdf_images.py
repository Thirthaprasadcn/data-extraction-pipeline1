"""Extract printed figures from a PDF and attach a URL to each matching row."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

_DIAGRAM_HINT = re.compile(
    r"\[DIAGRAM\]|diagram|figure|fig\.|draw\s+(?:a|the|an)\b|"
    r"ಚಿತ್ರ|चित्र|படம்|చిత్రం",
    re.IGNORECASE,
)

DIAGRAM_COLUMN = "diagram_url"
_SAFE_NAME = re.compile(r"^[\w.\-]+$")


def diagrams_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "diagrams"


def diagram_dir(run_id: str, create: bool = True) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", run_id) or "run"
    path = diagrams_root() / safe
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def is_safe_diagram_name(name: str) -> bool:
    return bool(name and _SAFE_NAME.match(name) and ".." not in name)


def row_needs_diagram(row: Dict[str, str]) -> bool:
    blob = " ".join(
        str(row.get(key) or "")
        for key in (
            "question_text_en", "correct_answer",
            "two_to_five_correct_answer", "options",
        )
    )
    return bool(_DIAGRAM_HINT.search(blob))


def attach_diagram_links(
    rows: List[Dict[str, str]],
    images: List[Dict[str, str]],
    public_base: str,
    run_id: str,
) -> List[Dict[str, str]]:
    """Put a public URL on every row whose question/answer is a printed figure."""
    base = (public_base or "").rstrip("/")
    urls = [
        f"{base}/api/diagrams/{run_id}/{img['filename']}"
        for img in images if img.get("filename")
    ]
    needed = [i for i, row in enumerate(rows) if row_needs_diagram(row)]
    for row in rows:
        row.setdefault(DIAGRAM_COLUMN, "")
    if not urls or not needed:
        return rows
    for offset, row_index in enumerate(needed):
        if offset >= len(urls):
            break
        url = urls[offset]
        row = rows[row_index]
        row[DIAGRAM_COLUMN] = url
        for key in ("correct_answer", "two_to_five_correct_answer"):
            value = row.get(key) or ""
            if "[DIAGRAM]" in value:
                row[key] = value.replace("[DIAGRAM]", url, 1)
            elif key == "correct_answer" and url not in value:
                row[key] = (value + ("\n" if value else "") + url).strip()
    return rows


def extract_pdf_images(
    pdf_path: str,
    dest_dir: str,
    max_pages: int = 40,
    max_images: int = 60,
) -> List[Dict[str, str]]:
    """Save printed figures as PNG/JPEG files and return their metadata."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    saved = _extract_embedded_images(pdf_path, dest, max_images)
    if saved:
        return saved
    return _render_page_images(pdf_path, dest, max_pages, max_images)


def _extract_embedded_images(
    pdf_path: str, dest: Path, max_images: int,
) -> List[Dict[str, str]]:
    try:
        from pypdf import PdfReader
    except Exception:
        return []
    try:
        reader = PdfReader(pdf_path)
    except Exception:
        return []
    out: List[Dict[str, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        images = getattr(page, "images", None) or []
        for img_index, image in enumerate(images, start=1):
            if len(out) >= max_images:
                return out
            data = getattr(image, "data", None)
            if not data:
                continue
            filename = _write_image_bytes(
                dest, f"p{page_index:02d}_{img_index:02d}", data,
            )
            if filename:
                out.append({
                    "filename": filename,
                    "page": str(page_index),
                    "path": str(dest / filename),
                })
    return out


def _render_page_images(
    pdf_path: str, dest: Path, max_pages: int, max_images: int,
) -> List[Dict[str, str]]:
    """Scanned chapters store the figure as part of the page image."""
    try:
        from pdf2image import convert_from_path, pdfinfo_from_path
    except Exception:
        return []
    poppler = os.environ.get("POPPLER_PATH", "").strip()
    info_kwargs = {"poppler_path": poppler} if poppler else {}
    convert_kwargs = {"dpi": 150, **info_kwargs}
    try:
        page_count = int(pdfinfo_from_path(pdf_path, **info_kwargs).get("Pages", 0))
    except Exception:
        return []
    page_count = min(page_count, max_pages, max_images)
    if page_count <= 0:
        return []
    out: List[Dict[str, str]] = []
    try:
        pages = convert_from_path(
            pdf_path, first_page=1, last_page=page_count, **convert_kwargs,
        )
    except Exception:
        return []
    try:
        for index, image in enumerate(pages, start=1):
            filename = f"page_{index:02d}.png"
            path = dest / filename
            image.save(path, format="PNG")
            out.append({"filename": filename, "page": str(index), "path": str(path)})
    finally:
        for image in pages:
            try:
                image.close()
            except Exception:
                pass
    return out


def _write_image_bytes(dest: Path, stem: str, data: bytes) -> Optional[str]:
    if len(data) < 80:
        return None
    try:
        from PIL import Image
        import io
        with Image.open(io.BytesIO(data)) as picture:
            if min(picture.size) < 40:
                return None
            filename = f"{stem}.png"
            picture.convert("RGB").save(dest / filename, format="PNG")
            return filename
    except Exception:
        return None
