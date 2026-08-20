"""Extract printed figures from a PDF and attach a URL to each matching row."""

from __future__ import annotations

import io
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
_MIN_SIDE = 80
_MIN_PIXELS = 80 * 80
_MIN_VARIANCE = 40.0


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
    if not urls:
        return rows
    targets = needed if needed else list(range(min(len(rows), len(urls))))
    for offset, row_index in enumerate(targets):
        if offset >= len(urls):
            break
        url = urls[offset]
        row = rows[row_index]
        row[DIAGRAM_COLUMN] = url
        for key in ("correct_answer", "two_to_five_correct_answer"):
            value = row.get(key) or ""
            if "[DIAGRAM]" in value:
                row[key] = value.replace("[DIAGRAM]", url, 1)
            elif needed and key == "correct_answer" and url not in value:
                row[key] = (value + ("\n" if value else "") + url).strip()
    return rows


def extract_pdf_images(
    pdf_path: str,
    dest_dir: str,
    max_pages: int = 40,
    max_images: int = 80,
) -> List[Dict[str, str]]:
    """Save printed figures as PNG files and return their metadata."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    embedded = _extract_embedded_images(pdf_path, dest, max_images)
    if len(embedded) >= 2:
        return embedded[:max_images]
    rendered = _render_page_images(pdf_path, dest, max_pages, max_images)
    seen = {item["filename"] for item in embedded}
    for item in rendered:
        if item["filename"] not in seen:
            embedded.append(item)
            seen.add(item["filename"])
        if len(embedded) >= max_images:
            break
    return embedded[:max_images]


def _is_useful_raster(picture) -> bool:
    """Skip logos, masks, and blank white/black tiles."""
    width, height = picture.size
    if min(width, height) < _MIN_SIDE or width * height < _MIN_PIXELS:
        return False
    sample = picture.convert("L").resize((32, 32))
    pixels = list(sample.getdata())
    mean = sum(pixels) / len(pixels)
    variance = sum((pixel - mean) ** 2 for pixel in pixels) / len(pixels)
    if variance < _MIN_VARIANCE:
        return False
    if mean > 248 or mean < 8:
        return False
    return True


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
    convert_kwargs = {"dpi": 180, **info_kwargs}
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
            if not _is_useful_raster(image):
                continue
            filename = f"page_{index:02d}.png"
            path = dest / filename
            image.convert("RGB").save(path, format="PNG")
            out.append({"filename": filename, "page": str(index), "path": str(path)})
    finally:
        for image in pages:
            try:
                image.close()
            except Exception:
                pass
    return out


def _write_image_bytes(dest: Path, stem: str, data: bytes) -> Optional[str]:
    if len(data) < 400:
        return None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as picture:
            if not _is_useful_raster(picture):
                return None
            filename = f"{stem}.png"
            picture.convert("RGB").save(dest / filename, format="PNG")
            return filename
    except Exception:
        return None
