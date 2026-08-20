"""Read printed textbook pages from images when Tesseract cannot.

Tesseract's small script packs often split conjuncts into look-alike letters.
A vision-capable chat model sees the page and copies the printed script.
"""

from __future__ import annotations

import base64
import io
import os
import re
from typing import List, Optional


_VISION_NAME_HINTS = (
    "gpt-4o", "gpt-4.1", "gpt-5", "o4-mini", "vision",
    "phi-4-multimodal", "llama-4",
)
_TEXT_ONLY_HINTS = ("deepseek",)


def _looks_visual(name: str) -> bool:
    lowered = (name or "").lower()
    return any(hint in lowered for hint in _VISION_NAME_HINTS)


def _is_text_only_chat_model(name: str) -> bool:
    lowered = (name or "").lower()
    return any(hint in lowered for hint in _TEXT_ONLY_HINTS)


def vision_deployment_name(azure_config: Optional[dict]) -> str:
    """Return the Azure deployment that can read page images, or ''."""
    explicit = os.environ.get("AZURE_VISION_DEPLOYMENT", "").strip()
    if explicit and not _is_text_only_chat_model(explicit):
        return explicit
    if not azure_config:
        return ""
    current = (azure_config.get("deployment") or "").strip()
    if _looks_visual(current) and not _is_text_only_chat_model(current):
        return current
    endpoint = azure_config.get("endpoint") or ""
    if ".services.ai.azure.com" in endpoint:
        return "gpt-4o"
    return ""


def _vision_deployment_candidates(azure_config: Optional[dict], current: str = "") -> List[str]:
    """Return ordered vision deployments to try for OCR."""
    seen = set()
    ordered: List[str] = []

    def _add(name: str) -> None:
        cleaned = (name or "").strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen or _is_text_only_chat_model(cleaned):
            return
        seen.add(key)
        ordered.append(cleaned)

    _add(current)
    _add(os.environ.get("AZURE_VISION_DEPLOYMENT", ""))
    for name in (os.environ.get("AZURE_VISION_DEPLOYMENTS", "") or "").split(","):
        _add(name)
    _add((azure_config or {}).get("deployment", ""))
    for fallback in ("gpt-4o", "gpt-4.1", "gpt-4o-mini"):
        _add(fallback)
    return ordered


def _transcription_quality(text: str, language: str) -> float:
    """Heuristic score for OCR quality; higher is better."""
    body = (text or "").strip()
    if not body:
        return -1e9
    letters = sum(1 for ch in body if ch.isalpha())
    spaces = sum(1 for ch in body if ch.isspace())
    replacement = body.count("\ufffd") + body.count("�")
    symbol_noise = sum(1 for ch in body if ch in "*_#@|~^")
    latin = sum(1 for ch in body if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    kn = sum(1 for ch in body if 0x0C80 <= ord(ch) <= 0x0CFF)
    code = (language or "").strip().lower()
    latin_penalty = latin * 1.8 if code and code not in ("en", "auto") else 0
    jammed = bool(re.search(r"[*#@]{2,}|[^\x00-\x7F]{12,}", body.replace(" ", "")))
    return (
        len(body)
        + letters * 0.2
        + spaces * 0.5
        + kn * 1.2
        - replacement * 25
        - symbol_noise * 8
        - latin_penalty
        - (220 if jammed else 0)
    )


def extraction_deployment_name(azure_config: Optional[dict]) -> str:
    """Return the Azure chat deployment used to structure TSV rows.

    Text-only models invent look-alike glyphs for printed scripts. Always
    prefer a GPT-4o vision deployment instead.
    """
    visual = vision_deployment_name(azure_config)
    if visual and not _is_text_only_chat_model(visual):
        return visual
    current = ((azure_config or {}).get("deployment") or "").strip()
    if current and _looks_visual(current) and not _is_text_only_chat_model(current):
        return current
    return "gpt-4o"


def vision_client_for(azure_config: Optional[dict], deployment: str = ""):
    """Build a chat client for page-image transcription, or (None, '')."""
    name = (deployment or "").strip() or vision_deployment_name(azure_config)
    if not name or not azure_config:
        return None, ""
    from pipeline.tsv_extractor import _build_azure_client

    cfg = dict(azure_config)
    cfg["deployment"] = name
    client = _build_azure_client(cfg)
    return client, name


def transcribe_pdf_pages(
    pdf_path: str,
    client,
    model: str,
    language: str = "auto",
    max_pages: int = 40,
    azure_config: Optional[dict] = None,
) -> str:
    """Return exact printed text for up to *max_pages* rasterised PDF pages."""
    try:
        from pdf2image import convert_from_path, pdfinfo_from_path
    except Exception:
        return ""
    poppler = os.environ.get("POPPLER_PATH", "").strip()
    info_kwargs = {"poppler_path": poppler} if poppler else {}
    convert_kwargs = {"dpi": 350, **info_kwargs}
    try:
        page_count = int(pdfinfo_from_path(pdf_path, **info_kwargs).get("Pages", 0))
    except Exception:
        return ""
    page_count = min(page_count, max_pages)
    if page_count <= 0:
        return ""
    try:
        pages = convert_from_path(
            pdf_path, first_page=1, last_page=page_count, **convert_kwargs,
        )
    except Exception:
        return ""
    parts: List[str] = []
    candidates = _vision_deployment_candidates(azure_config, model)
    clients = {model: client}
    try:
        for index, image in enumerate(pages, start=1):
            payload = _jpeg_base64(image)
            try:
                text = _transcribe_one(client, model, payload, language)
            except Exception as exc:
                import logging
                logging.getLogger("odee.vision").warning(
                    "page %s transcription failed: %s", index, exc,
                )
                text = ""
                if index == 1:
                    switched = False
                    for name in ("GPT-4o", "gpt-4o", "gpt-4o-mini"):
                        if not azure_config or name == model:
                            continue
                        alt, used = vision_client_for(azure_config, deployment=name)
                        if not alt:
                            continue
                        try:
                            text = _transcribe_one(alt, used, payload, language)
                            client, model = alt, used
                            switched = True
                            break
                        except Exception:
                            continue
                    if not switched:
                        raise
            # For Kannada/non-English, try alternative vision deployments and
            # keep the highest-quality transcription for this page.
            code = (language or "").strip().lower()
            if code and code not in ("en", "auto") and azure_config:
                best_text = text or ""
                best_score = _transcription_quality(best_text, language)
                for name in candidates:
                    if name == model:
                        continue
                    alt = clients.get(name)
                    use_model = name
                    if alt is None:
                        built, used = vision_client_for(azure_config, deployment=name)
                        if not built:
                            continue
                        clients[used] = built
                        alt = built
                        use_model = used
                    try:
                        alt_text = _transcribe_one(alt, use_model, payload, language)
                    except Exception:
                        continue
                    score = _transcription_quality(alt_text, language)
                    if score > best_score:
                        best_score = score
                        best_text = alt_text
                        client, model = alt, use_model
                text = best_text
            if text.strip():
                parts.append(f"--- page {index} ---\n{text.strip()}")
    finally:
        for image in pages:
            try:
                image.close()
            except Exception:
                pass
    joined = "\n\n".join(parts)
    # #region agent log
    try:
        import json as _j, time as _t
        from pathlib import Path as _P
        with open(_P(__file__).resolve().parent.parent / "debug-56cf54.log", "a", encoding="utf-8") as _f:
            _f.write(_j.dumps({"sessionId":"56cf54","hypothesisId":"H2","location":"page_transcribe.py:done","message":"vision pages","data":{"model":model,"language":language,"page_count":page_count,"parts":len(parts),"joined_len":len(joined),"preview":joined[:100].replace("\n"," ")},"timestamp":int(_t.time()*1000)}, ensure_ascii=False)+"\n")
    except Exception:
        pass
    # #endregion
    return joined


def _jpeg_base64(image) -> str:
    rgb = image.convert("RGB")
    width, height = rgb.size
    max_side = 3072
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        rgb = rgb.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _transcribe_one(client, model: str, image_b64: str, language: str) -> str:
    lang_hint = language or "auto"
    extra = ""
    if lang_hint in ("kn", "ka", "kannada"):
        extra = (
            "This page is in KANNADA (ಕನ್ನಡ). Read every Kannada character "
            "carefully — conjuncts like ಕ್ಷ, ತ್ರ, ಜ್ಞ must be exact. "
            "Do NOT guess Latin look-alikes. If a word is unclear, copy the "
            "closest valid Kannada word from the textbook context. "
        )
    elif lang_hint not in ("en", "english", "auto"):
        extra = (
            f"This page is in the Indic language '{lang_hint}'. "
            "Read every character carefully, preserving conjuncts. "
        )
    prompt = (
        "Transcribe this textbook page EXACTLY as printed.\n"
        f"LANGUAGE={lang_hint}\n"
        f"{extra}"
        "Copy every numbered question as a FULL sentence, every option letter, "
        "and every printed answer / answer-key line. Keep the printed script. "
        "Never translate. Never invent words or extra questions.\n"
        "Never stop in the middle of a word. Never output a fragment such as "
        "'13. ______ xx'. If a line is a fill-in-the-blank, copy the entire "
        "printed sentence including the blank.\n"
        "Keep fill-in-the-blank lines as underscores.\n"
        "Keep numbers, formulas, option letters, and labels.\n"
        "Output plain text only."
    )
    request = {
        "model": model,
        "max_completion_tokens": 6000,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
    }
    try:
        response = client.chat.completions.create(**request)
    except Exception:
        request.pop("max_completion_tokens", None)
        request["max_tokens"] = 6000
        response = client.chat.completions.create(**request)
    choice = response.choices[0]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    return (content or "").strip()
