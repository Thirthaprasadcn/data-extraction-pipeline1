"""
pipeline/llm_author.py
----------------------
Real extraction "authors" for the Extractor stage.

The Extractor is engine-agnostic: it takes an ``author_fn(prompt) -> str`` that
returns a JSON array string. This module provides:

  * ``make_openai_author`` — a real OpenAI-backed author for accurate question
    extraction. Requires an API key (never hardcoded; passed in by the caller,
    which reads it from Streamlit secrets or the environment).
  * ``make_anthropic_author`` — the legacy Claude-backed author (kept for
    compatibility; no longer used by the app).
  * ``make_heuristic_author`` — a no-network fallback that produces simple,
    grounded questions directly from the chunk text so the app still runs
    without an API key.

Neither the key nor its value is logged.
"""

from __future__ import annotations

import json
import re
from typing import Callable, List, Optional

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _extract_json_array(text: str) -> str:
    """Return the first ``[...]`` block from *text*, stripping markdown fences.

    Claude sometimes wraps JSON in ```json fences or adds a sentence; the
    Extractor needs a bare JSON array. This pulls the widest bracketed span.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    match = _JSON_ARRAY_RE.search(cleaned)
    return match.group(0) if match else cleaned


def make_openai_author(
    api_key: str,
    model: str = "gpt-4o",
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> Callable[[str], str]:
    """Build an ``author_fn`` backed by the OpenAI Chat Completions API.

    Args:
        api_key:     OpenAI API key (supplied by the caller; never stored).
        model:       Model id (default gpt-4o).
        max_tokens:  Response cap.
        temperature: 0.0 for deterministic, grounded extraction.

    Returns:
        A callable ``(prompt: str) -> str`` returning a JSON array string.
    """
    import openai  # lazy import so the module loads without the SDK present

    client = openai.OpenAI(api_key=api_key.strip())

    def author(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            temperature=temperature,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a meticulous assessment author. You output ONLY a "
                        "JSON array of question objects, no prose, no markdown fences."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        return _extract_json_array(response.choices[0].message.content or "")

    return author


def make_anthropic_author(
    api_key: str,
    model: str = "claude-sonnet-5",
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> Callable[[str], str]:
    """Build an ``author_fn`` backed by the Anthropic Messages API.

    Args:
        api_key:     Anthropic API key (supplied by the caller; never stored).
        model:       Model id (default a current Claude Sonnet).
        max_tokens:  Response cap.
        temperature: 0.0 for deterministic, grounded extraction.

    Returns:
        A callable ``(prompt: str) -> str`` returning a JSON array string.
    """
    import anthropic  # lazy import so the module loads without the SDK present

    client = anthropic.Anthropic(api_key=api_key)

    def author(prompt: str) -> str:
        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=(
                "You are a meticulous assessment author. You output ONLY a JSON "
                "array of question objects, no prose, no markdown fences."
            ),
            messages=[{"role": "user", "content": prompt}],
        )
        parts: List[str] = [
            block.text for block in message.content if getattr(block, "type", None) == "text"
        ]
        return _extract_json_array("".join(parts))

    return author


def make_heuristic_author(
    board: str,
    grade: str,
    subject: str,
    source_reference: str,
    per_chunk: int,
    difficulty: str = "MEDIUM",
    cognitive_level: str = "UNDERSTAND",
) -> Callable[[str], str]:
    """Build a no-network fallback ``author_fn`` grounded in the chunk text.

    Generates up to ``per_chunk`` fill-in-the-blank questions from the most
    substantial sentences of the chunk. Deterministic and offline; question
    numbers are globally unique across chunks.

    Not a substitute for the LLM author — it exists so the app is usable and
    demonstrable when no API key is configured.
    """
    counter = {"n": 0}

    def _candidate_sentences(body: str) -> list:
        # Prefer real sentences; fall back to line/whitespace-delimited fragments
        # so sparse or badly-punctuated PDF text still yields questions.
        norm = re.sub(r"\s+", " ", body).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm) if len(s.strip()) > 30]
        if sentences:
            return sentences
        # No sentence punctuation — window the text into ~120-char fragments.
        frags, cur = [], ""
        for word in norm.split(" "):
            cur = f"{cur} {word}".strip()
            if len(cur) >= 120:
                frags.append(cur)
                cur = ""
        if cur and len(cur) > 20:
            frags.append(cur)
        return frags

    def author(prompt: str) -> str:
        # The rendered prompt contains the source text between the SOURCE markers.
        m = re.search(r"=== SOURCE TEXT.*?===(.*?)=== END SOURCE TEXT ===", prompt, re.DOTALL)
        body = m.group(1) if m else prompt
        sentences = _candidate_sentences(body)
        items = []
        for sentence in sentences[:per_chunk]:
            words = [w for w in re.findall(r"[A-Za-z]{4,}", sentence)]
            if not words:
                continue
            answer = max(words, key=len)
            counter["n"] += 1
            blanked = re.sub(rf"\b{re.escape(answer)}\b", "_____", sentence, count=1)
            items.append({
                "board_id": board, "grade": grade, "subject": subject,
                "curriculum_id": "UNMAPPED", "unit": "", "topic": "",
                "question_type": "FILL_IN_THE_BLANK",
                "question_text_en": f"Fill in the blank: {blanked}",
                "options": None, "correct_answer": answer, "marks": 1,
                "difficulty": difficulty, "cognitive_level": cognitive_level,
                "answer_explanation_en": f"From the source text: \"{sentence}\"",
                "source": "heuristic-extractor", "source_reference": source_reference,
                "question_number": counter["n"],
            })
        return json.dumps(items)

    return author
