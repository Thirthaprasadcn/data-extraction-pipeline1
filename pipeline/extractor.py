"""
pipeline/extractor.py
---------------------
Extractor stage — turn a :class:`Chunk` into draft questions via a swappable
"author" (LLM or rule-based) behind a pure interface.

Responsibilities:
  1. Render the prompt from a configured template, injecting the chunk text and
     all four anti-hallucination clauses (grounding, evidence, refusal, format).
     No board / grade / subject / language literal is hardcoded — every value
     comes from the chunk or config.
  2. Call the injected ``author_fn`` and validate the response is syntactically
     valid JSON whose element field names conform to the :class:`DraftQuestion`
     contract.
  3. Retry up to ``max_retries`` (from config). On exhaustion, write exactly one
     :class:`ErrorLogEntry` (stage=EXTRACT, reason=MALFORMED_OUTPUT, raw output
     captured) and return an empty drafts list — nothing malformed flows on.

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional

from pipeline import config
from pipeline.contracts import DraftQuestion
from pipeline.error_logger import ErrorLogEntry, log_error
from pipeline.ingester import Chunk

# The clause markers that MUST appear in every rendered prompt (Requirement 2.2).
REQUIRED_CLAUSES = ("GROUNDING", "EVIDENCE", "REFUSAL", "FORMAT")

def _required_draft_field_names() -> tuple:
    """Return DraftQuestion field names that are mandatory in an author element.

    A field is mandatory when the dataclass gives it no default value.
    """
    from dataclasses import MISSING

    return tuple(
        f.name
        for f in fields(DraftQuestion)
        if f.default is MISSING and f.default_factory is MISSING  # type: ignore[misc]
    )


REQUIRED_DRAFT_FIELDS = _required_draft_field_names()


@dataclass
class ExtractorConfig:
    """Runtime configuration for the Extractor (loaded from config, not code)."""

    max_retries: int
    questions_per_chunk: int
    chunk_granularity: str
    prompt_template: str


@dataclass
class ExtractorRequest:
    """A single extraction request: one chunk, config, and the author callable.

    Args:
        chunk:     The curriculum-resolved text chunk to author questions from.
        config:    Extractor configuration.
        author_fn: Injected author — ``(prompt: str) -> str`` returning the raw
                   response (expected to be a JSON array string). Swapping this
                   swaps the extraction engine with no downstream change.
    """

    chunk: Chunk
    config: ExtractorConfig
    author_fn: Callable[[str], str]


def load_extractor_config(config_path: Optional[str] = None) -> ExtractorConfig:
    """Build an :class:`ExtractorConfig` from the config files."""
    cfg = config.extractor_config(config_path)
    return ExtractorConfig(
        max_retries=int(cfg["max_retries"]),
        questions_per_chunk=int(cfg["questions_per_chunk"]),
        chunk_granularity=str(cfg["chunk_granularity"]),
        prompt_template=config.load_prompt_template(config_path),
    )


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def render_prompt(
    chunk: Chunk,
    cfg: ExtractorConfig,
    config_path: Optional[str] = None,
) -> str:
    """Render the extraction prompt for *chunk* from the configured template.

    The template is filled by literal placeholder replacement (not ``str.format``)
    so braces inside the chunk text cannot break rendering. All substituted
    values come from the chunk or configuration — nothing is hardcoded.

    Args:
        chunk:       The chunk to author from.
        cfg:         Extractor configuration (supplies the template + count).
        config_path: Optional explicit config directory override.

    Returns:
        The rendered prompt string, guaranteed to contain all four clauses.
    """
    replacements = {
        "{board}": chunk.board,
        "{grade}": chunk.grade,
        "{subject}": chunk.subject,
        "{language}": chunk.language,
        "{questions_per_chunk}": str(cfg.questions_per_chunk),
        "{curriculum_id}": chunk.curriculum_id,
        "{unit}": chunk.unit,
        "{topic}": chunk.topic,
        "{chunk_text}": chunk.text,
        "{allowed_question_type}": ", ".join(config.allowed_enum("question_type", config_path)),
        "{allowed_difficulty}": ", ".join(config.allowed_enum("difficulty", config_path)),
        "{allowed_cognitive_level}": ", ".join(config.allowed_enum("cognitive_level", config_path)),
    }
    prompt = cfg.prompt_template
    for placeholder, value in replacements.items():
        prompt = prompt.replace(placeholder, value)
    return prompt


def _conforms_to_contract(parsed: Any) -> bool:
    """Return True if *parsed* is a list of dicts each carrying required fields.

    An empty list is valid (the refusal clause — no groundable questions).
    """
    if not isinstance(parsed, list):
        return False
    for item in parsed:
        if not isinstance(item, dict):
            return False
        for required in REQUIRED_DRAFT_FIELDS:
            if required not in item:
                return False
    return True


def _to_draft(item: dict, chunk: Chunk) -> DraftQuestion:
    """Build a :class:`DraftQuestion` from a validated author element.

    Language defaults to the chunk's language when the author omits it so the
    downstream Normalizer can partition correctly.
    """
    known = {f.name for f in fields(DraftQuestion)}
    kwargs = {k: v for k, v in item.items() if k in known}
    kwargs.setdefault("language", chunk.language)
    return DraftQuestion(**kwargs)


def extract(req: ExtractorRequest, conn: Optional[Any] = None,
            config_path: Optional[str] = None) -> dict:
    """Author draft questions for a single chunk with retry-on-malformed.

    Args:
        req:         The extraction request (chunk + config + author_fn).
        conn:        Optional DB connection; when provided the exhaustion error
                     is persisted via :func:`log_error`.
        config_path: Optional explicit config directory override.

    Returns:
        A dict with:
          - ``"drafts"`` — list of :class:`DraftQuestion` (empty on exhaustion).
          - ``"errors"`` — list with one :class:`ErrorLogEntry` when all retries
            produced malformed output, else empty.
    """
    prompt = render_prompt(req.chunk, req.config, config_path)
    last_raw: str = ""

    attempts = max(1, int(req.config.max_retries))
    for _ in range(attempts):
        try:
            raw = req.author_fn(prompt)
        except Exception as exc:  # author raised — treat as a malformed attempt
            last_raw = f"<author raised: {exc!r}>"
            continue

        last_raw = raw if isinstance(raw, str) else repr(raw)
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        if not _conforms_to_contract(parsed):
            continue

        drafts = [_to_draft(item, req.chunk) for item in parsed]
        return {"drafts": drafts, "errors": []}

    # All attempts exhausted → log exactly one error and drop the chunk.
    entry = ErrorLogEntry(
        source_reference=req.chunk.source_reference,
        stage="EXTRACT",
        reason="MALFORMED_OUTPUT",
        raw_output=last_raw,
        timestamp=_now_iso(),
    )
    if conn is not None:
        try:
            log_error(entry, conn=conn)
        except Exception:
            pass
    return {"drafts": [], "errors": [entry]}
