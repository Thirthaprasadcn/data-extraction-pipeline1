"""
pipeline/normalizer.py
----------------------
Normalizer stage — a pure field-mapping transform.

Maps a :class:`DraftQuestion` onto the canonical :class:`NormalizedRow` schema.
There is no I/O here: given the same draft the Normalizer always returns the
same row. ``question_id`` is derived through the single canonical deriver in
:mod:`pipeline.identity`; ``validation_status`` is always ``PENDING`` and the
review-stamp fields are always ``None`` at this stage.

Multi-language partitioning (Requirement 7.4 / Property 12): because
``question_id`` is the primary key of the ``questions`` table, two rows that
share a natural key but differ in ``language`` must hash to different ids so
they can coexist. The canonical deriver takes a fixed five-field key, so the
Normalizer folds ``language`` in as an additional ``|``-delimited component of
the source-reference argument. The stored ``source_reference`` column stays
pipe-free (enforced by the Validator); only the transient hash input carries
the extra component.

Requirements: 3.1, 3.7, 7.4
"""

from __future__ import annotations

from pipeline.contracts import DraftQuestion, NormalizedRow
from pipeline.identity import derive_question_id


def _language_scoped_source_reference(source_reference: str, language: str) -> str:
    """Return the source-reference token used for ``question_id`` hashing.

    Appends ``language`` as an extra ``|``-delimited component so that the
    otherwise-fixed five-field natural key becomes language-aware:

        board | grade | subject | (source_reference|language) | question_number

    ``source_reference`` is guaranteed pipe-free by the Validator, so the
    composition is unambiguous.

    Args:
        source_reference: The pure textbook-edition identifier.
        language:         The language code for this partition.

    Returns:
        The composed token to pass as the deriver's ``source_reference`` arg.
    """
    return f"{source_reference}|{language}"


def normalize(draft: DraftQuestion) -> NormalizedRow:
    """Map a :class:`DraftQuestion` to a canonical :class:`NormalizedRow`.

    The mapping is one-to-one on content fields. ``question_id`` is derived from
    the draft's natural key (with ``language`` folded in, see module docstring).
    ``curriculum_id``, ``unit`` and ``topic`` pass through unchanged. Every
    output row is ``PENDING`` with null review stamps.

    Args:
        draft: The draft question produced by the Extractor.

    Returns:
        A :class:`NormalizedRow` with all fields populated and
        ``validation_status == "PENDING"``.
    """
    language = draft.language or ""

    question_id = derive_question_id(
        draft.board_id,
        draft.grade,
        draft.subject,
        _language_scoped_source_reference(draft.source_reference, language),
        draft.question_number,
    )

    return NormalizedRow(
        question_id=question_id,
        board_id=draft.board_id,
        grade=draft.grade,
        subject=draft.subject,
        language=language,
        curriculum_id=draft.curriculum_id,
        unit=draft.unit,
        topic=draft.topic,
        question_type=draft.question_type,
        question_text_en=draft.question_text_en,
        options=draft.options,
        correct_answer=draft.correct_answer,
        marks=draft.marks,
        difficulty=draft.difficulty,
        cognitive_level=draft.cognitive_level,
        riasec_tag=draft.riasec_tag,
        answer_explanation_en=draft.answer_explanation_en,
        easy_explanation=draft.easy_explanation,
        memory_tip=draft.memory_tip,
        common_mistakes=draft.common_mistakes,
        source=draft.source,
        source_reference=draft.source_reference,
        validation_status="PENDING",
        validated_at=None,
        validated_by=None,
    )
