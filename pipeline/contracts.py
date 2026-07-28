"""
pipeline/contracts.py
---------------------
Shared data contracts that flow between pipeline stages.

These dataclasses are the fixed JSON-shaped boundary objects described in the
design document. Keeping them in one module lets every stage import the same
definitions so the contract cannot drift between producer and consumer.

  DraftQuestion  — Extractor output / Normalizer input.
  NormalizedRow  — Normalizer output / Validator input.
  ValidatedRow   — Validator output / Upserter input (PENDING, schema-clean).

``Chunk`` lives in :mod:`pipeline.ingester` (Ingester output / Extractor input).

Design reference: design.md § "Components and Interfaces".
Requirements: 3.1, 3.7, 9.1, 9.4
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DraftQuestion:
    """A draft question emitted by the Extractor (pre-normalization).

    Optional fields default to ``None`` so a partial author response still maps
    onto the contract. ``question_number`` is sequential within a chunk and is
    part of the natural key used to derive ``question_id`` downstream.
    """

    board_id: str
    grade: str
    subject: str
    curriculum_id: str
    unit: str
    topic: str
    question_type: str
    question_text_en: str
    correct_answer: str
    marks: float
    difficulty: str
    cognitive_level: str
    answer_explanation_en: str
    source: str
    source_reference: str
    question_number: int
    options: Optional[List[str]] = field(default=None)
    riasec_tag: Optional[str] = field(default=None)
    easy_explanation: Optional[str] = field(default=None)
    memory_tip: Optional[str] = field(default=None)
    common_mistakes: Optional[str] = field(default=None)
    language: Optional[str] = field(default=None)
    question_id: Optional[str] = field(default=None)


@dataclass
class NormalizedRow:
    """Canonical question row produced by the Normalizer (pre-validation).

    ``validation_status`` is always ``"PENDING"`` at normalization time and
    ``validated_at`` / ``validated_by`` are always ``None``.
    """

    question_id: str
    board_id: str
    grade: str
    subject: str
    language: str
    curriculum_id: str
    unit: Optional[str]
    topic: Optional[str]
    question_type: str
    question_text_en: str
    options: Optional[List[str]]
    correct_answer: str
    marks: float
    difficulty: str
    cognitive_level: str
    riasec_tag: Optional[str]
    answer_explanation_en: Optional[str]
    easy_explanation: Optional[str]
    memory_tip: Optional[str]
    common_mistakes: Optional[str]
    source: Optional[str]
    source_reference: str
    validation_status: str = "PENDING"
    validated_at: Optional[str] = None
    validated_by: Optional[str] = None


@dataclass
class ValidatedRow:
    """A NormalizedRow that has passed all Validator checks.

    Structurally identical to :class:`NormalizedRow`; the distinct type marks
    that schema, required-field, and enum validation have all succeeded. Carries
    ``curriculum_status`` for the Upserter / Orphan Detector to persist.
    """

    question_id: str
    board_id: str
    grade: str
    subject: str
    language: str
    curriculum_id: str
    unit: Optional[str]
    topic: Optional[str]
    question_type: str
    question_text_en: str
    options: Optional[List[str]]
    correct_answer: str
    marks: float
    difficulty: str
    cognitive_level: str
    riasec_tag: Optional[str]
    answer_explanation_en: Optional[str]
    easy_explanation: Optional[str]
    memory_tip: Optional[str]
    common_mistakes: Optional[str]
    source: Optional[str]
    source_reference: str
    validation_status: str = "PENDING"
    validated_at: Optional[str] = None
    validated_by: Optional[str] = None
    curriculum_status: str = "ACTIVE"
