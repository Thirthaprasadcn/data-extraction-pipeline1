"""
pipeline/pbt_strategies.py
--------------------------
Shared Hypothesis strategies for the property-based tests.

Not a test module (no ``test_`` prefix) so pytest does not collect it. Provides
generators for valid natural-key fields, valid enum values, and complete
:class:`DraftQuestion` / :class:`ValidatedRow` instances used across the P1–P12
property tests.
"""

from __future__ import annotations

from hypothesis import strategies as st

from pipeline import config
from pipeline.contracts import DraftQuestion, ValidatedRow
from pipeline.normalizer import normalize

# Enum value pools loaded from config (never hardcoded in tests either).
DIFFICULTY = config.allowed_enum("difficulty")
COGNITIVE_LEVEL = config.allowed_enum("cognitive_level")
QUESTION_TYPE = config.allowed_enum("question_type")

# Natural-key-safe text: non-empty, pipe-free, no surrogates, non-blank.
safe_text = st.text(
    alphabet=st.characters(blacklist_characters="|", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=40,
).filter(lambda s: s.strip() != "")

# A language code that is also pipe-free (folded into the id hash).
safe_language = st.sampled_from(["en", "kn", "hi", "ta", "te", "mr"])

question_number = st.integers(min_value=0, max_value=100_000)
marks = st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False)


@st.composite
def draft_questions(draw, **overrides):
    """Generate a valid :class:`DraftQuestion` with all required fields populated.

    Any keyword override pins that field to a fixed value (used to construct
    invalid instances by mutating a single field in a property test).
    """
    values = dict(
        board_id=draw(safe_text),
        grade=draw(safe_text),
        subject=draw(safe_text),
        curriculum_id=draw(safe_text),
        unit=draw(safe_text),
        topic=draw(safe_text),
        question_type=draw(st.sampled_from(QUESTION_TYPE)),
        question_text_en=draw(safe_text),
        correct_answer=draw(safe_text),
        marks=draw(marks),
        difficulty=draw(st.sampled_from(DIFFICULTY)),
        cognitive_level=draw(st.sampled_from(COGNITIVE_LEVEL)),
        answer_explanation_en=draw(safe_text),
        source=draw(safe_text),
        source_reference=draw(safe_text),
        question_number=draw(question_number),
        options=draw(st.one_of(st.none(), st.lists(safe_text, max_size=5))),
        riasec_tag=draw(st.one_of(st.none(), safe_text)),
        easy_explanation=draw(st.one_of(st.none(), safe_text)),
        memory_tip=draw(st.one_of(st.none(), safe_text)),
        common_mistakes=draw(st.one_of(st.none(), safe_text)),
        language=draw(safe_language),
    )
    values.update(overrides)
    return DraftQuestion(**values)


@st.composite
def validated_rows(draw, **overrides):
    """Generate a valid :class:`ValidatedRow` by normalizing a generated draft.

    Overrides are applied to the resulting row (e.g. to force APPROVED status).
    """
    draft = draw(draft_questions())
    row = normalize(draft)
    validated = ValidatedRow(**{**row.__dict__})
    for k, v in overrides.items():
        setattr(validated, k, v)
    return validated
