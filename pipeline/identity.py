"""
pipeline/identity.py
--------------------
Canonical source for question_id derivation.

This module is the SINGLE authoritative place that computes question_id.
No other module in the pipeline may independently derive a question_id —
all callers must import derive_question_id from here.

Design reference: design.md § "question_id Derivation (Normative)"
Requirements: 3.2, 5.1
"""

import hashlib


def derive_question_id(
    board: str,
    grade: str,
    subject: str,
    source_reference: str,
    question_number: int,
) -> str:
    """Return the SHA-256 hex digest of the question's natural key.

    The natural key is the five fields concatenated with ``|`` as delimiter:

        board | grade | subject | source_reference | question_number

    The delimiter ``|`` is safe because none of the field values may contain
    ``|`` (enforced by the Validator before this function is called).
    The string is always encoded as UTF-8 before hashing.

    Args:
        board:            Educational board identifier (e.g. "<board>").
        grade:            Grade or class identifier (e.g. "<grade>").
        subject:          Subject name (e.g. "<subject>").
        source_reference: Textbook edition identifier (e.g. "<edition-id>").
        question_number:  Sequential question number within the source chunk.

    Returns:
        A 64-character lowercase hexadecimal SHA-256 digest string.

    Example:
        >>> derive_question_id("<board>", "<grade>", "<subject>", "<edition-id>", 1)
        'e3b0...'  # deterministic for the same inputs
    """
    natural_key = (
        f"{board}|{grade}|{subject}|{source_reference}|{question_number}"
    )
    return hashlib.sha256(natural_key.encode("utf-8")).hexdigest()
