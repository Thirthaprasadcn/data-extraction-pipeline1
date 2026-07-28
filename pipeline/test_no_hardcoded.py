"""
pipeline/test_no_hardcoded.py
-----------------------------
Task 14.2 — enforce no hardcoded board / grade / subject / language literals in
pipeline source files (test fixtures and config excluded).

Scans every ``pipeline/*.py`` module that is not a test file for a set of known
curriculum-specific literals. A match means a value that should be runtime- or
config-driven has leaked into source code.

Feature: odee-content-extraction-pipeline
Validates: Requirements 7.2, 7.3
"""

from __future__ import annotations

import pathlib
import re

# Known board / subject / language literals that must never appear in source.
# These are the values used only in tests and real deployments, never in logic.
_FORBIDDEN_LITERALS = [
    "KSEEB", "CBSE", "ICSE", "NCERT",
    "Mathematics", "Biology", "Chemistry", "Physics", "History",
    "Kannada", "Hindi", "Tamil", "Telugu", "Marathi",
]

_PIPELINE_DIR = pathlib.Path(__file__).resolve().parent


def _source_modules():
    for path in _PIPELINE_DIR.glob("*.py"):
        name = path.name
        if name.startswith("test_"):
            continue
        if name in ("pbt_strategies.py", "_debug_pdf.py", "__init__.py"):
            continue
        yield path


def test_no_hardcoded_curriculum_literals():
    offenders = {}
    for path in _source_modules():
        text = path.read_text(encoding="utf-8")
        for literal in _FORBIDDEN_LITERALS:
            # Word-boundary match so "History" won't hit inside unrelated words.
            if re.search(rf"\b{re.escape(literal)}\b", text):
                offenders.setdefault(path.name, []).append(literal)
    assert not offenders, f"Hardcoded curriculum literals found in source: {offenders}"
