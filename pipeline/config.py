"""
pipeline/config.py
------------------
Central configuration loader for the ODEE Content Extraction Pipeline.

Every configurable value — enum sets, required-field lists, batch sizes, retry
counts, prompt templates — is loaded from the ``config/`` directory (JSON + text
files), never hardcoded in source. This is the single place that reads those
files, so downstream stages depend on the loaded values rather than literals.

The config directory is resolved in this order:
  1. Explicit ``path`` argument.
  2. The ``ODEE_CONFIG_PATH`` environment variable.
  3. The ``config/`` directory alongside the repository root.

Requirements: 2.1, 2.2, 3.4, 7.2, 7.3 (parameterization / no hardcoded values)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

_DEFAULT_CONFIG_DIRNAME = "config"
_CONFIG_FILENAME = "pipeline_config.json"


def _repo_root() -> Path:
    """Return the repository root (parent of the ``pipeline`` package)."""
    return Path(__file__).resolve().parent.parent


def config_dir(path: str | os.PathLike | None = None) -> Path:
    """Resolve the configuration directory.

    Args:
        path: Explicit directory path. When *None*, falls back to the
              ``ODEE_CONFIG_PATH`` environment variable, then to the
              ``config/`` directory at the repository root.

    Returns:
        A :class:`pathlib.Path` to the configuration directory.
    """
    if path is not None:
        return Path(path)
    env = os.environ.get("ODEE_CONFIG_PATH")
    if env:
        return Path(env)
    return _repo_root() / _DEFAULT_CONFIG_DIRNAME


@lru_cache(maxsize=8)
def _load_config_cached(resolved_dir: str) -> Dict[str, Any]:
    config_path = Path(resolved_dir) / _CONFIG_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Pipeline config file not found at {config_path}. "
            "Set ODEE_CONFIG_PATH or create the config/ directory."
        )
    with open(config_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Load and return the pipeline configuration dict.

    Args:
        path: Optional explicit config directory (see :func:`config_dir`).

    Returns:
        The parsed ``pipeline_config.json`` as a dict.
    """
    return _load_config_cached(str(config_dir(path)))


# ---------------------------------------------------------------------------
# Typed accessors
# ---------------------------------------------------------------------------


def allowed_enum(field: str, path: str | os.PathLike | None = None) -> List[str]:
    """Return the allowed value list for an enum ``field`` from config.

    Args:
        field: One of the keys under ``enums`` (e.g. "difficulty").
        path:  Optional explicit config directory.

    Returns:
        The list of allowed string values.

    Raises:
        KeyError: If the enum field is not defined in config.
    """
    enums = load_config(path)["enums"]
    if field not in enums:
        raise KeyError(f"No enum named {field!r} in pipeline config")
    return list(enums[field])


def required_fields(path: str | os.PathLike | None = None) -> List[str]:
    """Return the list of required non-null field names from config."""
    return list(load_config(path)["required_fields"])


def natural_key_no_pipe_fields(path: str | os.PathLike | None = None) -> List[str]:
    """Return the natural-key fields that must not contain the ``|`` delimiter."""
    return list(load_config(path)["natural_key_no_pipe_fields"])


def extractor_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Return the extractor config sub-dict (max_retries, questions_per_chunk, ...)."""
    return dict(load_config(path)["extractor"])


def upsert_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Return the upsert config sub-dict (batch_size, ...)."""
    return dict(load_config(path)["upsert"])


def load_prompt_template(path: str | os.PathLike | None = None) -> str:
    """Load the extractor prompt template text from config.

    The filename is read from ``extractor.prompt_template_path`` in the config
    JSON and resolved relative to the config directory.

    Args:
        path: Optional explicit config directory.

    Returns:
        The raw prompt template string (with ``{placeholder}`` markers).
    """
    cfg_dir = config_dir(path)
    template_name = load_config(path)["extractor"]["prompt_template_path"]
    template_path = cfg_dir / template_name
    if not template_path.is_file():
        raise FileNotFoundError(f"Prompt template not found at {template_path}")
    with open(template_path, "r", encoding="utf-8") as fh:
        return fh.read()
