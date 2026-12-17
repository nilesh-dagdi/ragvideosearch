"""Prompt loading and versioning."""

from __future__ import annotations

import hashlib
from pathlib import Path

from sceneseek.domain.errors import ConfigError

CAPTION_PROMPT = "caption_v1"
RERANK_PROMPT = "rerank_v1"
RERANK_STRUCTURED_PROMPT = "rerank_structured_v1"
TRANSLATE_PROMPT = "translate_v1"
SPEECH_QUERY_PROMPT = "speech_query_v1"
SPEECH_JUDGE_PROMPT = "speech_judge_v1"


def prompts_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "prompts"


def load_prompt(name: str, root: Path | None = None) -> str:
    path = (root or prompts_dir()) / f"{name}.txt"
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"could not read prompt {path}: {exc}") from exc


def prompt_version(name: str, root: Path | None = None) -> str:
    text = load_prompt(name, root)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{name}-{digest}"
