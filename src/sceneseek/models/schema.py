"""JSON schema used for VLM structured decoding (Ollama `format`).

Kept flat (no ``$defs``/``$ref``) for maximum compatibility with llama.cpp
grammar-based structured outputs.
"""

from __future__ import annotations

from typing import Any


def caption_schema() -> dict[str, Any]:
    person: dict[str, Any] = {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "emotion": {"type": "string"},
            "body_language": {"type": "string"},
        },
        "required": ["description", "emotion", "body_language"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "actions": {"type": "array", "items": {"type": "string"}},
            "objects": {"type": "array", "items": {"type": "string"}},
            "scene": {"type": "string"},
            "people": {"type": "array", "items": person},
            "mood": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "summary",
            "actions",
            "objects",
            "scene",
            "people",
            "mood",
            "tags",
        ],
        "additionalProperties": False,
    }
