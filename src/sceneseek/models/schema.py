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
            "description": {"type": "string", "maxLength": 400},
            "emotion": {"type": "string", "maxLength": 60},
            "body_language": {"type": "string", "maxLength": 200},
        },
        "required": ["description", "emotion", "body_language"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "maxLength": 600},
            "actions": {
                "type": "array",
                "items": {"type": "string", "maxLength": 160},
                "maxItems": 8,
            },
            "objects": {
                "type": "array",
                "items": {"type": "string", "maxLength": 120},
                "maxItems": 12,
            },
            "scene": {"type": "string", "maxLength": 300},
            "people": {"type": "array", "items": person, "maxItems": 6},
            "mood": {"type": "string", "maxLength": 120},
            "tags": {
                "type": "array",
                "items": {"type": "string", "maxLength": 60},
                "maxItems": 12,
            },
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
