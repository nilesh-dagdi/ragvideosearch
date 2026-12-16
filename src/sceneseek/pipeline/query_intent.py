"""Lightweight deterministic query-intent classification.

The classifier intentionally uses no extra model call. It is used only when
query-type weighting is explicitly enabled during evaluation.
"""

from __future__ import annotations

from sceneseek.config import QueryType

_OBJECT_ACTION_HINTS = (
    "ball",
    "bat",
    "bike",
    "bird",
    "boat",
    "boy",
    "building",
    "car",
    "cat",
    "chair",
    "child",
    "clothes",
    "computer",
    "cooking",
    "dance",
    "dancing",
    "dog",
    "door",
    "dragon",
    "drink",
    "drinking",
    "eating",
    "falling",
    "fighting",
    "fire",
    "flying",
    "girl",
    "gun",
    "holding",
    "horse",
    "jump",
    "jumping",
    "man",
    "money",
    "motorcycle",
    "object",
    "opening",
    "person",
    "phone",
    "picking",
    "playing",
    "red",
    "riding",
    "robot",
    "running",
    "sitting",
    "standing",
    "sword",
    "throwing",
    "toy",
    "tree",
    "vehicle",
    "walking",
    "woman",
)

_EMOTION_EVENT_HINTS = (
    "afraid",
    "alone",
    "angry",
    "annoyed",
    "anxious",
    "attack",
    "celebration",
    "cheerful",
    "conflict",
    "crying",
    "death",
    "disgust",
    "disgusted",
    "escape",
    "excited",
    "excitement",
    "fear",
    "fearful",
    "fight",
    "happy",
    "hide",
    "hiding",
    "hope",
    "hurt",
    "joy",
    "laugh",
    "laughing",
    "lonely",
    "love",
    "meeting",
    "mourn",
    "party",
    "pursuit",
    "rage",
    "rescue",
    "sad",
    "sadness",
    "scream",
    "scared",
    "shock",
    "shocked",
    "smile",
    "smiling",
    "sobbing",
    "surprise",
    "surprised",
    "tense",
    "threat",
    "threatened",
    "triumph",
    "worried",
    "worry",
)


def classify_query(query: str) -> QueryType:
    lowered = f" {' '.join(query.lower().split())} "
    emotion_event = any(f" {hint}" in lowered or f"{hint} " in lowered for hint in _EMOTION_EVENT_HINTS)
    object_action = any(f" {hint}" in lowered or f"{hint} " in lowered for hint in _OBJECT_ACTION_HINTS)
    if emotion_event:
        return "emotion_event"
    if object_action:
        return "object_action"
    return "unknown"
