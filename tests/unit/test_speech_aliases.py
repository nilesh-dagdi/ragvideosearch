from __future__ import annotations

from sceneseek.pipeline.speech_aliases import speech_query_expansions


def test_i_love_you_adds_hindi_phrase_aliases() -> None:
    expansions = speech_query_expansions("i love you is said")

    assert "मैं तुमसे प्यार करता हूँ" in expansions
    assert "मैंने प्यार किया है तुमसे" in expansions
    assert all(expansion != "i love you is said" for expansion in expansions)


def test_password_and_camera_add_hindi_aliases() -> None:
    assert "पासवर्ड" in speech_query_expansions("says password")
    assert "कैमरा" in speech_query_expansions("what does he say about the camera")


def test_romanized_hindi_aliases() -> None:
    assert "प्यार" in speech_query_expansions("pyar")
    assert "पासवर्ड" in speech_query_expansions("pasavarda")


def test_unknown_negative_queries_are_not_expanded() -> None:
    assert speech_query_expansions("says helicopter") == []
    assert speech_query_expansions("says cryptocurrency") == []


def test_alias_expansion_can_be_disabled() -> None:
    assert speech_query_expansions("i love you", enabled=False) == []
