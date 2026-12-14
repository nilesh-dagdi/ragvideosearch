"""Zero-latency English-to-Hindi aliases for speech search.

BGE-M3 ranks English queries against Hindi transcripts slightly below the
speech precision floor (for example ``i love you`` -> 0.606/0.609) while the
Hindi translation clears it (0.670-0.722). These curated aliases provide a
fast, deterministic cross-lingual path; the optional VLM translator covers
arbitrary phrases when enabled.
"""

from __future__ import annotations

import re

from sceneseek.pipeline.speech import tokenize

_PHRASE_ALIASES: dict[str, tuple[str, ...]] = {
    "i love you": ("मैं तुमसे प्यार करता हूँ", "मैंने प्यार किया है तुमसे"),
    "love you": ("मैं तुमसे प्यार करता हूँ",),
    "i miss you": ("मुझे तुम्हारी याद आती है",),
    "thank you": ("थैंक यू", "धन्यवाद"),
    "good morning": ("सुप्रभात",),
    "what happened": ("क्या हुआ",),
}

_TOKEN_ALIASES: dict[str, tuple[str, ...]] = {
    "love": ("प्यार",),
    "camera": ("कैमरा",),
    "password": ("पासवर्ड",),
    "mother": ("माँ", "मां"),
    "mummy": ("मम्मी", "माँ"),
    "father": ("पापा", "पिता"),
    "money": ("पैसा",),
    "phone": ("फोन",),
    "house": ("घर",),
    "home": ("घर",),
    "car": ("कार", "गाड़ी"),
    "dog": ("कुत्ता",),
    "brother": ("भाई",),
    "sister": ("बहन",),
    "friend": ("दोस्त",),
    "water": ("पानी",),
    "food": ("खाना",),
    "police": ("पुलिस",),
    "doctor": ("डॉक्टर",),
    "school": ("स्कूल",),
    "office": ("ऑफिस",),
    "ticket": ("टिकट",),
    "train": ("ट्रेन",),
    "bus": ("बस",),
    "pyar": ("प्यार",),
    "pyaar": ("प्यार",),
    "pasavarda": ("पासवर्ड",),
    "pasword": ("पासवर्ड",),
    "kamra": ("कैमरा",),
    "maa": ("माँ", "मां"),
}

_MAX_EXPANSIONS = 4
_CLEAN = re.compile(r"[^0-9a-z\u0900-\u097f]+")


def speech_query_expansions(
    query: str, *, enabled: bool = True, max_expansions: int = _MAX_EXPANSIONS
) -> list[str]:
    """Return unique Hindi aliases for a speech query, phrase aliases first."""
    if not enabled:
        return []
    normalized = f" {_CLEAN.sub(' ', query.lower()).strip()} "
    expansions: list[str] = []
    for phrase, aliases in _PHRASE_ALIASES.items():
        if f" {phrase} " in normalized:
            expansions.extend(aliases)
    for token in tokenize(query):
        expansions.extend(_TOKEN_ALIASES.get(token, ()))

    unique: list[str] = []
    for value in expansions:
        alias = value.strip()
        if alias and alias != query and alias not in unique:
            unique.append(alias)
        if len(unique) >= max_expansions:
            break
    return unique
