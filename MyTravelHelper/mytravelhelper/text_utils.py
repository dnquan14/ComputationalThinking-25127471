"""Small text helpers (no model needed)."""
from __future__ import annotations

import re
import unicodedata

# Contrast words split a sentence into clauses with possibly different opinions.
_CONTRAST = r"\b(?:but|however|although|though|whereas|while|nhưng|tuy nhiên|mặc dù|song)\b"
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def split_clauses(text: str) -> list[str]:
    """Split a review into sentences, then into clauses around contrast words."""
    text = normalize(text)
    clauses: list[str] = []
    for sent in _SENT_SPLIT.split(text):
        sent = sent.strip()
        if not sent:
            continue
        parts = re.split(_CONTRAST, sent, flags=re.IGNORECASE)
        for part in parts:
            part = part.strip(" ,.;:-")
            if len(part) >= 3:
                clauses.append(part)
    return clauses or ([text] if text else [])


def contains_keyword(text: str, keyword: str) -> bool:
    """Case-insensitive whole-word match that also works with Vietnamese."""
    pattern = r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None
