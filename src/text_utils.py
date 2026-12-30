"""Shared text tokenization helpers (stdlib only)."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "into", "is", "it", "of", "on", "or",
        "that", "the", "this", "to", "use", "uses", "what", "when", "why", "with",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization with optional stopword removal."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens
