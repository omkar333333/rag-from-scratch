"""Pure-Python dense vector store with unit-normalized cosine search.

Includes a lightweight deterministic feature-hashed character n-gram embedder
so everything runs offline with zero dependencies. Pass any real ``embed_fn``
(OpenAI, Gemini, sentence-transformers, Ollama) to upgrade to neural embeddings.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
import re

from .chunker import Chunk


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


def dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def hashed_ngram_embed(text: str, dims: int = 128) -> list[float]:
    """Deterministic feature-hashed embedding over word + char 3-grams.

    Useful as an offline stand-in that captures partial/typo matches.
    """
    vec = [0.0] * dims
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = cleaned.split()
    features: list[tuple[str, float]] = []

    for w in words:
        features.append((f"w:{w}", 2.0))
        padded = f"<{w}>"
        for i in range(len(padded) - 2):
            features.append((f"c:{padded[i:i+3]}", 1.0))

    for feat, weight in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[bucket] += sign * weight

    return l2_normalize(vec)


@dataclass(frozen=True)
class StoredVector:
    chunk: Chunk
    vector: list[float]


class VectorStore:
    """In-memory dense vector database supporting metadata filtering."""

    def __init__(self, embed_fn: Callable[[str], list[float]] = hashed_ngram_embed):
        self.embed_fn = embed_fn
        self._items: list[StoredVector] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            vec = l2_normalize(self.embed_fn(chunk.text))
            self._items.append(StoredVector(chunk=chunk, vector=vec))

    def search(
        self, query: str, top_k: int = 3, filter_meta: dict[str, str] | None = None
    ) -> list[tuple[Chunk, float]]:
        q_vec = l2_normalize(self.embed_fn(query))
        scored: list[tuple[Chunk, float]] = []
        for item in self._items:
            if filter_meta and any(
                item.chunk.metadata.get(k) != v for k, v in filter_meta.items()
            ):
                continue
            score = dot_product(q_vec, item.vector)
            scored.append((item.chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
