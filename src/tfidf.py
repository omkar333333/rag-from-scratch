"""From-scratch TF-IDF vectorizer and cosine similarity retriever."""

from __future__ import annotations

from collections import Counter
import math

from .chunker import Chunk
from .text_utils import tokenize


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity for sparse dicts (fast — loops only over smaller dict)."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(val * large.get(key, 0.0) for key, val in small.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return 0.0 if (norm_a == 0.0 or norm_b == 0.0) else dot / (norm_a * norm_b)


class TfidfRetriever:
    """Sparse lexical retriever using smoothed TF-IDF + cosine similarity."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.n_docs = len(chunks)
        tokenized = [tokenize(c.text) for c in chunks]

        df: Counter[str] = Counter()
        for tokens in tokenized:
            for term in set(tokens):
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.n_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }
        self.vectors: list[dict[str, float]] = [self._vectorize(t) for t in tokenized]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = len(tokens)
        return {
            term: (cnt / total) * self.idf[term]
            for term, cnt in counts.items()
            if term in self.idf
        }

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_vec = self._vectorize(tokenize(query))
        scored = [
            (chunk, cosine_similarity(q_vec, vec))
            for chunk, vec in zip(self.chunks, self.vectors)
        ]
        scored = [(c, s) for c, s in scored if s > 0.0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
