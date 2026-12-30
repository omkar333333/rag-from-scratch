"""From-scratch Okapi BM25 lexical retriever (the production keyword baseline)."""

from __future__ import annotations

from collections import Counter
import math

from .chunker import Chunk
from .text_utils import tokenize


class BM25Retriever:
    """Okapi BM25 with standard parameters (k1=1.5, b=0.75)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)

        self.tokenized = [tokenize(c.text) for c in chunks]
        self.doc_freqs = [Counter(tokens) for tokens in self.tokenized]
        self.doc_lens = [len(tokens) for tokens in self.tokenized]
        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

        df: Counter[str] = Counter()
        for freq_map in self.doc_freqs:
            for term in freq_map:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_doc(self, q_tokens: list[str], idx: int) -> float:
        score = 0.0
        freq_map = self.doc_freqs[idx]
        dl = self.doc_lens[idx]
        denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
        for term in q_tokens:
            tf = freq_map.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            score += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
        return score

    def search(self, query: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        scored = [
            (chunk, self.score_doc(q_tokens, idx))
            for idx, chunk in enumerate(self.chunks)
        ]
        scored = [(c, s) for c, s in scored if s > 0.0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
