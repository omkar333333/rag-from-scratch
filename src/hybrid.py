"""Hybrid retrieval combining sparse (BM25/TF-IDF) and dense search.

Implements Reciprocal Rank Fusion (RRF), the industry-standard rank merger
that needs no score calibration between retrievers.
"""

from __future__ import annotations

from .bm25 import BM25Retriever
from .chunker import Chunk
from .vector_store import VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Chunk, float]]],
    rrf_k: int = 60,
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    """Merge multiple ranked retrieval lists using RRF: sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}

    for results in ranked_lists:
        for rank, (chunk, _) in enumerate(results, start=1):
            by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

    merged = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(by_id[cid], score) for cid, score in merged[:top_k]]


class HybridRetriever:
    """Combines Okapi BM25 lexical search with VectorStore dense search via RRF."""

    def __init__(self, bm25: BM25Retriever, vector_store: VectorStore, rrf_k: int = 60):
        self.bm25 = bm25
        self.vector_store = vector_store
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 3, pool_k: int = 8) -> list[tuple[Chunk, float]]:
        sparse_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.vector_store.search(query, top_k=pool_k)
        return reciprocal_rank_fusion(
            [sparse_hits, dense_hits], rrf_k=self.rrf_k, top_k=top_k
        )
