"""Prompt builder, grounded citation verifier, and offline answer synthesizer."""

from __future__ import annotations

import re

from .chunker import Chunk
from .text_utils import tokenize


def build_rag_prompt(query: str, hits: list[tuple[Chunk, float]]) -> str:
    """Format retrieved chunks with XML-style delimiters and citation IDs."""
    context_blocks = [
        f'  <doc id="{chunk.chunk_id}" source="{chunk.source}">{chunk.text}</doc>'
        for chunk, _ in hits
    ]
    context_xml = "\n".join(context_blocks) if context_blocks else "  (no relevant context)"
    return (
        "SYSTEM: Answer the question using ONLY the <context> documents below. "
        "Cite sources inline as [chunk_id]. If unsure, say you don't know.\n\n"
        f"<context>\n{context_xml}\n</context>\n\n"
        f"QUESTION: {query.strip()}\n"
        "ANSWER:"
    )


def verify_citations(answer: str, hits: list[tuple[Chunk, float]]) -> dict:
    """Check that every inline [chunk_id] citation exists in retrieved hits."""
    valid_ids = {chunk.chunk_id for chunk, _ in hits}
    cited = set(re.findall(r"\[([a-zA-Z0-9_-]+)\]", answer))
    hallucinated = sorted(cited - valid_ids)
    return {
        "cited": sorted(cited),
        "hallucinated": hallucinated,
        "all_valid": len(hallucinated) == 0,
    }


def synthesize_grounded_answer(query: str, hits: list[tuple[Chunk, float]]) -> str:
    """Offline extractive answer generator for zero-API-key demos.

    Picks the single most relevant sentence from each top chunk and attaches
    its real ``[chunk_id]`` citation. Swap this function with any LLM SDK call.
    """
    if not hits:
        return "I don't have enough information in the provided documents."

    q_tokens = set(tokenize(query))
    lines: list[str] = []
    for chunk, _ in hits[:2]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if s.strip()]
        if not sentences:
            continue
        best = max(
            sentences,
            key=lambda s: len(q_tokens & set(tokenize(s))),
        )
        lines.append(f"- {best} [{chunk.chunk_id}]")

    return "Based on the retrieved context:\n" + "\n".join(lines)
