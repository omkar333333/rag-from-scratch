"""Overlapping word-based chunker with SHA-256 deduplication."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from .loader import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    index: int
    metadata: dict[str, str]


def clean_text(text: str) -> str:
    """Strip simple markdown headings/markup symbols and collapse whitespace."""
    text = re.sub(r"[#`*]+", " ", text)
    return " ".join(text.split())


def chunk_words(text: str, chunk_size: int = 45, overlap: int = 10) -> list[str]:
    """Split text into overlapping word windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = clean_text(text).split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def _fingerprint(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def chunk_documents(
    documents: list[Document], chunk_size: int = 45, overlap: int = 10
) -> tuple[list[Chunk], int]:
    """Chunk documents and deduplicate identical normalized chunks.

    Returns ``(unique_chunks, duplicates_skipped)``.
    """
    seen: set[str] = set()
    unique: list[Chunk] = []
    dupes = 0

    for doc in documents:
        pieces = chunk_words(doc.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            digest = _fingerprint(piece)
            if digest in seen:
                dupes += 1
                continue
            seen.add(digest)
            unique.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{idx}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=piece,
                    index=idx,
                    metadata=dict(doc.metadata),
                )
            )
    return unique, dupes
