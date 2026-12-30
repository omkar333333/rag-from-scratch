"""Document loader using pathlib and UTF-8 encoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    source: str
    text: str
    metadata: dict[str, str]


def load_documents(folder: str | Path) -> list[Document]:
    """Recursively load .md and .txt files from ``folder``."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Document folder not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        rel = path.relative_to(root).as_posix()
        documents.append(
            Document(
                doc_id=path.stem,
                source=rel,
                text=text,
                metadata={"ext": path.suffix.lower(), "source": rel},
            )
        )
    return documents
