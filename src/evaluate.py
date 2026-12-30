"""Information Retrieval evaluation metrics: Recall@K and MRR."""

from __future__ import annotations

import json
from pathlib import Path


def load_eval_dataset(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def evaluate_retriever(retriever, dataset: list[dict], k: int = 3) -> dict[str, float]:
    """Compute Recall@K and Mean Reciprocal Rank (MRR) over golden Q&A pairs."""
    if not dataset:
        return {"recall@k": 0.0, "mrr": 0.0, "queries": 0}

    hits = 0
    rr_total = 0.0
    for row in dataset:
        expected_doc = row["expected_doc"]
        results = retriever.search(row["query"], top_k=k)
        doc_ids = [chunk.doc_id for chunk, _ in results]

        if expected_doc in doc_ids:
            hits += 1
            rank = doc_ids.index(expected_doc) + 1
            rr_total += 1.0 / rank

    n = len(dataset)
    return {
        "recall@k": hits / n,
        "mrr": rr_total / n,
        "queries": n,
    }
