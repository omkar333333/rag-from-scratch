"""End-to-end CLI demo for rag-from-scratch (zero external dependencies).

Usage:
    python demo.py
    python demo.py --query "How does hybrid search use RRF?" --top-k 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.bm25 import BM25Retriever
from src.chunker import chunk_documents
from src.evaluate import evaluate_retriever, load_eval_dataset
from src.generator import build_rag_prompt, synthesize_grounded_answer, verify_citations
from src.hybrid import HybridRetriever
from src.loader import load_documents
from src.tfidf import TfidfRetriever
from src.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure-Python RAG pipeline demo.")
    parser.add_argument(
        "--query",
        default="How does hybrid search combine BM25 and cosine similarity?",
        help="Question to search against data/ docs.",
    )
    parser.add_argument("--top-k", type=int, default=2, help="Number of chunks to retrieve.")
    parser.add_argument("--data-dir", default="data", help="Directory containing .md/.txt docs.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    docs = load_documents(data_dir)
    chunks, dupes = chunk_documents(docs, chunk_size=45, overlap=10)

    print("1) INGESTION")
    print("=" * 68)
    print(f"Loaded {len(docs)} documents -> {len(chunks)} unique chunks ({dupes} duplicates skipped)")

    # Build retrievers
    tfidf = TfidfRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    vstore = VectorStore()
    vstore.add_chunks(chunks)
    hybrid = HybridRetriever(bm25=bm25, vector_store=vstore)

    # Retrieve
    hits = hybrid.search(args.query, top_k=args.top_k)
    print(f"\n2) HYBRID RETRIEVAL (RRF) — Query: {args.query!r}")
    print("=" * 68)
    for rank, (chunk, score) in enumerate(hits, start=1):
        print(f"  #{rank} [{chunk.chunk_id}] rrf={score:.4f} ({chunk.source})")
        print(f"     {chunk.text[:95]}...")

    # Prompt + Answer + Citation Verification
    prompt = build_rag_prompt(args.query, hits)
    answer = synthesize_grounded_answer(args.query, hits)
    check = verify_citations(answer, hits)

    print("\n3) GROUNDED ANSWER & CITATION CHECK")
    print("=" * 68)
    print(answer)
    print(f"\nCitation check: {check}")

    # Evaluate all retrievers on golden JSONL dataset
    eval_path = data_dir / "eval_dataset.jsonl"
    if eval_path.exists():
        dataset = load_eval_dataset(eval_path)
        print(f"\n4) RETRIEVAL BENCHMARK ({len(dataset)} golden queries, k=2)")
        print("=" * 68)
        print(f"{'Retriever':<14} | {'Recall@2':>8} | {'MRR':>6}")
        print("-" * 36)
        for name, ret in [
            ("TF-IDF", tfidf),
            ("BM25", bm25),
            ("VectorStore", vstore),
            ("Hybrid (RRF)", hybrid),
        ]:
            m = evaluate_retriever(ret, dataset, k=2)
            print(f"{name:<14} | {m['recall@k']:>7.0%} | {m['mrr']:>6.3f}")

    # Show prompt preview for learning
    print("\n5) GENERATED RAG PROMPT (sent to any LLM)")
    print("=" * 68)
    print(prompt)


if __name__ == "__main__":
    main()
