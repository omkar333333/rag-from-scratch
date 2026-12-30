"""Unit tests for rag-from-scratch (stdlib unittest — zero installs)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from src.bm25 import BM25Retriever
from src.chunker import Chunk, chunk_documents, chunk_words
from src.evaluate import evaluate_retriever
from src.generator import build_rag_prompt, synthesize_grounded_answer, verify_citations
from src.hybrid import HybridRetriever, reciprocal_rank_fusion
from src.loader import Document, load_documents
from src.tfidf import TfidfRetriever
from src.vector_store import VectorStore, dot_product, hashed_ngram_embed, l2_normalize


class TestIngestion(unittest.TestCase):
    def test_load_documents_filters_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.md").write_text("# Hello\nWorld", encoding="utf-8")
            (root / "b.txt").write_text("Plain text.", encoding="utf-8")
            (root / "ignore.png").write_bytes(b"PNG")
            docs = load_documents(root)
            self.assertEqual([d.doc_id for d in docs], ["a", "b"])

    def test_chunk_words_overlap_and_validation(self):
        chunks = chunk_words("one two three four five six seven", chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["one two three four", "four five six seven"])
        with self.assertRaises(ValueError):
            chunk_words("abc", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_words("abc", chunk_size=3, overlap=3)

    def test_deduplication_skips_normalized_duplicates(self):
        docs = [
            Document("d1", "d1.md", "RAG grounds answers.", {}),
            Document("d2", "d2.md", "  rag   grounds   answers.  ", {}),
        ]
        chunks, dupes = chunk_documents(docs, chunk_size=10, overlap=2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(dupes, 1)


class TestRetrievers(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk("py-0", "py", "py.md", "Python dicts use .get() safely.", 0, {"topic": "python"}),
            Chunk("rag-0", "rag", "rag.md", "RAG retrieves documents with BM25 and cosine similarity.", 0, {"topic": "rag"}),
            Chunk("llm-0", "llm", "llm.md", "XML delimiters reduce prompt injection risk.", 0, {"topic": "safety"}),
        ]

    def test_tfidf_and_bm25_find_expected_chunk(self):
        self.assertEqual(TfidfRetriever(self.chunks).search("prompt injection", top_k=1)[0][0].doc_id, "llm")
        self.assertEqual(BM25Retriever(self.chunks).search("BM25 cosine", top_k=1)[0][0].doc_id, "rag")

    def test_vector_store_and_metadata_filter(self):
        vec = l2_normalize(hashed_ngram_embed("hello world"))
        self.assertAlmostEqual(math.sqrt(dot_product(vec, vec)), 1.0, places=6)

        store = VectorStore()
        store.add_chunks(self.chunks)
        top = store.search("python dicts", top_k=1)[0][0]
        self.assertEqual(top.doc_id, "py")

        filtered = store.search("python", top_k=2, filter_meta={"topic": "rag"})
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0][0].doc_id, "rag")

    def test_hybrid_rrf_and_evaluation(self):
        bm25 = BM25Retriever(self.chunks)
        store = VectorStore()
        store.add_chunks(self.chunks)
        hybrid = HybridRetriever(bm25, store)

        merged = reciprocal_rank_fusion([[(self.chunks[1], 1.0)], [(self.chunks[1], 0.9)]], top_k=1)
        self.assertEqual(merged[0][0].chunk_id, "rag-0")

        eval_data = [
            {"query": "prompt injection", "expected_doc": "llm"},
            {"query": "python dicts", "expected_doc": "py"},
        ]
        metrics = evaluate_retriever(hybrid, eval_data, k=2)
        self.assertEqual(metrics["recall@k"], 1.0)
        self.assertGreaterEqual(metrics["mrr"], 0.5)


class TestGenerationAndCitations(unittest.TestCase):
    def test_prompt_and_citation_verification(self):
        chunk = Chunk("rag-0", "rag", "rag.md", "RAG grounds LLMs. Citations help verify facts.", 0, {})
        hits = [(chunk, 0.9)]
        prompt = build_rag_prompt("How does RAG help?", hits)
        self.assertIn("<context>", prompt)
        self.assertIn('id="rag-0"', prompt)

        answer = synthesize_grounded_answer("How does RAG help?", hits)
        check = verify_citations(answer, hits)
        self.assertTrue(check["all_valid"])
        self.assertEqual(check["cited"], ["rag-0"])

        bad_check = verify_citations("Fake claim [ghost-99].", hits)
        self.assertFalse(bad_check["all_valid"])
        self.assertEqual(bad_check["hallucinated"], ["ghost-99"])


if __name__ == "__main__":
    unittest.main()
