# rag-from-scratch

**A complete, easy-to-read Retrieval-Augmented Generation (RAG) pipeline built in pure Python — zero external packages, zero API keys.**

Learn exactly how production RAG works under the hood by reading clean, modular, standard-library Python code you can run in **one command**.

---

## Architecture

```mermaid
flowchart LR
    A["Documents (.md / .txt)"] --> B["Loader & Cleaner"]
    B --> C["Overlapping Chunker + SHA-256 Dedup"]
    C --> D["BM25 (Sparse)"]
    C --> E["TF-IDF (Sparse)"]
    C --> F["VectorStore (Dense Cosine)"]
    D --> G["Hybrid Search (RRF)"]
    E --> H["Evaluator (Recall@K / MRR)"]
    F --> G
    G --> I["XML Prompt Builder"]
    I --> J["Grounded Answer + Citation Check"]
    G --> H
```

## Features
- **Zero dependencies:** 100% Python 3.11+ standard library (`pathlib`, `re`, `math`, `hashlib`, `json`, `dataclasses`, `unittest`).
- **Real ingestion pipeline:** Recursive `.md`/`.txt` loading, overlapping word chunking, and SHA-256 deduplication.
- **3 retrievers + Hybrid RRF:**
  - `TfidfRetriever` — smoothed TF-IDF + sparse cosine similarity
  - `BM25Retriever` — Okapi BM25 (`k1=1.5`, `b=0.75`)
  - `VectorStore` — L2 unit-normalized dense cosine search with metadata filtering (ships with a deterministic feature-hashed char 3-gram embedder; plug in OpenAI/Gemini/SentenceTransformers via `embed_fn`)
  - `HybridRetriever` — **Reciprocal Rank Fusion (`1 / (k + rank)`)** combining BM25 + VectorStore
- **Grounded prompting & guardrails:** XML `<context>` delimiters, inline `[chunk_id]` citations, and automatic hallucinated-citation detection.
- **IR Evaluation:** Measures **Recall@K** and **MRR** against `data/eval_dataset.jsonl`.
- **Unit tested:** 7 `unittest` tests covering ingestion, dedup, all retrievers, metadata filtering, RRF, citations, and eval metrics.

---

## Quick Start (1 Command)

```bash
git clone https://github.com/omkar333333/rag-from-scratch.git
cd rag-from-scratch
python demo.py
```

Try your own question:
```bash
python demo.py --query "embedings cosin similarty" --top-k 2
```

Run the test suite:
```bash
python -m unittest discover -s tests -v
```

---

## Sample Output

```text
1) INGESTION
====================================================================
Loaded 4 documents -> 9 unique chunks (0 duplicates skipped)

2) HYBRID RETRIEVAL (RRF) — Query: 'How does hybrid search combine BM25 and cosine similarity?'
====================================================================
  #1 [embeddings_and_search-0] rrf=0.0328 (embeddings_and_search.md)
  #2 [embeddings_and_search-1] rrf=0.0323 (embeddings_and_search.md)

3) GROUNDED ANSWER & CITATION CHECK
====================================================================
Citation check: {'cited': ['embeddings_and_search-0', 'embeddings_and_search-1'], 'hallucinated': [], 'all_valid': True}

4) RETRIEVAL BENCHMARK (11 golden queries, k=2)
====================================================================
Retriever      | Recall@2 |    MRR
------------------------------------
TF-IDF         |    100% |  1.000
BM25           |    100% |  1.000
VectorStore    |    100% |  1.000
Hybrid (RRF)   |    100% |  1.000
```

### Why Hybrid Search Matters (Typo Query Demo)
On a typo query with **zero exact keyword matches** (`"embedings cosin similarty"`):
```text
TF-IDF      -> []                                    (missed!)
BM25        -> []                                    (missed!)
VectorStore -> [('embeddings_and_search-0', 0.331)]  (found!)
Hybrid (RRF)-> [('embeddings_and_search-0', 0.0164)] (found!)
```

---

## Project Structure

```text
rag-from-scratch/
├── demo.py                  # End-to-end CLI walkthrough
├── data/                    # Sample markdown docs + eval_dataset.jsonl
├── src/
│   ├── loader.py            # Recursive .md/.txt loader
│   ├── chunker.py           # Overlapping chunker + SHA-256 deduplication
│   ├── text_utils.py        # Tokenizer & stopwords
│   ├── tfidf.py             # From-scratch TF-IDF + sparse cosine
│   ├── bm25.py              # From-scratch Okapi BM25
│   ├── vector_store.py      # Dense cosine store + metadata filter
│   ├── hybrid.py            # Reciprocal Rank Fusion (RRF)
│   ├── generator.py         # XML prompt builder + citation verifier
│   └── evaluate.py          # Recall@K & MRR metrics
├── tests/
│   └── test_rag.py          # Unit test suite (7 tests)
├── LICENSE                  # MIT
└── README.md
```

---

## Plugging In Real Embeddings or an LLM
This repo runs **100% offline** using a deterministic hashed character n-gram embedder and an extractive answer generator so anyone can learn the mechanics free of charge. To connect real models:
- **Embeddings:** Pass any `Callable[[str], list[float]]` to `VectorStore(embed_fn=your_embed_fn)`.
- **LLM generation:** Replace `synthesize_grounded_answer()` in `src/generator.py` with your OpenAI, Gemini, Anthropic, or Ollama client call using the prompt returned by `build_rag_prompt()`.

## License & Related Work
- Licensed under the [MIT License](./LICENSE).
- Part of my broader 6-month learning journey: [`genai-2027`](https://github.com/omkar333333/genai-2027).
