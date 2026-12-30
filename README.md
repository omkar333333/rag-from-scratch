# rag-from-scratch

[![Tests](https://github.com/omkar333333/rag-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/omkar333333/rag-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dependencies](https://img.shields.io/badge/Dependencies-Zero-brightgreen)

**Learn RAG (Retrieval-Augmented Generation) step by step in pure Python — zero installs, zero API keys, zero scary math.**

Start with the quick **all-in-one notebook**, or go through the **6 detailed subfolders** one small topic at a time (each subfolder has a simple `README.md` + a runnable `.ipynb` notebook with pre-run outputs!).

---

## Step-by-Step Learning Path

| Step | Subfolder | What You Learn | Notebook |
| :---: | :--- | :--- | :--- |
| **Start** | [`rag_from_scratch.ipynb`](./rag_from_scratch.ipynb) | Quick 5-minute all-in-one overview | [Open](./rag_from_scratch.ipynb) |
| **01** | [`01-loading-and-chunking/`](./01-loading-and-chunking/README.md) | Clean text, fixed vs overlapping vs sentence chunks, SHA-256 dedup | [Open](./01-loading-and-chunking/loading_and_chunking.ipynb) |
| **02** | [`02-keyword-search/`](./02-keyword-search/README.md) | Word overlap → **TF-IDF** → **Okapi BM25** side-by-side | [Open](./02-keyword-search/keyword_search.ipynb) |
| **03** | [`03-vector-search/`](./03-vector-search/README.md) | Embeddings, cosine similarity, metadata filter, char 3-gram typo match | [Open](./03-vector-search/vector_search.ipynb) |
| **04** | [`04-hybrid-search/`](./04-hybrid-search/README.md) | Combine keyword + vector results with **Reciprocal Rank Fusion (RRF)** | [Open](./04-hybrid-search/hybrid_search.ipynb) |
| **05** | [`05-prompts-and-citations/`](./05-prompts-and-citations/README.md) | XML `<context>` prompts, `[doc-id]` citation check, simple guardrails | [Open](./05-prompts-and-citations/prompts_and_citations.ipynb) |
| **06** | [`06-evaluation/`](./06-evaluation/README.md) | Score retrieval honestly with **`Recall@K`** & **`MRR`** | [Open](./06-evaluation/evaluation.ipynb) |

---

## How RAG Works (Simple Picture)

```mermaid
flowchart LR
    A["01. Load & Chunk"] --> B["02. Keyword Search (BM25)"]
    A --> C["03. Vector Search (Cosine)"]
    B --> D["04. Hybrid Search (RRF)"]
    C --> D
    D --> E["05. Prompt + Citations"]
    D --> F["06. Eval (Recall@K / MRR)"]
```

---

## Full Modular Package (After the Notebooks)

| File / Folder | Purpose |
| :--- | :--- |
| `demo.py` | 1-command CLI walkthrough combining every step |
| `src/` | Clean modules: `loader`, `chunker`, `tfidf`, `bm25`, `vector_store`, `hybrid`, `generator`, `evaluate` |
| `data/` | Sample `.md` docs + `eval_dataset.jsonl` (11 golden queries) |
| `tests/test_rag.py` | 7 passing `unittest` tests |

```bash
git clone https://github.com/omkar333333/rag-from-scratch.git
cd rag-from-scratch
python demo.py
python -m unittest discover -s tests -v
```

---

## License & Related Repo
- Licensed under the [MIT License](./LICENSE).
- Part of my 6-month learning journey: [`genai-2027`](https://github.com/omkar333333/genai-2027).
