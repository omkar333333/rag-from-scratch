# rag-from-scratch

[![Tests](https://github.com/omkar333333/rag-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/omkar333333/rag-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dependencies](https://img.shields.io/badge/Dependencies-Zero-brightgreen)

**Learn RAG (Retrieval-Augmented Generation) step by step in pure Python — zero installs, zero API keys, zero scary math.**

Start with the quick **all-in-one notebook**, or go through the **6 detailed subfolders** one small topic at a time (each subfolder has a plain-English `README.md` + a runnable `.ipynb` notebook with pre-run outputs).

---

## Architecture

```mermaid
flowchart LR
    A["01. Load & Chunk"] --> B["02. Keyword Search (BM25 / TF-IDF)"]
    A --> C["03. Vector Search (Cosine)"]
    B --> D["04. Hybrid Search (RRF)"]
    C --> D
    D --> E["05. Prompt + Citations"]
    D --> F["06. Eval (Recall@K / MRR)"]
```

```text
Documents (.md/.txt) -> Clean & Overlapping Chunks -> SHA-256 Dedup
                     -> BM25 + TF-IDF (sparse)  +  VectorStore (dense cosine)
                     -> Hybrid Reciprocal Rank Fusion (RRF)
                     -> XML <context> Prompt -> Answer + [chunk_id] Verifier
```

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

## Quick Start

```bash
git clone https://github.com/omkar333333/rag-from-scratch.git
cd rag-from-scratch
python demo.py
python -m unittest discover -s tests -v
```

Try a custom query:
```bash
python demo.py --query "embedings cosin similarty" --top-k 2
```

---

## Verified Benchmark & Retrieval Comparison

Measured by running `python demo.py` on `data/eval_dataset.jsonl` (11 golden queries across 4 markdown docs / 9 chunks, `k=2`):

| Retriever | Recall@2 | MRR | Behavior on Typo Query (`"embedings cosin similarty"`) |
| :--- | :---: | :---: | :--- |
| **TF-IDF** | 100% | 1.000 | `[]` *(missed — no exact word match)* |
| **Okapi BM25** | 100% | 1.000 | `[]` *(missed — no exact word match)* |
| **VectorStore** *(char 3-gram)* | 100% | 1.000 | Found `embeddings_and_search-0` (`0.331`) |
| **Hybrid (RRF)** | 100% | 1.000 | Found `embeddings_and_search-0` (`0.0164`) |

> **Note on benchmark size:** `100%` Recall@2 reflects a small 4-document learning corpus designed to verify correctness, **not** a production benchmark. On larger corpora with paraphrased questions, dense neural embeddings + reranking make a much bigger difference.

---

## Optional Extension: Plug In Real Embeddings or an LLM

This repo intentionally runs **100% offline** with zero installs. To connect real models:

```python
# 1) Swap the embedder (e.g., OpenAI, Gemini, SentenceTransformers, or Ollama)
from src.vector_store import VectorStore

def my_embed_fn(text: str) -> list[float]:
    # return real_client.embeddings.create(model="...", input=text).data[0].embedding
    ...

store = VectorStore(embed_fn=my_embed_fn)

# 2) Swap answer synthesis in src/generator.py
# prompt = build_rag_prompt(query, hits)
# answer = real_llm_client.generate(prompt)
# check = verify_citations(answer, hits)
```

---

## Known Limitations (Honest Scope)
- **Not true semantic embeddings:** The built-in `hashed_ngram_embed` uses deterministic word + character 3-grams — great for typos and zero-API learning, not true synonym understanding (`"car"` vs `"automobile"`).
- **Extractive mock generator:** `synthesize_grounded_answer()` selects relevant sentences instead of calling a generative LLM.
- **Brute-force vector scan (`O(N)`):** Searches every stored vector linearly; production scale (100k+ chunks) uses ANN indexes like HNSW (`Qdrant`, `pgvector`, `FAISS`, `Chroma`).
- **Simple text cleaner:** Supports `.md` / `.txt` only (no PDF/DOCX/table parsing yet).

---

## Project Structure

```text
rag-from-scratch/
├── .github/workflows/tests.yml   # GitHub Actions CI (Python 3.11)
├── rag_from_scratch.ipynb        # Quick 6-step overview notebook
├── 01-loading-and-chunking/      # Subfolder 01 (README + notebook)
├── 02-keyword-search/            # Subfolder 02 (README + notebook)
├── 03-vector-search/             # Subfolder 03 (README + notebook)
├── 04-hybrid-search/             # Subfolder 04 (README + notebook)
├── 05-prompts-and-citations/     # Subfolder 05 (README + notebook)
├── 06-evaluation/                # Subfolder 06 (README + notebook)
├── data/                         # Sample .md docs + eval_dataset.jsonl
├── src/                          # Modular pure-Python package
├── tests/test_rag.py             # 7 passing unittest tests
├── demo.py                       # 1-command CLI walkthrough
└── LICENSE                       # MIT
```

## License & Related Repo
- Licensed under the [MIT License](./LICENSE).
- Part of my 6-month learning journey: [`genai-2027`](https://github.com/omkar333333/genai-2027).
