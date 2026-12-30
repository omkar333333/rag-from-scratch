# rag-from-scratch

**Learn how RAG (Retrieval-Augmented Generation) works in 5 minutes — pure Python, zero API keys, zero installs.**

### Start Here (Beginner-Friendly!)
👉 **Open [`rag_from_scratch.ipynb`](./rag_from_scratch.ipynb)** — a simple, visual, 6-step Jupyter notebook with **zero scary math** and **pre-run outputs** you can read right on GitHub:
1. Load 4 tiny notes (our "book")
2. Chop text into small pieces (**chunking**)
3. **Keyword Search** (simple word matching)
4. **Vector Search** (matching *meaning* with 4-number lists + cosine similarity)
5. Build an AI prompt with **`[doc-id]` citations**
6. Test if search actually works (**`Recall@2`**)

---

## How RAG Works (Simple Picture)

```mermaid
flowchart LR
    A["Your Notes"] --> B["Chop into Chunks"]
    B --> C["Search (Keywords + Vectors)"]
    C --> D["Put Best Note in Prompt"]
    D --> E["AI Answers with Citation"]
```

---

## Run Locally (Optional)

```bash
git clone https://github.com/omkar333333/rag-from-scratch.git
cd rag-from-scratch
```
- **Easy version:** open `rag_from_scratch.ipynb` in VS Code or Jupyter and press `Shift + Enter`.
- **Full modular version:** run `python demo.py` (or `python -m unittest discover -s tests -v`).

---

## Folder Guide

| File / Folder | Level | What's Inside |
| :--- | :--- | :--- |
| **`rag_from_scratch.ipynb`** | **Beginner** | Simple 6-step notebook (best place to start!) |
| `demo.py` | Intermediate | Full CLI pipeline demo |
| `src/` | Intermediate | Modular `loader`, `chunker`, `tfidf`, `bm25`, `vector_store`, `hybrid` (RRF), `generator`, `evaluate` |
| `data/` | Both | Sample `.md` notes + `eval_dataset.jsonl` |
| `tests/test_rag.py` | Intermediate | 7 passing `unittest` tests |

---

## License & Related Repo
- Licensed under the [MIT License](./LICENSE).
- Part of my 6-month learning journey: [`genai-2027`](https://github.com/omkar333333/genai-2027).
