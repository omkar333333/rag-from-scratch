# Step 01 — Loading & Chunking

> **Next:** [Step 02 — Keyword Search](../02-keyword-search/README.md) · **Notebook:** [`loading_and_chunking.ipynb`](./loading_and_chunking.ipynb)

### Simple Idea
An AI model cannot read a giant 200-page PDF all at once (it's slow, expensive, and loses focus). So first we **load** your documents, **clean** junk symbols, **chop** them into small overlapping pieces (**chunks**), and **remove duplicates**.

### What You Learn Here
- Loading `.md` and `.txt` files safely with `pathlib` and `encoding="utf-8"`.
- **3 chunking strategies** side by side:
  1. Fixed-size word chunking
  2. Overlapping word chunking *(prevents cutting an idea in half!)*
  3. Sentence-aware chunking
- **SHA-256 deduplication** so you never store or pay to embed the exact same chunk twice.
