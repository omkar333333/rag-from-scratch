# Step 02 — Keyword Search (Word Match → TF-IDF → BM25)

> **Prev:** [Step 01 — Loading & Chunking](../01-loading-and-chunking/README.md) · **Next:** [Step 03 — Vector Search](../03-vector-search/README.md) · **Notebook:** [`keyword_search.ipynb`](./keyword_search.ipynb)

### Simple Idea
How do search engines find the right chunk by **words**?
1. **Simple Word Match:** count shared words (fast, but treats `"the"` as important as `"RAG"`!).
2. **TF-IDF:** gives **rare, useful words** a higher score than boring words like `"is"` or `"the"`.
3. **Okapi BM25:** the **industry standard** keyword scorer — adds diminishing returns if a word repeats 50 times and balances short vs long docs!
