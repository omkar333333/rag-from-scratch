# Step 04 — Hybrid Search (Reciprocal Rank Fusion)

> **Prev:** [Step 03 — Vector Search](../03-vector-search/README.md) · **Next:** [Step 05 — Prompts & Citations](../05-prompts-and-citations/README.md) · **Notebook:** [`hybrid_search.ipynb`](./hybrid_search.ipynb)

### Simple Idea
- **Keyword search** wins on exact codes, IDs, and acronyms (like `"HTTP 429"`).
- **Vector search** wins on meaning, paraphrases, and typos.
- **Hybrid Search (RRF)** combines **both rankings** using one tiny formula: `score += 1 / (60 + rank)`!
