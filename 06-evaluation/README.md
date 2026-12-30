# Step 06 — Evaluation (`Recall@K` & `MRR`)

> **Prev:** [Step 05 — Prompts & Citations](../05-prompts-and-citations/README.md) · **Root:** [`rag-from-scratch`](../README.md) · **Notebook:** [`evaluation.ipynb`](./evaluation.ipynb)

### Simple Idea
Never improve a RAG app by guessing! Test a small list of `(question, right_doc)` pairs and track two simple scores:
- **`Recall@K`:** *Out of all questions, how often was the right doc inside the Top K?* (Higher = better!)
- **`MRR` (Mean Reciprocal Rank):** *How high up was the right doc?* `#1` = `1.00`, `#2` = `0.50`, `#3` = `0.33`, miss = `0.00`.
