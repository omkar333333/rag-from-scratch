# Step 05 — Prompts, Citations & Guardrails

> **Prev:** [Step 04 — Hybrid Search](../04-hybrid-search/README.md) · **Next:** [Step 06 — Evaluation](../06-evaluation/README.md) · **Notebook:** [`prompts_and_citations.ipynb`](./prompts_and_citations.ipynb)

### Simple Idea
Finding the right note is only half of RAG! You also need to:
1. Wrap retrieved notes inside clear **`<context>...</context>`** tags.
2. Tell the AI to cite **`[doc-id]`** inline and say *"I don't know"* when missing.
3. **Verify every citation** actually came from the retrieved notes (catch hallucinations!).
4. Check user text for simple **prompt injection** tricks and mask secrets/emails.
