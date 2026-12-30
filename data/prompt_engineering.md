# Prompt Engineering & Evaluation

Structured prompts separate system instructions, retrieved context inside XML delimiters
like `<context>...</context>`, and the user question to reduce prompt injection risk.

Always validate JSON outputs against a strict schema and retry with the validation error
message when parsing fails. Measure retrieval quality objectively with Recall@K and Mean
Reciprocal Rank (MRR) on a golden JSONL evaluation dataset instead of guessing.
