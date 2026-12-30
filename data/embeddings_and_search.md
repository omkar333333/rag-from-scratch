# Embeddings, BM25 & Hybrid Search

Dense embeddings map text into numeric vectors where similar meanings point in similar
directions. Cosine similarity measures the angle between two vectors and equals the dot
product once both vectors are L2 unit-normalized.

Sparse lexical methods like TF-IDF and Okapi BM25 score exact keyword matches and rare
identifiers such as error codes or product names. Hybrid search combines BM25 and dense
vector search using Reciprocal Rank Fusion (RRF), summing 1 / (k + rank) without needing
score calibration between retrievers.
