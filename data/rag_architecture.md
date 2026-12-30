# RAG Architecture

Retrieval-Augmented Generation (RAG) grounds large language models in external documents
so answers stay accurate, fresh, and verifiable with inline citations.

A typical RAG pipeline has two stages. The offline ingestion stage loads documents, cleans
markup, splits text into overlapping chunks, deduplicates with SHA-256 hashes, and indexes
those chunks. The online query stage retrieves the top-k relevant chunks, injects them into
a delimited prompt template, calls the LLM, and verifies every citation against retrieved IDs.
