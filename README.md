# CitedRAG — Hybrid Retrieval & Evaluation Engine

An end-to-end retrieval-augmented generation (RAG) application that answers technical questions using the PyTorch 2.9 documentation. CitedRAG compares sparse, dense and hybrid retrieval, generates source-cited answers, and abstains when the indexed evidence is insufficient.

**120 documentation pages · 555 chunks · 50 evaluation questions · 92.5% hybrid source Recall@5**

## Features

- Version-specific corpus ingestion from the PyTorch documentation.
- Token-aware chunking with overlapping windows and stable chunk IDs.
- Dense retrieval using BGE embeddings and a persistent local Qdrant index.
- Sparse retrieval using BM25, with Reciprocal Rank Fusion (RRF) for hybrid retrieval.
- Evidence-grounded generation with numbered citations, source URLs and retrieved text.
- Citation-ID validation and an insufficient-evidence response.
- FastAPI backend and Streamlit interface with selectable retrieval methods, configurable top-k and evaluation dashboard.
- Reproducible retrieval benchmark and a small RAGAS answer-quality pilot.

## Architecture

```mermaid
flowchart TD
    A[PyTorch 2.9 documentation] --> B[HTML collection and cleaning]
    B --> C[Token-aware chunking]
    C --> D[BGE embeddings]
    D --> E[Qdrant vector index]
    C --> F[BM25 index]
    G[User question] --> H[FastAPI]
    H --> E
    H --> F
    E --> I[Reciprocal Rank Fusion]
    F --> I
    I --> J[Retrieved evidence]
    J --> K[Groq LLM]
    K --> L[Citation validation and abstention]
