# RAG Capstone (Isolated)

A self-contained Retrieval-Augmented Generation (RAG) system demonstrating:

- Corpus ingestion and chunking
- Dense retrieval with FAISS
- Optional reranking
- Explicit ANSWER vs ABSTAIN decision policy
- Per-query tracing
- Evaluation with ship-gates and failure analysis

This project is intentionally isolated from other phases to show a complete,
auditable RAG pipeline in one place.

## Key Features
- Confidence-based abstention (score + dominance + consensus)
- False-answer vs false-abstain tracking
- Reproducible eval runs with summaries
- Clear failure modes documented

## Run
```bash
python -m rag.cli build
python -m rag.cli query "your question" --rerank
python -m rag.cli eval --rerank
