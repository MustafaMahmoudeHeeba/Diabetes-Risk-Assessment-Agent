# rag/ - ChromaDB retrieval component

## Purpose
Extract, clean, chunk and embed diabetes-related PDFs from `data/rag/documents/` into ChromaDB (`rag/chroma_db/`) and provide semantic retrieval.

## Expected files
`ingestion.py`, `chunking.py`, `embeddings.py`, `retrieval.py` (exposes `retrieve_diabetes_info`), `chroma_db/`

## Rules
Independent of Ollama and the other tools. Every result must carry source metadata. Testable alone via `tests/test_rag/`.
