# rag/ - ChromaDB retrieval component

## Purpose
Extract, clean, chunk and embed diabetes-related PDFs from `data/rag/documents/` into ChromaDB (`rag/chroma_db/`) and provide semantic retrieval.

## Expected files
`ingestion.py`, `chunking.py`, `embeddings.py`, `retrieval.py` (exposes `retrieve_diabetes_info`), `chroma_db/`

## Rules
Independent of Ollama and the other tools. Every result must carry source metadata. Testable alone via `tests/test_rag/`.
## How to run
From the project root:
1. `pip install -r requirements.txt`
2. `python -m rag.ingestion`            # build the vector DB (once)
3. `python -m rag.retrieval "How can I prevent type 2 diabetes?"`
4. `python -m pytest tests/test_rag -v`  # run the tests