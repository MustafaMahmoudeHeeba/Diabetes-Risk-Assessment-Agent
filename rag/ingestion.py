"""Extract, clean, chunk and embed the PDFs into ChromaDB.

Run once from the project root:  python -m rag.ingestion
"""
from pathlib import Path

import chromadb
from pypdf import PdfReader

from .chunking import chunk_text, clean_text
from .embeddings import get_embedding_function

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "rag" / "documents"
DB_DIR = ROOT / "rag" / "chroma_db"
COLLECTION_NAME = "diabetes_docs"


def read_pdf_pages(path: Path):
    """Yield (page_number, text) for every page of a PDF."""
    reader = PdfReader(str(path))
    for page_num, page in enumerate(reader.pages, start=1):
        yield page_num, (page.extract_text() or "")


def ingest() -> None:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        COLLECTION_NAME, embedding_function=get_embedding_function()
    )
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        ids, docs, metas = [], [], []
        for page_num, text in read_pdf_pages(pdf):
            for i, chunk in enumerate(chunk_text(clean_text(text))):
                if len(chunk) < 30:          # skip junk like lone page numbers
                    continue
                ids.append(f"{pdf.stem}_p{page_num}_c{i}")
                docs.append(chunk)
                metas.append({"source": pdf.name, "page": page_num})
        if docs:
            collection.upsert(ids=ids, documents=docs, metadatas=metas)
        print(f"{pdf.name}: {len(docs)} chunks")
    print(f"Total chunks in DB: {collection.count()}")


if __name__ == "__main__":
    ingest()