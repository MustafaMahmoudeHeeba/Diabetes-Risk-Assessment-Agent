"""Text cleaning and chunking for the RAG component."""
import re


def clean_text(text: str) -> str:
    """Clean text extracted from a PDF."""
    text = text.replace("\u00ad", "")            # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)     # join words split across lines: "diabe-\ntes"
    text = re.sub(r"\s+", " ", text)             # collapse spaces/newlines
    return text.strip()


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into chunks of ~size characters, each overlapping the previous one."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks