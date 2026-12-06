import pytest
from rag.chunking import chunk_text, clean_text


def test_clean_text_joins_split_words_and_spaces():
    assert clean_text("diabe-\ntes   is\n common") == "diabetes is common"


def test_chunks_are_not_longer_than_size():
    chunks = chunk_text("word " * 1000, size=800, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = chunk_text("a" * 2000, size=800, overlap=100)
    assert chunks[0][-100:] == chunks[1][:100]


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", size=100, overlap=100)