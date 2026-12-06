"""Embedding model for the RAG component"""
from chromadb.utils import embedding_functions


def get_embedding_function():
    """Embedding model used for BOTH storing documents and searching."""
    return embedding_functions.DefaultEmbeddingFunction()