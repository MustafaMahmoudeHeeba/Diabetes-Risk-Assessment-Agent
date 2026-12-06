"""Semantic retrieval entry point."""
from typing import Any, Dict

import chromadb

from .embeddings import get_embedding_function
from .ingestion import COLLECTION_NAME, DB_DIR

# Results with a distance above this are treated as off-topic (L2 distance: lower = better).
MAX_DISTANCE = 1.3


def retrieve_diabetes_info(
    query: str, top_k: int = 5, max_distance: float = MAX_DISTANCE
) -> Dict[str, Any]:
    """Return relevant document chunks from ChromaDB.

    Never raises: errors are returned as {"status": "error", ...}.
    If nothing is close enough, returns {"status": "no_relevant_results", ...}.
    Every result carries its source metadata (file name + page).
    """
    if not isinstance(query, str) or not query.strip():
        return {"status": "error", "message": "Query must be a non-empty string.", "results": []}
    if not isinstance(top_k, int) or top_k < 1:
        top_k = 5

    try:
        client = chromadb.PersistentClient(path=str(DB_DIR))
        collection = client.get_collection(
            COLLECTION_NAME, embedding_function=get_embedding_function()
        )
        total = collection.count()
        if total == 0:
            return {
                "status": "error",
                "message": "Vector DB is empty. Run: python -m rag.ingestion",
                "results": [],
            }
        res = collection.query(query_texts=[query], n_results=min(top_k, total))
    except Exception as e:
        return {"status": "error", "message": f"Vector DB error: {e}", "results": []}

    results = [
        {
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(dist, 3),
        }
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
        if dist <= max_distance
    ]

    if not results:
        return {
            "status": "no_relevant_results",
            "query": query,
            "results": [],
            "message": "No relevant information found in the knowledge base.",
        }
    return {"status": "ok", "query": query, "results": results}


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "What are the symptoms of diabetes?"
    print(json.dumps(retrieve_diabetes_info(q), indent=2, ensure_ascii=False))