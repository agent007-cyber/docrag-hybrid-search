import logging

from langchain_core.documents import Document
from qdrant_client import models

from src.storage.vector_store import get_vector_store

logger = logging.getLogger(__name__)
DEFAULT_K = 4


def _build_source_filter(source_names: list[str] | None):
    """Build a Qdrant payload filter that constrains chunks by source_name."""
    if not source_names:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.source_name",
                match=models.MatchAny(any=list(source_names)),
            )
        ]
    )


def retrieve(
    query: str,
    k: int = DEFAULT_K,
    with_scores: bool = False,
    source_names: list[str] | None = None,
) -> list[Document]:
    """Retrieve the most relevant chunks using dense vector search."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    store = get_vector_store()
    qdrant_filter = _build_source_filter(source_names)

    try:
        if with_scores:
            scored = store.similarity_search_with_score(query, k=k, filter=qdrant_filter)
            results = []
            for doc, score in scored:
                doc.metadata["score"] = score
                results.append(doc)
        else:
            results = store.similarity_search(query, k=k, filter=qdrant_filter)
    finally:
        store.client.close()

    logger.info("Retrieved %d chunks for query: %r", len(results), query)
    return results


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    query = "What is the attention mechanism?"
    results = retrieve(query, k=3, with_scores=True)

    print(f"\n--- top {len(results)} results for: {query!r} ---")
    for i, doc in enumerate(results):
        page = doc.metadata.get("page_number")
        score = doc.metadata.get("score")
        print(f"\nresult {i}  (page {page}, score {score:.4f}):")
        print("_____________________________________________________")
        print(doc.page_content[:500])
        print("_____________________________________________________")
