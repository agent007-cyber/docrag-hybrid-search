import logging

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.retrieval.retriever import retrieve
from src.storage.vector_store import COLLECTION_NAME, QDRANT_PATH, get_vector_store

logger = logging.getLogger(__name__)
DEFAULT_K = 4

_bm25_index: BM25Okapi | None = None
_bm25_corpus_docs: list[Document] | None = None


def _tokenize(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying."""
    return text.lower().split()


def _load_corpus(
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
) -> list[Document]:
    """Load all stored chunks used to build the BM25 corpus."""
    store = get_vector_store(collection_name, path)
    try:
        all_docs: list[Document] = []
        offset = None
        while True:
            points, offset = store.client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                text = payload.get("page_content", "")
                metadata = payload.get("metadata", {})
                all_docs.append(Document(page_content=text, metadata=metadata))
            if offset is None:
                break
    finally:
        store.client.close()
    logger.info("Loaded %d chunks from '%s' for BM25 corpus", len(all_docs), collection_name)
    return all_docs


def _get_bm25_index(
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
    force_rebuild: bool = False,
    source_names: list[str] | None = None,
) -> tuple[BM25Okapi, list[Document]]:
    """Return the cached BM25 index, building it on first use.

    When source_names is provided, the index is built over the filtered subset
    and is NOT cached globally (the cache always represents the full corpus).
    """
    global _bm25_index, _bm25_corpus_docs
    if source_names is None and _bm25_index is not None and not force_rebuild:
        return _bm25_index, _bm25_corpus_docs
    corpus_docs = _load_corpus(collection_name, path)
    if source_names is not None:
        corpus_docs = [d for d in corpus_docs if d.metadata.get("source_name") in source_names]
    if not corpus_docs:
        raise RuntimeError(
            "No chunks found in the collection — ingest a document before running sparse search."
        )
    tokenized_corpus = [_tokenize(doc.page_content) for doc in corpus_docs]
    index = BM25Okapi(tokenized_corpus)
    logger.info("Built BM25 index over %d chunks", len(corpus_docs))
    if source_names is None:
        _bm25_index = index
        _bm25_corpus_docs = corpus_docs
    return index, corpus_docs
def invalidate_bm25_cache() -> None:
    """Clear the BM25 cache after the underlying collection changes."""
    global _bm25_index, _bm25_corpus_docs
    if _bm25_index is not None:
        logger.info("Invalidating cached BM25 index (corpus changed)")
    _bm25_index = None
    _bm25_corpus_docs = None


def sparse_search(
    query: str,
    k: int = DEFAULT_K,
    with_scores: bool = False,
    source_names: list[str] | None = None,
) -> list[Document]:
    """Retrieve chunks using BM25 keyword matching."""
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")
    bm25, corpus_docs = _get_bm25_index(source_names=source_names)
    scores = bm25.get_scores(_tokenize(query))
    ranked_indices = [
        i
        for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if scores[i] > 0
    ][:k]
    results = []
    for i in ranked_indices:
        doc = corpus_docs[i]
        if with_scores:
            doc = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            doc.metadata["score"] = float(scores[i])
        results.append(doc)
    logger.info("Sparse (BM25) retrieved %d chunks for query: %r", len(results), query)
    return results


def hybrid_search(
    query: str,
    k: int = DEFAULT_K,
    with_scores: bool = False,
    source_names: list[str] | None = None,
) -> dict[str, list[Document]]:
    """Return separate dense and BM25 rankings for a query."""
    dense_results = retrieve(query, k=k, with_scores=with_scores, source_names=source_names)
    sparse_results = sparse_search(query, k=k, with_scores=with_scores, source_names=source_names)
    return {"dense": dense_results, "sparse": sparse_results}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    query = "What is the attention mechanism?"
    results = hybrid_search(query, k=4, with_scores=True)
    for method in ("dense", "sparse"):
        docs = results[method]
        print(f"\n--- {method.upper()} ({len(docs)} chunks) for: {query!r} ---")
        for rank, doc in enumerate(docs):
            page = doc.metadata.get("page_number")
            score = doc.metadata.get("score")
            score_str = f"{score:.4f}" if score is not None else "n/a"
            preview = doc.page_content[:100].replace("\n", " ")
            print(f"  rank {rank} | page {page} | score {score_str} | {preview}...")
