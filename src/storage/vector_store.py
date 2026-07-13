import hashlib
import logging
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv(override=True)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDRANT_PATH = str(_PROJECT_ROOT / "qdrant_data")
COLLECTION_NAME = "doc_rag"

EMBEDDING_MODEL = "models/gemini-embedding-001"

EMBED_BATCH_SIZE = 64
EMBED_MAX_RETRIES = 3
EMBED_RETRY_BASE_DELAY = 2.0
ProgressCallback = Callable[[str, str, int | None], None]


def _emit_progress(
    callback: ProgressCallback | None,
    stage: str,
    message: str,
    progress: int | None = None,
) -> None:
    if callback:
        callback(stage, message, progress)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Build the Google embeddings client used for both storing and querying."""
    api_key = os.getenv("GOOGLE_EMBEDDING_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_EMBEDDING_API_KEY or GOOGLE_API_KEY is not set in .env")
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


def _make_point_id(source_id: str, page_content: str) -> str:
    """
    Deterministic, content-addressed point ID.

    Qdrant point ids must be an unsigned int or a UUID. We hash the
    (source_id, content) pair with md5 and format it as a proper dashed
    UUID string so Qdrant accepts it without relying on lenient parsing.
    """
    digest = hashlib.md5(f"{source_id}:{page_content}".encode()).hexdigest()
    return str(uuid.UUID(hex=digest))


def _ensure_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """Create keyword indexes used by our metadata filters, if missing."""
    for field in ("metadata.source_id", "metadata.source_name"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema="keyword",
            )
        except Exception as e:
            logger.debug("Payload index on %s not created (likely already exists): %s", field, e)


def _embed_and_add_with_retry(
    store: QdrantVectorStore,
    docs: list[Document],
    ids: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Add documents in batches with retry/backoff around embedding calls."""
    for start in range(0, len(docs), batch_size):
        batch_docs = docs[start : start + batch_size]
        batch_ids = ids[start : start + batch_size]
        batch_end = start + len(batch_docs)
        progress = 45 + int((batch_end / max(len(docs), 1)) * 45)
        _emit_progress(
            progress_callback,
            "embedding",
            f"Embedding and storing chunks {start + 1}-{batch_end} of {len(docs)}",
            min(progress, 90),
        )
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                store.add_documents(batch_docs, ids=batch_ids)
                break
            except Exception as e:
                if attempt == EMBED_MAX_RETRIES:
                    logger.error(
                        "Failed to embed/store batch [%d:%d] after %d attempts: %s",
                        start, start + len(batch_docs), attempt, e,
                    )
                    raise
                delay = EMBED_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "Embedding batch [%d:%d] failed (attempt %d/%d): %s — retrying in %.1fs",
                    start, start + len(batch_docs), attempt, EMBED_MAX_RETRIES, e, delay,
                )
                time.sleep(delay)


def store_documents(
    documents: list[Document],
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
    progress_callback: ProgressCallback | None = None,
) -> QdrantVectorStore:
    """Embed chunks and upsert them into a local Qdrant collection."""
    _emit_progress(progress_callback, "embedding", "Preparing Gemini embeddings", 42)
    embeddings = get_embeddings()

    ids = [
        _make_point_id(doc.metadata.get("source_id", ""), doc.page_content)
        for doc in documents
    ]

    client = QdrantClient(path=path)
    try:
        collection_exists = client.collection_exists(collection_name)
        if collection_exists:
            found = client.retrieve(
                collection_name, ids=ids, with_payload=False, with_vectors=False
            )
            existing_ids = {str(p.id) for p in found}
        else:
            existing_ids = set()
    finally:
        client.close()

    new_docs, new_ids, seen = [], [], set()
    for doc, _id in zip(documents, ids, strict=False):
        if _id in existing_ids or _id in seen:
            continue
        seen.add(_id)
        new_docs.append(doc)
        new_ids.append(_id)
    skipped = len(documents) - len(new_docs)

    if not new_docs:
        logger.info(
            "All %d chunks already present in '%s' — skipped %d.",
            len(documents),
            collection_name,
            skipped,
        )
        _emit_progress(progress_callback, "stored", "All chunks were already indexed", 95)
        return get_vector_store(collection_name, path)

    if collection_exists:
        store = get_vector_store(collection_name, path)
        client = store.client
        _ensure_payload_indexes(client, collection_name)
        _embed_and_add_with_retry(
            store,
            new_docs,
            new_ids,
            progress_callback=progress_callback,
        )
    else:
        first_batch = new_docs[:EMBED_BATCH_SIZE]
        first_ids = new_ids[:EMBED_BATCH_SIZE]
        _emit_progress(
            progress_callback,
            "embedding",
            f"Creating vector collection with {len(first_batch)} chunks",
            55,
        )
        store = QdrantVectorStore.from_documents(
            first_batch,
            embedding=embeddings,
            ids=first_ids,
            path=path,
            collection_name=collection_name,
        )
        client = store.client
        _ensure_payload_indexes(client, collection_name)

        remaining_docs = new_docs[EMBED_BATCH_SIZE:]
        remaining_ids = new_ids[EMBED_BATCH_SIZE:]
        if remaining_docs:
            _embed_and_add_with_retry(
                store,
                remaining_docs,
                remaining_ids,
                progress_callback=progress_callback,
            )

    logger.info(
        "Stored %d new chunks (skipped %d already present) in '%s' at '%s'",
        len(new_docs),
        skipped,
        collection_name,
        path,
    )

    try:
        from src.hybrid_search.hybrid import invalidate_bm25_cache
        invalidate_bm25_cache()
    except Exception as e:
        logger.warning("Could not invalidate BM25 cache after ingestion: %s", e)

    _emit_progress(progress_callback, "stored", f"Stored {len(new_docs)} new chunks", 95)
    return store


def get_vector_store(
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
) -> QdrantVectorStore:
    """Reopen an existing on-disk collection for querying."""
    embeddings = get_embeddings()
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        path=path,
        collection_name=collection_name,
        validate_embeddings=False,
        validate_collection_config=False,
    )


def file_source_id(file_path: str) -> str:
    """A stable id for a file's contents (md5 of the bytes)."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def document_already_ingested(
    source_id: str,
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
    expected_chunk_count: int | None = None,
) -> bool:
    """
    True if this source_id's chunks are already (completely) in the collection.

    If expected_chunk_count is given, we require the stored count to be >=
    that many chunks — this prevents a crashed/partial ingestion (e.g. only
    3 of 100 chunks stored before an API error) from being mistaken for a
    fully-ingested document and skipped forever on retry.
    """
    if not os.path.exists(path):
        return False
    client = QdrantClient(path=path)
    try:
        if not client.collection_exists(collection_name):
            return False
        source_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=source_id),
                )
            ]
        )
        count = client.count(
            collection_name,
            count_filter=source_filter,
            exact=True,
        ).count

        if count == 0:
            return False
        if expected_chunk_count is None:
            client.close()
            client = None
            stored_total = get_expected_chunk_count_for_source(source_id, collection_name, path)
            if stored_total is None:
                return True
            return count >= stored_total
        return count >= expected_chunk_count
    finally:
        if client is not None:
            client.close()


def get_expected_chunk_count_for_source(
    source_id: str,
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
) -> int | None:
    """Return the stored expected chunk count for a source, if metadata has it."""
    if not os.path.exists(path):
        return None
    client = QdrantClient(path=path)
    try:
        if not client.collection_exists(collection_name):
            return None
        source_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source_id",
                    match=models.MatchValue(value=source_id),
                )
            ]
        )
        totals: list[int] = []
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=source_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                metadata = (point.payload or {}).get("metadata", {})
                total = metadata.get("chunk_total")
                if isinstance(total, int):
                    totals.append(total)
            if offset is None:
                break
        return max(totals) if totals else None
    finally:
        client.close()


def delete_by_source_id(
    source_id: str,
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
) -> None:
    """Delete all chunks belonging to a given source_id (used for force re-ingestion)."""
    if not os.path.exists(path):
        return
    client = QdrantClient(path=path)
    try:
        if not client.collection_exists(collection_name):
            return
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.source_id",
                            match=models.MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )
        logger.info("Deleted existing chunks for source_id=%s before re-ingesting.", source_id)
    finally:
        client.close()
    try:
        from src.hybrid_search.hybrid import invalidate_bm25_cache

        invalidate_bm25_cache()
    except Exception as exc:
        logger.warning("Could not invalidate BM25 cache after deletion: %s", exc)


def get_ingested_source_names(
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
) -> list[str]:
    """Return a sorted list of unique source_name values in the collection."""
    if not os.path.exists(path):
        return []
    client = QdrantClient(path=path)
    try:
        if not client.collection_exists(collection_name):
            return []
        names: set[str] = set()
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=collection_name,
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                metadata = payload.get("metadata", {})
                name = metadata.get("source_name")
                if name:
                    names.add(name)
            if offset is None:
                break
        return sorted(names)
    finally:
        client.close()


def ingest_document(
    file_path: str,
    collection_name: str = COLLECTION_NAME,
    path: str = QDRANT_PATH,
    force: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> QdrantVectorStore:
    """Load -> chunk -> embed -> store a document, skipping it entirely if already done."""
    from src.ingestion.chunker import chunk_documents
    from src.ingestion.loader import load_document

    source_id = file_source_id(file_path)
    file_name = Path(file_path).name
    _emit_progress(progress_callback, "checking", f"Checking {file_name}", 5)

    if not force and document_already_ingested(source_id, collection_name, path):
        logger.info(
            "Document %s already fully ingested — skipping load/chunk/embed.",
            file_name,
        )
        _emit_progress(progress_callback, "complete", f"{file_name} is already indexed", 100)
        return get_vector_store(collection_name, path)

    _emit_progress(progress_callback, "loading", f"Loading and parsing {file_name}", 15)
    docs = load_document(file_path)
    _emit_progress(progress_callback, "chunking", f"Chunking {len(docs)} parsed elements", 32)
    chunks = chunk_documents(docs)
    _emit_progress(progress_callback, "chunking", f"Created {len(chunks)} chunks", 40)

    for chunk in chunks:
        chunk.metadata["source_id"] = source_id
        chunk.metadata["source_name"] = file_name
        chunk.metadata["chunk_total"] = len(chunks)

    if force:
        _emit_progress(progress_callback, "storing", "Replacing existing indexed chunks", 41)
        delete_by_source_id(source_id, collection_name, path)
    elif document_already_ingested(source_id, collection_name, path, expected_chunk_count=len(chunks)):
        logger.info(
            "Document %s already fully ingested — skipping.",
            file_name,
        )
        _emit_progress(progress_callback, "complete", f"{file_name} is already indexed", 100)
        return get_vector_store(collection_name, path)

    store = store_documents(
        chunks,
        collection_name,
        path,
        progress_callback=progress_callback,
    )
    _emit_progress(progress_callback, "complete", f"{file_name} is ready", 100)
    return store


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    store = ingest_document("docs/attention.pdf")
    query = "What is the attention mechanism?"
    results = store.similarity_search(query, k=3)
    print(f"\n--- top {len(results)} results for: {query!r} ---")
    for i, doc in enumerate(results):
        print(f"\nresult {i}  (page {doc.metadata.get('page_number')}):")
        print("_____________________________________________________")
        print(doc.page_content[:500])
        print("_____________________________________________________")
    store.client.close()
