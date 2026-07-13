import hashlib
import logging
import os
import sqlite3
from pathlib import Path

from langchain_core.documents import Document

from src.llm_client import call_llm, configured_llm_name

logger = logging.getLogger(__name__)

ENABLE_ANSWER_CACHE = os.getenv("ENABLE_ANSWER_CACHE", "1").lower() in {"1", "true", "yes"}
CACHE_DB_PATH = Path(
    os.getenv("CHAT_DB_PATH") or Path(__file__).resolve().parents[2] / "chat_history.db"
)


def _format_source(doc: Document, index: int) -> str:
    """Format one retrieved chunk with source metadata for grounded generation."""
    source = doc.metadata.get("source_name") or doc.metadata.get("filename") or "unknown source"
    page = doc.metadata.get("page_number") or doc.metadata.get("page")
    page_text = f", page {page}" if page is not None else ""
    rrf_score = doc.metadata.get("rrf_score")
    score_text = f", rrf_score {rrf_score:.5f}" if isinstance(rrf_score, float) else ""
    citation_id = doc.metadata.get("citation_id", f"S{index}")
    return (
        f"[{citation_id} | chunk {index} | source: {source}{page_text}{score_text}]\n"
        f"{doc.page_content}"
    )


def _document_fingerprint(documents: list[Document]) -> str:
    parts = []
    for doc in documents:
        parts.append(
            "|".join(
                [
                    str(doc.metadata.get("source_id", "")),
                    str(doc.metadata.get("source_name", "")),
                    str(doc.metadata.get("page_number", doc.metadata.get("page", ""))),
                    hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest(),
                ]
            )
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _cache_key(query: str, documents: list[Document]) -> str:
    raw = f"{configured_llm_name()}\n{query.strip()}\n{_document_fingerprint(documents)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _get_cached_answer(key: str) -> str | None:
    if not ENABLE_ANSWER_CACHE:
        return None
    CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB_PATH)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS answer_cache (cache_key TEXT PRIMARY KEY, answer TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')))"
        )
        row = conn.execute("SELECT answer FROM answer_cache WHERE cache_key = ?", (key,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def _set_cached_answer(key: str, answer: str) -> None:
    if not ENABLE_ANSWER_CACHE:
        return
    CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB_PATH)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS answer_cache (cache_key TEXT PRIMARY KEY, answer TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')))"
        )
        conn.execute(
            "INSERT OR REPLACE INTO answer_cache (cache_key, answer) VALUES (?, ?)",
            (key, answer),
        )
        conn.commit()
    finally:
        conn.close()


def generate_response(query: str, documents: list[Document]) -> str:
    """Generate an answer from the configured chat LLM and retrieved chunks.
    
    Args:
        query: the user's question
        documents: retrieved chunks from retriever.py
    
    Returns:
        A structured string answer grounded in the provided chunks.
    """
    if not documents:
        return "I couldn't find any relevant information to answer your question."

    cache_key = _cache_key(query, documents)
    cached = _get_cached_answer(cache_key)
    if cached is not None:
        logger.info("Using cached final answer for query: %r", query)
        return cached

    source_names = sorted(
        {
            doc.metadata.get("source_name")
            for doc in documents
            if doc.metadata.get("source_name")
        }
    )

    context = "\n\n".join(
        _format_source(doc, i + 1)
        for i, doc in enumerate(documents)
    )

    prompt = f"""You are a research assistant. Answer the user's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information to answer this."
Be structured, clear, and concise.
Use evidence from all provided source files when they contain relevant information.
Every factual claim supported by the context must end with one or more matching
source markers such as [S1] or [S1][S2]. Use only marker IDs that appear in the
context. Do not invent citations and do not add a separate references section.

Source files represented in the context:
{", ".join(source_names) if source_names else "unknown"}

Context:
{context}

Question: {query}


Answer:"""

    logger.info(
        "Calling %s for final answer with %d retrieved chunks (%d context characters).",
        configured_llm_name(),
        len(documents),
        len(context),
    )

    try:
        content = call_llm(prompt, task="final answer", temperature=0)
        logger.info("Generated response for query: %r", query)
        _set_cached_answer(cache_key, content)
        return content
    except Exception as e:
        logger.error("LLM call failed: %s", e, exc_info=True)
        raise RuntimeError(f"LLM call failed: {e}") from e
