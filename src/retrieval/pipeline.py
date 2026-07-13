"""Shared retrieval and answer orchestration for the web and CLI clients."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from langchain_core.documents import Document

from src.hybrid_search.hybrid import hybrid_search
from src.multi_query_retrieval.multi_query import multi_query_retrieve
from src.retrieval.generator import generate_response
from src.rrf.rrf import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

DEFAULT_FUSED_TOP_N = 8
DEFAULT_PER_SOURCE_TOP_N = 1


@dataclass(frozen=True)
class RagResult:
    """The complete, UI-agnostic result of a RAG request."""

    answer: str
    documents: list[Document]
    sources: list[dict]


def _document_key(doc: Document) -> tuple[str, str]:
    return (str(doc.metadata.get("source_id", "")), doc.page_content)


def ensure_source_coverage(
    query: str,
    documents: list[Document],
    source_names: list[str],
    *,
    per_source_top_n: int = DEFAULT_PER_SOURCE_TOP_N,
) -> list[Document]:
    """Add one relevant chunk from each selected source when possible."""
    covered = {
        doc.metadata.get("source_name")
        for doc in documents
        if doc.metadata.get("source_name")
    }
    seen = {_document_key(doc) for doc in documents}
    expanded = list(documents)

    for name in source_names:
        if name in covered:
            continue
        try:
            results = hybrid_search(
                query,
                k=per_source_top_n,
                with_scores=True,
                source_names=[name],
            )
        except Exception as exc:
            logger.warning("Could not retrieve a coverage chunk for %s: %s", name, exc)
            continue

        fused = reciprocal_rank_fusion(
            [results["dense"], results["sparse"]],
            top_n=per_source_top_n,
        )
        for doc in fused:
            key = _document_key(doc)
            if key in seen:
                continue
            expanded.append(doc)
            seen.add(key)
            covered.add(name)
            break
    return expanded


def assign_citation_ids(documents: list[Document]) -> list[Document]:
    """Assign stable source-level citation IDs without mutating caller documents."""
    source_ids: dict[str, str] = {}
    annotated: list[Document] = []
    for doc in documents:
        source = str(
            doc.metadata.get("source_name")
            or doc.metadata.get("filename")
            or "unknown"
        )
        citation_id = source_ids.setdefault(source, f"S{len(source_ids) + 1}")
        metadata = dict(doc.metadata)
        metadata["citation_id"] = citation_id
        annotated.append(Document(page_content=doc.page_content, metadata=metadata))
    return annotated


def summarize_sources(documents: list[Document]) -> list[dict]:
    """Return the best excerpt and citation ID for each retrieved source file."""
    summaries: dict[str, dict] = {}
    for doc in documents:
        source = str(
            doc.metadata.get("source_name")
            or doc.metadata.get("filename")
            or "unknown"
        )
        score = round(float(doc.metadata.get("rrf_score", 0)), 5)
        summary = {
            "citation_id": doc.metadata.get("citation_id"),
            "page": doc.metadata.get("page_number", doc.metadata.get("page")),
            "score": score,
            "source": source,
            "excerpt": " ".join(doc.page_content.split())[:500],
        }
        if source not in summaries or score > summaries[source]["score"]:
            summaries[source] = summary
    return list(summaries.values())


def retrieve_documents(
    query: str,
    source_names: list[str] | None = None,
    *,
    retrieval_k: int | None = None,
    fused_top_n: int = DEFAULT_FUSED_TOP_N,
    ensure_coverage: bool | None = None,
) -> list[Document]:
    """Run multi-query hybrid retrieval, RRF, optional coverage, and annotation."""
    k = retrieval_k or int(os.getenv("RETRIEVAL_K", "4"))
    if ensure_coverage is None:
        ensure_coverage = os.getenv("ENSURE_SOURCE_COVERAGE", "0").lower() in {
            "1",
            "true",
            "yes",
        }

    per_query_results = multi_query_retrieve(
        query,
        k=k,
        with_scores=True,
        source_names=source_names,
    )
    ranked_lists = [
        entry[method]
        for entry in per_query_results
        for method in ("dense", "sparse")
    ]
    documents = reciprocal_rank_fusion(ranked_lists, top_n=fused_top_n)
    if ensure_coverage and source_names:
        documents = ensure_source_coverage(query, documents, source_names)
    return assign_citation_ids(documents)


def answer_query(
    query: str,
    source_names: list[str] | None = None,
    **retrieval_options,
) -> RagResult:
    """Retrieve evidence and generate one grounded, explicitly cited answer."""
    documents = retrieve_documents(query, source_names, **retrieval_options)
    answer = generate_response(query, documents)
    return RagResult(
        answer=answer,
        documents=documents,
        sources=summarize_sources(documents),
    )
