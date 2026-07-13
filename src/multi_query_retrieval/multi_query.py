import logging
import os

from src.hybrid_search.hybrid import hybrid_search
from src.llm_client import call_llm, configured_llm_name

logger = logging.getLogger(__name__)

ENABLE_MULTI_QUERY = os.getenv("ENABLE_MULTI_QUERY", "0").lower() in {"1", "true", "yes"}
NUM_QUERIES = int(os.getenv("MULTI_QUERY_COUNT", "2"))


def generate_queries(query: str) -> list[str]:
    """Generate alternative phrasings to broaden document retrieval."""
    if not ENABLE_MULTI_QUERY:
        logger.info("LLM multi-query retrieval disabled; using original query only.")
        return []

    prompt = f"""You are an expert at rephrasing questions to improve document retrieval.
Given the question below, generate exactly {NUM_QUERIES} different rephrasings of it.
Each rephrasing should approach the same information need from a different angle.
Output ONLY the {NUM_QUERIES} questions, one per line, no numbering, no extra text.

Original question: {query}

Rephrasings:"""

    try:
        logger.info("Calling %s for multi-query generation.", configured_llm_name())
        content = call_llm(prompt, task="multi-query generation", temperature=0)
        
        lines = [line.strip() for line in content.strip().split("\n") if line.strip()]
        queries = lines[:NUM_QUERIES]
        logger.info("Generated %d rephrasings for query: %r", len(queries), query)
        return queries
    except Exception as e:
        logger.warning("Query generation failed (%s); using original query only", e)
        return []


def multi_query_retrieve(
    query: str,
    k: int = 4,
    with_scores: bool = False,
    source_names: list[str] | None = None,
) -> list[dict]:
    """Run dense and sparse retrieval for the original and expanded queries."""
    rephrasings = generate_queries(query)
    all_queries = [query] + rephrasings

    logger.info(
        "Running multi-query hybrid retrieval with %d queries (1 original + %d rephrasings)",
        len(all_queries),
        len(rephrasings),
    )

    per_query_results: list[dict] = []
    for q in all_queries:
        results = hybrid_search(q, k=k, with_scores=with_scores, source_names=source_names)
        per_query_results.append({"query": q, **results})
        logger.debug(
            "Query %r retrieved %d dense + %d sparse chunks",
            q,
            len(results["dense"]),
            len(results["sparse"]),
        )

    total_chunks = sum(
        len(entry["dense"]) + len(entry["sparse"]) for entry in per_query_results
    )
    logger.info(
        "Multi-query hybrid retrieval fetched %d queries x 2 methods (%d total chunks before any fusion)",
        len(per_query_results),
        total_chunks,
    )

    return per_query_results


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    query = "How does the attention mechanism work?"
    per_query_results = multi_query_retrieve(query, k=4, with_scores=True)

    print(f"\n--- {len(per_query_results)} queries run for: {query!r} ---")
    for i, entry in enumerate(per_query_results):
        print(f"\n=== query {i}: {entry['query']!r} ===")
        for method in ("dense", "sparse"):
            docs = entry[method]
            print(f"  -- {method} ({len(docs)} chunks) --")
            for rank, doc in enumerate(docs):
                page = doc.metadata.get("page_number")
                score = doc.metadata.get("score")
                score_str = f"{score:.4f}" if score is not None else "n/a"
                preview = doc.page_content[:80].replace("\n", " ")
                print(f"    rank {rank} | page {page} | score {score_str} | {preview}...")
