import hashlib
import logging

from langchain_core.documents import Document

logger = logging.getLogger(__name__)
RRF_K = 60


def _content_hash(doc: Document) -> str:
    """Return a stable chunk identifier used for deduplication."""
    source_id = doc.metadata.get("source_id", "")
    return hashlib.md5(f"{source_id}:{doc.page_content}".encode()).hexdigest()


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = RRF_K,
    top_n: int | None = None,
) -> list[Document]:
    """Fuse ranked document lists using reciprocal-rank fusion."""
    if not ranked_lists:
        return []
    fused: dict[str, dict] = {}
    for list_idx, ranked_list in enumerate(ranked_lists):
        for rank, doc in enumerate(ranked_list):
            chunk_hash = _content_hash(doc)
            contribution = 1.0 / (rrf_k + rank)
            if chunk_hash not in fused:
                fused[chunk_hash] = {"doc": doc, "score": 0.0, "ranks": []}
            fused[chunk_hash]["score"] += contribution
            fused[chunk_hash]["ranks"].append(
                {"list_index": list_idx, "rank": rank}
            )
    ordered = sorted(fused.values(), key=lambda entry: entry["score"], reverse=True)
    results = []
    for entry in ordered:
        doc = entry["doc"]
        doc.metadata["rrf_score"] = entry["score"]
        doc.metadata["rrf_ranks"] = entry["ranks"]
        results.append(doc)
    logger.info(
        "RRF fused %d ranked list(s) (%d total hits) into %d unique chunks",
        len(ranked_lists),
        sum(len(ranked_list) for ranked_list in ranked_lists),
        len(results),
    )
    if top_n is not None:
        results = results[:top_n]
    return results


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from src.multi_query_retrieval.multi_query import multi_query_retrieve

    query = "How does the attention mechanism work?"
    per_query_results = multi_query_retrieve(query, k=4, with_scores=True)
    ranked_lists = []
    for entry in per_query_results:
        ranked_lists.append(entry["dense"])
        ranked_lists.append(entry["sparse"])
    fused = reciprocal_rank_fusion(ranked_lists, top_n=8)
    print(f"\n--- {len(fused)} fused chunks for: {query!r} ---")
    for i, doc in enumerate(fused):
        score = doc.metadata.get("rrf_score")
        ranks = doc.metadata.get("rrf_ranks")
        page = doc.metadata.get("page_number")
        print(f"\nchunk {i} | page {page} | rrf_score {score:.5f} | hit in {len(ranks)} list(s)")
        print(f"ranks: {ranks}")
        print("_" * 60)
        print(doc.page_content[:400])
        print("_" * 60)
