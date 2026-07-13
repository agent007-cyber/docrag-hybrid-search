"""Evaluate source retrieval against a small human-labelled JSONL dataset."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from src.hybrid_search.hybrid import sparse_search
from src.retrieval.pipeline import retrieve_documents
from src.retrieval.retriever import retrieve


def load_cases(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")
    for case in cases:
        if not case.get("query") or not case.get("expected_sources"):
            raise ValueError("Every case needs a query and at least one expected_sources entry")
    return cases


def search(query: str, method: str, k: int):
    if method == "dense":
        return retrieve(query, k=k)
    if method == "sparse":
        return sparse_search(query, k=k)
    return retrieve_documents(query, retrieval_k=k, fused_top_n=k, ensure_coverage=False)


def evaluate(cases: list[dict], method: str, k: int) -> dict:
    rows = []
    for case in cases:
        started = time.perf_counter()
        documents = search(case["query"], method, k)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        ranked_sources = [doc.metadata.get("source_name") for doc in documents]
        expected = set(case["expected_sources"])
        retrieved = set(ranked_sources)
        ranks = [index + 1 for index, source in enumerate(ranked_sources) if source in expected]
        rows.append(
            {
                "query": case["query"],
                "expected_sources": sorted(expected),
                "retrieved_sources": ranked_sources,
                "hit": bool(expected & retrieved),
                "source_recall": len(expected & retrieved) / len(expected),
                "reciprocal_rank": 1 / min(ranks) if ranks else 0,
                "latency_ms": latency_ms,
            }
        )
    return {
        "method": method,
        "k": k,
        "case_count": len(rows),
        "hit_rate": statistics.mean(row["hit"] for row in rows),
        "mean_source_recall": statistics.mean(row["source_recall"] for row in rows),
        "mrr": statistics.mean(row["reciprocal_rank"] for row in rows),
        "median_latency_ms": statistics.median(row["latency_ms"] for row in rows),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSONL file with labelled queries")
    parser.add_argument("--method", choices=("dense", "sparse", "hybrid"), default="hybrid")
    parser.add_argument("-k", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = evaluate(load_cases(args.dataset), args.method, args.k)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
