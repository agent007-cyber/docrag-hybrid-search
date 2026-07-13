from langchain_core.documents import Document

from src.retrieval import pipeline


def doc(text, source="paper.pdf", source_id="paper"):
    return Document(
        page_content=text,
        metadata={"source_name": source, "source_id": source_id},
    )


def test_retrieve_documents_fuses_all_dense_and_sparse_lists(monkeypatch):
    repeated = doc("repeated")
    one_off = doc("one off", "appendix.pdf", "appendix")
    monkeypatch.setattr(
        pipeline,
        "multi_query_retrieve",
        lambda *_args, **_kwargs: [
            {"query": "q", "dense": [one_off, repeated], "sparse": [repeated]}
        ],
    )

    results = pipeline.retrieve_documents("q", retrieval_k=2, ensure_coverage=False)

    assert results[0].page_content == "repeated"
    assert results[0].metadata["citation_id"] == "S1"
    assert results[1].metadata["citation_id"] == "S2"


def test_ensure_source_coverage_adds_missing_source(monkeypatch):
    existing = doc("existing")
    missing = doc("missing evidence", "appendix.pdf", "appendix")
    monkeypatch.setattr(
        pipeline,
        "hybrid_search",
        lambda *_args, **_kwargs: {"dense": [missing], "sparse": []},
    )

    results = pipeline.ensure_source_coverage(
        "query", [existing], ["paper.pdf", "appendix.pdf"]
    )

    assert [item.metadata["source_name"] for item in results] == [
        "paper.pdf",
        "appendix.pdf",
    ]


def test_answer_query_returns_sources_from_same_documents(monkeypatch):
    evidence = pipeline.assign_citation_ids([doc("evidence")])
    monkeypatch.setattr(pipeline, "retrieve_documents", lambda *_args, **_kwargs: evidence)
    monkeypatch.setattr(pipeline, "generate_response", lambda *_args: "Claim [S1].")

    result = pipeline.answer_query("question", ["paper.pdf"])

    assert result.answer == "Claim [S1]."
    assert result.sources[0]["citation_id"] == "S1"


def test_coverage_failure_keeps_existing_results(monkeypatch):
    existing = doc("existing")

    def fail(*_args, **_kwargs):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(pipeline, "hybrid_search", fail)
    assert pipeline.ensure_source_coverage("q", [existing], ["missing.pdf"]) == [existing]
