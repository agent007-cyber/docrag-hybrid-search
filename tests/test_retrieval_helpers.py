from langchain_core.documents import Document

from src.chat_history import db
from src.hybrid_search import hybrid
from src.multi_query_retrieval import multi_query
from src.storage import vector_store


def test_context_dependency_heuristic_handles_pronouns_and_standalone_questions():
    assert db._looks_context_dependent("How does it scale?")
    assert not db._looks_context_dependent(
        "Which optimization algorithm was used during model training?"
    )


def test_multi_query_generation_parses_and_limits_lines(monkeypatch):
    monkeypatch.setattr(multi_query, "ENABLE_MULTI_QUERY", True)
    monkeypatch.setattr(multi_query, "NUM_QUERIES", 2)
    monkeypatch.setattr(
        multi_query,
        "call_llm",
        lambda *_args, **_kwargs: "First rephrasing\nSecond rephrasing\nExtra",
    )
    assert multi_query.generate_queries("Original") == [
        "First rephrasing",
        "Second rephrasing",
    ]


def test_multi_query_generation_falls_back_on_provider_error(monkeypatch):
    monkeypatch.setattr(multi_query, "ENABLE_MULTI_QUERY", True)

    def fail(*_args, **_kwargs):
        raise RuntimeError("quota")

    monkeypatch.setattr(multi_query, "call_llm", fail)
    assert multi_query.generate_queries("Original") == []


def test_sparse_search_ranks_matching_document(monkeypatch):
    docs = [
        Document(page_content="alpha beta", metadata={}),
        Document(page_content="gamma delta", metadata={}),
        Document(page_content="epsilon zeta", metadata={}),
    ]
    index = hybrid.BM25Okapi([hybrid._tokenize(item.page_content) for item in docs])
    monkeypatch.setattr(hybrid, "_get_bm25_index", lambda **_kwargs: (index, docs))
    assert hybrid.sparse_search("alpha", k=1)[0].page_content == "alpha beta"


def test_content_addressed_vector_id_is_deterministic():
    first = vector_store._make_point_id("source", "content")
    assert first == vector_store._make_point_id("source", "content")
    assert first != vector_store._make_point_id("source", "different")
