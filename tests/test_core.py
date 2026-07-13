
import pytest
from fastapi import HTTPException
from langchain_core.documents import Document

import app as web_app
from src.retrieval.pipeline import RagResult, assign_citation_ids, summarize_sources
from src.rrf.rrf import reciprocal_rank_fusion


def document(text: str, source_id: str = "source") -> Document:
    return Document(page_content=text, metadata={"source_id": source_id, "source_name": "example.pdf"})


def test_rrf_returns_empty_for_no_lists():
    assert reciprocal_rank_fusion([]) == []


def test_rrf_deduplicates_the_same_chunk():
    first = document("same text")
    second = document("same text")
    result = reciprocal_rank_fusion([[first], [second]])
    assert len(result) == 1
    assert len(result[0].metadata["rrf_ranks"]) == 2


def test_rrf_rewards_chunks_found_by_multiple_retrievers():
    repeated = document("repeated")
    one_off = document("one off", "other")
    result = reciprocal_rank_fusion([[one_off, repeated], [repeated]])
    assert result[0].page_content == "repeated"


def test_rrf_honors_top_n():
    result = reciprocal_rank_fusion([[document("a", "a"), document("b", "b")]], top_n=1)
    assert len(result) == 1


def test_source_summary_includes_page_and_excerpt():
    doc = document("  Supporting   evidence for the answer.  ")
    doc.metadata.update({"page_number": 7, "rrf_score": 0.25})
    summary = summarize_sources([doc])[0]
    assert summary["page"] == 7
    assert summary["excerpt"] == "Supporting evidence for the answer."


def test_source_summary_keeps_best_scoring_chunk():
    low = document("low")
    high = document("high")
    low.metadata.update({"page_number": 1, "rrf_score": 0.1})
    high.metadata.update({"page_number": 2, "rrf_score": 0.2})
    summary = summarize_sources([low, high])[0]
    assert summary["page"] == 2
    assert summary["excerpt"] == "high"


def test_safe_upload_path_rejects_unsupported_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOAD_DIR", tmp_path)
    with pytest.raises(HTTPException) as exc:
        web_app._safe_upload_path("malware.exe")
    assert exc.value.status_code == 400


def test_safe_upload_path_strips_parent_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOAD_DIR", tmp_path)
    assert web_app._safe_upload_path("../../notes.txt") == tmp_path / "notes.txt"


def test_safe_upload_path_renames_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOAD_DIR", tmp_path)
    (tmp_path / "notes.txt").write_text("existing", encoding="utf-8")
    assert web_app._safe_upload_path("notes.txt") == tmp_path / "notes_2.txt"


def test_document_discovery_only_scans_upload_directory(tmp_path, monkeypatch):
    upload_dir = tmp_path / "docs"
    upload_dir.mkdir()
    (upload_dir / "paper.pdf").write_bytes(b"pdf")
    (tmp_path / "README.md").write_text("project readme", encoding="utf-8")
    monkeypatch.setattr(web_app, "UPLOAD_DIR", upload_dir)

    assert web_app.discover_document_files() == [upload_dir / "paper.pdf"]


def test_excerpts_are_bounded():
    summary = summarize_sources([document("x" * 1000)])[0]
    assert len(summary["excerpt"]) == 500


def test_citation_ids_are_stable_per_source_without_mutating_inputs():
    first = document("first", "a")
    second = document("second", "a")
    other = document("third", "b")
    other.metadata["source_name"] = "other.pdf"

    annotated = assign_citation_ids([first, second, other])

    assert [doc.metadata["citation_id"] for doc in annotated] == ["S1", "S1", "S2"]
    assert "citation_id" not in first.metadata


def test_source_summary_exposes_citation_id():
    doc = document("Evidence")
    doc.metadata.update({"citation_id": "S1", "page_number": 3})
    assert summarize_sources([doc])[0]["citation_id"] == "S1"


def test_chat_endpoint_returns_cited_mocked_result(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(web_app, "AVAILABLE_SOURCES", ["example.pdf"])
    monkeypatch.setattr(web_app, "conversation_exists", lambda _: True)
    monkeypatch.setattr(web_app, "get_conversation_history", lambda *_args, **_kwargs: [{"role": "user"}])
    monkeypatch.setattr(web_app, "set_conversation_docs", lambda *_args: None)
    monkeypatch.setattr(web_app, "rewrite_query_with_history", lambda query, _conv: query)
    monkeypatch.setattr(web_app, "add_message", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        web_app,
        "answer_query",
        lambda *_args, **_kwargs: RagResult(
            answer="The answer is supported [S1].",
            documents=[],
            sources=[
                {
                    "citation_id": "S1",
                    "source": "example.pdf",
                    "page": 2,
                    "score": 0.1,
                    "excerpt": "Supporting text",
                }
            ],
        ),
    )

    response = TestClient(web_app.app).post(
        "/api/chat",
        json={
            "conversation_id": 1,
            "query": "What is supported?",
            "selected_documents": ["example.pdf"],
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"].endswith("[S1].")
    assert response.json()["sources"][0]["citation_id"] == "S1"


def test_chat_endpoint_rejects_unknown_document(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(web_app, "AVAILABLE_SOURCES", ["known.pdf"])
    monkeypatch.setattr(web_app, "conversation_exists", lambda _: True)
    response = TestClient(web_app.app).post(
        "/api/chat",
        json={
            "conversation_id": 1,
            "query": "Question",
            "selected_documents": ["unknown.pdf"],
        },
    )
    assert response.status_code == 400
    assert "Unknown document" in response.json()["detail"]


def test_chat_endpoint_maps_provider_failures_to_gateway_error(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(web_app, "AVAILABLE_SOURCES", ["known.pdf"])
    monkeypatch.setattr(web_app, "conversation_exists", lambda _: True)
    monkeypatch.setattr(
        web_app, "get_conversation_history", lambda *_args, **_kwargs: [{"role": "user"}]
    )
    monkeypatch.setattr(web_app, "set_conversation_docs", lambda *_args: None)
    monkeypatch.setattr(web_app, "rewrite_query_with_history", lambda query, _conv: query)

    def fail(*_args, **_kwargs):
        raise ValueError("embedding provider unavailable")

    monkeypatch.setattr(web_app, "answer_query", fail)
    response = TestClient(web_app.app).post(
        "/api/chat",
        json={
            "conversation_id": 1,
            "query": "Question",
            "selected_documents": ["known.pdf"],
        },
    )
    assert response.status_code == 502
    assert "embedding provider unavailable" in response.json()["detail"]
