from langchain_core.documents import Document

from src.retrieval import generator


def test_generation_prompt_requires_matching_inline_citations(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(generator, "ENABLE_ANSWER_CACHE", False)

    def fake_call(prompt, **_kwargs):
        captured["prompt"] = prompt
        return "A grounded claim [S1]."

    monkeypatch.setattr(generator, "call_llm", fake_call)
    doc = Document(
        page_content="Grounded evidence",
        metadata={"source_name": "paper.pdf", "page_number": 4, "citation_id": "S1"},
    )

    answer = generator.generate_response("What is the claim?", [doc])

    assert answer == "A grounded claim [S1]."
    assert "[S1 | chunk 1 | source: paper.pdf, page 4]" in captured["prompt"]
    assert "must end with one or more matching" in captured["prompt"]
