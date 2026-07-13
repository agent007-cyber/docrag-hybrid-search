# DocRAG

DocRAG is a local document-question-answering application built with FastAPI, LangChain, Qdrant, Unstructured, and configurable chat models. It combines dense and sparse retrieval, expands questions into multiple searches, fuses the results, and produces grounded answers with source citations.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

## Interface

![DocRAG desktop interface](docs/screenshots/docrag-desktop.png)

<details>
<summary>Responsive 500px layout</summary>

![DocRAG responsive interface](docs/screenshots/docrag-mobile.png)

</details>

## Features

- PDF, Word, text, and Markdown uploads
- Live ingestion progress with re-indexing and deletion
- Dense semantic retrieval plus BM25 keyword retrieval
- Multi-query retrieval and reciprocal-rank fusion
- Conversation-aware follow-up questions
- Per-conversation document selection
- Persistent local chat history and answer caching
- Statement-level markers such as `[S1]`, linked to expandable evidence
- Shared retrieval pipeline for the CLI and browser interfaces
- Retrieval evaluation harness, health endpoint, and CI checks

## Architecture

```mermaid
flowchart TD
    UI["Browser UI or CLI"]

    subgraph Ingestion["Document ingestion"]
        Upload["PDF, Word, text, or Markdown"] --> Parse["Unstructured parsing"]
        Parse --> Chunk["Title-aware chunking"]
        Chunk --> Embed["Gemini embeddings"]
        Embed --> VectorDB[("Local Qdrant collection")]
    end

    subgraph Retrieval["Question answering"]
        Question["User question"] --> Rewrite["Conversation-aware rewrite"]
        Rewrite --> Expand["Multi-query expansion"]
        Expand --> Dense["Dense vector search"]
        Expand --> Sparse["BM25 keyword search"]
        Dense --> Fusion["Reciprocal-rank fusion"]
        Sparse --> Fusion
        Fusion --> Pipeline["Shared RAG pipeline"]
        Pipeline --> Generate["Grounded generation"]
        Generate --> Answer["Answer with inline source markers"]
    end

    UI --> Upload
    UI --> Question
    VectorDB --> Dense
    VectorDB --> Sparse
    History[("SQLite history and cache")] --> Rewrite
    Generate --> History
    Answer --> UI
```

The ingestion path creates content-addressed chunks in Qdrant. At query time, a question can be rewritten using recent conversation context, expanded into alternative searches, and sent through semantic and keyword retrieval. Reciprocal-rank fusion combines the rankings before the shared pipeline assigns stable source IDs and passes selected evidence to the chat model.

## Tech stack

| Layer | Technology |
|---|---|
| API and web server | FastAPI, Uvicorn |
| Document parsing | Unstructured |
| Chunking and orchestration | LangChain |
| Embeddings | Google Gemini embeddings |
| Vector storage | Local Qdrant |
| Keyword retrieval | BM25 |
| Chat models | Groq, Mistral, or Google |
| Persistence | SQLite |

## Requirements

- Python 3.11 or 3.12
- A Google API key for embeddings
- An Unstructured API key for high-resolution parsing
- A Groq, Mistral, or explicitly configured Google chat model

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder keys. Never commit that file.

Start the web application:

```powershell
python app.py
```

Then open `http://127.0.0.1:8001`. The app chooses the next available port when `PORT` is not explicitly set.

To use the terminal interface:

```powershell
python main.py
```

The health endpoint is available at `http://127.0.0.1:8001/api/health`.

## Using the app

1. Select **Add document** and wait for ingestion to finish.
2. Choose which documents should be searched.
3. Ask a question. Inline markers such as `[S1]` open the matching source excerpt.
4. Use the circular-arrow control to re-index a document or the x control to delete it.

Uploaded documents, Qdrant data, API keys, and chat history remain local and are excluded from Git.

## Configuration

The most useful settings are documented in `.env.example`:

- `RETRIEVAL_K`: results retrieved for each generated query
- `MULTI_QUERY_COUNT`: number of alternative searches
- `ENABLE_QUERY_REWRITE`: rewrite context-dependent follow-ups
- `ENABLE_ANSWER_CACHE`: cache identical grounded answers locally
- `ENSURE_SOURCE_COVERAGE`: attempt to include every selected source
- `MAX_UPLOAD_MB`: maximum upload size, 50 MB by default
- `MAX_QUERY_CHARS`: maximum question length
- `UPLOAD_JOB_TTL_SECONDS`: retention period for completed ingestion jobs
- `CHAT_DB_PATH`: optional SQLite database location

## Project structure

```text
app.py                         FastAPI web application
main.py                        Terminal interface
src/ingestion/                 Document loading and title-aware chunking
src/storage/                   Qdrant storage and content-addressed indexing
src/hybrid_search/             Dense and BM25 search
src/multi_query_retrieval/     Query expansion
src/rrf/                       Reciprocal-rank fusion
src/retrieval/pipeline.py      Shared retrieval, citation, and generation flow
src/chat_history/              SQLite conversation storage
static/ and templates/         Browser interface
tests/                         Unit and mocked API integration tests
scripts/                       Retrieval evaluation command
evaluation/                    Labelled-query template and instructions
.github/workflows/             Continuous integration
```

## Tests and quality checks

The suite covers ranking fusion, source citations, upload validation, document isolation, query expansion fallbacks, source coverage, sparse ranking, the shared pipeline, and a mocked chat API request. It does not make embedding, parsing, or LLM API calls.

```powershell
ruff check app.py main.py src tests scripts
mypy src/retrieval/pipeline.py
python -m pytest -q --cov --cov-report=term-missing
```

GitHub Actions runs syntax validation, Ruff, mypy, and the coverage-enabled suite on Python 3.11 and 3.12 for every push and pull request.

## Retrieval evaluation

The repository includes a human-labelled JSONL workflow that reports hit rate, source recall, mean reciprocal rank, per-query rankings, and latency. Copy the provided example to `evaluation/queries.jsonl`, label expected files for your own questions, and compare the retrieval modes:

```powershell
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method dense --output evaluation/results-dense.json
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method sparse --output evaluation/results-sparse.json
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method hybrid --output evaluation/results-hybrid.json
```

No benchmark score is claimed until the example dataset has been replaced with real labelled cases.

## Limitations

This is a personal, single-user application rather than a hosted multi-user service. Parsing and dense-query embeddings use external APIs, complicated documents may parse imperfectly, and generated answers should be checked against displayed evidence. In-process ingestion threads are appropriate for this local deployment but should be replaced with a durable queue before a multi-instance deployment.
