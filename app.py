"""FastAPI web application for DocRAG."""
import asyncio
import hashlib
import logging
import os
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

load_dotenv(override=True)

from src.chat_history import (
    add_message,
    conversation_exists,
    create_conversation,
    delete_conversation,
    get_conversation_docs,
    get_conversation_history,
    get_recent_conversations,
    remove_document_references,
    rewrite_query_with_history,
    set_conversation_docs,
)
from src.llm_client import configured_llm_name
from src.retrieval.pipeline import answer_query
from src.storage.vector_store import delete_by_source_id, file_source_id, ingest_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
IGNORED_NAMES = {"requirements.txt"}

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "docs"
UPLOAD_JOBS: dict[str, dict] = {}
UPLOAD_JOBS_LOCK = threading.Lock()
SOURCES_LOCK = threading.Lock()
UPLOAD_JOB_TTL_SECONDS = int(os.getenv("UPLOAD_JOB_TTL_SECONDS", "3600"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "8000"))

def discover_document_files() -> list[Path]:
    """Find supported user documents inside the dedicated upload directory."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in UPLOAD_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.name.lower() in IGNORED_NAMES:
            continue
        if p.suffix.lower() in SUPPORTED_EXTENSIONS:
            paths.append(p)
    return sorted(paths)


def ingest_documents(paths: list[Path]) -> list[str]:
    """Ingest every discovered document and return their source names."""
    source_names = []
    for path in paths:
        try:
            logger.info("Ensuring document is ingested: %s", path)
            store = ingest_document(str(path))
            if hasattr(store, "client"):
                store.client.close()
            source_names.append(path.name)
        except Exception:
            logger.exception("Could not ingest %s; continuing startup.", path.name)
    return source_names


def _safe_upload_path(filename: str) -> Path:
    name = Path(unquote(filename)).name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Missing filename.")
    if name.lower() in IGNORED_NAMES or Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Use one of: {allowed}")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    candidate = UPLOAD_DIR / name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(2, 1000):
        next_candidate = UPLOAD_DIR / f"{stem}_{index}{suffix}"
        if not next_candidate.exists():
            return next_candidate
    raise HTTPException(status_code=409, detail="Too many files with that name.")


def _set_upload_job(job_id: str, **updates) -> None:
    with UPLOAD_JOBS_LOCK:
        cutoff = time.time() - UPLOAD_JOB_TTL_SECONDS
        expired = [
            key
            for key, value in UPLOAD_JOBS.items()
            if value.get("updated_at", 0) < cutoff
        ]
        for key in expired:
            UPLOAD_JOBS.pop(key, None)
        job = UPLOAD_JOBS.setdefault(job_id, {})
        job.update(updates)
        job["updated_at"] = time.time()


def _run_upload_ingestion(job_id: str, path: Path, force: bool = False) -> None:
    global AVAILABLE_SOURCES

    def progress(stage: str, message: str, percent: int | None = None) -> None:
        _set_upload_job(
            job_id,
            status="running",
            stage=stage,
            message=message,
            progress=percent,
        )

    try:
        progress("queued", f"Starting {path.name}", 1)
        store = ingest_document(str(path), force=force, progress_callback=progress)
        if hasattr(store, "client"):
            store.client.close()
        with SOURCES_LOCK:
            if path.name not in AVAILABLE_SOURCES:
                AVAILABLE_SOURCES = sorted([*AVAILABLE_SOURCES, path.name])
        _set_upload_job(
            job_id,
            status="complete",
            stage="complete",
            message=f"{path.name} is ready",
            progress=100,
            document=path.name,
        )
    except Exception as e:
        logger.exception("Upload ingestion failed for %s", path.name)
        _set_upload_job(
            job_id,
            status="error",
            stage="error",
            message=str(e),
            progress=None,
            document=path.name,
        )


AVAILABLE_SOURCES: list[str] = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    global AVAILABLE_SOURCES
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        logger.error("GOOGLE_API_KEY is not set. Set it in your .env file for embeddings.")
    else:
        logger.info("Using GOOGLE_API_KEY ending in ...%s for embeddings.", google_api_key[-4:])
        logger.info("Configured chat LLM: %s", configured_llm_name())
        logger.info("Discovering and ingesting documents on startup…")
        document_paths = discover_document_files()
        if document_paths:
            AVAILABLE_SOURCES = ingest_documents(document_paths)
            logger.info("Ingested/available sources: %s", ", ".join(AVAILABLE_SOURCES))
        else:
            logger.warning("No documents found to ingest.")
    yield


app = FastAPI(title="DocRAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class ChatRequest(BaseModel):
    conversation_id: int
    query: str
    selected_documents: list[str] | None = None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/documents")
async def api_documents():
    with SOURCES_LOCK:
        return {"documents": list(AVAILABLE_SOURCES)}


@app.get("/api/health")
async def api_health():
    with SOURCES_LOCK:
        document_count = len(AVAILABLE_SOURCES)
    return {
        "status": "ok",
        "documents": document_count,
        "chat_model": configured_llm_name(),
    }


@app.post("/api/documents/upload")
async def api_upload_document(request: Request):
    filename = request.headers.get("x-filename", "")
    path = _safe_upload_path(filename)
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from exc
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    path.write_bytes(body)
    job_id = hashlib.md5(f"{path.name}:{time.time()}".encode()).hexdigest()
    _set_upload_job(
        job_id,
        status="queued",
        stage="queued",
        message=f"Queued {path.name}",
        progress=0,
        document=path.name,
    )
    thread = threading.Thread(
        target=_run_upload_ingestion,
        args=(job_id, path),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "document": path.name}


@app.get("/api/documents/upload/{job_id}")
async def api_upload_status(job_id: str):
    with UPLOAD_JOBS_LOCK:
        job = UPLOAD_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Upload job not found.")
    return dict(job)


@app.delete("/api/documents/{document_name}")
async def api_delete_document(document_name: str):
    global AVAILABLE_SOURCES
    name = Path(unquote(document_name)).name
    path = UPLOAD_DIR / name
    with SOURCES_LOCK:
        available = name in AVAILABLE_SOURCES
    if not available or not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found.")
    source_id = await asyncio.to_thread(file_source_id, str(path))
    await asyncio.to_thread(delete_by_source_id, source_id)
    await asyncio.to_thread(path.unlink)
    await asyncio.to_thread(remove_document_references, name)
    with SOURCES_LOCK:
        AVAILABLE_SOURCES = [source for source in AVAILABLE_SOURCES if source != name]
    return {"ok": True, "document": name}


@app.post("/api/documents/{document_name}/reindex")
async def api_reindex_document(document_name: str):
    name = Path(unquote(document_name)).name
    path = UPLOAD_DIR / name
    with SOURCES_LOCK:
        available = name in AVAILABLE_SOURCES
    if not available or not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found.")
    job_id = hashlib.sha256(f"reindex:{name}:{time.time()}".encode()).hexdigest()
    _set_upload_job(job_id, status="queued", stage="queued", message=f"Queued {name}", progress=0, document=name)
    threading.Thread(target=_run_upload_ingestion, args=(job_id, path, True), daemon=True).start()
    return {"job_id": job_id, "document": name}


@app.get("/api/conversations")
async def api_conversations():
    return {"conversations": get_recent_conversations(limit=50)}


@app.post("/api/conversations")
async def api_create_conversation():
    conv_id = create_conversation(title="New Chat")
    return {"conversation_id": conv_id}


@app.get("/api/conversations/{conversation_id}")
async def api_get_conversation(conversation_id: int):
    if not conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    history = get_conversation_history(conversation_id, limit=100)
    docs = get_conversation_docs(conversation_id)
    return {"history": history, "documents": docs}


@app.delete("/api/conversations/{conversation_id}")
async def api_delete_conversation(conversation_id: int):
    if not conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    delete_conversation(conversation_id)
    return {"ok": True}


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if len(req.query) > MAX_QUERY_CHARS:
        raise HTTPException(status_code=400, detail=f"Query must be at most {MAX_QUERY_CHARS} characters.")

    with SOURCES_LOCK:
        available_sources = list(AVAILABLE_SOURCES)
    return await asyncio.to_thread(_process_chat, req, available_sources)


def _process_chat(req: ChatRequest, available_sources: list[str]) -> dict:
    """Run blocking database, retrieval, embedding, and LLM work off the event loop."""
    conv_id = req.conversation_id
    if not conversation_exists(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    query = req.query.strip()

    history = get_conversation_history(conv_id, limit=1)
    if not history:
        title = (query[:30] + "…") if len(query) > 30 else query
        from src.chat_history.db import get_connection
        conn = get_connection()
        try:
            conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conv_id))
            conn.commit()
        finally:
            conn.close()

    source_names = req.selected_documents if req.selected_documents is not None else available_sources
    invalid_sources = sorted(set(source_names) - set(available_sources))
    if invalid_sources:
        raise HTTPException(status_code=400, detail=f"Unknown document(s): {', '.join(invalid_sources)}")
    if not source_names:
        raise HTTPException(status_code=400, detail="Select or upload at least one document.")
    set_conversation_docs(conv_id, source_names)

    search_query = rewrite_query_with_history(query, conv_id)

    try:
        rag_result = answer_query(search_query, source_names)
    except Exception as e:
        message = str(e)
        if "RESOURCE_EXHAUSTED" in message or "429" in message:
            raise HTTPException(
                status_code=429,
                detail=(
                    "The configured chat LLM quota/rate limit was reached. "
                    "Wait for the reset or switch to another Groq/Mistral key or model."
                ),
            ) from e
        if "503" in message or "UNAVAILABLE" in message or "high demand" in message.lower():
            raise HTTPException(
                status_code=503,
                detail=(
                    "The configured chat LLM is temporarily unavailable. "
                    "Please try again in a minute, or switch the Groq/Mistral model in .env."
                ),
            ) from e
        raise HTTPException(status_code=502, detail=message) from e

    add_message(conv_id, "user", query)
    add_message(conv_id, "assistant", rag_result.answer, sources=rag_result.sources)

    return {"answer": rag_result.answer, "sources": rag_result.sources}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port_env = os.getenv("PORT")
    port = int(port_env or "8001")
    reload_enabled = os.getenv("RELOAD", "").lower() in {"1", "true", "yes"}

    if port_env is None:
        for candidate in range(port, port + 10):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sock.connect_ex((host, candidate)) != 0:
                    port = candidate
                    break

    uvicorn.run("app:app", host=host, port=port, reload=reload_enabled)
