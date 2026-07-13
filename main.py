import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.chat_history import (
    add_message,
    get_or_create_today_conversation,
    rewrite_query_with_history,
    set_conversation_docs,
)
from src.retrieval.pipeline import answer_query
from src.storage.vector_store import ingest_document

SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
IGNORED_DOCUMENT_NAMES = {"requirements.txt"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def discover_document_files() -> list[Path]:
    """Find supported user documents inside the dedicated docs directory."""
    root = Path(__file__).resolve().parent / "docs"
    root.mkdir(parents=True, exist_ok=True)
    document_paths = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name.lower() in IGNORED_DOCUMENT_NAMES:
            continue
        if path.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS:
            document_paths.append(path)
    return sorted(document_paths)


def ingest_documents(paths: list[Path]) -> list[str]:
    """Ingest every discovered document and return their source names."""
    source_names = []
    for path in paths:
        logger.info("Ensuring document is ingested: %s", path)
        store = ingest_document(str(path))
        if hasattr(store, "client"):
            store.client.close()
        source_names.append(path.name)
    return source_names


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.getenv("GOOGLE_API_KEY"):
        logger.error("GOOGLE_API_KEY is not set in the environment for embeddings.")
        return

    document_paths = discover_document_files()
    if not document_paths:
        print("No supported documents found to ingest.")
        return

    source_names = ingest_documents(document_paths)
    logger.info("Ingested/available sources: %s", ", ".join(source_names))

    conv_id = get_or_create_today_conversation()
    set_conversation_docs(conv_id, source_names)
    logger.info("Conversation ID: %d", conv_id)

    print("\nReady! Type 'exit' or 'quit' to end the conversation.")
    while True:
        try:
            query = input("\nAsk a question about the document: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("\nExiting chat.")
            break

        search_query = rewrite_query_with_history(query, conv_id)
        if search_query != query:
            logger.info("Retrieving with rewritten query: %r", search_query)

        result = answer_query(search_query, source_names)
        answer = result.answer
        sources = result.sources
        add_message(conv_id, "user", query)
        add_message(conv_id, "assistant", answer, sources=sources)

        print("\n--- Answer ---")
        print(answer)
        print("\n--- Sources Used ---")
        for source in sources:
            page = f" page {source['page']}" if source["page"] is not None else ""
            print(f"- {source['source']}{page} (score {source['score']})")


if __name__ == "__main__":
    main()
