import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_unstructured import UnstructuredLoader

load_dotenv(override=True)

logger = logging.getLogger(__name__)


def load_document(file_path: str, use_api: bool = True) -> list[Document]:
    """Load and partition a document via Unstructured.

    Returns a list of LangChain Documents (one per partitioned element).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"No file at: {file_path}")
    logger.info("Loading document: %s", path)

    api_key = os.getenv("UNSTRUCTURED_API_KEY")
    api_url = os.getenv("UNSTRUCTURED_URL")
    if use_api and not api_key:
        raise ValueError("UNSTRUCTURED_API_KEY is not set in .env")

    loader = UnstructuredLoader(
        str(path),
        partition_via_api=use_api,
        api_key=api_key,
        url=api_url,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image", "Table"],
        extract_image_block_to_payload=True,
    )

    try:
        data = loader.load()
    except Exception as e:
        raise RuntimeError(f"Failed to partition {file_path}: {e}") from e

    tables = sum(1 for d in data if d.metadata.get("category") == "Table")
    images = sum(1 for d in data if d.metadata.get("image_base64"))
    logger.info(
        "Loaded %d elements from %s (%d tables, %d image payloads)",
        len(data),
        path.name,
        tables,
        images,
    )
    return data


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    docs = load_document("docs/attention.pdf")

    for doc in docs[:6]:
        print(doc.metadata.get("category"), ":", doc.page_content[:300])
        print("---")

    for doc in docs:
        if doc.metadata.get("category") == "Table":
            print("\n=== first TABLE (text_as_html) ===")
            print(doc.metadata.get("text_as_html", "<no html>")[:800])
            break

    for doc in docs:
        if doc.metadata.get("image_base64"):
            print("\n=== first IMAGE payload ===")
            print("mime:", doc.metadata.get("image_mime_type"))
            print("base64 length:", len(doc.metadata["image_base64"]))
            break
