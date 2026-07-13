import logging

from langchain_core.documents import Document
from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import elements_from_dicts

logger = logging.getLogger(__name__)


def _documents_to_elements(documents: list[Document]):
    """Rebuild Unstructured elements from LangChain Documents.

    The loader flattens each Unstructured element into a Document
    (page_content = element text, metadata = the element's fields). To chunk
    by title we hand those fields back to Unstructured as element dicts.
    """
    dicts = []
    for doc in documents:
        meta = dict(doc.metadata)
        dicts.append(
            {
                "type": meta.pop("category", "Text"),
                "element_id": meta.pop("element_id", None),
                "text": doc.page_content,
                "metadata": meta,
            }
        )
    return elements_from_dicts(dicts)


def chunk_documents(
    documents: list[Document],
    max_characters: int = 2000,
    new_after_n_chars: int = 1600,
    combine_text_under_n_chars: int = 300,
    overlap: int = 200,
) -> list[Document]:
    """Split loaded Documents into chunks grouped by section title.

    Instead of blindly cutting text on a character window, this respects the
    document's structure: elements are grouped under their Title elements, and
    a new chunk is started whenever a new title (section) is reached.
    Metadata (source, page, etc.) is preserved on each chunk.
    """
    elements = _documents_to_elements(documents)
    chunks = chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
        overlap=overlap,
        include_orig_elements=False,
    )

    docs = [
        Document(
            page_content=chunk.text,
            metadata={**chunk.metadata.to_dict(), "category": chunk.category},
        )
        for chunk in chunks
    ]

    logger.info(
        "Chunked %d documents into %d chunks (by_title, max_characters=%d, overlap=%d)",
        len(documents),
        len(docs),
        max_characters,
        overlap,
    )

    return docs


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from src.ingestion.loader import load_document

    docs = load_document("docs/attention.pdf")
    chunks = chunk_documents(docs)
    for index, chunk in enumerate(chunks[:10]):
        print("chunk:", index)
        print("_____________________________________________________")
        print(chunk.page_content[:1000])
        print("_____________________________________________________")
 
