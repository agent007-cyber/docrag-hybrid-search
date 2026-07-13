import json
import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from src.llm_client import call_llm, configured_llm_name

logger = logging.getLogger(__name__)

DB_PATH = Path(
    os.getenv("CHAT_DB_PATH") or Path(__file__).resolve().parents[2] / "chat_history.db"
)
ENABLE_QUERY_REWRITE = os.getenv("ENABLE_QUERY_REWRITE", "auto").lower()


def _looks_context_dependent(query: str) -> bool:
    """Cheap heuristic so follow-up rewriting only calls the LLM when useful."""
    q = f" {query.strip().lower()} "
    if len(query.split()) <= 5:
        return True
    markers = (
        " it ",
        " this ",
        " that ",
        " they ",
        " them ",
        " those ",
        " these ",
        " he ",
        " she ",
        " their ",
        " its ",
        " above ",
        " earlier ",
        " same ",
        " previous ",
    )
    return any(marker in q for marker in markers)


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _ensure_tables(conn)
    return conn


def _ensure_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT    NOT NULL DEFAULT 'New Chat',
            created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS conversation_docs (
            conversation_id INTEGER NOT NULL,
            doc_name        TEXT    NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
            PRIMARY KEY (conversation_id, doc_name)
        );
        CREATE TABLE IF NOT EXISTS messages (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            role            TEXT    NOT NULL CHECK(role IN ('user','assistant')),
            content         TEXT    NOT NULL,
            sources         TEXT,
            created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
        );
    """)
    conn.commit()


def create_conversation(title: str = "New Chat") -> int:
    conn = get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO conversations (title) VALUES (?)", (title,)
        )
        conn.commit()
        conversation_id = cur.lastrowid
        logger.info("Created conversation %d", conversation_id)
        return conversation_id
    finally:
        conn.close()


def get_or_create_today_conversation() -> int:
    today = datetime.now().strftime("%Y-%m-%d")
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id FROM conversations WHERE date(created_at) = ? ORDER BY id DESC LIMIT 1",
            (today,),
        ).fetchone()
        if row:
            return row["id"]
        cur = conn.execute("INSERT INTO conversations (title) VALUES (?)", (f"Chat {today}",))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_message(
    conversation_id: int,
    role: str,
    content: str,
    sources: list[dict] | None = None,
):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(sources) if sources else None),
        )
        conn.commit()
        logger.debug("Added %s message to conversation %d", role, conversation_id)
    finally:
        conn.close()


def get_conversation_history(
    conversation_id: int,
    limit: int = 20,
) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT role, content, sources, created_at
               FROM messages
               WHERE conversation_id = ?
               ORDER BY id DESC
               LIMIT ?""",
            (conversation_id, limit),
        ).fetchall()
        rows = list(reversed(rows))
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources"]) if r["sources"] else None,
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def conversation_exists(conversation_id: int) -> bool:
    conn = get_connection()
    try:
        row = conn.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return row is not None
    finally:
        conn.close()


def remove_document_references(doc_name: str) -> None:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM conversation_docs WHERE doc_name = ?", (doc_name,))
        conn.commit()
    finally:
        conn.close()


def get_recent_conversations(limit: int = 10) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT c.id, c.title, c.created_at,
                      (SELECT content FROM messages WHERE conversation_id = c.id AND role = 'user' ORDER BY id ASC LIMIT 1) AS first_question
               FROM conversations c
               ORDER BY c.created_at DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_conversation(conversation_id: int):
    conn = get_connection()
    try:
        conn.execute("DELETE FROM conversation_docs WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        conn.commit()
        logger.info("Deleted conversation %d", conversation_id)
    finally:
        conn.close()


def set_conversation_docs(conversation_id: int, doc_names: list[str]):
    conn = get_connection()
    try:
        conn.execute("DELETE FROM conversation_docs WHERE conversation_id = ?", (conversation_id,))
        conn.executemany(
            "INSERT INTO conversation_docs (conversation_id, doc_name) VALUES (?, ?)",
            [(conversation_id, name) for name in set(doc_names)],
        )
        conn.commit()
        logger.debug("Set docs for conversation %d: %s", conversation_id, doc_names)
    finally:
        conn.close()


def get_conversation_docs(conversation_id: int) -> list[str]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT doc_name FROM conversation_docs WHERE conversation_id = ? ORDER BY doc_name",
            (conversation_id,),
        ).fetchall()
        return [r["doc_name"] for r in rows]
    finally:
        conn.close()


def add_conversation_doc(conversation_id: int, doc_name: str):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO conversation_docs (conversation_id, doc_name) VALUES (?, ?)",
            (conversation_id, doc_name),
        )
        conn.commit()
    finally:
        conn.close()


def remove_conversation_doc(conversation_id: int, doc_name: str):
    conn = get_connection()
    try:
        conn.execute(
            "DELETE FROM conversation_docs WHERE conversation_id = ? AND doc_name = ?",
            (conversation_id, doc_name),
        )
        conn.commit()
    finally:
        conn.close()


def format_history_for_context(conversation_id: int, max_turns: int = 6) -> str:
    messages = get_conversation_history(conversation_id, limit=max_turns)
    if not messages:
        return ""
    lines = []
    for m in messages:
        prefix = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {m['content']}")
    return "\n".join(lines)


def rewrite_query_with_history(query: str, conversation_id: int, max_turns: int = 4) -> str:
    """Rewrite a follow-up query into a standalone question using recent chat history.

    If there's no history yet (first turn of a conversation), returns the query
    unchanged with zero LLM calls. Otherwise asks the configured chat LLM to fold in whatever
    context the raw query is missing (pronouns, implied subjects, etc.) so
    retrieval sees a self-contained question instead of e.g. "How does it scale?"

    This is deliberately separate from generate_response()'s prompt: retrieval
    needs a clean standalone QUESTION (for embedding + BM25), not an answer.
    """
    history_context = format_history_for_context(conversation_id, max_turns=max_turns)
    if not history_context:
        return query
    if ENABLE_QUERY_REWRITE in {"0", "false", "no", "off"}:
        logger.info("Query rewriting disabled; using original query.")
        return query
    if ENABLE_QUERY_REWRITE == "auto" and not _looks_context_dependent(query):
        logger.info("Query appears standalone; skipping rewrite LLM call.")
        return query
    prompt = f"""Given the conversation history below, rewrite the follow-up question
into a standalone question that makes sense without the history.
Preserve the original intent exactly. If the follow-up question is already
standalone, return it unchanged.
Output ONLY the rewritten question, nothing else.

Conversation history:
{history_context}

Follow-up question: {query}

Standalone question:"""

    try:
        logger.info("Calling %s for query rewrite.", configured_llm_name())
        content = call_llm(prompt, task="query rewrite", temperature=0)
        
        rewritten = content.strip().strip('"').strip()
        logger.info("Rewrote query %r -> %r", query, rewritten)
        return rewritten if rewritten else query
    except Exception as e:
        logger.warning("Query rewrite failed (%s), falling back to original query", e)
        return query


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    conv_id = get_or_create_today_conversation()
    print(f"Using conversation: {conv_id}")
    add_message(conv_id, "user", "What is the attention mechanism?")
    add_message(conv_id, "assistant", "Attention is a mechanism that allows models to focus on relevant parts of the input.", sources=[{"page": 3, "score": 0.95}])
    history = get_conversation_history(conv_id)
    print(f"\n--- history ({len(history)} messages) ---")
    for m in history:
        print(f"  [{m['role']}] {m['content'][:80]}...")

    follow_up = "How does it scale with sequence length?"
    rewritten = rewrite_query_with_history(follow_up, conv_id)
    print("\n--- rewrite test ---")
    print(f"original:  {follow_up!r}")
    print(f"rewritten: {rewritten!r}")

    print("\n--- recent conversations ---")
    for c in get_recent_conversations():
        print(f"  #{c['id']}: {c['title']} ({c['created_at']})")
