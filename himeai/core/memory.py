"""SQLite persistence for memories, conversations, and messages."""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..config import database_path

CATEGORIES: dict[str, tuple[str, str]] = {
    "identity": ("Identity", "#ff9ecb"),
    "interest": ("Interest", "#7fd6ff"),
    "hobby": ("Hobby", "#8ee6a8"),
    "preference": ("Preference", "#ffd479"),
    "event": ("Event", "#ff9f7a"),
    "relationship": ("Relationship", "#d8a3ff"),
    "fact": ("Fact", "#a6b8ff"),
}

_ROLE_MAP = {"user": "user", "assistant": "assistant", "system": "system"}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "with", "at",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "have", "has", "had", "i", "me", "my", "mine", "myself", "you", "your",
    "yours", "we", "us", "our", "it", "its", "this", "that", "these", "those", "there",
    "here", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "so",
    "if", "then", "than", "too", "very", "can", "could", "should", "would", "will", "just",
    "about", "into", "over", "after", "before", "again", "not", "no", "yes", "oh", "hey",
    "hi", "hello", "ok", "okay", "like", "really", "some", "any", "all", "also", "up", "out",
    "im", "ive", "id", "ill", "dont", "doesnt", "didnt", "cant", "wont", "isnt", "arent",
    "wasnt", "werent", "thats", "theres", "whats", "lets", "gonna", "wanna", "got", "get",
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(value[:26], fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    lowered = (text or "").lower()
    for run in _CJK_RE.findall(lowered):
        # Single characters plus bigrams give useful matches for CJK text.
        tokens.extend(list(run))
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    for raw in _TOKEN_RE.findall(lowered):
        if raw in _STOPWORDS:
            continue
        if len(raw) == 1 and not raw.isalpha():
            continue
        # Light stemming so "games" matches "game" and "coffee" matches "coffees".
        if len(raw) > 4 and raw.endswith("ies"):
            raw = raw[:-3] + "y"
        elif len(raw) > 3 and raw.endswith("s") and not raw.endswith("ss"):
            raw = raw[:-1]
        tokens.append(raw)
    return tokens


@dataclass
class Memory:
    id: int
    category: str
    key: str
    content: str
    importance: int
    created_at: str
    updated_at: str
    source: str = "auto"


@dataclass
class Message:
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: str


@dataclass
class Conversation:
    id: int
    personality_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0
    preview: str = ""


class MemoryStore:
    """Thread-safe SQLite store shared by the UI and background workers."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or database_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL DEFAULT 'fact',
                key TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 3,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'auto'
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                personality_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
            CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(category, key);
            CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------------ memories
    def add_memory(
        self,
        category: str,
        content: str,
        *,
        key: str = "",
        importance: int = 3,
        source: str = "auto",
    ) -> tuple[Memory, bool]:
        """Insert a memory, or refresh an existing matching one.

        Returns (memory, created). Matching is by (category, key) when a key is
        given, otherwise by case-insensitive content.
        """
        category = category if category in CATEGORIES else "fact"
        content = re.sub(r"\s+", " ", (content or "").strip())[:500]
        if not content:
            raise ValueError("Memory content cannot be empty.")
        key = re.sub(r"[^a-z0-9_]+", "_", (key or "").strip().lower()).strip("_")[:40]
        importance = max(1, min(5, int(importance or 3)))
        ts = now_str()

        with self._lock:
            existing = None
            if key:
                # A key identifies the same fact even if two extractors disagree on its category.
                existing = self.conn.execute(
                    "SELECT * FROM memories WHERE key=? ORDER BY id LIMIT 1",
                    (key,),
                ).fetchone()
            else:
                existing = self.conn.execute(
                    "SELECT * FROM memories WHERE lower(content)=lower(?) ORDER BY id LIMIT 1",
                    (content,),
                ).fetchone()

            if existing is not None:
                new_importance = max(int(existing["importance"]), importance)
                # Keep a specific category when the incoming one is just the generic "fact".
                new_category = existing["category"]
                if existing["category"] == "fact" or category != "fact":
                    new_category = category
                self.conn.execute(
                    "UPDATE memories SET category=?, content=?, importance=?, updated_at=?, source=? WHERE id=?",
                    (new_category, content, new_importance, ts, source, existing["id"]),
                )
                self.conn.commit()
                row = self.conn.execute("SELECT * FROM memories WHERE id=?", (existing["id"],)).fetchone()
                return self._memory(row), False

            cur = self.conn.execute(
                "INSERT INTO memories(category, key, content, importance, created_at, updated_at, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (category, key, content, importance, ts, ts, source),
            )
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM memories WHERE id=?", (cur.lastrowid,)).fetchone()
            return self._memory(row), True

    @staticmethod
    def _memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=int(row["id"]),
            category=row["category"],
            key=row["key"],
            content=row["content"],
            importance=int(row["importance"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            source=row["source"],
        )

    def list_memories(self) -> list[Memory]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC, id DESC"
            ).fetchall()
        return [self._memory(r) for r in rows]

    def get_memory(self, memory_id: int) -> Memory | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return self._memory(row) if row else None

    def update_memory(
        self,
        memory_id: int,
        *,
        category: str | None = None,
        content: str | None = None,
        key: str | None = None,
        importance: int | None = None,
    ) -> Memory | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
            if row is None:
                return None
            new_category = category if category in CATEGORIES else row["category"]
            new_content = re.sub(r"\s+", " ", (content if content is not None else row["content"]).strip())[:500]
            if not new_content:
                raise ValueError("Memory content cannot be empty.")
            new_key = (
                re.sub(r"[^a-z0-9_]+", "_", (key or "").strip().lower()).strip("_")[:40]
                if key is not None
                else row["key"]
            )
            new_importance = max(1, min(5, int(importance if importance is not None else row["importance"])))
            self.conn.execute(
                "UPDATE memories SET category=?, key=?, content=?, importance=?, updated_at=? WHERE id=?",
                (new_category, new_key, new_content, new_importance, now_str(), memory_id),
            )
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return self._memory(row)

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            self.conn.commit()
            return cur.rowcount > 0

    def count_memories(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def search_memories(self, query: str, limit: int = 6) -> list[Memory]:
        """Rank memories by keyword overlap, importance, and recency."""
        if limit <= 0:
            return []
        memories = self.list_memories()
        if not memories:
            return []
        q_tokens = set(tokenize(query))
        now = datetime.now()
        scored: list[tuple[float, Memory]] = []
        for mem in memories:
            m_tokens = set(tokenize(mem.content + " " + mem.key.replace("_", " ")))
            overlap = len(q_tokens & m_tokens)
            score = overlap * 3.0 + mem.importance * 0.45
            # Identity facts (name, nickname) are always useful.
            if mem.category == "identity" and mem.key in ("name", "nickname"):
                score += 1.2
            stamp = parse_time(mem.updated_at)
            if stamp is not None:
                days = max(0.0, (now - stamp).total_seconds() / 86400.0)
                if days < 2:
                    score += 0.5
                elif days < 14:
                    score += 0.25
            scored.append((score, mem))
        scored.sort(key=lambda item: (item[0], item[1].importance, item[1].id), reverse=True)
        return [mem for _, mem in scored[:limit]]

    # ------------------------------------------------------------- conversations
    def create_conversation(self, personality_id: str, title: str = "New chat") -> Conversation:
        ts = now_str()
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO conversations(personality_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (personality_id, title, ts, ts),
            )
            self.conn.commit()
            conv_id = int(cur.lastrowid)
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def get_conversation(self, conversation_id: int) -> Conversation | None:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c WHERE c.id=?
                """,
                (conversation_id,),
            ).fetchone()
        if row is None:
            return None
        return Conversation(
            id=int(row["id"]),
            personality_id=row["personality_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"] or 0),
        )

    def get_latest_conversation(self, personality_id: str | None = None) -> Conversation | None:
        with self._lock:
            if personality_id:
                row = self.conn.execute(
                    "SELECT id FROM conversations WHERE personality_id=? ORDER BY updated_at DESC, id DESC LIMIT 1",
                    (personality_id,),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT id FROM conversations ORDER BY updated_at DESC, id DESC LIMIT 1"
                ).fetchone()
        return self.get_conversation(int(row["id"])) if row else None

    def list_conversations(self) -> list[Conversation]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()
            result: list[Conversation] = []
            for row in rows:
                preview_row = self.conn.execute(
                    "SELECT content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 1",
                    (row["id"],),
                ).fetchone()
                preview = preview_row["content"] if preview_row else ""
                preview = re.sub(r"\s+", " ", preview).strip()
                if len(preview) > 70:
                    preview = preview[:67] + "…"
                result.append(
                    Conversation(
                        id=int(row["id"]),
                        personality_id=row["personality_id"],
                        title=row["title"],
                        created_at=row["created_at"],
                        updated_at=row["updated_at"],
                        message_count=int(row["message_count"] or 0),
                        preview=preview,
                    )
                )
        return result

    def delete_conversation(self, conversation_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
            self.conn.commit()
            return cur.rowcount > 0

    def add_message(self, conversation_id: int, role: str, content: str) -> Message:
        role = _ROLE_MAP.get(role, "assistant")
        content = (content or "").strip()
        if not content:
            raise ValueError("Message content cannot be empty.")
        ts = now_str()
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, ts),
            )
            self.conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, conversation_id))
            if role == "user":
                row = self.conn.execute(
                    "SELECT title FROM conversations WHERE id=?", (conversation_id,)
                ).fetchone()
                if row and row["title"] == "New chat":
                    title = re.sub(r"\s+", " ", content).strip()
                    title = title[:46] + ("…" if len(title) > 46 else "")
                    self.conn.execute(
                        "UPDATE conversations SET title=? WHERE id=?", (title, conversation_id)
                    )
            self.conn.commit()
            msg_id = int(cur.lastrowid)
            row = self.conn.execute("SELECT * FROM messages WHERE id=?", (msg_id,)).fetchone()
        return Message(
            id=int(row["id"]),
            conversation_id=int(row["conversation_id"]),
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )

    def get_messages(self, conversation_id: int) -> list[Message]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        return [
            Message(
                id=int(r["id"]),
                conversation_id=int(r["conversation_id"]),
                role=r["role"],
                content=r["content"],
                created_at=r["created_at"],
            )
            for r in rows
        ]
