"""SQLite persistence for chat history and ChatGPT-style layered memories."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MemoryScope = Literal["buyer", "global"]


@dataclass(frozen=True)
class MemoryRecord:
    """Single stored long-term memory fact or shop tip."""

    id: int
    scope: MemoryScope
    buyer_key: str | None
    fact_key: str
    content: str
    tags: tuple[str, ...]
    importance: int
    recall_count: int
    last_recalled_at: float | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class ChatMessageRecord:
    """Single persisted chat turn."""

    id: int
    buyer_key: str
    chat_id: str
    role: Literal["user", "assistant"]
    sender_name: str
    text: str
    funpay_msg_id: int | None
    created_at: float


@dataclass(frozen=True)
class TgUserState:
    """Persisted Telegram user preferences for modes, model, and simulator."""

    tg_user_id: int
    mode: str
    model: str
    custom_prompt: str
    sim_delay_seconds: float
    show_thinking: bool
    updated_at: float


class MemoryStore:
    """Thread-safe SQLite store for buyer profiles, chat history, and memories."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS buyers (
                    buyer_key TEXT PRIMARY KEY,
                    username TEXT NOT NULL DEFAULT '',
                    user_id INTEGER,
                    last_chat_id TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer_key TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    sender_name TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    funpay_msg_id INTEGER,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_buyer_created
                ON chat_messages (buyer_key, created_at DESC, id DESC);
                """
            )
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_messages_funpay_id
                ON chat_messages (funpay_msg_id)
                WHERE funpay_msg_id IS NOT NULL;
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL CHECK (scope IN ('buyer', 'global')),
                    buyer_key TEXT,
                    fact_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    importance INTEGER NOT NULL DEFAULT 3,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    last_recalled_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_scope_buyer
                ON memories (scope, buyer_key);
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tg_user_states (
                    tg_user_id INTEGER PRIMARY KEY,
                    mode TEXT NOT NULL DEFAULT 'gpt',
                    model TEXT NOT NULL DEFAULT '',
                    custom_prompt TEXT NOT NULL DEFAULT '',
                    sim_delay_seconds REAL NOT NULL DEFAULT 10.0,
                    show_thinking INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        tags_raw = json.loads(row["tags_json"] or "[]")
        return MemoryRecord(
            id=int(row["id"]),
            scope=row["scope"],
            buyer_key=row["buyer_key"],
            fact_key=row["fact_key"],
            content=row["content"],
            tags=tuple(str(t).strip() for t in tags_raw if str(t).strip()),
            importance=int(row["importance"]),
            recall_count=int(row["recall_count"]),
            last_recalled_at=row["last_recalled_at"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def upsert_buyer(
        self,
        buyer_key: str,
        *,
        username: str = "",
        user_id: int | None = None,
        chat_id: str = "",
    ) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO buyers (buyer_key, username, user_id, last_chat_id, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(buyer_key) DO UPDATE SET
                    username = CASE WHEN excluded.username != '' THEN excluded.username ELSE buyers.username END,
                    user_id = COALESCE(excluded.user_id, buyers.user_id),
                    last_chat_id = CASE WHEN excluded.last_chat_id != '' THEN excluded.last_chat_id ELSE buyers.last_chat_id END,
                    updated_at = excluded.updated_at;
                """,
                (buyer_key, username, user_id, chat_id, now),
            )

    def add_message(
        self,
        *,
        buyer_key: str,
        chat_id: str,
        role: Literal["user", "assistant"],
        text: str,
        sender_name: str = "",
        funpay_msg_id: int | None = None,
    ) -> bool:
        """Persist a chat message. Returns False if funpay_msg_id was already recorded."""
        now = time.time()
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO chat_messages (buyer_key, chat_id, role, sender_name, text, funpay_msg_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (buyer_key, chat_id, role, sender_name, text, funpay_msg_id, now),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def has_funpay_message(self, funpay_msg_id: int) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM chat_messages WHERE funpay_msg_id = ? LIMIT 1;",
            (funpay_msg_id,),
        )
        return cur.fetchone() is not None

    def get_recent_messages(self, buyer_key: str, limit: int = 12) -> list[ChatMessageRecord]:
        cur = self._conn.execute(
            """
            SELECT id, buyer_key, chat_id, role, sender_name, text, funpay_msg_id, created_at
            FROM chat_messages
            WHERE buyer_key = ?
            ORDER BY id DESC
            LIMIT ?;
            """,
            (buyer_key, limit),
        )
        rows = list(reversed(cur.fetchall()))
        return [
            ChatMessageRecord(
                id=int(r["id"]),
                buyer_key=r["buyer_key"],
                chat_id=r["chat_id"],
                role=r["role"],
                sender_name=r["sender_name"],
                text=r["text"],
                funpay_msg_id=r["funpay_msg_id"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def list_memories(
        self,
        *,
        scope: MemoryScope,
        buyer_key: str | None = None,
    ) -> list[MemoryRecord]:
        if scope == "buyer":
            cur = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE scope = 'buyer' AND buyer_key = ?
                ORDER BY importance DESC, updated_at DESC, id DESC;
                """,
                (buyer_key,),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT * FROM memories
                WHERE scope = 'global'
                ORDER BY importance DESC, updated_at DESC, id DESC;
                """
            )
        return [self._row_to_memory(r) for r in cur.fetchall()]

    def find_by_fact_key(
        self,
        *,
        scope: MemoryScope,
        buyer_key: str | None,
        fact_key: str,
    ) -> MemoryRecord | None:
        if scope == "buyer":
            cur = self._conn.execute(
                "SELECT * FROM memories WHERE scope = 'buyer' AND buyer_key = ? AND fact_key = ? LIMIT 1;",
                (buyer_key, fact_key),
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM memories WHERE scope = 'global' AND fact_key = ? LIMIT 1;",
                (fact_key,),
            )
        row = cur.fetchone()
        return self._row_to_memory(row) if row else None

    def get_memory(self, memory_id: int) -> MemoryRecord | None:
        cur = self._conn.execute("SELECT * FROM memories WHERE id = ? LIMIT 1;", (memory_id,))
        row = cur.fetchone()
        return self._row_to_memory(row) if row else None

    def add_memory(
        self,
        *,
        scope: MemoryScope,
        buyer_key: str | None,
        fact_key: str,
        content: str,
        tags: list[str] | tuple[str, ...] = (),
        importance: int = 3,
    ) -> MemoryRecord:
        now = time.time()
        clamped_importance = max(1, min(5, int(importance)))
        normalized_buyer = buyer_key if scope == "buyer" else None
        tags_json = json.dumps([str(t).strip().lower() for t in tags if str(t).strip()], ensure_ascii=False)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO memories (scope, buyer_key, fact_key, content, tags_json, importance, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (scope, normalized_buyer, fact_key.strip(), content.strip(), tags_json, clamped_importance, now, now),
            )
            mem_id = int(cur.lastrowid)
        record = self.get_memory(mem_id)
        assert record is not None
        return record

    def update_memory(
        self,
        memory_id: int,
        *,
        fact_key: str | None = None,
        content: str | None = None,
        tags: list[str] | tuple[str, ...] | None = None,
        importance: int | None = None,
    ) -> MemoryRecord | None:
        existing = self.get_memory(memory_id)
        if existing is None:
            return None
        new_fact_key = fact_key.strip() if fact_key else existing.fact_key
        new_content = content.strip() if content else existing.content
        new_tags = (
            json.dumps([str(t).strip().lower() for t in tags if str(t).strip()], ensure_ascii=False)
            if tags is not None
            else json.dumps(list(existing.tags), ensure_ascii=False)
        )
        new_importance = max(1, min(5, int(importance))) if importance is not None else existing.importance
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                UPDATE memories
                SET fact_key = ?, content = ?, tags_json = ?, importance = ?, updated_at = ?
                WHERE id = ?;
                """,
                (new_fact_key, new_content, new_tags, new_importance, now, memory_id),
            )
        return self.get_memory(memory_id)

    def delete_memory(self, memory_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?;", (memory_id,))
            return cur.rowcount > 0

    def clear_buyer_memories(self, buyer_key: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE scope = 'buyer' AND buyer_key = ?;",
                (buyer_key,),
            )
            return cur.rowcount

    def clear_chat_messages(self, buyer_key: str) -> int:
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM chat_messages WHERE buyer_key = ?;",
                (buyer_key,),
            )
            return cur.rowcount

    def get_tg_state(
        self,
        tg_user_id: int,
        *,
        default_model: str = "",
        default_sim_delay: float = 10.0,
    ) -> TgUserState:
        cur = self._conn.execute(
            "SELECT * FROM tg_user_states WHERE tg_user_id = ? LIMIT 1;",
            (tg_user_id,),
        )
        row = cur.fetchone()
        if row is None:
            return TgUserState(
                tg_user_id=tg_user_id,
                mode="gpt",
                model=default_model,
                custom_prompt="",
                sim_delay_seconds=default_sim_delay,
                show_thinking=True,
                updated_at=time.time(),
            )
        return TgUserState(
            tg_user_id=int(row["tg_user_id"]),
            mode=row["mode"],
            model=row["model"] or default_model,
            custom_prompt=row["custom_prompt"] or "",
            sim_delay_seconds=float(row["sim_delay_seconds"]),
            show_thinking=bool(row["show_thinking"]),
            updated_at=float(row["updated_at"]),
        )

    def upsert_tg_state(
        self,
        tg_user_id: int,
        *,
        mode: str | None = None,
        model: str | None = None,
        custom_prompt: str | None = None,
        sim_delay_seconds: float | None = None,
        show_thinking: bool | None = None,
        default_model: str = "",
        default_sim_delay: float = 10.0,
    ) -> TgUserState:
        current = self.get_tg_state(
            tg_user_id,
            default_model=default_model,
            default_sim_delay=default_sim_delay,
        )
        new_mode = current.mode if mode is None else mode
        new_model = current.model if model is None else model
        new_prompt = current.custom_prompt if custom_prompt is None else custom_prompt
        new_delay = current.sim_delay_seconds if sim_delay_seconds is None else max(0.0, sim_delay_seconds)
        new_thinking = current.show_thinking if show_thinking is None else show_thinking
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tg_user_states (tg_user_id, mode, model, custom_prompt, sim_delay_seconds, show_thinking, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tg_user_id) DO UPDATE SET
                    mode = excluded.mode,
                    model = excluded.model,
                    custom_prompt = excluded.custom_prompt,
                    sim_delay_seconds = excluded.sim_delay_seconds,
                    show_thinking = excluded.show_thinking,
                    updated_at = excluded.updated_at;
                """,
                (tg_user_id, new_mode, new_model, new_prompt, new_delay, int(new_thinking), now),
            )
        return self.get_tg_state(tg_user_id, default_model=default_model, default_sim_delay=default_sim_delay)

    def mark_recalled(self, memory_ids: list[int]) -> None:
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in memory_ids)
        with self._conn:
            self._conn.execute(
                f"""
                UPDATE memories
                SET recall_count = recall_count + 1, last_recalled_at = ?
                WHERE id IN ({placeholders});
                """,
                [now, *memory_ids],
            )

    def get_setting(self, key: str, default: str = "") -> str:
        cur = self._conn.execute("SELECT value FROM app_settings WHERE key = ? LIMIT 1;", (key,))
        row = cur.fetchone()
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                """,
                (key, value),
            )

    def list_recent_buyers(self, limit: int = 10) -> list[dict[str, str]]:
        cur = self._conn.execute(
            """
            SELECT buyer_key, username, last_chat_id
            FROM buyers
            ORDER BY updated_at DESC
            LIMIT ?;
            """,
            (limit,),
        )
        return [
            {
                "buyer_key": r["buyer_key"],
                "username": r["username"],
                "last_chat_id": r["last_chat_id"],
            }
            for r in cur.fetchall()
        ]

    def close(self) -> None:
        self._conn.close()
