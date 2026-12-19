"""SQLite & PostgreSQL persistence for chat history, smart memories, and stats."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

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
class VipRentalMember:
    """Additional Roblox friend invited onto an active VIP rental."""

    id: int
    rental_id: int
    roblox_username: str
    roblox_user_id: int
    status: str  # active | pending_manual | expired | revoke_failed
    created_at: float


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


@dataclass(frozen=True)
class PeriodStats:
    """Aggregated bot activity statistics over a rolling time window."""

    hours: int
    buyer_messages: int
    ai_replies: int
    active_buyers: int
    new_memories: int
    sales_count: int
    sales_totals: dict[str, float]


@dataclass(frozen=True)
class VipServerRecord:
    """Configured Roblox VIP/private server available for rental."""

    id: int
    name: str
    vip_server_id: int | None
    universe_id: int | None
    invite_link: str
    access_mode: str  # 'link' | 'friend' | 'whitelist'
    max_slots: int
    notes: str
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class VipRentalMember:
    """Additional Roblox friend invited onto an active VIP rental."""

    id: int
    rental_id: int
    roblox_username: str
    roblox_user_id: int
    status: str  # active | pending_manual | expired | revoke_failed
    created_at: float


@dataclass(frozen=True)
class VipOfferRule:
    """Maps a FunPay offer_id to a VIP server and rental duration."""

    offer_id: int
    server_id: int
    offer_title: str
    duration_hours: float
    access_mode: str
    updated_at: float


@dataclass(frozen=True)
class VipRentalRecord:
    """Single FunPay order rental lifecycle with timer and review bonus state."""

    id: int
    order_id: str
    server_id: int
    offer_id: int | None
    buyer_name: str
    buyer_chat_id: str
    roblox_username: str
    roblox_user_id: int | None
    access_mode: str
    duration_hours: float
    started_at: float | None
    expires_at: float | None
    reminded_at: float | None
    review_bonus_granted: bool
    status: str  # waiting_nick | pending_manual | active | expired | revoke_failed | revoked
    last_error: str
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class VipRentalMember:
    """Additional Roblox friend invited onto an active VIP rental."""

    id: int
    rental_id: int
    roblox_username: str
    roblox_user_id: int
    status: str  # active | pending_manual | expired | revoke_failed
    created_at: float


class MemoryStore:
    """Thread-safe SQLite/PostgreSQL store for buyers, chat history, memories, and stats."""

    def __init__(self, db_path: str | Path, database_url: str = "") -> None:
        self.db_path = Path(db_path)
        self.database_url = (database_url or "").strip()
        self.is_postgres = self.database_url.startswith(("postgresql://", "postgres://"))
        self._lock = threading.RLock()
        self._conn: Any = None
        self._connect()
        self._init_schema()

    def _connect(self) -> None:
        if self.is_postgres:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            dsn = self.database_url
            if dsn.startswith("postgres://"):
                dsn = "postgresql://" + dsn[len("postgres://") :]
            self._conn = psycopg2.connect(dsn, cursor_factory=RealDictCursor)
            self._conn.autocommit = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row

    def _prepare_sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_postgres else sql

    def _run(self, fn):
        with self._lock:
            for attempt in range(2):
                try:
                    return fn()
                except Exception as exc:
                    if not self.is_postgres or attempt == 1:
                        try:
                            self._conn.rollback()
                        except Exception:
                            pass
                        raise
                    # Reconnect transparently on dropped PostgreSQL socket
                    import psycopg2

                    if isinstance(exc, (psycopg2.OperationalError, psycopg2.InterfaceError)):
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._connect()
                        continue
                    try:
                        self._conn.rollback()
                    except Exception:
                        pass
                    raise

    def _execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> int:
        prepared = self._prepare_sql(sql)

        def _op() -> int:
            cur = self._conn.cursor()
            cur.execute(prepared, params)
            rowcount = cur.rowcount
            self._conn.commit()
            return rowcount

        return self._run(_op)

    def _insert_returning_id(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> int:
        if self.is_postgres:
            prepared = self._prepare_sql(sql.rstrip().rstrip(";") + " RETURNING id;")

            def _op() -> int:
                cur = self._conn.cursor()
                cur.execute(prepared, params)
                row = cur.fetchone()
                self._conn.commit()
                return int(row["id"])

            return self._run(_op)

        prepared = self._prepare_sql(sql)

        def _op_sqlite() -> int:
            cur = self._conn.cursor()
            cur.execute(prepared, params)
            last_id = int(cur.lastrowid)
            self._conn.commit()
            return last_id

        return self._run(_op_sqlite)

    def _fetchall(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> list[Any]:
        prepared = self._prepare_sql(sql)

        def _op() -> list[Any]:
            cur = self._conn.cursor()
            cur.execute(prepared, params)
            rows = cur.fetchall()
            if self.is_postgres:
                self._conn.commit()
            return list(rows)

        return self._run(_op)

    def _fetchone(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        prepared = self._prepare_sql(sql)

        def _op() -> Any:
            cur = self._conn.cursor()
            cur.execute(prepared, params)
            row = cur.fetchone()
            if self.is_postgres:
                self._conn.commit()
            return row

        return self._run(_op)

    def _init_schema(self) -> None:
        pk_col = "BIGSERIAL PRIMARY KEY" if self.is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        stmts: list[str] = []
        if not self.is_postgres:
            stmts.append("PRAGMA journal_mode=WAL;")

        stmts.extend([
            """
            CREATE TABLE IF NOT EXISTS buyers (
                buyer_key TEXT PRIMARY KEY,
                username TEXT NOT NULL DEFAULT '',
                user_id BIGINT,
                last_chat_id TEXT NOT NULL DEFAULT '',
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            f"""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id {pk_col},
                buyer_key TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                sender_name TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                funpay_msg_id BIGINT,
                created_at DOUBLE PRECISION NOT NULL
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_chat_messages_buyer_created
            ON chat_messages (buyer_key, created_at DESC, id DESC);
            """,
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_messages_funpay_id
            ON chat_messages (funpay_msg_id)
            WHERE funpay_msg_id IS NOT NULL;
            """,
            f"""
            CREATE TABLE IF NOT EXISTS memories (
                id {pk_col},
                scope TEXT NOT NULL CHECK (scope IN ('buyer', 'global')),
                buyer_key TEXT,
                fact_key TEXT NOT NULL,
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                importance INTEGER NOT NULL DEFAULT 3,
                recall_count INTEGER NOT NULL DEFAULT 0,
                last_recalled_at DOUBLE PRECISION,
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_memories_scope_buyer
            ON memories (scope, buyer_key);
            """,
            """
            CREATE TABLE IF NOT EXISTS tg_user_states (
                tg_user_id BIGINT PRIMARY KEY,
                mode TEXT NOT NULL DEFAULT 'gpt',
                model TEXT NOT NULL DEFAULT '',
                custom_prompt TEXT NOT NULL DEFAULT '',
                sim_delay_seconds DOUBLE PRECISION NOT NULL DEFAULT 10.0,
                show_thinking INTEGER NOT NULL DEFAULT 1,
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """,
            f"""
            CREATE TABLE IF NOT EXISTS sales_events (
                id {pk_col},
                order_id TEXT UNIQUE NOT NULL,
                buyer_name TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                total_value DOUBLE PRECISION,
                currency TEXT NOT NULL DEFAULT '₽',
                created_at DOUBLE PRECISION NOT NULL
            );
            """,
            f"""
            CREATE TABLE IF NOT EXISTS vip_servers (
                id {pk_col},
                name TEXT NOT NULL,
                vip_server_id BIGINT,
                universe_id BIGINT,
                invite_link TEXT NOT NULL DEFAULT '',
                access_mode TEXT NOT NULL DEFAULT 'link',
                max_slots INTEGER NOT NULL DEFAULT 50,
                notes TEXT NOT NULL DEFAULT '',
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS vip_offer_rules (
                offer_id BIGINT PRIMARY KEY,
                server_id BIGINT NOT NULL,
                offer_title TEXT NOT NULL DEFAULT '',
                duration_hours DOUBLE PRECISION NOT NULL,
                access_mode TEXT NOT NULL DEFAULT '',
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            f"""
            CREATE TABLE IF NOT EXISTS vip_rentals (
                id {pk_col},
                order_id TEXT UNIQUE NOT NULL,
                server_id BIGINT NOT NULL,
                offer_id BIGINT,
                buyer_name TEXT NOT NULL DEFAULT '',
                buyer_chat_id TEXT NOT NULL DEFAULT '',
                roblox_username TEXT NOT NULL DEFAULT '',
                roblox_user_id BIGINT,
                access_mode TEXT NOT NULL,
                duration_hours DOUBLE PRECISION NOT NULL,
                started_at DOUBLE PRECISION,
                expires_at DOUBLE PRECISION,
                reminded_at DOUBLE PRECISION,
                review_bonus_granted INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                last_error TEXT NOT NULL DEFAULT '',
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_vip_rentals_status_exp
            ON vip_rentals (status, expires_at);
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_vip_rentals_chat
            ON vip_rentals (buyer_chat_id, status);
            """,
            f"""
            CREATE TABLE IF NOT EXISTS vip_rental_members (
                id {pk_col},
                rental_id BIGINT NOT NULL,
                roblox_username TEXT NOT NULL,
                roblox_user_id BIGINT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at DOUBLE PRECISION NOT NULL,
                UNIQUE(rental_id, roblox_user_id)
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_vip_rental_members_rental
            ON vip_rental_members (rental_id);
            """,
        ])

        def _op() -> None:
            cur = self._conn.cursor()
            for stmt in stmts:
                cur.execute(stmt)
            self._conn.commit()

        self._run(_op)

    @staticmethod
    def _row_to_memory(row: Any) -> MemoryRecord:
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
        chat_id: str | None = "",
    ) -> None:
        now = time.time()
        clean_user = str(username or "")
        clean_chat = str(chat_id or "")
        self._execute(
            """
            INSERT INTO buyers (buyer_key, username, user_id, last_chat_id, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(buyer_key) DO UPDATE SET
                username = CASE WHEN excluded.username != '' THEN excluded.username ELSE buyers.username END,
                user_id = COALESCE(excluded.user_id, buyers.user_id),
                last_chat_id = CASE WHEN excluded.last_chat_id != '' THEN excluded.last_chat_id ELSE buyers.last_chat_id END,
                updated_at = excluded.updated_at;
            """,
            (buyer_key, clean_user, user_id, clean_chat, now),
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
            self._execute(
                """
                INSERT INTO chat_messages (buyer_key, chat_id, role, sender_name, text, funpay_msg_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (buyer_key, chat_id, role, sender_name, text, funpay_msg_id, now),
            )
            return True
        except Exception as exc:
            # Handle duplicate funpay_msg_id across SQLite and PostgreSQL
            if "unique" in str(exc).lower() or isinstance(exc, sqlite3.IntegrityError):
                return False
            raise

    def has_funpay_message(self, funpay_msg_id: int) -> bool:
        row = self._fetchone(
            "SELECT 1 FROM chat_messages WHERE funpay_msg_id = ? LIMIT 1;",
            (funpay_msg_id,),
        )
        return row is not None

    def get_recent_messages(self, buyer_key: str, limit: int = 12) -> list[ChatMessageRecord]:
        rows = list(
            reversed(
                self._fetchall(
                    """
                    SELECT id, buyer_key, chat_id, role, sender_name, text, funpay_msg_id, created_at
                    FROM chat_messages
                    WHERE buyer_key = ?
                    ORDER BY id DESC
                    LIMIT ?;
                    """,
                    (buyer_key, limit),
                )
            )
        )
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
            rows = self._fetchall(
                """
                SELECT * FROM memories
                WHERE scope = 'buyer' AND buyer_key = ?
                ORDER BY importance DESC, updated_at DESC, id DESC;
                """,
                (buyer_key,),
            )
        else:
            rows = self._fetchall(
                """
                SELECT * FROM memories
                WHERE scope = 'global'
                ORDER BY importance DESC, updated_at DESC, id DESC;
                """
            )
        return [self._row_to_memory(r) for r in rows]

    def find_by_fact_key(
        self,
        *,
        scope: MemoryScope,
        buyer_key: str | None,
        fact_key: str,
    ) -> MemoryRecord | None:
        if scope == "buyer":
            row = self._fetchone(
                "SELECT * FROM memories WHERE scope = 'buyer' AND buyer_key = ? AND fact_key = ? LIMIT 1;",
                (buyer_key, fact_key),
            )
        else:
            row = self._fetchone(
                "SELECT * FROM memories WHERE scope = 'global' AND fact_key = ? LIMIT 1;",
                (fact_key,),
            )
        return self._row_to_memory(row) if row else None

    def get_memory(self, memory_id: int) -> MemoryRecord | None:
        row = self._fetchone("SELECT * FROM memories WHERE id = ? LIMIT 1;", (memory_id,))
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
        mem_id = self._insert_returning_id(
            """
            INSERT INTO memories (scope, buyer_key, fact_key, content, tags_json, importance, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (scope, normalized_buyer, fact_key.strip(), content.strip(), tags_json, clamped_importance, now, now),
        )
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
        self._execute(
            """
            UPDATE memories
            SET fact_key = ?, content = ?, tags_json = ?, importance = ?, updated_at = ?
            WHERE id = ?;
            """,
            (new_fact_key, new_content, new_tags, new_importance, now, memory_id),
        )
        return self.get_memory(memory_id)

    def delete_memory(self, memory_id: int) -> bool:
        return self._execute("DELETE FROM memories WHERE id = ?;", (memory_id,)) > 0

    def purge_memories_by_substrings(self, phrases: tuple[str, ...]) -> int:
        """Delete outdated memories whose content matches any deprecated substring (case-insensitive)."""
        needles = tuple(p.strip().lower() for p in phrases if p.strip())
        if not needles:
            return 0
        rows = self._fetchall("SELECT id, content FROM memories;")
        deleted = 0
        for row in rows:
            low = str(row["content"] or "").lower()
            if any(n in low for n in needles):
                if self.delete_memory(int(row["id"])):
                    deleted += 1
        return deleted

    def clear_buyer_memories(self, buyer_key: str) -> int:
        return self._execute(
            "DELETE FROM memories WHERE scope = 'buyer' AND buyer_key = ?;",
            (buyer_key,),
        )

    def clear_chat_messages(self, buyer_key: str) -> int:
        return self._execute("DELETE FROM chat_messages WHERE buyer_key = ?;", (buyer_key,))

    def get_tg_state(
        self,
        tg_user_id: int,
        *,
        default_model: str = "",
        default_sim_delay: float = 10.0,
    ) -> TgUserState:
        row = self._fetchone(
            "SELECT * FROM tg_user_states WHERE tg_user_id = ? LIMIT 1;",
            (tg_user_id,),
        )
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
        self._execute(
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
        self._execute(
            f"""
            UPDATE memories
            SET recall_count = recall_count + 1, last_recalled_at = ?
            WHERE id IN ({placeholders});
            """,
            [now, *memory_ids],
        )

    def get_setting(self, key: str, default: str = "") -> str:
        row = self._fetchone("SELECT value FROM app_settings WHERE key = ? LIMIT 1;", (key,))
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        self._execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value;
            """,
            (key, value),
        )

    def list_recent_buyers(self, limit: int = 10) -> list[dict[str, str]]:
        rows = self._fetchall(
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
            for r in rows
        ]

    def get_buyer_loyalty_summary(self, buyer_key: str, buyer_name: str = "") -> tuple[int, str]:
        """Return `(past_orders_count, latest_title)` from sales and VIP rentals."""
        clean_name = (buyer_name or "").strip().lower()
        chat_id = ""
        row_b = self._fetchone("SELECT username, last_chat_id FROM buyers WHERE buyer_key = ? LIMIT 1;", (buyer_key,))
        if row_b:
            if not clean_name and row_b["username"]:
                clean_name = str(row_b["username"]).strip().lower()
            chat_id = str(row_b["last_chat_id"] or "").strip()

        seen_orders: set[str] = set()
        latest_title = ""
        latest_ts = -1.0

        if clean_name:
            s_rows = self._fetchall(
                "SELECT order_id, title, created_at FROM sales_events WHERE LOWER(buyer_name) = ? ORDER BY created_at DESC LIMIT 20;",
                (clean_name,),
            )
            for r in s_rows:
                oid = str(r["order_id"] or "")
                if oid:
                    seen_orders.add(oid)
                ts = float(r["created_at"] or 0.0)
                if ts > latest_ts and r["title"]:
                    latest_ts = ts
                    latest_title = str(r["title"])

        if chat_id or clean_name:
            v_rows = self._fetchall(
                """
                SELECT r.order_id, r.created_at, s.name AS srv_name
                FROM vip_rentals r
                LEFT JOIN vip_servers s ON s.id = r.server_id
                WHERE (? != '' AND r.buyer_chat_id = ?) OR (? != '' AND LOWER(r.buyer_name) = ?)
                ORDER BY r.created_at DESC LIMIT 20;
                """,
                (chat_id, chat_id, clean_name, clean_name),
            )
            for r in v_rows:
                oid = str(r["order_id"] or "")
                if oid:
                    seen_orders.add(oid)
                ts = float(r["created_at"] or 0.0)
                if ts > latest_ts and r["srv_name"]:
                    latest_ts = ts
                    latest_title = f"VIP {r['srv_name']}"

        return len(seen_orders), latest_title

    def record_sale(
        self,
        *,
        order_id: str,
        buyer_name: str,
        title: str,
        total_value: float | None,
        currency: str = "₽",
    ) -> bool:
        """Persist a new FunPay sale for daily stats. Returns False if already recorded."""
        now = time.time()
        try:
            self._execute(
                """
                INSERT INTO sales_events (order_id, buyer_name, title, total_value, currency, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (order_id, buyer_name, title, total_value, currency or "₽", now),
            )
            return True
        except Exception as exc:
            if "unique" in str(exc).lower() or isinstance(exc, sqlite3.IntegrityError):
                return False
            raise

    def list_recent_sales_for_buyer(self, buyer_name: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """List recent FunPay sales matching `buyer_name` (newest first)."""
        clean_name = (buyer_name or "").strip().lower()
        if not clean_name:
            return []
        rows = self._fetchall(
            """
            SELECT order_id, buyer_name, title, total_value, currency, created_at
            FROM sales_events
            WHERE LOWER(buyer_name) = ?
            ORDER BY created_at DESC
            LIMIT ?;
            """,
            (clean_name, max(1, int(limit))),
        )
        return [dict(r) for r in rows]

    def get_period_stats(self, hours: int = 24) -> PeriodStats:
        """Compute FunPay activity and sales summary over the last N hours."""
        since = time.time() - (max(1, hours) * 3600)
        msg_rows = self._fetchall(
            """
            SELECT role, COUNT(*) AS cnt
            FROM chat_messages
            WHERE buyer_key LIKE 'fp_%' AND created_at >= ?
            GROUP BY role;
            """,
            (since,),
        )
        buyer_messages = 0
        ai_replies = 0
        for row in msg_rows:
            if row["role"] == "user":
                buyer_messages = int(row["cnt"])
            elif row["role"] == "assistant":
                ai_replies = int(row["cnt"])

        active_row = self._fetchone(
            """
            SELECT COUNT(DISTINCT buyer_key) AS cnt
            FROM chat_messages
            WHERE buyer_key LIKE 'fp_%' AND created_at >= ?;
            """,
            (since,),
        )
        active_buyers = int(active_row["cnt"]) if active_row else 0

        mem_row = self._fetchone(
            """
            SELECT COUNT(*) AS cnt
            FROM memories
            WHERE (buyer_key LIKE 'fp_%' OR scope = 'global') AND created_at >= ?;
            """,
            (since,),
        )
        new_memories = int(mem_row["cnt"]) if mem_row else 0

        sales_rows = self._fetchall(
            """
            SELECT currency, COUNT(*) AS cnt, COALESCE(SUM(total_value), 0) AS total_sum
            FROM sales_events
            WHERE created_at >= ?
            GROUP BY currency;
            """,
            (since,),
        )
        sales_count = 0
        sales_totals: dict[str, float] = {}
        for row in sales_rows:
            sales_count += int(row["cnt"])
            cur_sym = str(row["currency"] or "₽")
            sales_totals[cur_sym] = round(float(row["total_sum"] or 0.0), 2)

        return PeriodStats(
            hours=hours,
            buyer_messages=buyer_messages,
            ai_replies=ai_replies,
            active_buyers=active_buyers,
            new_memories=new_memories,
            sales_count=sales_count,
            sales_totals=sales_totals,
        )

    # ------------------------------------------------------------------
    # Roblox VIP Servers, Offer Rules & Rentals
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_vip_server(row: Any) -> VipServerRecord:
        return VipServerRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            vip_server_id=int(row["vip_server_id"]) if row["vip_server_id"] is not None else None,
            universe_id=int(row["universe_id"]) if row["universe_id"] is not None else None,
            invite_link=str(row["invite_link"] or ""),
            access_mode=str(row["access_mode"] or "link"),
            max_slots=int(row["max_slots"] or 50),
            notes=str(row["notes"] or ""),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_vip_rule(row: Any) -> VipOfferRule:
        return VipOfferRule(
            offer_id=int(row["offer_id"]),
            server_id=int(row["server_id"]),
            offer_title=str(row["offer_title"] or ""),
            duration_hours=float(row["duration_hours"]),
            access_mode=str(row["access_mode"] or ""),
            updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _row_to_vip_rental(row: Any) -> VipRentalRecord:
        return VipRentalRecord(
            id=int(row["id"]),
            order_id=str(row["order_id"]),
            server_id=int(row["server_id"]),
            offer_id=int(row["offer_id"]) if row["offer_id"] is not None else None,
            buyer_name=str(row["buyer_name"] or ""),
            buyer_chat_id=str(row["buyer_chat_id"] or ""),
            roblox_username=str(row["roblox_username"] or ""),
            roblox_user_id=int(row["roblox_user_id"]) if row["roblox_user_id"] is not None else None,
            access_mode=str(row["access_mode"] or "link"),
            duration_hours=float(row["duration_hours"]),
            started_at=float(row["started_at"]) if row["started_at"] is not None else None,
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
            reminded_at=float(row["reminded_at"]) if row["reminded_at"] is not None else None,
            review_bonus_granted=bool(row["review_bonus_granted"]),
            status=str(row["status"] or "active"),
            last_error=str(row["last_error"] or ""),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def create_or_update_vip_server(
        self,
        *,
        server_id: int | None = None,
        name: str,
        invite_link: str = "",
        vip_server_id: int | None = None,
        universe_id: int | None = None,
        access_mode: str = "link",
        max_slots: int = 50,
        notes: str = "",
    ) -> VipServerRecord:
        now = time.time()
        clean_mode = access_mode if access_mode in {"link", "friend", "whitelist"} else "link"
        if server_id is not None:
            self._execute(
                """
                UPDATE vip_servers
                SET name = ?, vip_server_id = ?, universe_id = ?, invite_link = ?,
                    access_mode = ?, max_slots = ?, notes = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    name.strip(),
                    vip_server_id,
                    universe_id,
                    invite_link.strip(),
                    clean_mode,
                    max(1, int(max_slots)),
                    notes.strip(),
                    now,
                    int(server_id),
                ),
            )
            rec = self.get_vip_server(int(server_id))
            if rec is not None:
                return rec
        new_id = self._insert_returning_id(
            """
            INSERT INTO vip_servers (
                name, vip_server_id, universe_id, invite_link, access_mode, max_slots, notes, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                name.strip(),
                vip_server_id,
                universe_id,
                invite_link.strip(),
                clean_mode,
                max(1, int(max_slots)),
                notes.strip(),
                now,
                now,
            ),
        )
        rec = self.get_vip_server(new_id)
        assert rec is not None
        return rec

    def get_vip_server(self, server_id: int) -> VipServerRecord | None:
        row = self._fetchone("SELECT * FROM vip_servers WHERE id = ?;", (int(server_id),))
        return self._row_to_vip_server(row) if row else None

    def get_vip_server_by_roblox_id(self, vip_server_id: int) -> VipServerRecord | None:
        row = self._fetchone(
            "SELECT * FROM vip_servers WHERE vip_server_id = ? LIMIT 1;",
            (int(vip_server_id),),
        )
        return self._row_to_vip_server(row) if row else None

    def list_vip_servers(self) -> list[VipServerRecord]:
        rows = self._fetchall("SELECT * FROM vip_servers ORDER BY id ASC;")
        return [self._row_to_vip_server(r) for r in rows]

    def delete_vip_server(self, server_id: int) -> bool:
        self._execute("DELETE FROM vip_offer_rules WHERE server_id = ?;", (int(server_id),))
        self._execute("DELETE FROM vip_servers WHERE id = ?;", (int(server_id),))
        return True

    def set_vip_offer_rule(
        self,
        offer_id: int,
        *,
        server_id: int,
        duration_hours: float,
        offer_title: str = "",
        access_mode: str = "",
    ) -> VipOfferRule:
        now = time.time()
        clean_mode = access_mode if access_mode in {"link", "friend", "whitelist"} else ""
        self._execute(
            """
            INSERT INTO vip_offer_rules (offer_id, server_id, offer_title, duration_hours, access_mode, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(offer_id) DO UPDATE SET
                server_id = excluded.server_id,
                offer_title = CASE WHEN excluded.offer_title != '' THEN excluded.offer_title ELSE vip_offer_rules.offer_title END,
                duration_hours = excluded.duration_hours,
                access_mode = excluded.access_mode,
                updated_at = excluded.updated_at;
            """,
            (int(offer_id), int(server_id), offer_title.strip(), max(0.1, float(duration_hours)), clean_mode, now),
        )
        rule = self.get_vip_offer_rule(int(offer_id))
        assert rule is not None
        return rule

    def get_vip_offer_rule(self, offer_id: int) -> VipOfferRule | None:
        row = self._fetchone("SELECT * FROM vip_offer_rules WHERE offer_id = ?;", (int(offer_id),))
        return self._row_to_vip_rule(row) if row else None

    def list_vip_offer_rules(self) -> list[VipOfferRule]:
        rows = self._fetchall("SELECT * FROM vip_offer_rules ORDER BY server_id ASC, duration_hours ASC;")
        return [self._row_to_vip_rule(r) for r in rows]

    def delete_vip_offer_rule(self, offer_id: int) -> bool:
        self._execute("DELETE FROM vip_offer_rules WHERE offer_id = ?;", (int(offer_id),))
        return True

    def create_vip_rental(
        self,
        *,
        order_id: str,
        server_id: int,
        offer_id: int | None,
        buyer_name: str,
        buyer_chat_id: str,
        access_mode: str,
        duration_hours: float,
        status: str,
        started_at: float | None = None,
        expires_at: float | None = None,
        roblox_username: str = "",
        roblox_user_id: int | None = None,
        last_error: str = "",
    ) -> VipRentalRecord | None:
        now = time.time()
        try:
            new_id = self._insert_returning_id(
                """
                INSERT INTO vip_rentals (
                    order_id, server_id, offer_id, buyer_name, buyer_chat_id,
                    roblox_username, roblox_user_id, access_mode, duration_hours,
                    started_at, expires_at, reminded_at, review_bonus_granted,
                    status, last_error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, ?);
                """,
                (
                    order_id,
                    int(server_id),
                    offer_id,
                    buyer_name,
                    buyer_chat_id or "",
                    roblox_username or "",
                    roblox_user_id,
                    access_mode,
                    float(duration_hours),
                    started_at,
                    expires_at,
                    status,
                    last_error,
                    now,
                    now,
                ),
            )
            return self.get_vip_rental_by_id(new_id)
        except Exception as exc:
            if "unique" in str(exc).lower() or isinstance(exc, sqlite3.IntegrityError):
                return None
            raise

    def get_vip_rental_by_id(self, rental_id: int) -> VipRentalRecord | None:
        row = self._fetchone("SELECT * FROM vip_rentals WHERE id = ?;", (int(rental_id),))
        return self._row_to_vip_rental(row) if row else None

    def get_vip_rental_by_order(self, order_id: str) -> VipRentalRecord | None:
        row = self._fetchone("SELECT * FROM vip_rentals WHERE order_id = ?;", (order_id,))
        return self._row_to_vip_rental(row) if row else None

    def get_waiting_nick_rental(self, chat_id: str) -> VipRentalRecord | None:
        row = self._fetchone(
            """
            SELECT * FROM vip_rentals
            WHERE buyer_chat_id = ? AND status = 'waiting_nick'
            ORDER BY id DESC LIMIT 1;
            """,
            (str(chat_id),),
        )
        return self._row_to_vip_rental(row) if row else None

    def list_vip_rentals_by_chat(
        self,
        chat_id: str,
        *,
        statuses: tuple[str, ...] | None = None,
    ) -> list[VipRentalRecord]:
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            rows = self._fetchall(
                f"SELECT * FROM vip_rentals WHERE buyer_chat_id = ? AND status IN ({placeholders}) ORDER BY id ASC;",
                (str(chat_id), *statuses),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM vip_rentals WHERE buyer_chat_id = ? ORDER BY id ASC;",
                (str(chat_id),),
            )
        return [self._row_to_vip_rental(r) for r in rows]

    def get_active_rental_by_chat(self, chat_id: str) -> VipRentalRecord | None:
        row = self._fetchone(
            """
            SELECT * FROM vip_rentals
            WHERE buyer_chat_id = ? AND status = 'active'
            ORDER BY id DESC LIMIT 1;
            """,
            (str(chat_id),),
        )
        return self._row_to_vip_rental(row) if row else None

    def add_vip_rental_member(
        self,
        rental_id: int,
        roblox_username: str,
        roblox_user_id: int,
        *,
        status: str = "active",
    ) -> VipRentalMember | None:
        now = time.time()
        try:
            new_id = self._insert_returning_id(
                """
                INSERT INTO vip_rental_members (rental_id, roblox_username, roblox_user_id, status, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (int(rental_id), str(roblox_username or ""), int(roblox_user_id), str(status), now),
            )
            row = self._fetchone("SELECT * FROM vip_rental_members WHERE id = ?;", (new_id,))
        except Exception as exc:
            if "unique" in str(exc).lower() or isinstance(exc, sqlite3.IntegrityError):
                row = self._fetchone(
                    "SELECT * FROM vip_rental_members WHERE rental_id = ? AND roblox_user_id = ?;",
                    (int(rental_id), int(roblox_user_id)),
                )
            else:
                raise
        return self._row_to_vip_rental_member(row) if row else None

    def list_vip_rental_members(
        self,
        rental_id: int,
        *,
        statuses: tuple[str, ...] | None = None,
    ) -> list[VipRentalMember]:
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            rows = self._fetchall(
                f"SELECT * FROM vip_rental_members WHERE rental_id = ? AND status IN ({placeholders}) ORDER BY id ASC;",
                (int(rental_id), *statuses),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM vip_rental_members WHERE rental_id = ? ORDER BY id ASC;",
                (int(rental_id),),
            )
        return [self._row_to_vip_rental_member(r) for r in rows]

    def update_vip_rental_member_status(self, member_id: int, status: str) -> None:
        self._execute(
            "UPDATE vip_rental_members SET status = ? WHERE id = ?;",
            (str(status), int(member_id)),
        )

    @staticmethod
    def _row_to_vip_rental_member(row: dict[str, Any]) -> VipRentalMember:
        return VipRentalMember(
            id=int(row["id"]),
            rental_id=int(row["rental_id"]),
            roblox_username=row["roblox_username"],
            roblox_user_id=int(row["roblox_user_id"]),
            status=row["status"],
            created_at=float(row["created_at"]),
        )

    def get_queued_rental_without_nick(self, chat_id: str) -> VipRentalRecord | None:
        row = self._fetchone(
            """
            SELECT * FROM vip_rentals
            WHERE buyer_chat_id = ? AND status = 'queued' AND roblox_user_id IS NULL
            ORDER BY id ASC LIMIT 1;
            """,
            (str(chat_id),),
        )
        return self._row_to_vip_rental(row) if row else None

    def get_server_busy_rental(
        self,
        server_id: int,
        *,
        exclude_chat_id: str = "",
    ) -> VipRentalRecord | None:
        """Return currently occupying rental (`active`/`waiting_nick`/`pending_manual`) for `server_id`."""
        if exclude_chat_id:
            row = self._fetchone(
                """
                SELECT * FROM vip_rentals
                WHERE server_id = ?
                  AND status IN ('active', 'waiting_nick', 'pending_manual')
                  AND buyer_chat_id != ?
                ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, COALESCE(expires_at, 9999999999) DESC, id DESC
                LIMIT 1;
                """,
                (int(server_id), str(exclude_chat_id)),
            )
        else:
            row = self._fetchone(
                """
                SELECT * FROM vip_rentals
                WHERE server_id = ?
                  AND status IN ('active', 'waiting_nick', 'pending_manual')
                ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, COALESCE(expires_at, 9999999999) DESC, id DESC
                LIMIT 1;
                """,
                (int(server_id),),
            )
        return self._row_to_vip_rental(row) if row else None

    def get_next_queued_rental(self, server_id: int) -> VipRentalRecord | None:
        row = self._fetchone(
            """
            SELECT * FROM vip_rentals
            WHERE server_id = ? AND status = 'queued'
            ORDER BY id ASC LIMIT 1;
            """,
            (int(server_id),),
        )
        return self._row_to_vip_rental(row) if row else None

    def list_queued_rentals_for_server(self, server_id: int) -> list[VipRentalRecord]:
        rows = self._fetchall(
            """
            SELECT * FROM vip_rentals
            WHERE server_id = ? AND status = 'queued'
            ORDER BY id ASC;
            """,
            (int(server_id),),
        )
        return [self._row_to_vip_rental(r) for r in rows]

    def list_vip_rentals(
        self,
        *,
        statuses: tuple[str, ...] | None = None,
        limit: int = 50,
    ) -> list[VipRentalRecord]:
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            rows = self._fetchall(
                f"SELECT * FROM vip_rentals WHERE status IN ({placeholders}) ORDER BY id DESC LIMIT ?;",
                (*statuses, int(limit)),
            )
        else:
            rows = self._fetchall(
                "SELECT * FROM vip_rentals ORDER BY id DESC LIMIT ?;",
                (int(limit),),
            )
        return [self._row_to_vip_rental(r) for r in rows]

    def count_active_vip_rentals(self, server_id: int) -> int:
        row = self._fetchone(
            """
            SELECT COUNT(*) AS cnt FROM vip_rentals
            WHERE server_id = ? AND status IN ('active', 'waiting_nick', 'pending_manual');
            """,
            (int(server_id),),
        )
        return int(row["cnt"]) if row else 0

    def update_vip_rental(self, rental_id: int, **fields: Any) -> VipRentalRecord | None:
        allowed = {
            "roblox_username",
            "roblox_user_id",
            "access_mode",
            "started_at",
            "expires_at",
            "reminded_at",
            "review_bonus_granted",
            "status",
            "last_error",
            "buyer_chat_id",
        }
        assignments: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            assignments.append(f"{k} = ?")
            if k == "review_bonus_granted":
                params.append(1 if v else 0)
            else:
                params.append(v)
        if not assignments:
            return self.get_vip_rental_by_id(rental_id)
        assignments.append("updated_at = ?")
        params.append(time.time())
        params.append(int(rental_id))
        self._execute(
            f"UPDATE vip_rentals SET {', '.join(assignments)} WHERE id = ?;",
            tuple(params),
        )
        return self.get_vip_rental_by_id(rental_id)

    def extend_vip_rental(
        self,
        rental_id: int,
        extra_hours: float,
        *,
        mark_review_bonus: bool = False,
    ) -> VipRentalRecord | None:
        rec = self.get_vip_rental_by_id(rental_id)
        if rec is None:
            return None
        now = time.time()
        extra_sec = max(0.0, float(extra_hours) * 3600.0)
        new_duration = rec.duration_hours + max(0.0, float(extra_hours))
        if rec.expires_at is not None:
            new_exp = max(now, rec.expires_at) + extra_sec
            new_started = rec.started_at or now
            new_status = "active" if rec.status in {"active", "expired", "revoke_failed"} else rec.status
        else:
            new_exp = None
            new_started = rec.started_at
            new_status = rec.status

        self._execute(
            """
            UPDATE vip_rentals
            SET duration_hours = ?, started_at = ?, expires_at = ?,
                reminded_at = NULL,
                status = ?,
                review_bonus_granted = CASE WHEN ? = 1 THEN 1 ELSE review_bonus_granted END,
                updated_at = ?
            WHERE id = ?;
            """,
            (
                new_duration,
                new_started,
                new_exp,
                new_status,
                1 if mark_review_bonus else 0,
                now,
                int(rental_id),
            ),
        )
        return self.get_vip_rental_by_id(rental_id)

    def close(self) -> None:
        self._conn.close()
