# api/store.py
# 会话与消息的 SQLite 存储：全项目唯一的记忆来源。
# 终端入口（main.py）与 HTTP 入口（api/）共用这张表，进程重启后历史还在。

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id   TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (thread_id) REFERENCES sessions(thread_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id, id);
"""

ROLES = ("human", "ai")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MessageStore:
    """极简消息存储：一次会话 = 一串 human/ai 消息。

    每次操作单开连接，避免 FastAPI 多线程共享同一个 sqlite3 连接（默认不允许跨线程）。
    """

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        # WAL 让读写并发更友好；外键约束用于级联删会话
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------- 会话 ----------

    def ensure_session(self, thread_id: str) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions(thread_id, created_at, updated_at) VALUES (?, ?, ?)",
                (thread_id, now, now),
            )

    def touch_session(self, thread_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE thread_id = ?",
                (_now(), thread_id),
            )

    def list_sessions(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.thread_id, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.thread_id = s.thread_id) AS message_count
                FROM sessions s
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, thread_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM sessions WHERE thread_id = ?", (thread_id,))
            # 显式删消息，兼容未开启外键约束的旧库
            conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            return cursor.rowcount > 0

    # ---------- 消息 ----------

    def append(self, thread_id: str, role: str, content: str) -> None:
        if role not in ROLES:
            raise ValueError(f"role 只能是 {ROLES}，收到：{role}")

        self.ensure_session(thread_id)

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages(thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (thread_id, role, content, _now()),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE thread_id = ?",
                (_now(), thread_id),
            )

    def history(self, thread_id: str, limit: int = 40) -> list[dict]:
        """返回最近 limit 条消息（按时间正序），用于拼进模型上下文。"""

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM (
                    SELECT role, content, id FROM messages
                    WHERE thread_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (thread_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def messages(self, thread_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role, content, created_at FROM messages WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
