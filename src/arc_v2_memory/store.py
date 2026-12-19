"""SQLite persistence and migration layer for ARC Memory."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS persona_entries (
    id INTEGER PRIMARY KEY,
    category TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    protected INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(category, key)
);
CREATE INDEX IF NOT EXISTS idx_persona_enabled
    ON persona_entries(enabled, priority DESC, category, key);

CREATE TABLE IF NOT EXISTS directives (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(scope, key)
);
CREATE INDEX IF NOT EXISTS idx_directives_enabled
    ON directives(scope, enabled, priority DESC);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    memory_type TEXT NOT NULL CHECK(memory_type IN
        ('episodic', 'semantic', 'procedural', 'preference', 'observation')),
    event_type TEXT,
    title TEXT,
    content TEXT NOT NULL,
    subject TEXT,
    predicate TEXT,
    object TEXT,
    occurred_at TEXT,
    session_id TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 0.8 CHECK(confidence BETWEEN 0.0 AND 1.0),
    importance REAL NOT NULL DEFAULT 0.5 CHECK(importance BETWEEN 0.0 AND 1.0),
    source_type TEXT,
    source_id TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active', 'superseded', 'archived')),
    valid_from TEXT,
    valid_until TEXT,
    supersedes_id INTEGER REFERENCES memories(id) ON DELETE SET NULL,
    dedupe_key TEXT NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(namespace, dedupe_key)
);
CREATE INDEX IF NOT EXISTS idx_memories_namespace_status
    ON memories(namespace, status, memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_subject_predicate
    ON memories(namespace, subject, predicate, status);
CREATE INDEX IF NOT EXISTS idx_memories_importance
    ON memories(namespace, importance DESC, confidence DESC);
CREATE INDEX IF NOT EXISTS idx_memories_occurred
    ON memories(namespace, occurred_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    title, content, subject, predicate, object, tags,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, title, content, subject, predicate, object, tags)
    VALUES (new.id, new.title, new.content, new.subject, new.predicate, new.object, new.tags);
END;
DROP TRIGGER IF EXISTS memories_au;
DROP TRIGGER IF EXISTS memories_ad;
CREATE TRIGGER memories_au AFTER UPDATE ON memories BEGIN
    DELETE FROM memories_fts WHERE rowid=old.id;
    INSERT INTO memories_fts(rowid, title, content, subject, predicate, object, tags)
    VALUES (new.id, new.title, new.content, new.subject, new.predicate, new.object, new.tags);
END;
CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memories_fts WHERE rowid=old.id;
END;

CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    vector BLOB NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_memory_vectors_model ON memory_vectors(model_name);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def stable_hash(*parts: str) -> str:
    normalized = "\x1f".join(" ".join(part.casefold().split()) for part in parts)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class SQLiteStore:
    """Connection-per-operation SQLite store with WAL and legacy import."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        if str(path) == ":memory:":
            raise ValueError("Use a file-backed SQLite path; ARC Memory opens short-lived connections.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 10000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        with sqlite3.connect(self.path, timeout=10.0) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported version {SCHEMA_VERSION}."
                )
            conn.executescript(SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._migrate_legacy_tables()

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        return row is not None

    def _migrate_legacy_tables(self) -> None:
        """Import records created by the original ARC Memory schema once."""
        with self.connection() as conn:
            marker = conn.execute(
                "SELECT value FROM memory_meta WHERE key='legacy_import_v1'"
            ).fetchone()
            if marker is not None:
                return

            legacy_persona = {
                "self_model": "self_model",
            }
            for table, category in legacy_persona.items():
                if not self._table_exists(conn, table):
                    continue
                for row in conn.execute(f"SELECT key, content, priority, enabled FROM {table}"):
                    conn.execute(
                        """INSERT OR IGNORE INTO persona_entries
                           (category, key, content, priority, enabled, protected)
                           VALUES (?, ?, ?, ?, ?, 0)""",
                        (category, row["key"], row["content"], row["priority"], row["enabled"]),
                    )

            directive_tables = {
                "core_instructions": "core",
                "first_contact_protocol": "first_contact",
                "curiosity_seed": "curiosity",
            }
            for table, scope in directive_tables.items():
                if not self._table_exists(conn, table):
                    continue
                for row in conn.execute(f"SELECT key, content, priority, enabled FROM {table}"):
                    conn.execute(
                        """INSERT OR IGNORE INTO directives
                           (scope, key, content, priority, enabled)
                           VALUES (?, ?, ?, ?, ?)""",
                        (scope, row["key"], row["content"], row["priority"], row["enabled"]),
                    )

            for table, memory_type in (("episodic_memory", "episodic"), ("semantic_memory", "semantic")):
                if not self._table_exists(conn, table):
                    continue
                rows = conn.execute(f"SELECT * FROM {table}").fetchall()
                for row in rows:
                    data = dict(row)
                    content = str(data.get("content") or "").strip()
                    if not content:
                        continue
                    title = data.get("title")
                    subject = data.get("subject")
                    predicate = data.get("predicate")
                    obj = data.get("object")
                    event_type = data.get("event_type")
                    dedupe = stable_hash(
                        memory_type,
                        str(title or ""),
                        content,
                        str(subject or ""),
                        str(predicate or ""),
                        str(obj or ""),
                    )
                    conn.execute(
                        """INSERT OR IGNORE INTO memories
                           (namespace, memory_type, event_type, title, content,
                            subject, predicate, object, occurred_at, session_id,
                            confidence, importance, source_type, source_id,
                            dedupe_key, created_at, updated_at)
                           VALUES ('default', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            memory_type,
                            event_type,
                            title,
                            content,
                            subject,
                            predicate,
                            obj,
                            data.get("occurred_at"),
                            data.get("session_id"),
                            float(data.get("confidence", 0.8)),
                            float(data.get("importance", 0.5)),
                            data.get("source_type") or "legacy_import",
                            str(data.get("source_id")) if data.get("source_id") is not None else str(data.get("id")),
                            dedupe,
                            data.get("created_at") or utc_now(),
                            data.get("updated_at") or data.get("created_at") or utc_now(),
                        ),
                    )
            conn.execute(
                "INSERT OR REPLACE INTO memory_meta(key, value) VALUES ('legacy_import_v1', ?)",
                (utc_now(),),
            )

    def rebuild_fts(self) -> None:
        with self.connection() as conn:
            conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')")
