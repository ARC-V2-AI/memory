from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from arc_v2_memory import MemoryDraft, MemoryManager


class FakeEmbeddings:
    model_name = "fake-v1"

    @staticmethod
    def _vector(text: str) -> list[float]:
        lowered = text.casefold()
        # Tiny deterministic vectors for the test only.
        hardware = float(any(word in lowered for word in ("hardware", "computer", "ram", "memory", "pi")))
        storage = float(any(word in lowered for word in ("sqlite", "database", "storage")))
        sport = float(any(word in lowered for word in ("running", "swimming", "sport")))
        return [hardware, storage, sport, 1.0]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str):
        return self._vector(text)


@pytest.fixture
def memory(tmp_path: Path) -> MemoryManager:
    return MemoryManager(tmp_path / "arc-memory.db")


def test_identity_is_seeded_and_protected(memory: MemoryManager) -> None:
    identity = memory.identity_prompt()
    assert "ARC identity" in identity
    assert "local-first" in identity
    with pytest.raises(PermissionError):
        memory.set_persona_entry("voice", "communication_style", "Changed silently")

    memory.set_persona_entry("trait", "systems_thinker", "Understand system boundaries first.")
    assert "Understand system boundaries first." in memory.identity_prompt()


def test_lexical_retrieval_and_namespace_isolation(memory: MemoryManager) -> None:
    record_id = memory.remember(
        "The Raspberry Pi deployment has 4 GB RAM.",
        memory_type="observation",
        title="Pi hardware",
        importance=0.9,
    )
    results = memory.retrieve("Raspberry Pi RAM")
    assert results
    assert results[0]["id"] == record_id
    assert "lexical" in results[0]["matched_by"]

    memory.remember("A different fact.", namespace="other")
    assert all(item["content"] != "A different fact." for item in memory.retrieve("different"))


def test_fact_updates_supersede_old_value(memory: MemoryManager) -> None:
    first = memory.remember_fact("Desktop", "has_gpu", "RTX 3060", embed=False)
    second = memory.remember_fact("Desktop", "has_gpu", "RTX 4070", embed=False)
    assert first != second
    assert memory.get_memory(first)["status"] == "superseded"
    current = memory.retrieve("Desktop GPU", memory_types=["semantic"])
    assert current[0]["object"] == "RTX 4070"


def test_same_fact_is_deduplicated(memory: MemoryManager) -> None:
    first = memory.remember_fact("ARC", "uses", "SQLite", embed=False)
    second = memory.remember_fact("ARC", "uses", "SQLite", confidence=0.99, embed=False)
    assert first == second
    assert memory.get_memory(first)["confidence"] == pytest.approx(0.99)


def test_context_always_contains_identity_and_relevant_memory(memory: MemoryManager) -> None:
    memory.remember_fact(
        "ARC Memory", "uses", "SQLite",
        content="ARC Memory persists records in SQLite.", embed=False,
    )
    context = memory.build_context("What database stores ARC Memory?")
    rendered = context.as_system_message()
    assert "# ARC identity" in rendered
    assert "# Operating directives" in rendered
    assert "ARC Memory persists records in SQLite." in rendered


def test_archive_and_forget(memory: MemoryManager) -> None:
    record_id = memory.remember("A temporary note about a test.", embed=False)
    assert memory.archive(record_id)
    assert memory.retrieve("temporary note") == []
    assert memory.get_memory(record_id)["status"] == "archived"
    assert memory.forget(record_id)
    assert memory.get_memory(record_id) is None


def test_ingest_structured_drafts(memory: MemoryManager) -> None:
    ids = memory.ingest([
        MemoryDraft(
            memory_type="semantic",
            subject="ARC",
            predicate="has_memory_layer",
            object="ARC Memory",
            content="ARC has a dedicated persistent memory layer.",
            confidence=0.95,
        ),
        MemoryDraft(
            memory_type="episodic",
            title="Test event",
            content="The memory test suite was executed.",
            event_type="test",
        ),
    ], embed=False)
    assert len(ids) == 2
    assert memory.get_memory(ids[0])["memory_type"] == "semantic"
    assert memory.get_memory(ids[1])["memory_type"] == "episodic"


def test_embedding_hybrid_retrieval(tmp_path: Path) -> None:
    memory = MemoryManager(tmp_path / "vectors.db", embedding_provider=FakeEmbeddings())
    memory.remember(
        "The Raspberry Pi has 4 GB of RAM available.",
        memory_type="observation",
        title="Hardware setup",
    )
    results = memory.retrieve("What are the computer hardware constraints?")
    assert results
    assert "vector" in results[0]["matched_by"]


def test_embedding_backfill_after_model_name_change(tmp_path: Path) -> None:
    class FakeV2(FakeEmbeddings):
        model_name = "fake-v2"

    path = tmp_path / "backfill.db"
    first = MemoryManager(path, embedding_provider=FakeEmbeddings())
    first.remember("The Pi has 4 GB RAM.", embed=True)
    second = MemoryManager(path, embedding_provider=FakeV2())
    assert second.index_pending_embeddings() == 1
    with second.store.connection() as conn:
        names = [row[0] for row in conn.execute("SELECT model_name FROM memory_vectors")]
    assert names == ["fake-v2"]


def test_original_database_is_migrated_non_destructively(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
        CREATE TABLE self_model (id INTEGER PRIMARY KEY, key TEXT UNIQUE, content TEXT, priority INTEGER, enabled INTEGER, created_at TEXT);
        CREATE TABLE core_instructions (id INTEGER PRIMARY KEY, key TEXT UNIQUE, content TEXT, priority INTEGER, enabled INTEGER, created_at TEXT);
        CREATE TABLE episodic_memory (id INTEGER PRIMARY KEY, event_type TEXT, title TEXT, content TEXT, occurred_at TEXT, session_id TEXT, importance REAL, confidence REAL, created_at TEXT);
        CREATE TABLE semantic_memory (id INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, content TEXT, confidence REAL, importance REAL, source_type TEXT, source_id INTEGER, created_at TEXT, updated_at TEXT);
        INSERT INTO self_model VALUES (1, 'legacy_identity', 'Legacy ARC self model.', 10, 1, CURRENT_TIMESTAMP);
        INSERT INTO core_instructions VALUES (1, 'legacy_rule', 'Legacy core rule.', 10, 1, CURRENT_TIMESTAMP);
        INSERT INTO episodic_memory VALUES (1, 'event', 'Old event', 'An old event was recorded.', CURRENT_TIMESTAMP, NULL, 0.6, 0.9, CURRENT_TIMESTAMP);
        INSERT INTO semantic_memory VALUES (1, 'ARC', 'uses', 'SQLite', 'ARC uses SQLite.', 0.9, 0.8, 'test', 42, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
        """)

    memory = MemoryManager(path)
    assert any(item["key"] == "legacy_identity" for item in memory.get_persona())
    assert any(item["key"] == "legacy_rule" for item in memory.get_directives())
    assert any(item["content"] == "An old event was recorded." for item in memory.list_memories(memory_types=["episodic"]))
    assert any(item["object"] == "SQLite" for item in memory.list_memories(memory_types=["semantic"]))
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT content FROM episodic_memory WHERE id=1").fetchone()[0] == "An old event was recorded."


def test_compatibility_add_memory(memory: MemoryManager) -> None:
    episode_id = memory.add_memory("episodic_memory", event_type="event", content="A legacy caller added an event.")
    fact_id = memory.add_memory(
        "semantic_memory", subject="ARC", predicate="stores", object="knowledge", content="ARC stores knowledge."
    )
    assert memory.get_memory(episode_id)["memory_type"] == "episodic"
    assert memory.get_memory(fact_id)["memory_type"] == "semantic"


def test_preference_update_supersedes_previous_value(memory: MemoryManager) -> None:
    first = memory.remember_preference("response style", "detailed", embed=False)
    second = memory.remember_preference("response style", "concise", embed=False)
    assert first != second
    assert memory.get_memory(first)["status"] == "superseded"
    current = memory.list_memories(memory_types=["preference"])
    assert len(current) == 1
    assert current[0]["object"] == "concise"


def test_namespace_prevents_cross_access(memory: MemoryManager) -> None:
    other = memory.remember("secret from another namespace", namespace="agent-b", embed=False)
    assert memory.get_memory(other) is None
    assert memory.archive(other) is False
    assert memory.forget(other) is False
    with pytest.raises(KeyError):
        memory.update_memory(other, content="changed")
    assert memory.get_memory(other, namespace="agent-b")["content"] == "secret from another namespace"
    assert memory.forget(other, namespace="agent-b") is True


def test_invalid_fact_scores_are_rejected(memory: MemoryManager) -> None:
    memory.remember_fact("ARC", "uses", "SQLite", embed=False)
    with pytest.raises(ValueError):
        memory.remember_fact("ARC", "uses", "SQLite", confidence=1.5, embed=False)


def test_update_reindexes_and_refreshes_full_text_index(memory: MemoryManager) -> None:
    record_id = memory.remember("Old phrase about an orange bicycle.", embed=False)
    memory.update_memory(record_id, content="New phrase about a blue telescope.")
    assert memory.retrieve("blue telescope")
    assert memory.retrieve("orange bicycle") == []


def test_legacy_search_adapter(memory: MemoryManager) -> None:
    memory.set_directive("core", "test_rule", "Prefer deterministic tests.")
    hits = memory.search("deterministic", tables="core_instructions")
    assert hits
    assert hits[0]["table"] == "core_instructions"
    assert hits[0]["record"]["key"] == "test_rule"


def test_context_contains_fact_relation_and_provenance(memory: MemoryManager) -> None:
    memory.remember_fact(
        "ARC",
        "uses_storage",
        "SQLite",
        content="ARC stores long-term memories in SQLite.",
        source_type="architecture_document",
        embed=False,
    )
    rendered = memory.build_context("Which storage does ARC use?").as_system_message()
    assert "ARC --uses_storage--> SQLite" in rendered
    assert "source=architecture_document" in rendered


def test_validity_window_filters_future_and_expired_records(memory: MemoryManager) -> None:
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    future_id = memory.remember(
        "A future deployment setting should not appear yet.",
        valid_from=(now + timedelta(days=1)).isoformat(),
        embed=False,
    )
    expired_id = memory.remember(
        "An expired deployment setting should not appear.",
        valid_until=(now - timedelta(days=1)).isoformat(),
        embed=False,
    )
    assert memory.get_memory(future_id) is not None
    assert memory.get_memory(expired_id) is not None
    assert memory.retrieve("future deployment setting") == []
    assert memory.retrieve("expired deployment setting") == []


def test_ingest_validates_entire_batch_before_writing(memory: MemoryManager) -> None:
    with pytest.raises(ValueError, match="Semantic drafts require"):
        memory.ingest(
            [
                MemoryDraft(content="A valid first draft."),
                MemoryDraft(
                    memory_type="semantic",
                    content="Invalid semantic draft without a relation.",
                ),
            ],
            embed=False,
        )
    assert memory.list_memories() == []


def test_repeated_fact_refreshes_description_and_search_index(memory: MemoryManager) -> None:
    memory_id = memory.remember_fact(
        "ARC",
        "stores_memories_in",
        "SQLite",
        content="ARC's legacy falcon database was retired.",
        embed=False,
    )
    same_id = memory.remember_fact(
        "ARC",
        "stores_memories_in",
        "SQLite",
        content="ARC's persistent memory database uses SQLite.",
        embed=False,
    )
    assert same_id == memory_id
    assert memory.retrieve("persistent database")
    assert memory.retrieve("falcon") == []
