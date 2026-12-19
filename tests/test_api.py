from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from arc_v2_memory import MemoryManager
from arc_v2_memory.api import create_app


def make_client(tmp_path: Path, *, token: str | None = None) -> TestClient:
    memory = MemoryManager(tmp_path / "api-memory.db")
    return TestClient(create_app(memory, api_token=token))


def test_api_health_identity_and_context(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["service"] == "memory"

    identity = client.get("/v1/memory/identity")
    assert identity.status_code == 200
    assert "ARC identity" in identity.json()["identity"]

    context = client.post("/v1/memory/context", json={"query": "local first principles"})
    assert context.status_code == 200
    assert "# ARC identity" in context.json()["system_message"]


def test_api_store_retrieve_and_supersede_fact(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    first = client.post(
        "/v1/memory/facts",
        json={
            "subject": "ARC",
            "predicate": "uses_storage",
            "object": "SQLite v1",
            "content": "ARC initially uses SQLite v1.",
        },
    )
    assert first.status_code == 200
    first_id = first.json()["id"]

    second = client.post(
        "/v1/memory/facts",
        json={
            "subject": "ARC",
            "predicate": "uses_storage",
            "object": "SQLite v2",
            "content": "ARC now uses SQLite v2.",
        },
    )
    assert second.status_code == 200
    assert second.json()["memory"]["supersedes_id"] == first_id

    retrieved = client.post(
        "/v1/memory/retrieve", json={"query": "Which storage does ARC use?", "memory_types": ["semantic"]}
    )
    assert retrieved.status_code == 200
    assert any(item["object"] == "SQLite v2" for item in retrieved.json()["results"])
    assert all(item["object"] != "SQLite v1" for item in retrieved.json()["results"])


def test_api_namespace_isolation_and_delete(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    created = client.post(
        "/v1/memory/memories",
        json={"content": "Private memory for agent A", "namespace": "agent-a"},
    )
    assert created.status_code == 200
    memory_id = created.json()["id"]

    hidden = client.get(f"/v1/memory/memories/{memory_id}", params={"namespace": "agent-b"})
    assert hidden.status_code == 404

    deleted = client.delete(
        f"/v1/memory/memories/{memory_id}", params={"namespace": "agent-a"}
    )
    assert deleted.status_code == 200
    missing = client.get(
        f"/v1/memory/memories/{memory_id}", params={"namespace": "agent-a"}
    )
    assert missing.status_code == 404


def test_api_bearer_auth_protects_everything_except_health(tmp_path: Path) -> None:
    client = make_client(tmp_path, token="test-secret")
    assert client.get("/health").status_code == 200
    assert client.get("/v1/memory/identity").status_code == 401
    assert client.get(
        "/v1/memory/identity", headers={"Authorization": "Bearer test-secret"}
    ).status_code == 200


def test_api_rejects_unknown_request_fields(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/v1/memory/memories",
        json={"content": "This should not be accepted", "unvalidated_sql": "DROP TABLE memories"},
    )
    assert response.status_code == 422


def test_api_batch_ingest_respects_namespace(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post(
        "/v1/memory/ingest",
        json={
            "namespace": "sub-agent",
            "embed": False,
            "drafts": [
                {
                    "memory_type": "semantic",
                    "subject": "ARC",
                    "predicate": "has_memory_service",
                    "object": "yes",
                    "content": "ARC has a dedicated memory service.",
                    "confidence": 0.95,
                    "tags": ["architecture", "memory"],
                },
                {
                    "memory_type": "episodic",
                    "title": "Integration test",
                    "content": "The memory service API batch ingestion was tested.",
                    "event_type": "test",
                },
            ],
        },
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert all(item["namespace"] == "sub-agent" for item in response.json()["memories"])


def test_api_validity_window_fields_are_supported(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    client = make_client(tmp_path)
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    created = client.post(
        "/v1/memory/memories",
        json={
            "content": "A future API memory should be hidden from retrieval.",
            "valid_from": future,
            "namespace": "future-test",
        },
    )
    assert created.status_code == 200
    result = client.post(
        "/v1/memory/retrieve",
        json={"query": "future API memory", "namespace": "future-test"},
    )
    assert result.status_code == 200
    assert result.json()["count"] == 0
