from __future__ import annotations

import asyncio
from types import SimpleNamespace

from arc_v2_memory.service import MemoryService


class FakeManager:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error

    def stats(self):
        if self.error:
            raise self.error
        return {"active": 1}


def test_memory_service_reports_not_ready_before_server_starts() -> None:
    service = MemoryService()
    service._server = SimpleNamespace(started=False, force_exit=False, should_exit=False)

    assert asyncio.run(service.ready()) == (False, "Memory API is starting.")


def test_memory_service_reports_ready_and_healthy_when_api_is_live() -> None:
    service = MemoryService()
    service._manager = FakeManager()
    service._server = SimpleNamespace(started=True, force_exit=False, should_exit=False)

    assert asyncio.run(service.ready()) == (True, None)
    assert asyncio.run(service.healthy()) == (True, None)


def test_memory_service_health_fails_when_server_is_exiting() -> None:
    service = MemoryService()
    service._manager = FakeManager()
    service._server = SimpleNamespace(started=True, force_exit=False, should_exit=True)

    assert asyncio.run(service.healthy()) == (False, "Memory API is shutting down.")


def test_memory_service_health_reports_database_failure() -> None:
    service = MemoryService()
    service._manager = FakeManager(error=RuntimeError("database unavailable"))
    service._server = SimpleNamespace(started=True, force_exit=False, should_exit=False)

    healthy, reason = asyncio.run(service.healthy())

    assert healthy is False
    assert reason == "Memory database check failed: database unavailable"


def test_memory_service_stop_requests_server_exit_and_closes_client() -> None:
    service = MemoryService()
    server = SimpleNamespace(should_exit=False)
    client = SimpleNamespace(closed=False)

    def close():
        client.closed = True

    client.close = close
    service._server = server
    service._inference_client = client

    asyncio.run(service.stop())

    assert server.should_exit is True
    assert client.closed is True
    assert service._inference_client is None
