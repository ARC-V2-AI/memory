"""Small standard-library HTTP client for a running ARC Memory Service."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class MemoryServiceClient:
    """Synchronous client for ARC Memory's local HTTP API.

    It uses only the Python standard library, so agent applications do not need
    FastAPI or an additional HTTP dependency just to call the service.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:7843",
        *,
        api_token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        request = Request(
            f"{self.base_url}{path}", data=body, headers=headers, method=method.upper()
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ARC Memory API returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Could not reach ARC Memory at {self.base_url}: {error}") from error
        if not raw:
            return {}
        decoded = json.loads(raw.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise TypeError("ARC Memory API returned a non-object JSON response.")
        return decoded

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def identity(self) -> dict[str, Any]:
        return self._request("GET", "/v1/memory/identity")

    def build_context(
        self,
        query: str,
        *,
        namespace: str = "default",
        memory_limit: int = 8,
        max_memory_chars: int = 7000,
        first_contact: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/memory/context",
            {
                "query": query,
                "namespace": namespace,
                "memory_limit": memory_limit,
                "max_memory_chars": max_memory_chars,
                "first_contact": first_contact,
            },
        )

    def retrieve(self, query: str, *, namespace: str = "default", limit: int = 8) -> list[dict[str, Any]]:
        response = self._request(
            "POST", "/v1/memory/retrieve", {"query": query, "namespace": namespace, "limit": limit}
        )
        return list(response.get("results", []))

    def ingest(
        self,
        drafts: list[dict[str, Any]],
        *,
        namespace: str = "default",
        embed: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/memory/ingest",
            {"drafts": drafts, "namespace": namespace, "embed": embed},
        )

    def remember(self, content: str, **fields: Any) -> dict[str, Any]:
        return self._request("POST", "/v1/memory/memories", {"content": content, **fields})

    def remember_fact(self, subject: str, predicate: str, object: str, **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST", "/v1/memory/facts",
            {"subject": subject, "predicate": predicate, "object": object, **fields},
        )

    def remember_episode(self, content: str, **fields: Any) -> dict[str, Any]:
        return self._request("POST", "/v1/memory/episodes", {"content": content, **fields})

    def remember_preference(self, subject: str, preference: str, **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST", "/v1/memory/preferences",
            {"subject": subject, "preference": preference, **fields},
        )

    def remember_procedure(self, title: str, instructions: str, **fields: Any) -> dict[str, Any]:
        return self._request(
            "POST", "/v1/memory/procedures",
            {"title": title, "instructions": instructions, **fields},
        )

    def forget(self, memory_id: int, *, namespace: str = "default") -> dict[str, Any]:
        query = urlencode({"namespace": namespace})
        return self._request("DELETE", f"/v1/memory/memories/{memory_id}?{query}")

    def archive(self, memory_id: int, *, namespace: str = "default") -> dict[str, Any]:
        query = urlencode({"namespace": namespace})
        return self._request(
            "POST", f"/v1/memory/memories/{memory_id}/archive?{query}"
        )

    def stats(self, *, namespace: str = "default") -> dict[str, Any]:
        query = urlencode({"namespace": namespace})
        return self._request("GET", f"/v1/memory/stats?{query}")
