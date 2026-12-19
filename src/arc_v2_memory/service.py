"""ARC Service Runner entry point for the persistent memory service."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
from collections.abc import Mapping
from typing import Any

import uvicorn
from arc_service import Service

from .api import create_app
from .embeddings import ARCInferenceEmbeddingProvider
from .manager import MemoryManager

logger = logging.getLogger(__name__)


def _enabled(value: str | None) -> bool:
    return (value or "").strip().casefold() in {"1", "true", "yes", "on"}


def _is_loopback(host: str) -> bool:
    if host.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class MemoryService(Service):
    """ARC-managed HTTP service exposing identity and long-term memory."""

    def __init__(self) -> None:
        super().__init__(
            name="ARC Memory Service",
            version="0.2.0",
            description="Persistent identity, personality, knowledge and experience for ARC V2.",
        )
        self._manager: MemoryManager | None = None
        self._server: uvicorn.Server | None = None
        self._inference_client: Any | None = None
        self._startup_error: str | None = None

    def _environment(self) -> Mapping[str, str]:
        if self.ctx is not None:
            return self.ctx.env
        return os.environ

    def _create_embedding_provider(
        self, env: Mapping[str, str]
    ) -> ARCInferenceEmbeddingProvider | None:
        if not _enabled(env.get("ARC_MEMORY_EMBEDDINGS_ENABLED")):
            return None
        inference_url = env.get("ARC_MEMORY_INFERENCE_URL", "http://127.0.0.1:7842")
        model_name = env.get("ARC_MEMORY_EMBEDDING_MODEL", "arc-runtime-embedding")
        try:
            from arc_v2_inference_client import InferenceClient

            self._inference_client = InferenceClient(inference_url)
            return ARCInferenceEmbeddingProvider(self._inference_client, model_name=model_name)
        except ImportError:
            log = self.ctx.logger if self.ctx is not None else logger
            log.warning(
                "ARC Memory embeddings were requested, but arc-v2-inference-client is not installed; using FTS5 only."
            )
            return None

    async def run(self) -> None:
        env = self._environment()
        host = env.get("ARC_MEMORY_HOST", "127.0.0.1")
        port = int(env.get("ARC_MEMORY_PORT", "7843"))
        if not 1 <= port <= 65535:
            raise ValueError("ARC_MEMORY_PORT must be between 1 and 65535.")
        api_token = env.get("ARC_MEMORY_API_TOKEN") or None
        if not _is_loopback(host) and not api_token:
            raise RuntimeError(
                "Refusing to bind ARC Memory to a non-loopback address without ARC_MEMORY_API_TOKEN."
            )
        db_path = env.get("ARC_MEMORY_DB_PATH") or env.get("ARC_V2_MEMORY") or "~/arc/memory.arc.db"
        namespace = env.get("ARC_MEMORY_NAMESPACE", "default")
        provider = self._create_embedding_provider(env)
        self._manager = MemoryManager(
            db_path,
            namespace=namespace,
            embedding_provider=provider,
        )
        app = create_app(self._manager, api_token=api_token)
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level=env.get("ARC_MEMORY_LOG_LEVEL", "info").casefold(),
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        log = self.ctx.logger if self.ctx is not None else logger
        log.info("Starting ARC Memory on %s:%s using %s", host, port, db_path)
        await self._server.serve()

    async def ready(self) -> tuple[bool, str | None]:
        if self._startup_error:
            return False, self._startup_error
        if self._server is not None and self._server.started:
            return True, None
        return False, "Memory API is starting."

    async def healthy(self) -> tuple[bool, str | None]:
        if self._server is None:
            return False, "Memory API has not started."
        if self._server.force_exit or self._server.should_exit:
            return False, "Memory API is shutting down."
        if not self._server.started:
            return False, "Memory API is not accepting requests."
        try:
            if self._manager is None:
                return False, "Memory database is unavailable."
            self._manager.stats()
        except Exception as error:
            return False, f"Memory database check failed: {error}"
        return True, None

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._inference_client is not None:
            close = getattr(self._inference_client, "close", None)
            if callable(close):
                result = close()
                if asyncio.iscoroutine(result):
                    await result
            self._inference_client = None


# The service runner discovers this subclass from the module.
