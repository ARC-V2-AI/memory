"""Local HTTP API for the ARC Memory Service."""

from __future__ import annotations

import hmac
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .manager import MemoryDraft, MemoryManager

MemoryType = Literal["episodic", "semantic", "procedural", "preference", "observation"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContextRequest(StrictModel):
    query: str
    namespace: str = "default"
    memory_limit: int = Field(default=8, ge=0, le=50)
    max_memory_chars: int = Field(default=7000, ge=0, le=50000)
    first_contact: bool = False
    memory_types: list[MemoryType] | None = None


class RetrieveRequest(StrictModel):
    query: str
    namespace: str = "default"
    limit: int = Field(default=8, ge=1, le=100)
    mode: Literal["any", "all", "phrase"] = "any"
    memory_types: list[MemoryType] | None = None
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class RememberRequest(StrictModel):
    content: str
    memory_type: MemoryType = "observation"
    namespace: str = "default"
    title: str | None = None
    event_type: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    occurred_at: str | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    session_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source_type: str | None = "conversation"
    source_id: str | None = None


class FactRequest(StrictModel):
    subject: str
    predicate: str
    object: str
    content: str | None = None
    namespace: str = "default"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    source_type: str | None = "conversation"
    source_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class EpisodeRequest(StrictModel):
    content: str
    namespace: str = "default"
    event_type: str = "interaction"
    title: str | None = None
    session_id: str | None = None
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source_type: str | None = "conversation"
    source_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class PreferenceRequest(StrictModel):
    subject: str
    preference: str
    namespace: str = "default"
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    source_type: str = "conversation"
    source_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class ProcedureRequest(StrictModel):
    title: str
    instructions: str
    namespace: str = "default"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    source_type: str | None = "conversation"
    source_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class MemoryDraftRequest(StrictModel):
    content: str
    memory_type: MemoryType = "observation"
    title: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    event_type: str | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    source_type: str | None = "conversation"
    source_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class IngestRequest(StrictModel):
    namespace: str = "default"
    embed: bool = True
    drafts: list[MemoryDraftRequest] = Field(min_length=1, max_length=100)


class UpdateMemoryRequest(StrictModel):
    namespace: str = "default"
    title: str | None = None
    content: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    tags: list[str] | None = None
    source_type: str | None = None
    source_id: str | None = None


class PersonaEntryRequest(StrictModel):
    content: str
    priority: int = 50
    enabled: bool = True
    override_protected: bool = False


class DirectiveRequest(StrictModel):
    content: str
    priority: int = 50
    enabled: bool = True


def create_app(memory: MemoryManager, *, api_token: str | None = None) -> FastAPI:
    app = FastAPI(
        title="ARC Memory Service",
        version="0.2.0",
        description="Persistent identity, personality, knowledge and experience for ARC V2.",
    )
    app.state.memory = memory

    @app.middleware("http")
    async def require_token(request: Request, call_next: Any) -> Any:
        if api_token and request.url.path != "/health":
            supplied = request.headers.get("authorization", "")
            expected = f"Bearer {api_token}"
            if not hmac.compare_digest(supplied, expected):
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing bearer token."})
        return await call_next(request)

    def manager() -> MemoryManager:
        return app.state.memory

    def map_error(error: Exception) -> HTTPException:
        if isinstance(error, PermissionError):
            return HTTPException(status_code=403, detail=str(error))
        if isinstance(error, KeyError):
            return HTTPException(status_code=404, detail=str(error))
        if isinstance(error, ValueError):
            return HTTPException(status_code=422, detail=str(error))
        return HTTPException(status_code=500, detail="Memory operation failed.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "memory", "stats": manager().stats()}

    @app.get("/v1/memory/identity")
    def identity() -> dict[str, Any]:
        mem = manager()
        return {
            "identity": mem.identity_prompt(),
            "directives": mem.directive_prompt(),
            "persona_entries": mem.get_persona(),
            "curiosity_seeds": mem.curiosity_seeds(),
        }

    @app.get("/v1/memory/curiosity")
    def curiosity(limit: int = 20) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 100.")
        return {"seeds": manager().curiosity_seeds(limit=limit)}

    @app.post("/v1/memory/context")
    def context(body: ContextRequest) -> dict[str, Any]:
        result = manager().build_context(
            body.query,
            memory_limit=body.memory_limit,
            max_memory_chars=body.max_memory_chars,
            first_contact=body.first_contact,
            memory_types=body.memory_types,
            namespace=body.namespace,
        )
        return {
            "identity": result.identity,
            "directives": result.directives,
            "memories": list(result.memories),
            "system_message": result.as_system_message(),
        }

    @app.post("/v1/memory/retrieve")
    def retrieve(body: RetrieveRequest) -> dict[str, Any]:
        try:
            results = manager().retrieve(
                body.query,
                limit=body.limit,
                mode=body.mode,
                memory_types=body.memory_types,
                min_confidence=body.min_confidence,
                namespace=body.namespace,
            )
        except (ValueError, KeyError) as error:
            raise map_error(error) from error
        return {"results": results, "count": len(results)}

    @app.post("/v1/memory/ingest")
    def ingest(body: IngestRequest) -> dict[str, Any]:
        try:
            drafts = [
                MemoryDraft(**draft.model_dump(exclude={"tags"}), tags=tuple(draft.tags))
                for draft in body.drafts
            ]
            ids = manager().ingest(drafts, embed=body.embed, namespace=body.namespace)
            records = [manager().get_memory(memory_id, namespace=body.namespace) for memory_id in ids]
            return {"ids": ids, "memories": records, "count": len(ids)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.post("/v1/memory/memories")
    def remember(body: RememberRequest) -> dict[str, Any]:
        try:
            fields = body.model_dump(exclude={"namespace"})
            memory_id = manager().remember(**fields, namespace=body.namespace)
            return {"id": memory_id, "memory": manager().get_memory(memory_id, namespace=body.namespace)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.post("/v1/memory/facts")
    def remember_fact(body: FactRequest) -> dict[str, Any]:
        try:
            memory_id = manager().remember_fact(**body.model_dump())
            return {"id": memory_id, "memory": manager().get_memory(memory_id, namespace=body.namespace)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.post("/v1/memory/episodes")
    def remember_episode(body: EpisodeRequest) -> dict[str, Any]:
        try:
            memory_id = manager().remember_episode(**body.model_dump())
            return {"id": memory_id, "memory": manager().get_memory(memory_id, namespace=body.namespace)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.post("/v1/memory/preferences")
    def remember_preference(body: PreferenceRequest) -> dict[str, Any]:
        try:
            memory_id = manager().remember_preference(**body.model_dump())
            return {"id": memory_id, "memory": manager().get_memory(memory_id, namespace=body.namespace)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.post("/v1/memory/procedures")
    def remember_procedure(body: ProcedureRequest) -> dict[str, Any]:
        try:
            memory_id = manager().remember_procedure(
                body.title,
                body.instructions,
                namespace=body.namespace,
                confidence=body.confidence,
                importance=body.importance,
                source_type=body.source_type,
                source_id=body.source_id,
                tags=body.tags,
            )
            return {"id": memory_id, "memory": manager().get_memory(memory_id, namespace=body.namespace)}
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error

    @app.get("/v1/memory/memories")
    def list_memories(
        namespace: str = "default",
        status: Literal["active", "superseded", "archived"] = "active",
        memory_type: MemoryType | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        try:
            results = manager().list_memories(
                namespace=namespace,
                status=status,
                memory_types=[memory_type] if memory_type else None,
                limit=limit,
                offset=offset,
            )
        except ValueError as error:
            raise map_error(error) from error
        return {"results": results, "count": len(results)}

    @app.get("/v1/memory/memories/{memory_id}")
    def get_memory(memory_id: int, namespace: str = "default") -> dict[str, Any]:
        result = manager().get_memory(memory_id, namespace=namespace)
        if result is None:
            raise HTTPException(status_code=404, detail="Memory not found.")
        return result

    @app.patch("/v1/memory/memories/{memory_id}")
    def update_memory(memory_id: int, body: UpdateMemoryRequest) -> dict[str, Any]:
        fields = body.model_dump(exclude={"namespace"}, exclude_unset=True)
        fields = {key: value for key, value in fields.items() if value is not None}
        try:
            manager().update_memory(memory_id, namespace=body.namespace, **fields)
        except (ValueError, KeyError, PermissionError) as error:
            raise map_error(error) from error
        return {"memory": manager().get_memory(memory_id, namespace=body.namespace)}

    @app.post("/v1/memory/memories/{memory_id}/archive")
    def archive_memory(memory_id: int, namespace: str = "default") -> dict[str, Any]:
        if not manager().archive(memory_id, namespace=namespace):
            raise HTTPException(status_code=404, detail="Active memory not found.")
        return {"archived": True, "id": memory_id}

    @app.delete("/v1/memory/memories/{memory_id}")
    def forget_memory(memory_id: int, namespace: str = "default") -> dict[str, Any]:
        if not manager().forget(memory_id, namespace=namespace):
            raise HTTPException(status_code=404, detail="Memory not found.")
        return {"deleted": True, "id": memory_id}

    @app.get("/v1/memory/stats")
    def stats(namespace: str = "default") -> dict[str, Any]:
        return manager().stats(namespace=namespace)

    @app.put("/v1/memory/persona/{category}/{key}")
    def set_persona(category: str, key: str, body: PersonaEntryRequest) -> dict[str, Any]:
        try:
            manager().set_persona_entry(
                category,
                key,
                body.content,
                priority=body.priority,
                enabled=body.enabled,
                override_protected=body.override_protected,
            )
        except (ValueError, PermissionError) as error:
            raise map_error(error) from error
        return {"updated": True, "identity": manager().identity_prompt()}

    @app.put("/v1/memory/directives/{scope}/{key}")
    def set_directive(scope: str, key: str, body: DirectiveRequest) -> dict[str, Any]:
        try:
            manager().set_directive(
                scope, key, body.content, priority=body.priority, enabled=body.enabled
            )
        except ValueError as error:
            raise map_error(error) from error
        return {"updated": True, "directives": manager().directive_prompt()}

    return app
