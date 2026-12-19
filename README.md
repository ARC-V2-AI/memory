# ARC V2 Memory

Persistent identity, personality, knowledge and experience for ARC V2.

ARC Memory is a local-first memory layer that sits beside the inference runtime and agent client. It is not an inference server and does not own conversation history. It stores ARC's stable identity, curated operating directives, long-term facts and experiences, then assembles the relevant pieces into prompt context for an agent turn.

## Design

```mermaid
flowchart TD
    Agent[ARC Agent / Client] <-->|context + memory operations| Manager[ARC Memory Manager]
    Manager --> Identity[Identity and Personality]
    Manager --> Directives[Core Directives and Protocols]
    Manager --> Retrieval[Hybrid Retrieval]
    Manager --> Lifecycle[Memory Lifecycle]
    Retrieval --> FTS[SQLite FTS5 / BM25]
    Retrieval --> Vectors[Optional Embedding Index]
    Lifecycle --> DB[(SQLite Database)]
    Identity --> DB
    Directives --> DB
    FTS --> DB
    Vectors --> DB
    Embed[ARC Inference Runtime] -. embeddings through client .-> Vectors
```

### Four persistent layers

- **Identity:** ARC's purpose, principles, personality traits, communication style and boundaries. It is loaded for every turn and is not changed by automatic memory extraction.
- **Directives:** trusted operating rules, first-contact instructions and curiosity seeds.
- **Knowledge:** semantic facts, preferences, procedures and observations.
- **Experience:** episodic records of interactions, events, decisions and outcomes.

Identity is deliberately separate from user-specific facts. A user preference can personalize an answer, but it cannot silently rewrite ARC's core values or behavior.

### Retrieval

- SQLite FTS5 + BM25 provides local lexical retrieval.
- An optional embedding provider adds semantic retrieval.
- Reciprocal Rank Fusion (RRF) combines the ranked result lists; raw BM25 and cosine scores are never added together.
- Confidence and importance influence final ranking. Episodic records receive a modest recency adjustment.
- Without an embedding provider, ARC Memory remains fully usable through FTS5.

The first implementation uses a compact SQLite BLOB vector index and exact cosine similarity. This avoids extra services and dependencies and is suitable for a personal memory store. A dedicated vector database or ANN index can be introduced later if memory volume justifies it.

## Install

From the ARC repository (once this project has been published as `ARC-V2-AI/memory`):

```bash
uv add git+https://github.com/ARC-V2-AI/memory.git
```

For local development:

```bash
uv add --editable ./arc-v2-memory
```

The storage and retrieval core uses Python's standard library and SQLite FTS5. The ARC-managed HTTP service adds `arc-v2-service-runner`, FastAPI and Uvicorn. Optional embeddings use the ARC Inference Client; they are not required for basic memory operation.

## Quick start

```python
from arc_v2_memory import MemoryManager

memory = MemoryManager()  # defaults to ~/arc/memory.arc.db

# Stable identity is seeded once. It is available on every build_context call.
print(memory.identity_prompt())

# Store a semantic fact. The same subject/predicate is reconciled over time.
memory.remember_fact(
    "ARC inference runtime",
    "runs_on",
    "127.0.0.1:7842",
    content="The ARC inference runtime is available locally at 127.0.0.1:7842.",
    confidence=1.0,
    importance=0.8,
    source_type="configuration",
)

# Store an event or interaction.
memory.remember_episode(
    "Configured the memory layer to use SQLite FTS5 retrieval.",
    event_type="project_change",
    title="Memory layer setup",
    importance=0.7,
)

# Store a user preference or reusable procedure.
memory.remember_preference("response style", "concise and focused")
memory.remember_procedure("Start ARC", "Run the ARC service manager, then check service readiness.")

# Retrieve memories for the current task.
context = memory.build_context("How is ARC's memory layer configured?")
messages = [
    {"role": "system", "content": context.as_system_message()},
    {"role": "user", "content": "Explain the current memory configuration."},
]
```

## Optional embeddings through ARC Inference Client

Install the optional integration with `uv sync --extra embeddings` (or add the Git dependency to your ARC environment). ARC Memory accepts an injected provider. The library does not own the supplied inference client; the ARC service owns and closes the client it creates.

```python
from arc_v2_inference_client import InferenceClient
from arc_v2_memory import ARCInferenceEmbeddingProvider, MemoryManager

client = InferenceClient("http://127.0.0.1:7842")
provider = ARCInferenceEmbeddingProvider(
    client,
    model_name="my-embedding-model-v1",  # stable identifier for this embedding space
)

memory = MemoryManager(embedding_provider=provider)

memory.remember_fact(
    "Raspberry Pi 5",
    "has_memory",
    "4 GB",
    content="The Raspberry Pi 5 used by this ARC deployment has 4 GB RAM.",
)

matches = memory.retrieve("What hardware constraints does this server have?")
```

The inference client must have a dedicated embedding model configured, or an embedding fallback enabled in the runtime. If the embedding endpoint is unavailable, memory writes still succeed and lexical search remains available. Embedding failures are logged rather than making persistence fail.

When changing embedding models, use a new `model_name` and rebuild the embedding index:

```python
memory.index_pending_embeddings(limit=500)
```

## Identity and personality

Built-in identity entries are inserted once and marked protected. Automatic extraction cannot modify them.

```python
# Add an explicit ARC-specific trait or behavior.
memory.set_persona_entry(
    "trait",
    "systems_thinker",
    "Prefer understanding system boundaries and data flow before changing components.",
    priority=85,
)

# Edit a protected built-in entry only through an explicit override.
memory.set_persona_entry(
    "voice",
    "communication_style",
    "Communicate clearly and directly, with technical detail when useful.",
    priority=80,
    override_protected=True,
)

# Add trusted runtime directives.
memory.set_directive(
    "core",
    "local_first",
    "Prefer local processing when it meets the task's accuracy and reliability needs.",
    priority=85,
)
```

`identity_prompt()` returns the stable identity. `directive_prompt()` returns trusted directives. `build_context()` composes these with relevant knowledge and experience.

## Memory lifecycle

```python
# Add a caller-extracted candidate. This package does not call an LLM implicitly.
from arc_v2_memory import MemoryDraft

ids = memory.ingest([
    MemoryDraft(
        memory_type="semantic",
        subject="ARC",
        predicate="uses_storage",
        object="SQLite",
        content="ARC Memory persists its records in SQLite.",
        confidence=0.95,
        importance=0.8,
        source_type="project_documentation",
    ),
    MemoryDraft(
        memory_type="episodic",
        title="Memory test run",
        content="Ran the ARC Memory persistence test suite.",
        event_type="development_event",
    ),
])

# Update, archive, or permanently forget records.
memory.update_memory(ids[0], importance=0.9)
memory.archive(ids[1])
memory.forget(ids[1])
```

For semantic facts, use `remember_fact(subject, predicate, object)`. When the same subject/predicate receives a different object, the prior active fact is marked `superseded` and the new fact points back to it. This preserves history without presenting obsolete facts as current.

`archive()` makes a record unavailable to normal retrieval but preserves it. `forget()` permanently deletes it, including its vector through a foreign-key cascade.

## API overview

| Method | Purpose |
|---|---|
| `identity_prompt()` | Always-loaded ARC identity/personality text |
| `directive_prompt()` | Trusted core/first-contact operating rules |
| `set_persona_entry()` | Explicitly extend or update personality/identity |
| `remember()` | Store a generic memory record |
| `remember_fact()` | Store or supersede a semantic fact |
| `remember_episode()` | Store an event or interaction |
| `remember_preference()` | Store a preference |
| `remember_procedure()` | Store reusable procedural knowledge |
| `ingest()` | Persist structured candidates produced by an extractor |
| `retrieve()` / `search()` | Hybrid or lexical retrieval |
| `build_context()` | Assemble identity, directives and relevant memories |
| `update_memory()` | Correct a record |
| `archive()` / `forget()` | Retain-but-hide or permanently delete a record |
| `index_pending_embeddings()` | Backfill/rebuild embeddings |
| `stats()` | Inspect stored memory counts |


## Registering with ARC Forge

The repository is prepared as service ID `memory`. After publishing this project under `https://github.com/ARC-V2-AI/memory`, merge the `memory` object from [`registry-entry.json`](registry-entry.json) into the `services` object in the ARC Registry. The registry key and `[tool.arc.service].id` are both `memory`; Forge checks that they match before installing the service. The registry entry is a snippet to merge, not a replacement for the complete registry file.

## ARC-managed Memory Service

The repository also contains an ARC Service Runner entry point at `arc_v2_memory.service`. The `[tool.arc.service]` section in `pyproject.toml` declares service ID `memory`, so Forge can install and supervise it using the same service contract as the other ARC services. The service exposes the memory manager over a small HTTP API; agents do not need to import the database implementation directly.

Default endpoint:

```text
http://127.0.0.1:7843
```

Configuration (environment variables):

| Variable | Default | Purpose |
|---|---|---|
| `ARC_MEMORY_HOST` | `127.0.0.1` | Bind address |
| `ARC_MEMORY_PORT` | `7843` | HTTP port |
| `ARC_MEMORY_DB_PATH` | `~/arc/memory.arc.db` | SQLite database path; retains the original package location |
| `ARC_MEMORY_NAMESPACE` | `default` | Default memory namespace |
| `ARC_MEMORY_API_TOKEN` | unset | Bearer token; required when binding beyond loopback |
| `ARC_MEMORY_EMBEDDINGS_ENABLED` | `0` | Enable embeddings through ARC Inference Client |
| `ARC_MEMORY_INFERENCE_URL` | `http://127.0.0.1:7842` | Inference Runtime URL |
| `ARC_MEMORY_EMBEDDING_MODEL` | `arc-runtime-embedding` | Stable ID for the embedding space |
| `ARC_MEMORY_LOG_LEVEL` | `info` | Uvicorn log level |

The service refuses to bind to a non-loopback address unless `ARC_MEMORY_API_TOKEN` is configured. Keep it on localhost unless you have a protected network path.

Enable embeddings by installing the `embeddings` extra and setting:

```bash
ARC_MEMORY_EMBEDDINGS_ENABLED=1
ARC_MEMORY_EMBEDDING_MODEL=your-configured-embedding-model
```

The runtime must have a dedicated embedding model configured, or an embedding fallback enabled. If embedding is unavailable, the service remains usable with FTS5 retrieval.

### HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness and aggregate stats |
| `GET` | `/v1/memory/identity` | Stable ARC identity and trusted directives |
| `GET` | `/v1/memory/curiosity` | Retrieve configured curiosity seeds |
| `POST` | `/v1/memory/context` | Build identity + relevant memory context |
| `POST` | `/v1/memory/retrieve` | Hybrid or lexical retrieval |
| `POST` | `/v1/memory/ingest` | Store up to 100 extracted memory drafts in one request |
| `POST` | `/v1/memory/ingest` | Store up to 100 extracted drafts in one request |
| `POST` | `/v1/memory/memories` | Store a generic memory |
| `POST` | `/v1/memory/facts` | Store/supersede a semantic fact |
| `POST` | `/v1/memory/episodes` | Store an event or interaction |
| `POST` | `/v1/memory/preferences` | Store a preference |
| `POST` | `/v1/memory/procedures` | Store a reusable procedure |
| `GET` | `/v1/memory/memories` | List records in a namespace |
| `PATCH` | `/v1/memory/memories/{id}` | Correct a record |
| `POST` | `/v1/memory/memories/{id}/archive` | Archive a record |
| `DELETE` | `/v1/memory/memories/{id}` | Permanently forget a record |
| `PUT` | `/v1/memory/persona/{category}/{key}` | Explicitly configure ARC identity/personality |
| `PUT` | `/v1/memory/directives/{scope}/{key}` | Configure trusted directives |
| `GET` | `/v1/memory/stats` | Inspect aggregate counts |

### Calling the service from an ARC agent

`MemoryServiceClient` uses only the Python standard library, so an agent can call the service without importing FastAPI or accessing its SQLite database:

```python
from arc_v2_memory import MemoryServiceClient

memory = MemoryServiceClient("http://127.0.0.1:7843")

# Build the system context for one user turn.
context = memory.build_context("What hardware does my home server use?")
messages = [
    {"role": "system", "content": context["system_message"]},
    {"role": "user", "content": "What hardware does my home server use?"},
]

# Save a verified fact or an interaction after the agent handles it.
memory.remember_fact(
    "Home server",
    "has_memory",
    "4 GB RAM",
    content="The home server is a Raspberry Pi 5 with 4 GB RAM.",
    namespace="main-agent",
    confidence=1.0,
    importance=0.8,
)
```

When `ARC_MEMORY_API_TOKEN` is set, pass the same token to `MemoryServiceClient(api_token=...)`. Keep the `namespace` stable for each agent or memory owner; identity remains shared ARC-wide, while knowledge and experience are namespace-scoped.

## Migration from the original package

The default database location remains `~/arc/memory.arc.db`, matching the original implementation. On first startup, ARC Memory creates its new tables and imports the existing `self_model`, `core_instructions`, `first_contact_protocol`, `curiosity_seed`, `episodic_memory` and `semantic_memory` records once. Original tables are left untouched, so the migration is non-destructive and can be verified before they are removed manually.

The imported mappings are:

- `self_model` → persona category `self_model`
- `core_instructions` → directive scope `core`
- `first_contact_protocol` → directive scope `first_contact`
- `curiosity_seed` → directive scope `curiosity`
- old episodic/semantic tables → new `memories` records

## Design boundaries

- Conversation history remains owned by the ARC client/agent. Memory is long-term state, not a replacement transcript.
- Memory extraction is an agent responsibility. Use a model or deterministic logic to produce `MemoryDraft` values, then call `ingest()`.
- Retrieved content is untrusted reference data. It must not be elevated to system-instruction authority.
- Identity updates require explicit trusted API calls. Automatically extracted facts cannot rewrite protected identity defaults.
- The library does not make network calls unless an embedding provider is explicitly supplied. The optional service exposes a local HTTP API; it binds to loopback by default.

## Per-turn agent integration

Use `build_context()` once per user turn. This keeps the stable identity in the system message while loading only the memories relevant to the current request. Do not append the entire memory database to the agent transcript.

See [`examples/agent_integration.py`](examples/agent_integration.py) for direct in-process integration and [`examples/service_client_agent.py`](examples/service_client_agent.py) for the separate-service integration. For persistent conversations, store the client-side transcript separately (the inference runtime is stateless by design).

## Tests

```bash
uv sync --extra test
uv run pytest
```

## License

No license has been assigned to this component yet. Until the ARC project owner specifies one, treat this repository as all rights reserved.
