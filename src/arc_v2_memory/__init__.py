"""ARC V2 persistent identity and memory layer."""

from .embeddings import ARCInferenceEmbeddingProvider, EmbeddingProvider
from .manager import MemoryContext, MemoryDraft, MemoryManager
from .service_client import MemoryServiceClient

# Backwards-friendly public name for applications that prefer ``Memory``.
Memory = MemoryManager

__all__ = [
    "ARCInferenceEmbeddingProvider",
    "EmbeddingProvider",
    "Memory",
    "MemoryContext",
    "MemoryDraft",
    "MemoryManager",
    "MemoryServiceClient",
]
