"""Optional embedding-provider adapters. No inference dependency is imported here."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


Vector = Sequence[float]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal interface required by ARC Memory for hybrid retrieval."""

    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class ARCInferenceEmbeddingProvider:
    """Adapter for ``arc_v2_inference_client.InferenceClient``.

    Pass an already-created client so ARC Memory does not own or close the runtime
    connection. The adapter follows the public ``client.embeddings.create`` API.
    """

    def __init__(self, client: Any, *, model_name: str = "arc-runtime-embedding") -> None:
        self._client = client
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    def _request(self, inputs: str | Sequence[str], input_type: str) -> list[list[float]]:
        response = self._client.embeddings.create(inputs, input_type=input_type)
        data = self._field(response, "data")
        if data is None:
            raise TypeError("Embedding response does not expose a 'data' field.")

        indexed: list[tuple[int, list[float]]] = []
        for position, item in enumerate(data):
            vector = self._field(item, "embedding")
            if vector is None:
                raise TypeError("Embedding item does not expose an 'embedding' field.")
            index = self._field(item, "index", position)
            indexed.append((int(index), [float(value) for value in vector]))
        indexed.sort(key=lambda pair: pair[0])
        return [vector for _, vector in indexed]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]:
        if not texts:
            return []
        return self._request(list(texts), "document")

    def embed_query(self, text: str) -> Vector:
        vectors = self._request(text, "query")
        if len(vectors) != 1:
            raise ValueError(f"Expected one query embedding, received {len(vectors)}.")
        return vectors[0]
