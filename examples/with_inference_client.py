from arc_v2_inference_client import InferenceClient
from arc_v2_memory import ARCInferenceEmbeddingProvider, MemoryManager


with InferenceClient("http://127.0.0.1:7842") as client:
    embeddings = ARCInferenceEmbeddingProvider(client, model_name="arc-embedding-v1")
    memory = MemoryManager(embedding_provider=embeddings)

    memory.remember_fact(
        "ARC runtime",
        "serves_http_at",
        "127.0.0.1:7842",
        content="The ARC inference runtime exposes its local HTTP API at 127.0.0.1:7842.",
    )

    context = memory.build_context("Where is the ARC inference API available?")
    print(context.as_system_message())
