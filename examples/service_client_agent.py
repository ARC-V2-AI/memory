"""Minimal agent loop using ARC Memory as a separate local service."""

from arc_v2_inference_client import InferenceClient
from arc_v2_memory import MemoryServiceClient


memory = MemoryServiceClient("http://127.0.0.1:7843")
namespace = "main-agent"
history: list[dict[str, str]] = []

with InferenceClient("http://127.0.0.1:7842") as inference:
    while True:
        user_text = input("You: ").strip()
        if user_text.casefold() in {"exit", "quit"}:
            break
        if not user_text:
            continue

        # Stable ARC identity is always loaded; only relevant long-term memories
        # are selected for the current request.
        context = memory.build_context(user_text, namespace=namespace)
        messages = [
            {"role": "system", "content": context["system_message"]},
            *history,
            {"role": "user", "content": user_text},
        ]
        response = inference.chat.create(messages, max_output_tokens=512)
        answer = response.text
        print(f"ARC: {answer}")

        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])

        # Memory extraction should select durable information, not blindly store
        # every message. This explicit event record is only an example.
        memory.remember_episode(
            f"User asked: {user_text}\nARC answered: {answer}",
            namespace=namespace,
            event_type="interaction",
            importance=0.2,
            confidence=1.0,
        )
