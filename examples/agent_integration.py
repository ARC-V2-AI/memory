"""Minimal per-turn integration with the ARC inference client."""

from arc_v2_inference_client import InferenceClient
from arc_v2_memory import MemoryManager


memory = MemoryManager()
history: list[dict[str, str]] = []

with InferenceClient("http://127.0.0.1:7842") as client:
    while True:
        user_text = input("You: ").strip()
        if user_text.casefold() in {"exit", "quit"}:
            break
        if not user_text:
            continue

        # Identity and trusted directives are always included. Knowledge is selected
        # for this turn instead of permanently appending every memory to history.
        context = memory.build_context(user_text)
        messages = [
            {"role": "system", "content": context.as_system_message()},
            *history,
            {"role": "user", "content": user_text},
        ]
        response = client.chat.create(messages, max_output_tokens=512)
        answer = response.text
        print(f"ARC: {answer}")

        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])

        # Memory extraction is intentionally explicit. An agent-side extractor can
        # produce MemoryDraft objects and call memory.ingest(...) after this turn.
