from arc_v2_memory import MemoryManager


memory = MemoryManager()
memory.remember_fact(
    "ARC Memory",
    "uses",
    "SQLite",
    content="ARC Memory uses SQLite as its persistent storage backend.",
    confidence=1.0,
    importance=0.9,
    source_type="project",
)

context = memory.build_context("What storage does ARC Memory use?")
print(context.as_system_message())
