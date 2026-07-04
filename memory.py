"""
Minimal in-memory conversation store, keyed by session_id.

Kept intentionally simple (a dict) for this challenge; in production this
would be Redis or a DB table keyed by session_id with a TTL. The interface
(`get_history`, `add_turn`) is small so that swap wouldn't touch main.py.
"""
from collections import defaultdict, deque

MAX_TURNS_PER_SESSION = 6  # keep last N turns to bound prompt size

_store: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_TURNS_PER_SESSION))


def add_turn(session_id: str, question: str, answer: str) -> None:
    _store[session_id].append({"question": question, "answer": answer})


def get_history(session_id: str) -> list[dict]:
    return list(_store[session_id])


def format_history_for_prompt(session_id: str) -> str:
    history = get_history(session_id)
    if not history:
        return ""
    lines = []
    for turn in history:
        lines.append(f"User: {turn['question']}\nAssistant: {turn['answer']}")
    return "\n".join(lines)
