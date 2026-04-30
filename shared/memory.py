"""
Simple in-process shared memory for agents.
Acts as a key-value store and conversation history buffer.
Multiple agents in the same process can import and share this state.
"""
from typing import Any

# Agents share this dict — import it by reference, don't copy it
store: dict[str, Any] = {}

# Each agent gets its own history keyed by agent name
histories: dict[str, list[dict]] = {}


def remember(key: str, value: Any) -> None:
    store[key] = value


def recall(key: str, default: Any = None) -> Any:
    return store.get(key, default)


def forget(key: str) -> None:
    store.pop(key, None)


def get_history(agent_name: str) -> list[dict]:
    return histories.setdefault(agent_name, [])


def append_message(agent_name: str, role: str, content: str) -> None:
    get_history(agent_name).append({"role": role, "content": content})


def clear_history(agent_name: str) -> None:
    histories[agent_name] = []
