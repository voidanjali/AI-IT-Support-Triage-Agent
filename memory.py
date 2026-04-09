"""
memory.py — Agent Memory System

Implements two memory types, mirroring real agentic AI architectures:

  Short-term memory  — the current conversation window (ephemeral)
  Long-term memory   — a persistent JSON store of extracted facts/preferences
                       that survives across sessions
"""

import json
import os
from datetime import datetime
from pathlib import Path

MEMORY_FILE = Path("agent_memory.json")


# ------------------------------------------------------------------
# Short-term memory  (in-process conversation buffer)
# ------------------------------------------------------------------
class ShortTermMemory:
    """
    Sliding window of recent conversation turns.
    Prevents the context window from growing unbounded.
    """

    def __init__(self, window_size: int = 6):
        self.window_size = window_size
        self._turns: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self._turns.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
        })
        # Evict oldest turns beyond the window
        if len(self._turns) > self.window_size:
            self._turns = self._turns[-self.window_size:]

    def get_context_string(self) -> str:
        if not self._turns:
            return ""
        lines = ["[Conversation History]"]
        for turn in self._turns:
            role = "User" if turn["role"] == "user" else "Agent"
            lines.append(f"  {role}: {turn['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._turns = []

    def __len__(self) -> int:
        return len(self._turns)


# ------------------------------------------------------------------
# Long-term memory  (persistent JSON key-value store)
# ------------------------------------------------------------------
class LongTermMemory:
    """
    Persists facts and user preferences across sessions.
    Stored as a JSON file on disk — simple but effective for demos.
    In production, this would be a vector database.
    """

    def __init__(self, filepath: Path = MEMORY_FILE):
        self.filepath = filepath
        self._store: dict = self._load()

    def _load(self) -> dict:
        if self.filepath.exists():
            try:
                with open(self.filepath) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save(self) -> None:
        with open(self.filepath, "w") as f:
            json.dump(self._store, f, indent=2)

    def remember(self, key: str, value: str) -> None:
        """Store a fact or preference."""
        self._store[key] = {
            "value": value,
            "stored_at": datetime.utcnow().isoformat(),
        }
        self._save()

    def recall(self, key: str) -> str | None:
        """Retrieve a stored fact by key."""
        entry = self._store.get(key)
        return entry["value"] if entry else None

    def recall_all(self) -> dict:
        """Return all stored facts as {key: value} dict."""
        return {k: v["value"] for k, v in self._store.items()}

    def forget(self, key: str) -> bool:
        """Remove a specific memory."""
        if key in self._store:
            del self._store[key]
            self._save()
            return True
        return False

    def clear_all(self) -> None:
        """Wipe all long-term memory."""
        self._store = {}
        self._save()

    def get_memory_summary(self) -> str:
        """Returns a formatted string of all memories for injection into prompts."""
        if not self._store:
            return ""
        lines = ["[Persistent Memory — facts from past sessions]"]
        for key, entry in self._store.items():
            lines.append(f"  {key}: {entry['value']}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._store)


# ------------------------------------------------------------------
# Combined memory interface used by the agent
# ------------------------------------------------------------------
class AgentMemory:
    def __init__(self):
        self.short_term = ShortTermMemory(window_size=6)
        self.long_term = LongTermMemory()

    def build_memory_context(self) -> str:
        """Combine both memory types into a single context block for the LLM."""
        parts = []
        lt = self.long_term.get_memory_summary()
        st = self.short_term.get_context_string()
        if lt:
            parts.append(lt)
        if st:
            parts.append(st)
        return "\n\n".join(parts)

    def add_turn(self, role: str, content: str) -> None:
        self.short_term.add(role, content)

    def reset_session(self) -> None:
        self.short_term.clear()

    def remember(self, key: str, value: str) -> None:
        self.long_term.remember(key, value)

    def recall(self, key: str) -> str | None:
        return self.long_term.recall(key)