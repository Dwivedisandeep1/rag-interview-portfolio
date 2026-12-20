"""Conversation memory combining sliding window + compact rolling summary."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ConversationTurn:
    """Single user/assistant exchange."""

    role: str  # "user" | "assistant"
    content: str
    entities: tuple[str, ...] = field(default_factory=tuple)


class SlidingWindowSummaryMemory:
    """Keeps the last `window_size` turns verbatim and compresses older turns.

    Production interview point: unbounded chat history blows up context budget
    and introduces stale-topic drift ("lost in the middle").
    """

    def __init__(self, window_size: int = 4, max_summary_chars: int = 400) -> None:
        self.window_size = window_size
        self.max_summary_chars = max_summary_chars
        self._turns: list[ConversationTurn] = []
        self._summary: str = ""

    def add_turn(self, role: str, content: str, entities: tuple[str, ...] = ()) -> None:
        self._turns.append(ConversationTurn(role=role, content=content.strip(), entities=entities))
        while len(self._turns) > self.window_size:
            evicted = self._turns.pop(0)
            snippet = f"{evicted.role}: {evicted.content[:90]}"
            combined = f"{self._summary} | {snippet}".strip(" |") if self._summary else snippet
            self._summary = combined[-self.max_summary_chars :]

    @property
    def recent_turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    @property
    def summary(self) -> str:
        return self._summary

    def last_user_query(self) -> str | None:
        for turn in reversed(self._turns):
            if turn.role == "user":
                return turn.content
        return None

    def last_entities(self) -> list[str]:
        for turn in reversed(self._turns):
            if turn.entities:
                return list(turn.entities)
        return []

    def format_context(self) -> str:
        lines: list[str] = []
        if self._summary:
            lines.append(f"Summary of earlier turns: {self._summary}")
        for turn in self._turns:
            lines.append(f"{turn.role.capitalize()}: {turn.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        self._turns.clear()
        self._summary = ""
