"""Short-term session memory for multi-turn voice conversations.

Tracks active topic, data surfaced, turn count, and last N turns.
Provides compressed state for injection into LLM context.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Turn:
    """A single conversation turn."""
    role: str  # "user" or "assistant"
    text: str
    topic: Optional[str] = None
    tier: Optional[str] = None


@dataclass
class SessionState:
    """Voice session state for multi-turn context tracking."""

    turn_count: int = 0
    active_topic: Optional[str] = None
    active_store_id: Optional[int] = None
    data_surfaced: Dict[str, Any] = field(default_factory=dict)
    turns: List[Turn] = field(default_factory=list)
    max_turns_kept: int = 6  # Keep last 3 exchanges (user + assistant)

    def add_user_turn(self, text: str, topic: Optional[str] = None, tier: Optional[str] = None) -> None:
        self.turn_count += 1
        self.turns.append(Turn(role="user", text=text, topic=topic, tier=tier))
        if topic and topic not in ("greeting", "farewell"):
            self.active_topic = topic
        self._trim_turns()

    def add_assistant_turn(self, text: str) -> None:
        self.turns.append(Turn(role="assistant", text=text))
        self._trim_turns()

    def record_data(self, key: str, value: Any) -> None:
        """Record data that was surfaced to the user (for follow-up context)."""
        self.data_surfaced[key] = value

    def set_store(self, store_id: Optional[int]) -> None:
        if store_id is not None:
            self.active_store_id = store_id

    def get_context_summary(self) -> str:
        """Generate compressed context string for LLM injection."""
        from voice.prompts_voice import SESSION_CONTEXT_TEMPLATE

        topic_context = f"Active topic: {self.active_topic}. " if self.active_topic else ""
        data_keys = list(self.data_surfaced.keys())
        data_context = f"Data discussed: {', '.join(data_keys[-5:])}. " if data_keys else ""

        recent = []
        for turn in self.turns[-6:]:
            prefix = "User" if turn.role == "user" else "Assistant"
            # Truncate long turns for context injection
            text = turn.text[:120] + "..." if len(turn.text) > 120 else turn.text
            recent.append(f"{prefix}: {text}")

        recent_turns = "\n".join(recent) if recent else "(first turn)"

        return SESSION_CONTEXT_TEMPLATE.format(
            turn_count=self.turn_count,
            topic_context=topic_context,
            data_context=data_context,
            recent_turns=recent_turns,
        )

    def is_follow_up(self) -> bool:
        """Check if this is likely a follow-up question."""
        return self.turn_count > 1 and self.active_topic is not None

    def reset(self) -> None:
        """Reset session state (e.g., on farewell)."""
        self.turn_count = 0
        self.active_topic = None
        self.active_store_id = None
        self.data_surfaced.clear()
        self.turns.clear()

    def _trim_turns(self) -> None:
        if len(self.turns) > self.max_turns_kept:
            self.turns = self.turns[-self.max_turns_kept:]
