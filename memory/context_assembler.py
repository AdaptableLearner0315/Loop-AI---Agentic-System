"""Context window assembly from all 3 memory layers.

Assembles the full context for LLM injection:
1. System prompt (static)
2. User behavioral profile — Layer 3 (conditional on personalization ramp)
3. Business context — Layer 2 (events, watch items, query patterns)
4. Session state — Layer 1 (compressed + recent turns)
5. Current utterance

Total target: ~1,200-1,500 tokens.
"""

import logging
from typing import Any, Dict, Optional

from memory.behavioral_profile import BehavioralProfileStore, UserProfile
from memory.long_term_store import LongTermStore
from voice.session_state import SessionState

logger = logging.getLogger(__name__)


class ContextAssembler:
    """Builds the full context window from all memory layers."""

    def __init__(
        self,
        long_term_store: Optional[LongTermStore] = None,
        profile_store: Optional[BehavioralProfileStore] = None,
    ):
        self._lt_store = long_term_store or LongTermStore()
        self._profile_store = profile_store or BehavioralProfileStore()

    def assemble(
        self,
        store_id: int,
        session: SessionState,
        utterance: str = "",
    ) -> str:
        """Assemble the full context string for LLM injection.

        Args:
            store_id: The active store ID.
            session: Current session state (Layer 1).
            utterance: The current user utterance.

        Returns:
            Formatted context string ready for system/user prompt injection.
        """
        sections = []

        # Layer 3: User behavioral profile
        profile = self._profile_store.get_profile(store_id)
        profile_text = profile.to_context_string()
        if profile_text:
            sections.append(f"## User Profile\n{profile_text}")

        # Layer 2: Business context (events, watch items, patterns)
        business_context = self._format_business_context(store_id, profile)
        if business_context:
            sections.append(f"## Business Context\n{business_context}")

        # Layer 1: Session state
        if session.turn_count > 0:
            session_context = session.get_context_summary()
            if session_context:
                sections.append(session_context)

        return "\n\n".join(sections) if sections else ""

    def get_profile(self, store_id: int) -> UserProfile:
        """Get the current user profile for a store."""
        return self._profile_store.get_profile(store_id)

    def get_long_term_context(self, store_id: int) -> Dict[str, Any]:
        """Get raw long-term context dict for a store."""
        return self._lt_store.get_context_for_store(store_id)

    def _format_business_context(self, store_id: int, profile: UserProfile) -> str:
        """Format long-term memory into a concise context string."""
        # Only inject business context if personalization is at least light
        if profile.personalization_level == "none":
            return ""

        context = self._lt_store.get_context_for_store(store_id)
        if not context:
            return ""

        parts = []

        # Recent events
        events = context.get("recent_events", [])
        if events:
            event_lines = []
            for e in events[:5]:
                line = f"- {e['date']}: {e['description']}"
                if e.get("resolved"):
                    line += f" (Resolved{' ' + e['resolved_date'] if e.get('resolved_date') else ''})"
                event_lines.append(line)
            parts.append("Recent business events:\n" + "\n".join(event_lines))

        # Watch items
        watch = context.get("watch_items", [])
        if watch:
            watch_lines = [f"- {w['description']}" for w in watch[:3]]
            if any(w.get("last_value") for w in watch):
                watch_lines = [
                    f"- {w['description']}: {w['last_value']}" if w.get("last_value")
                    else f"- {w['description']}"
                    for w in watch[:3]
                ]
            parts.append("Monitoring:\n" + "\n".join(watch_lines))

        # Query patterns (only at moderate+ personalization)
        if profile.personalization_level in ("moderate", "full"):
            patterns = context.get("query_patterns", {})
            top_topics = patterns.get("top_topics", [])
            if top_topics:
                topic_str = ", ".join(
                    f"{t['topic']} ({t['frequency']}x)" for t in top_topics[:5]
                )
                parts.append(f"Frequent topics: {topic_str}")

        return "\n".join(parts)
