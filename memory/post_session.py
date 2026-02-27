"""Post-session processing: extract events, update traits, decay stale data.

Called when a voice session ends. Performs:
1. Extract business events from the conversation
2. Update query pattern frequencies
3. Update behavioral profile traits
4. Detect and create watch items
5. Run memory decay (prune stale data)
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from memory.behavioral_profile import BehavioralProfileStore, UserProfile
from memory.long_term_store import BusinessEvent, LongTermStore, WatchItem
from voice.session_state import SessionState

logger = logging.getLogger(__name__)


class PostSessionProcessor:
    """Processes a completed voice session to update long-term memory."""

    def __init__(
        self,
        long_term_store: Optional[LongTermStore] = None,
        profile_store: Optional[BehavioralProfileStore] = None,
    ):
        self._lt_store = long_term_store or LongTermStore()
        self._profile_store = profile_store or BehavioralProfileStore()

    def process(
        self,
        session: SessionState,
        store_id: int,
        session_duration_s: float = 0.0,
        barge_in_count: int = 0,
        suggestions_followed: int = 0,
        suggestions_offered: int = 0,
    ) -> Dict[str, Any]:
        """Process a completed session and update all memory layers.

        Args:
            session: The completed SessionState.
            store_id: Store ID for this session.
            session_duration_s: Total session duration in seconds.
            barge_in_count: Number of times user interrupted the agent.
            suggestions_followed: How many proactive suggestions user followed.
            suggestions_offered: How many proactive suggestions were offered.

        Returns:
            Summary of what was updated.
        """
        summary: Dict[str, Any] = {
            "store_id": store_id,
            "turn_count": session.turn_count,
            "events_created": 0,
            "watch_items_created": 0,
            "patterns_recorded": 0,
            "profile_updated": False,
            "decay_results": {},
        }

        if session.turn_count == 0:
            return summary

        # 1. Record query patterns
        self._record_query_patterns(session, store_id)
        summary["patterns_recorded"] = session.turn_count

        # 2. Detect and store business events
        events = self._detect_events(session, store_id)
        for event in events:
            self._lt_store.add_event(event)
        summary["events_created"] = len(events)

        # 3. Detect watch items
        watch_items = self._detect_watch_items(session, store_id)
        for item in watch_items:
            self._lt_store.add_watch_item(item)
        summary["watch_items_created"] = len(watch_items)

        # 4. Update behavioral profile
        signals = self._extract_session_signals(
            session, session_duration_s, barge_in_count,
            suggestions_followed, suggestions_offered,
        )
        self._profile_store.update_from_session(store_id, signals)
        summary["profile_updated"] = True

        # 5. Run decay
        decay_results = self._lt_store.run_decay()
        summary["decay_results"] = decay_results

        logger.info(
            f"Post-session for store {store_id}: "
            f"{summary['events_created']} events, "
            f"{summary['watch_items_created']} watch items, "
            f"profile updated"
        )

        return summary

    def _record_query_patterns(self, session: SessionState, store_id: int) -> None:
        """Record each user query as a pattern entry."""
        for turn in session.turns:
            if turn.role == "user" and turn.topic:
                period = None
                # Try to extract period from the text (basic heuristic)
                lower = turn.text.lower()
                for p in ["today", "this_week", "last_week", "this_month", "last_month", "last_7_days", "last_30_days"]:
                    if p.replace("_", " ") in lower:
                        period = p
                        break
                self._lt_store.record_query(store_id, turn.topic, period)

    def _detect_events(self, session: SessionState, store_id: int) -> List[BusinessEvent]:
        """Detect business events from the conversation.

        Looks for significant findings in assistant responses and data surfaced.
        """
        events = []
        today = datetime.now().strftime("%Y-%m-%d")

        # Check data surfaced for significant changes
        for key, value in session.data_surfaced.items():
            if not isinstance(value, str):
                continue
            lower_val = value.lower()

            # Detect significant sales changes
            if "drop" in lower_val or "declined" in lower_val or "fell" in lower_val:
                if any(kw in key.lower() for kw in ["analysis", "sales", "revenue"]):
                    events.append(BusinessEvent(
                        store_id=store_id,
                        event_type="anomaly",
                        description=_truncate(value, 200),
                        date=today,
                        impact={"metric": "sales", "direction": "down"},
                        source="agent_detected",
                    ))

            # Detect outage or error patterns
            if "outage" in lower_val or "error" in lower_val and "spike" in lower_val:
                events.append(BusinessEvent(
                    store_id=store_id,
                    event_type="platform_outage",
                    description=_truncate(value, 200),
                    date=today,
                    impact={"metric": "operations"},
                    source="agent_detected",
                ))

            # Detect marketing campaign insights
            if "campaign" in lower_val and ("best" in lower_val or "worst" in lower_val or "roi" in lower_val):
                events.append(BusinessEvent(
                    store_id=store_id,
                    event_type="marketing_campaign",
                    description=_truncate(value, 200),
                    date=today,
                    impact={"metric": "marketing"},
                    source="agent_detected",
                ))

        # Check user utterances for explicitly mentioned events
        for turn in session.turns:
            if turn.role != "user":
                continue
            lower = turn.text.lower()
            if any(phrase in lower for phrase in [
                "raised prices", "changed prices", "new menu",
                "opened a new", "closed", "new location",
            ]):
                events.append(BusinessEvent(
                    store_id=store_id,
                    event_type="price_change" if "price" in lower else "business_change",
                    description=_truncate(turn.text, 200),
                    date=today,
                    source="user_mentioned",
                ))

        return events

    def _detect_watch_items(self, session: SessionState, store_id: int) -> List[WatchItem]:
        """Detect things worth monitoring from the conversation."""
        items = []

        # If tier 2 analysis identified a problem, suggest watching it
        for key, value in session.data_surfaced.items():
            if not isinstance(value, str):
                continue
            lower_val = value.lower()

            # Watch for recovery after drops
            if "drop" in lower_val or "decline" in lower_val:
                topic = key.split("_")[0] if "_" in key else key
                items.append(WatchItem(
                    store_id=store_id,
                    description=f"Monitor {topic} recovery",
                    context=_truncate(value, 200),
                    status="active",
                ))
                break  # Only create one watch item per session

        return items

    def _extract_session_signals(
        self,
        session: SessionState,
        duration_s: float,
        barge_in_count: int,
        suggestions_followed: int,
        suggestions_offered: int,
    ) -> Dict[str, Any]:
        """Extract behavioral signals from the session for profile update."""
        topics = []
        periods = []
        max_follow_up_depth = 0
        current_depth = 0

        for turn in session.turns:
            if turn.role == "user":
                if turn.topic and turn.topic not in ("greeting", "farewell"):
                    topics.append(turn.topic)
                # Count follow-up depth (consecutive same-topic turns)
                if turn.topic == session.active_topic:
                    current_depth += 1
                    max_follow_up_depth = max(max_follow_up_depth, current_depth)
                else:
                    current_depth = 0

        # Extract periods from data surfaced keys
        for key in session.data_surfaced.keys():
            for p in ["today", "this_week", "last_week", "this_month", "last_month", "last_7_days", "last_30_days"]:
                if p in key:
                    periods.append(p)

        return {
            "turn_count": session.turn_count,
            "session_duration_s": duration_s,
            "topics_discussed": topics,
            "periods_used": periods,
            "follow_up_depth": max_follow_up_depth,
            "barge_in_count": barge_in_count,
            "total_responses": session.turn_count,
            "suggestions_followed": suggestions_followed,
            "suggestions_offered": suggestions_offered,
        }


def _truncate(text: str, max_len: int) -> str:
    """Truncate text to max length."""
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."
