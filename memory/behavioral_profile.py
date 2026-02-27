"""User behavioral profile with inferred traits and personalization ramp.

Traits are inferred from interaction patterns — zero user configuration.
Personalization ramps gradually as confidence grows:
  Sessions 1-2:   No personalization (observe only)
  Sessions 3-5:   Light (default time ranges, topic priority, event memory)
  Sessions 6-9:   Moderate (response length, visual push frequency)
  Sessions 10+:   Full (deep diver vs brief mode, proactive tuning)

Uses exponential moving average (EMA) for trait smoothing.
"""

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "tmp" / "memory.db"

# EMA smoothing factor (higher = recent sessions weighted more)
EMA_ALPHA = 0.3

# Personalization ramp thresholds
RAMP_NONE = 2        # Sessions 1-2: no personalization
RAMP_LIGHT = 5       # Sessions 3-5: light
RAMP_MODERATE = 9    # Sessions 6-9: moderate
# Sessions 10+: full


@dataclass
class UserProfile:
    """Inferred behavioral profile for a store/user."""
    store_id: int = 0
    detail_appetite: str = "moderate"  # brief, moderate, deep_diver
    top_topics: List[str] = field(default_factory=list)
    default_time_range: str = "this_week"
    barge_in_rate: float = 0.0
    preferred_response_length: str = "moderate"  # brief, moderate, detailed
    avg_session_turns: float = 3.0
    avg_session_duration_s: float = 120.0
    proactive_acceptance_rate: float = 0.5
    sessions_observed: int = 0
    confidence: float = 0.0
    last_updated: str = ""

    @property
    def personalization_level(self) -> str:
        """Current personalization level based on sessions observed."""
        if self.sessions_observed <= RAMP_NONE:
            return "none"
        elif self.sessions_observed <= RAMP_LIGHT:
            return "light"
        elif self.sessions_observed <= RAMP_MODERATE:
            return "moderate"
        else:
            return "full"

    def to_context_string(self) -> str:
        """Generate a concise context string for LLM injection.

        Only includes traits appropriate for the current personalization level.
        """
        level = self.personalization_level
        if level == "none":
            return ""

        parts = []

        # Light: topic priority + default time range
        if level in ("light", "moderate", "full"):
            if self.top_topics:
                parts.append(f"Cares most about: {', '.join(self.top_topics[:3])}")
            if self.default_time_range != "this_week":
                parts.append(f"Usually asks about: {self.default_time_range.replace('_', ' ')}")

        # Moderate: response length + detail appetite
        if level in ("moderate", "full"):
            if self.detail_appetite == "deep_diver":
                parts.append("Is a deep diver — give richer initial answers")
            elif self.detail_appetite == "brief":
                parts.append("Prefers brief answers — keep it concise")

            if self.preferred_response_length == "brief":
                parts.append("Prefers short responses")
            elif self.preferred_response_length == "detailed":
                parts.append("Prefers detailed responses")

        # Full: barge-in adaptation + proactive tuning
        if level == "full":
            if self.barge_in_rate > 0.3:
                parts.append("Interrupts often — speak concisely upfront")
            if self.proactive_acceptance_rate < 0.3:
                parts.append("Rarely follows suggestions — be less proactive")
            elif self.proactive_acceptance_rate > 0.7:
                parts.append("Engages with suggestions — be proactive")

        if not parts:
            return ""

        return "This user:\n" + "\n".join(f"- {p}" for p in parts)


class BehavioralProfileStore:
    """SQLite-backed storage for user behavioral profiles."""

    def __init__(self, db_path: Path = DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._get_conn()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_profiles (
                    store_id INTEGER PRIMARY KEY,
                    detail_appetite TEXT DEFAULT 'moderate',
                    top_topics TEXT DEFAULT '[]',
                    default_time_range TEXT DEFAULT 'this_week',
                    barge_in_rate REAL DEFAULT 0.0,
                    preferred_response_length TEXT DEFAULT 'moderate',
                    avg_session_turns REAL DEFAULT 3.0,
                    avg_session_duration_s REAL DEFAULT 120.0,
                    proactive_acceptance_rate REAL DEFAULT 0.5,
                    sessions_observed INTEGER DEFAULT 0,
                    confidence REAL DEFAULT 0.0,
                    last_updated TEXT
                )
            """)
            conn.commit()
        finally:
            conn.close()

    def get_profile(self, store_id: int) -> UserProfile:
        """Get or create a behavioral profile for a store."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE store_id = ?", (store_id,)
            ).fetchone()

            if row:
                return UserProfile(
                    store_id=row["store_id"],
                    detail_appetite=row["detail_appetite"],
                    top_topics=json.loads(row["top_topics"]) if row["top_topics"] else [],
                    default_time_range=row["default_time_range"],
                    barge_in_rate=row["barge_in_rate"],
                    preferred_response_length=row["preferred_response_length"],
                    avg_session_turns=row["avg_session_turns"],
                    avg_session_duration_s=row["avg_session_duration_s"],
                    proactive_acceptance_rate=row["proactive_acceptance_rate"],
                    sessions_observed=row["sessions_observed"],
                    confidence=row["confidence"],
                    last_updated=row["last_updated"] or "",
                )
            else:
                return UserProfile(store_id=store_id)
        finally:
            conn.close()

    def save_profile(self, profile: UserProfile) -> None:
        """Save or update a behavioral profile."""
        profile.last_updated = datetime.now().isoformat()
        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO user_profiles
                   (store_id, detail_appetite, top_topics, default_time_range,
                    barge_in_rate, preferred_response_length, avg_session_turns,
                    avg_session_duration_s, proactive_acceptance_rate,
                    sessions_observed, confidence, last_updated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    profile.store_id, profile.detail_appetite,
                    json.dumps(profile.top_topics), profile.default_time_range,
                    profile.barge_in_rate, profile.preferred_response_length,
                    profile.avg_session_turns, profile.avg_session_duration_s,
                    profile.proactive_acceptance_rate, profile.sessions_observed,
                    profile.confidence, profile.last_updated,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def update_from_session(self, store_id: int, session_signals: Dict[str, Any]) -> UserProfile:
        """Update a profile from session interaction signals.

        Args:
            store_id: The store to update.
            session_signals: Dict with keys like:
                - turn_count: int
                - session_duration_s: float
                - topics_discussed: List[str]
                - periods_used: List[str]
                - follow_up_depth: int (max consecutive follow-ups)
                - barge_in_count: int
                - total_responses: int
                - suggestions_followed: int
                - suggestions_offered: int

        Returns:
            Updated UserProfile.
        """
        profile = self.get_profile(store_id)
        profile.sessions_observed += 1

        alpha = EMA_ALPHA

        # Update avg session turns
        turn_count = session_signals.get("turn_count", 0)
        if turn_count > 0:
            profile.avg_session_turns = _ema(
                profile.avg_session_turns, turn_count, alpha
            )

        # Update avg session duration
        duration = session_signals.get("session_duration_s", 0)
        if duration > 0:
            profile.avg_session_duration_s = _ema(
                profile.avg_session_duration_s, duration, alpha
            )

        # Update barge-in rate
        barge_ins = session_signals.get("barge_in_count", 0)
        total_resp = session_signals.get("total_responses", 1)
        if total_resp > 0:
            session_barge_rate = barge_ins / total_resp
            profile.barge_in_rate = _ema(
                profile.barge_in_rate, session_barge_rate, alpha
            )

        # Update proactive acceptance rate
        suggestions_followed = session_signals.get("suggestions_followed", 0)
        suggestions_offered = session_signals.get("suggestions_offered", 0)
        if suggestions_offered > 0:
            session_accept_rate = suggestions_followed / suggestions_offered
            profile.proactive_acceptance_rate = _ema(
                profile.proactive_acceptance_rate, session_accept_rate, alpha
            )

        # Infer detail appetite from follow-up depth
        follow_up_depth = session_signals.get("follow_up_depth", 0)
        if follow_up_depth >= 3:
            profile.detail_appetite = _ema_category(
                profile.detail_appetite, "deep_diver",
                ["brief", "moderate", "deep_diver"], alpha,
            )
        elif follow_up_depth == 0 and turn_count <= 2:
            profile.detail_appetite = _ema_category(
                profile.detail_appetite, "brief",
                ["brief", "moderate", "deep_diver"], alpha,
            )

        # Update top topics from this session
        topics = session_signals.get("topics_discussed", [])
        if topics:
            # Merge with existing, keeping order by frequency
            topic_set = list(dict.fromkeys(topics + profile.top_topics))
            profile.top_topics = topic_set[:10]

        # Update default time range
        periods = session_signals.get("periods_used", [])
        if periods:
            # Most common period in this session
            from collections import Counter
            most_common = Counter(periods).most_common(1)[0][0]
            if most_common:
                profile.default_time_range = most_common

        # Infer preferred response length
        if profile.avg_session_turns > 5 and profile.detail_appetite == "deep_diver":
            profile.preferred_response_length = "detailed"
        elif profile.avg_session_turns < 2.5 and profile.barge_in_rate > 0.2:
            profile.preferred_response_length = "brief"
        else:
            profile.preferred_response_length = "moderate"

        # Update confidence (0 to 1, based on sessions observed)
        profile.confidence = min(1.0, profile.sessions_observed / 15.0)

        self.save_profile(profile)
        return profile


def _ema(old_val: float, new_val: float, alpha: float) -> float:
    """Exponential moving average update."""
    return round(alpha * new_val + (1 - alpha) * old_val, 4)


def _ema_category(
    current: str, new_signal: str, categories: List[str], alpha: float
) -> str:
    """EMA-like update for categorical traits.

    Converts categories to numeric indices, applies EMA, rounds back.
    """
    if current not in categories or new_signal not in categories:
        return current
    old_idx = categories.index(current)
    new_idx = categories.index(new_signal)
    blended = alpha * new_idx + (1 - alpha) * old_idx
    return categories[round(blended)]
