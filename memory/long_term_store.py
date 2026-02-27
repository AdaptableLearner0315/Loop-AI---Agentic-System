"""Long-term memory store for cross-session context.

SQLite-backed storage for:
- Business events (outages, price changes, campaigns, anomalies)
- Query patterns (topic frequencies, common time ranges)
- Watch items (things to monitor across sessions)

Provides retention/decay logic so stale data is pruned.
"""

import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "tmp" / "memory.db"

# Retention periods
EVENT_RETENTION_DAYS = 90
WATCH_ITEM_RETENTION_DAYS = 60
RESOLVED_WATCH_RETENTION_DAYS = 30
QUERY_PATTERN_WINDOW_DAYS = 90


@dataclass
class BusinessEvent:
    """A significant business event detected or mentioned."""
    event_id: str = ""
    store_id: int = 0
    event_type: str = ""  # platform_outage, price_change, marketing_campaign, anomaly, seasonal
    description: str = ""
    date: str = ""  # YYYY-MM-DD
    impact: Dict[str, Any] = field(default_factory=dict)
    resolved: Optional[bool] = None
    resolution_date: Optional[str] = None
    source: str = "agent_detected"  # agent_detected, user_mentioned, data_triggered
    created_at: str = ""


@dataclass
class WatchItem:
    """Something to monitor across sessions."""
    item_id: str = ""
    store_id: int = 0
    description: str = ""
    context: str = ""
    status: str = "active"  # active, resolved
    resolution: Optional[str] = None
    created_at: str = ""
    last_checked: Optional[str] = None
    last_value: Optional[str] = None


@dataclass
class QueryPattern:
    """Aggregated query pattern for a store/user."""
    store_id: int = 0
    topic: str = ""
    frequency_count: int = 0
    last_asked: str = ""
    typical_periods: List[str] = field(default_factory=list)


class LongTermStore:
    """SQLite-backed long-term memory for cross-session persistence."""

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
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS business_events (
                    event_id TEXT PRIMARY KEY,
                    store_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    date TEXT NOT NULL,
                    impact TEXT DEFAULT '{}',
                    resolved INTEGER,
                    resolution_date TEXT,
                    source TEXT DEFAULT 'agent_detected',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS watch_items (
                    item_id TEXT PRIMARY KEY,
                    store_id INTEGER NOT NULL,
                    description TEXT NOT NULL,
                    context TEXT DEFAULT '',
                    status TEXT DEFAULT 'active',
                    resolution TEXT,
                    created_at TEXT NOT NULL,
                    last_checked TEXT,
                    last_value TEXT
                );

                CREATE TABLE IF NOT EXISTS query_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    store_id INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    period TEXT,
                    queried_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_store ON business_events(store_id, date);
                CREATE INDEX IF NOT EXISTS idx_watch_store ON watch_items(store_id, status);
                CREATE INDEX IF NOT EXISTS idx_patterns_store ON query_patterns(store_id, queried_at);
            """)
            conn.commit()
        finally:
            conn.close()

    # --- Business Events ---

    def add_event(self, event: BusinessEvent) -> None:
        """Store a new business event."""
        if not event.event_id:
            import uuid
            event.event_id = f"evt-{uuid.uuid4().hex[:8]}"
        if not event.created_at:
            event.created_at = datetime.now().isoformat()

        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO business_events
                   (event_id, store_id, event_type, description, date, impact,
                    resolved, resolution_date, source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id, event.store_id, event.event_type,
                    event.description, event.date, json.dumps(event.impact),
                    1 if event.resolved else (0 if event.resolved is False else None),
                    event.resolution_date, event.source, event.created_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_recent_events(
        self, store_id: int, days: int = 30, limit: int = 10
    ) -> List[BusinessEvent]:
        """Get recent business events for a store."""
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM business_events
                   WHERE store_id = ? AND date >= ?
                   ORDER BY date DESC LIMIT ?""",
                (store_id, cutoff, limit),
            ).fetchall()
            return [self._row_to_event(r) for r in rows]
        finally:
            conn.close()

    def resolve_event(self, event_id: str, resolution_date: Optional[str] = None) -> None:
        """Mark an event as resolved."""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE business_events SET resolved = 1, resolution_date = ? WHERE event_id = ?",
                (resolution_date or datetime.now().strftime("%Y-%m-%d"), event_id),
            )
            conn.commit()
        finally:
            conn.close()

    def _row_to_event(self, row: sqlite3.Row) -> BusinessEvent:
        return BusinessEvent(
            event_id=row["event_id"],
            store_id=row["store_id"],
            event_type=row["event_type"],
            description=row["description"],
            date=row["date"],
            impact=json.loads(row["impact"]) if row["impact"] else {},
            resolved=bool(row["resolved"]) if row["resolved"] is not None else None,
            resolution_date=row["resolution_date"],
            source=row["source"],
            created_at=row["created_at"],
        )

    # --- Watch Items ---

    def add_watch_item(self, item: WatchItem) -> None:
        """Add a new watch item."""
        if not item.item_id:
            import uuid
            item.item_id = f"watch-{uuid.uuid4().hex[:8]}"
        if not item.created_at:
            item.created_at = datetime.now().isoformat()

        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO watch_items
                   (item_id, store_id, description, context, status,
                    resolution, created_at, last_checked, last_value)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item.item_id, item.store_id, item.description,
                    item.context, item.status, item.resolution,
                    item.created_at, item.last_checked, item.last_value,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_active_watch_items(self, store_id: int) -> List[WatchItem]:
        """Get active watch items for a store."""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM watch_items WHERE store_id = ? AND status = 'active' ORDER BY created_at DESC",
                (store_id,),
            ).fetchall()
            return [self._row_to_watch(r) for r in rows]
        finally:
            conn.close()

    def resolve_watch_item(self, item_id: str, resolution: str) -> None:
        """Mark a watch item as resolved."""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE watch_items SET status = 'resolved', resolution = ?, last_checked = ? WHERE item_id = ?",
                (resolution, datetime.now().isoformat(), item_id),
            )
            conn.commit()
        finally:
            conn.close()

    def update_watch_item(self, item_id: str, last_value: str) -> None:
        """Update the last checked value for a watch item."""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE watch_items SET last_checked = ?, last_value = ? WHERE item_id = ?",
                (datetime.now().isoformat(), last_value, item_id),
            )
            conn.commit()
        finally:
            conn.close()

    def _row_to_watch(self, row: sqlite3.Row) -> WatchItem:
        return WatchItem(
            item_id=row["item_id"],
            store_id=row["store_id"],
            description=row["description"],
            context=row["context"],
            status=row["status"],
            resolution=row["resolution"],
            created_at=row["created_at"],
            last_checked=row["last_checked"],
            last_value=row["last_value"],
        )

    # --- Query Patterns ---

    def record_query(self, store_id: int, topic: str, period: Optional[str] = None) -> None:
        """Record a query for pattern tracking."""
        conn = self._get_conn()
        try:
            conn.execute(
                "INSERT INTO query_patterns (store_id, topic, period, queried_at) VALUES (?, ?, ?, ?)",
                (store_id, topic, period, datetime.now().isoformat()),
            )
            conn.commit()
        finally:
            conn.close()

    def get_query_patterns(self, store_id: int) -> List[QueryPattern]:
        """Get aggregated query patterns for a store within the retention window."""
        cutoff = (datetime.now() - timedelta(days=QUERY_PATTERN_WINDOW_DAYS)).isoformat()
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT topic, COUNT(*) as cnt, MAX(queried_at) as last_asked,
                          GROUP_CONCAT(DISTINCT period) as periods
                   FROM query_patterns
                   WHERE store_id = ? AND queried_at >= ?
                   GROUP BY topic
                   ORDER BY cnt DESC""",
                (store_id, cutoff),
            ).fetchall()

            patterns = []
            for r in rows:
                periods = r["periods"].split(",") if r["periods"] else []
                patterns.append(QueryPattern(
                    store_id=store_id,
                    topic=r["topic"],
                    frequency_count=r["cnt"],
                    last_asked=r["last_asked"],
                    typical_periods=[p for p in periods if p],
                ))
            return patterns
        finally:
            conn.close()

    def get_total_sessions(self, store_id: int) -> int:
        """Estimate total sessions from query pattern count (approximation)."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT COUNT(DISTINCT date(queried_at)) as session_days
                   FROM query_patterns WHERE store_id = ?""",
                (store_id,),
            ).fetchone()
            return row["session_days"] if row else 0
        finally:
            conn.close()

    # --- Decay/Cleanup ---

    def run_decay(self) -> Dict[str, int]:
        """Prune stale data. Returns counts of items removed."""
        conn = self._get_conn()
        removed = {"events": 0, "watch_items": 0, "query_patterns": 0}
        try:
            # Archive old events
            cutoff = (datetime.now() - timedelta(days=EVENT_RETENTION_DAYS)).strftime("%Y-%m-%d")
            cursor = conn.execute("DELETE FROM business_events WHERE date < ?", (cutoff,))
            removed["events"] = cursor.rowcount

            # Remove old resolved watch items
            watch_cutoff = (datetime.now() - timedelta(days=RESOLVED_WATCH_RETENTION_DAYS)).isoformat()
            cursor = conn.execute(
                "DELETE FROM watch_items WHERE status = 'resolved' AND last_checked < ?",
                (watch_cutoff,),
            )
            removed["watch_items"] = cursor.rowcount

            # Remove expired active watch items
            active_cutoff = (datetime.now() - timedelta(days=WATCH_ITEM_RETENTION_DAYS)).isoformat()
            cursor = conn.execute(
                "DELETE FROM watch_items WHERE status = 'active' AND created_at < ?",
                (active_cutoff,),
            )
            removed["watch_items"] += cursor.rowcount

            # Prune old query patterns
            pattern_cutoff = (datetime.now() - timedelta(days=QUERY_PATTERN_WINDOW_DAYS)).isoformat()
            cursor = conn.execute("DELETE FROM query_patterns WHERE queried_at < ?", (pattern_cutoff,))
            removed["query_patterns"] = cursor.rowcount

            conn.commit()
        finally:
            conn.close()

        return removed

    # --- Context Retrieval ---

    def get_context_for_store(self, store_id: int) -> Dict[str, Any]:
        """Get all relevant long-term context for a store.

        Returns a compact dict suitable for LLM context injection (~400-500 tokens).
        """
        events = self.get_recent_events(store_id, days=30, limit=5)
        watch_items = self.get_active_watch_items(store_id)
        patterns = self.get_query_patterns(store_id)

        context: Dict[str, Any] = {}

        if events:
            context["recent_events"] = []
            for e in events:
                entry: Dict[str, Any] = {
                    "date": e.date,
                    "type": e.event_type,
                    "description": e.description,
                }
                if e.resolved:
                    entry["resolved"] = True
                    if e.resolution_date:
                        entry["resolved_date"] = e.resolution_date
                context["recent_events"].append(entry)

        if watch_items:
            context["watch_items"] = [
                {"description": w.description, "last_value": w.last_value}
                for w in watch_items
            ]

        if patterns:
            top_topics = [
                {"topic": p.topic, "frequency": p.frequency_count}
                for p in patterns[:5]
            ]
            context["query_patterns"] = {
                "top_topics": top_topics,
                "total_sessions": self.get_total_sessions(store_id),
            }

        return context
