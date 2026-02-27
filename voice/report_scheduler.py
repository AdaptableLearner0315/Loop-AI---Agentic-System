"""Report scheduling — voice-configured recurring reports.

Allows users to schedule recurring reports via voice commands like:
  "Send me a sales summary every Monday morning"
  "Give me a weekly marketing report"

Schedules are stored in SQLite. A background runner checks for due reports
and generates them using the metrics cache + analysis pipeline.

Usage:
    # Within the voice pipeline, the scheduler is invoked when the router
    # detects a scheduling intent. Can also be run standalone:
    python voice/report_scheduler.py --check   # Check and run due reports
    python voice/report_scheduler.py --list     # List all schedules
"""

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "tmp" / "memory.db"

# Supported schedule frequencies
FREQUENCIES = {
    "daily": timedelta(days=1),
    "weekly": timedelta(weeks=1),
    "biweekly": timedelta(weeks=2),
    "monthly": timedelta(days=30),
}

# Report type templates
REPORT_TEMPLATES = {
    "sales_summary": {
        "title": "Sales Summary",
        "topics": ["sales", "orders"],
        "description": "Weekly sales and order overview with WoW comparison",
    },
    "marketing_report": {
        "title": "Marketing Performance",
        "topics": ["marketing"],
        "description": "Campaign performance, ROI, and spend breakdown",
    },
    "operations_report": {
        "title": "Operations Report",
        "topics": ["errors", "fulfillment"],
        "description": "Error rates, fulfillment breakdown, and operational metrics",
    },
    "full_business_review": {
        "title": "Full Business Review",
        "topics": ["sales", "orders", "marketing", "errors", "top_items", "channels"],
        "description": "Comprehensive overview of all business metrics",
    },
}


@dataclass
class ReportSchedule:
    """A scheduled recurring report."""
    schedule_id: str = ""
    store_id: int = 0
    report_type: str = "sales_summary"
    frequency: str = "weekly"
    day_of_week: Optional[int] = None  # 0=Monday, 6=Sunday (for weekly)
    hour: int = 9  # Hour of day (24h)
    active: bool = True
    last_run: Optional[str] = None
    next_run: Optional[str] = None
    created_at: str = ""


class ReportScheduler:
    """Manages scheduled recurring reports."""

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
                CREATE TABLE IF NOT EXISTS report_schedules (
                    schedule_id TEXT PRIMARY KEY,
                    store_id INTEGER NOT NULL,
                    report_type TEXT NOT NULL,
                    frequency TEXT NOT NULL DEFAULT 'weekly',
                    day_of_week INTEGER,
                    hour INTEGER DEFAULT 9,
                    active INTEGER DEFAULT 1,
                    last_run TEXT,
                    next_run TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()
        finally:
            conn.close()

    def create_schedule(
        self,
        store_id: int,
        report_type: str = "sales_summary",
        frequency: str = "weekly",
        day_of_week: Optional[int] = None,
        hour: int = 9,
    ) -> ReportSchedule:
        """Create a new report schedule.

        Args:
            store_id: Store to generate reports for.
            report_type: One of REPORT_TEMPLATES keys.
            frequency: daily, weekly, biweekly, monthly.
            day_of_week: 0=Monday through 6=Sunday (for weekly/biweekly).
            hour: Hour of day (0-23).

        Returns:
            The created ReportSchedule.
        """
        import uuid
        schedule_id = f"sched-{uuid.uuid4().hex[:8]}"
        now = datetime.now()

        # Default day_of_week to Monday for weekly
        if day_of_week is None and frequency in ("weekly", "biweekly"):
            day_of_week = 0

        # Compute next run
        next_run = self._compute_next_run(frequency, day_of_week, hour, now)

        schedule = ReportSchedule(
            schedule_id=schedule_id,
            store_id=store_id,
            report_type=report_type,
            frequency=frequency,
            day_of_week=day_of_week,
            hour=hour,
            active=True,
            last_run=None,
            next_run=next_run.isoformat() if next_run else None,
            created_at=now.isoformat(),
        )

        conn = self._get_conn()
        try:
            conn.execute(
                """INSERT INTO report_schedules
                   (schedule_id, store_id, report_type, frequency, day_of_week,
                    hour, active, last_run, next_run, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    schedule.schedule_id, schedule.store_id, schedule.report_type,
                    schedule.frequency, schedule.day_of_week, schedule.hour,
                    1, schedule.last_run, schedule.next_run, schedule.created_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        logger.info(f"Created schedule {schedule_id}: {report_type} {frequency} for store {store_id}")
        return schedule

    def get_schedules(self, store_id: Optional[int] = None, active_only: bool = True) -> List[ReportSchedule]:
        """Get all schedules, optionally filtered by store."""
        conn = self._get_conn()
        try:
            query = "SELECT * FROM report_schedules"
            params: list = []
            conditions = []

            if store_id is not None:
                conditions.append("store_id = ?")
                params.append(store_id)
            if active_only:
                conditions.append("active = 1")

            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            query += " ORDER BY next_run"

            rows = conn.execute(query, params).fetchall()
            return [self._row_to_schedule(r) for r in rows]
        finally:
            conn.close()

    def get_due_schedules(self) -> List[ReportSchedule]:
        """Get schedules that are due to run now."""
        now = datetime.now().isoformat()
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM report_schedules WHERE active = 1 AND next_run <= ?",
                (now,),
            ).fetchall()
            return [self._row_to_schedule(r) for r in rows]
        finally:
            conn.close()

    def mark_run(self, schedule_id: str) -> None:
        """Mark a schedule as having just run and compute next run time."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM report_schedules WHERE schedule_id = ?",
                (schedule_id,),
            ).fetchone()

            if not row:
                return

            now = datetime.now()
            next_run = self._compute_next_run(
                row["frequency"], row["day_of_week"], row["hour"], now
            )

            conn.execute(
                "UPDATE report_schedules SET last_run = ?, next_run = ? WHERE schedule_id = ?",
                (now.isoformat(), next_run.isoformat() if next_run else None, schedule_id),
            )
            conn.commit()
        finally:
            conn.close()

    def cancel_schedule(self, schedule_id: str) -> bool:
        """Deactivate a schedule."""
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                "UPDATE report_schedules SET active = 0 WHERE schedule_id = ?",
                (schedule_id,),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def generate_report_content(
        self, schedule: ReportSchedule, cache: Any
    ) -> Dict[str, Any]:
        """Generate report content from the metrics cache.

        Args:
            schedule: The schedule to generate for.
            cache: MetricsCache instance.

        Returns:
            Dict with report title, sections, and voice summary.
        """
        template = REPORT_TEMPLATES.get(schedule.report_type, REPORT_TEMPLATES["sales_summary"])
        store_id = schedule.store_id
        metrics = cache.get_store_metrics(store_id)

        sections = []
        voice_parts = []

        for topic in template["topics"]:
            headline = cache.get_headline(topic, store_id)
            if headline and "No " not in headline:
                sections.append({"topic": topic, "headline": headline})
                voice_parts.append(headline)

        voice_summary = " ".join(voice_parts) if voice_parts else "No data available for this report."

        return {
            "title": template["title"],
            "store_id": store_id,
            "report_type": schedule.report_type,
            "generated_at": datetime.now().isoformat(),
            "sections": sections,
            "voice_summary": voice_summary,
        }

    def describe_schedule(self, schedule: ReportSchedule) -> str:
        """Generate a voice-friendly description of a schedule."""
        template = REPORT_TEMPLATES.get(schedule.report_type, {})
        title = template.get("title", schedule.report_type.replace("_", " ").title())

        freq = schedule.frequency
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        if freq == "daily":
            timing = f"every day at {schedule.hour}:00"
        elif freq in ("weekly", "biweekly"):
            day = day_names[schedule.day_of_week] if schedule.day_of_week is not None else "Monday"
            prefix = "every other" if freq == "biweekly" else "every"
            timing = f"{prefix} {day} at {schedule.hour}:00"
        else:
            timing = f"monthly at {schedule.hour}:00"

        return f"Your {title} is scheduled {timing}."

    def _compute_next_run(
        self,
        frequency: str,
        day_of_week: Optional[int],
        hour: int,
        after: datetime,
    ) -> Optional[datetime]:
        """Compute the next run time after the given datetime."""
        delta = FREQUENCIES.get(frequency)
        if not delta:
            return None

        if frequency == "daily":
            next_run = after.replace(hour=hour, minute=0, second=0, microsecond=0)
            if next_run <= after:
                next_run += timedelta(days=1)
            return next_run

        if frequency in ("weekly", "biweekly"):
            dow = day_of_week if day_of_week is not None else 0
            next_run = after.replace(hour=hour, minute=0, second=0, microsecond=0)
            days_ahead = dow - next_run.weekday()
            if days_ahead <= 0:
                days_ahead += 7
            next_run += timedelta(days=days_ahead)
            if frequency == "biweekly":
                # Ensure at least 2 weeks from last run
                if next_run - after < timedelta(weeks=2):
                    next_run += timedelta(weeks=1)
            return next_run

        # Monthly
        next_run = after.replace(day=1, hour=hour, minute=0, second=0, microsecond=0)
        if next_run.month == 12:
            next_run = next_run.replace(year=next_run.year + 1, month=1)
        else:
            next_run = next_run.replace(month=next_run.month + 1)
        return next_run

    def _row_to_schedule(self, row: sqlite3.Row) -> ReportSchedule:
        return ReportSchedule(
            schedule_id=row["schedule_id"],
            store_id=row["store_id"],
            report_type=row["report_type"],
            frequency=row["frequency"],
            day_of_week=row["day_of_week"],
            hour=row["hour"],
            active=bool(row["active"]),
            last_run=row["last_run"],
            next_run=row["next_run"],
            created_at=row["created_at"],
        )


def main():
    """CLI for managing report schedules."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Report scheduler")
    parser.add_argument("--check", action="store_true", help="Check and run due reports")
    parser.add_argument("--list", action="store_true", help="List all active schedules")
    parser.add_argument("--store", type=int, help="Filter by store ID")
    args = parser.parse_args()

    scheduler = ReportScheduler()

    if args.list:
        schedules = scheduler.get_schedules(store_id=args.store)
        if not schedules:
            print("No active schedules.")
            return
        print(f"\nActive Schedules ({len(schedules)}):")
        print(f"{'ID':<20} {'Store':>6} {'Type':<22} {'Frequency':<12} {'Next Run':<20}")
        print("-" * 82)
        for s in schedules:
            print(f"{s.schedule_id:<20} {s.store_id:>6} {s.report_type:<22} {s.frequency:<12} {s.next_run or 'N/A':<20}")

    elif args.check:
        due = scheduler.get_due_schedules()
        if not due:
            print("No reports due.")
            return
        print(f"\n{len(due)} reports due:")
        for s in due:
            print(f"  {s.schedule_id}: {s.report_type} for store {s.store_id}")
            scheduler.mark_run(s.schedule_id)
            print(f"    Marked as run. Next: {s.next_run}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
