"""Visual card push system — WebSocket channel for pushing charts/tables to the app.

When the voice agent determines a response needs visual support (complex data,
multi-row comparisons, charts), it generates a card payload and pushes it to
the connected frontend via a WebSocket side-channel.

Card types:
- kpi_summary: Single KPI with trend indicator
- table: Tabular data (rows + columns)
- bar_chart: Bar chart specification (rendered client-side)
- line_chart: Time series chart
- breakdown: Pie/donut chart for category breakdowns

The voice response says "I've sent the breakdown to your screen" and the
visual card appears in the app's card panel.
"""

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import websockets

logger = logging.getLogger(__name__)


@dataclass
class VisualCard:
    """A visual card payload to push to the frontend."""
    card_type: str  # kpi_summary, table, bar_chart, line_chart, breakdown
    title: str
    data: Dict[str, Any] = field(default_factory=dict)
    subtitle: Optional[str] = None
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


class CardBuilder:
    """Builds visual card payloads from query results and metrics."""

    @staticmethod
    def kpi_summary(
        title: str,
        value: float,
        unit: str = "$",
        change_pct: Optional[float] = None,
        change_label: str = "vs last week",
    ) -> VisualCard:
        """Build a single KPI card with optional trend."""
        data: Dict[str, Any] = {
            "value": value,
            "unit": unit,
            "formatted_value": _format_value(value, unit),
        }
        if change_pct is not None:
            data["change_pct"] = round(change_pct, 1)
            data["change_label"] = change_label
            data["trend"] = "up" if change_pct > 0 else ("down" if change_pct < 0 else "flat")
        return VisualCard(card_type="kpi_summary", title=title, data=data)

    @staticmethod
    def table(
        title: str,
        columns: List[str],
        rows: List[List[Any]],
        subtitle: Optional[str] = None,
    ) -> VisualCard:
        """Build a tabular data card."""
        return VisualCard(
            card_type="table",
            title=title,
            subtitle=subtitle,
            data={"columns": columns, "rows": rows[:20]},  # Cap at 20 rows
        )

    @staticmethod
    def bar_chart(
        title: str,
        labels: List[str],
        values: List[float],
        value_label: str = "Value",
        subtitle: Optional[str] = None,
    ) -> VisualCard:
        """Build a bar chart card."""
        return VisualCard(
            card_type="bar_chart",
            title=title,
            subtitle=subtitle,
            data={
                "labels": labels,
                "datasets": [{"label": value_label, "values": values}],
            },
        )

    @staticmethod
    def line_chart(
        title: str,
        labels: List[str],
        datasets: List[Dict[str, Any]],
        subtitle: Optional[str] = None,
    ) -> VisualCard:
        """Build a line chart card for time series.

        datasets: [{"label": "Sales", "values": [100, 200, ...]}, ...]
        """
        return VisualCard(
            card_type="line_chart",
            title=title,
            subtitle=subtitle,
            data={"labels": labels, "datasets": datasets},
        )

    @staticmethod
    def breakdown(
        title: str,
        categories: List[str],
        values: List[float],
        subtitle: Optional[str] = None,
    ) -> VisualCard:
        """Build a breakdown/pie chart card."""
        total = sum(values) if values else 1
        segments = [
            {
                "category": cat,
                "value": val,
                "percentage": round(val / total * 100, 1),
            }
            for cat, val in zip(categories, values)
        ]
        return VisualCard(
            card_type="breakdown",
            title=title,
            subtitle=subtitle,
            data={"segments": segments, "total": total},
        )

    @staticmethod
    def from_query_result(
        title: str,
        rows: List[Dict[str, Any]],
        chart_type: str = "table",
    ) -> VisualCard:
        """Auto-build a card from SQL query results.

        Attempts to choose the best visualization based on the data shape.
        """
        if not rows:
            return VisualCard(
                card_type="table", title=title,
                data={"columns": [], "rows": [], "note": "No data"},
            )

        columns = list(rows[0].keys())

        # If 2 columns and one is numeric, try bar chart
        if chart_type == "bar_chart" and len(columns) >= 2:
            labels = [str(r[columns[0]]) for r in rows]
            try:
                values = [float(r[columns[1]]) for r in rows]
                return CardBuilder.bar_chart(title, labels, values, columns[1])
            except (ValueError, TypeError):
                pass

        # Default to table
        table_rows = [[r.get(c, "") for c in columns] for r in rows]
        return CardBuilder.table(title, columns, table_rows)


class CardPushServer:
    """WebSocket server for pushing visual cards to connected frontends.

    Runs alongside the voice pipeline WebSocket. Frontend connects to
    receive card payloads in real-time.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8766):
        self._host = host
        self._port = port
        self._clients: Set[Any] = set()
        self._card_history: List[VisualCard] = []
        self._max_history = 50

    async def start(self) -> None:
        """Start the WebSocket server for card push."""
        server = await websockets.serve(self._handler, self._host, self._port)
        logger.info(f"Visual card push server running on ws://{self._host}:{self._port}")
        print(f"Visual card server: ws://{self._host}:{self._port}")
        await server.wait_closed()

    async def _handler(self, websocket: Any) -> None:
        """Handle a new client connection."""
        self._clients.add(websocket)
        logger.info(f"Card client connected ({len(self._clients)} total)")

        # Send recent card history on connect
        for card in self._card_history[-5:]:
            try:
                await websocket.send(card.to_json())
            except Exception:
                pass

        try:
            async for _ in websocket:
                pass  # Client doesn't send data, just receives
        finally:
            self._clients.discard(websocket)
            logger.info(f"Card client disconnected ({len(self._clients)} total)")

    async def push_card(self, card: VisualCard) -> int:
        """Push a visual card to all connected clients.

        Returns the number of clients that received the card.
        """
        self._card_history.append(card)
        if len(self._card_history) > self._max_history:
            self._card_history = self._card_history[-self._max_history:]

        if not self._clients:
            logger.debug("No clients connected, card queued in history")
            return 0

        payload = card.to_json()
        sent = 0
        disconnected = set()

        for client in self._clients:
            try:
                await client.send(payload)
                sent += 1
            except Exception:
                disconnected.add(client)

        self._clients -= disconnected
        logger.info(f"Card pushed to {sent} clients: {card.title}")
        return sent

    @property
    def client_count(self) -> int:
        return len(self._clients)


# Singleton for use across the pipeline
_card_server: Optional[CardPushServer] = None


def get_card_server(host: str = "0.0.0.0", port: int = 8766) -> CardPushServer:
    """Get or create the global card push server."""
    global _card_server
    if _card_server is None:
        _card_server = CardPushServer(host=host, port=port)
    return _card_server


def _format_value(value: float, unit: str) -> str:
    """Format a numeric value for display."""
    if unit == "$":
        if value >= 1_000_000:
            return f"${value / 1_000_000:.1f}M"
        elif value >= 1_000:
            return f"${value / 1_000:.1f}K"
        return f"${value:.0f}"
    elif unit == "%":
        return f"{value:.1f}%"
    elif value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"
