"""Tier 1 handler: cache lookup → template-based voice response.

Handles simple metric lookups with no LLM call needed.
Data comes from pre-computed MetricsCache.
"""

import logging
import random
from typing import Optional

from voice.metrics_cache import MetricsCache
from voice.prompts_voice import FAREWELL_RESPONSES, GREETING_RESPONSES
from voice.response_composer import add_proactive_suggestion, compose_for_voice
from voice.router import RouterResult
from voice.session_state import SessionState

logger = logging.getLogger(__name__)


class Tier1Handler:
    """Handle tier 1 (cached) voice responses."""

    def __init__(self, cache: MetricsCache):
        self._cache = cache

    async def handle(self, route: RouterResult, session: SessionState) -> str:
        """Generate a voice response from cached data.

        Args:
            route: Router classification result.
            session: Current session state.

        Returns:
            Voice-friendly response string.
        """
        topic = route.topic
        period = route.period or "this_week"
        store_id = route.store_id or session.active_store_id

        # Handle greetings and farewells without data lookup
        if topic == "greeting":
            return random.choice(GREETING_RESPONSES)

        if topic == "farewell":
            session.reset()
            return random.choice(FAREWELL_RESPONSES)

        # Update session with store context
        if store_id:
            session.set_store(store_id)

        # Get headline from cache
        headline = self._cache.get_headline(topic, store_id)

        # For sales/orders, also provide period-specific data if requested
        if topic == "sales" and period:
            response = self._sales_response(period, store_id)
        elif topic == "orders" and period:
            response = self._orders_response(period, store_id)
        else:
            response = headline

        # Record what data was surfaced
        session.record_data(f"{topic}_{period}", response)

        # Compose for voice (round numbers, strip markdown)
        response = compose_for_voice(response, session.turn_count)

        # Add proactive suggestion for early turns
        response = add_proactive_suggestion(response, session.turn_count)

        return response

    def _sales_response(self, period: str, store_id: Optional[int]) -> str:
        """Build sales response for a specific period."""
        sales = self._cache.get_metric("sales", period, store_id)
        orders = self._cache.get_metric("orders", period, store_id)
        aov = self._cache.get_metric("aov", period, store_id)
        metrics = self._cache.get_store_metrics(store_id)
        wow = metrics.get("sales_wow_change_pct")

        period_label = period.replace("_", " ")
        parts = []

        if sales is not None and sales > 0:
            parts.append(f"Your sales for {period_label} are ${sales:,.0f}")
        elif sales is not None:
            parts.append(f"No sales recorded for {period_label}")
        else:
            return self._cache.get_headline("sales", store_id)

        if orders:
            parts.append(f"from {orders:,} orders")

        if aov and aov > 0:
            parts.append(f"with an average of ${aov:,.2f} per order")

        response = " ".join(parts) + "."

        # Add WoW context for weekly queries
        if period in ("this_week", "last_7_days") and wow is not None:
            direction = "up" if wow > 0 else "down"
            response += f" That's {direction} {abs(wow):.1f}% compared to last week."

        return response

    def _orders_response(self, period: str, store_id: Optional[int]) -> str:
        """Build orders response for a specific period."""
        orders = self._cache.get_metric("orders", period, store_id)
        aov = self._cache.get_metric("aov", period, store_id)
        sales = self._cache.get_metric("sales", period, store_id)

        period_label = period.replace("_", " ")
        parts = []

        if orders is not None and orders > 0:
            parts.append(f"You've had {orders:,} orders for {period_label}")
        else:
            return self._cache.get_headline("orders", store_id)

        if sales:
            parts.append(f"totaling ${sales:,.0f} in sales")

        if aov and aov > 0:
            parts.append(f"The average order value is ${aov:,.2f}")

        return ". ".join(parts) + "."
