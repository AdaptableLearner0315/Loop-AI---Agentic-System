"""Flash router using Claude Haiku for fast intent classification.

Classifies user utterance into tier (1 or 2) with structured parameters.
Target latency: <500ms.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

from anthropic import Anthropic

from voice.prompts_voice import ROUTER_SYSTEM_PROMPT
from voice.session_state import SessionState

logger = logging.getLogger(__name__)

# Haiku model for fast classification
ROUTER_MODEL = "claude-haiku-4-5-20251001"


class RouterResult:
    """Parsed result from the flash router."""

    def __init__(self, data: Dict[str, Any]):
        self.tier: str = data.get("tier", "tier_1")
        self.topic: str = data.get("topic", "greeting")
        self.period: Optional[str] = data.get("period")
        self.store_id: Optional[int] = data.get("store_id")
        self.detail: str = data.get("detail", "")
        self.raw = data

    def __repr__(self) -> str:
        return f"RouterResult(tier={self.tier}, topic={self.topic}, period={self.period})"


class FlashRouter:
    """Fast intent classifier using Claude Haiku."""

    def __init__(self):
        self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    async def classify(
        self, utterance: str, session: SessionState
    ) -> RouterResult:
        """Classify a user utterance into tier + parameters.

        Args:
            utterance: The user's spoken text (from STT).
            session: Current session state for context.

        Returns:
            RouterResult with tier, topic, period, store_id, detail.
        """
        context = session.get_context_summary() if session.turn_count > 0 else ""
        user_message = f"{context}\n\nUser utterance: {utterance}" if context else f"User utterance: {utterance}"

        try:
            response = self._client.messages.create(
                model=ROUTER_MODEL,
                max_tokens=200,
                system=ROUTER_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )

            text = response.content[0].text.strip()
            # Extract JSON from response (handle potential wrapping)
            json_start = text.find("{")
            json_end = text.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                data = json.loads(text[json_start:json_end])
            else:
                logger.warning(f"Router returned non-JSON: {text}")
                data = self._fallback_classify(utterance)

            return RouterResult(data)

        except json.JSONDecodeError as e:
            logger.warning(f"Router JSON parse error: {e}")
            return RouterResult(self._fallback_classify(utterance))
        except Exception as e:
            logger.error(f"Router error: {e}")
            return RouterResult(self._fallback_classify(utterance))

    def _fallback_classify(self, utterance: str) -> Dict[str, Any]:
        """Rule-based fallback when Haiku call fails."""
        lower = utterance.lower().strip()
        words = set(lower.replace("!", "").replace("?", "").replace(",", "").split())

        # Greetings (check word boundaries, not substrings)
        if words & {"hi", "hey", "hello"} or "good morning" in lower or "good afternoon" in lower:
            return {"tier": "tier_1", "topic": "greeting", "period": None, "store_id": None, "detail": "greeting"}

        # Farewells
        if words & {"thanks", "bye", "goodbye"} or "that's all" in lower or "see you" in lower:
            return {"tier": "tier_1", "topic": "farewell", "period": None, "store_id": None, "detail": "farewell"}

        # Sales
        if "sales" in lower or "revenue" in lower:
            period = self._extract_period(lower)
            if any(w in lower for w in ["why", "how come", "reason", "explain", "drop", "increase"]):
                return {"tier": "tier_2", "topic": "general_analysis", "period": period, "store_id": None, "detail": "sales analysis"}
            return {"tier": "tier_1", "topic": "sales", "period": period, "store_id": None, "detail": "sales lookup"}

        # Orders
        if "order" in lower:
            period = self._extract_period(lower)
            return {"tier": "tier_1", "topic": "orders", "period": period, "store_id": None, "detail": "order lookup"}

        # Marketing
        if any(w in lower for w in ["marketing", "campaign", "ad", "promo", "roi"]):
            return {"tier": "tier_1", "topic": "marketing", "period": "last_30_days", "store_id": None, "detail": "marketing summary"}

        # Errors
        if any(w in lower for w in ["error", "mistake", "issue", "problem", "dispute"]):
            return {"tier": "tier_1", "topic": "errors", "period": "last_30_days", "store_id": None, "detail": "error rate"}

        # Items
        if any(w in lower for w in ["top item", "best seller", "popular", "selling"]):
            return {"tier": "tier_1", "topic": "top_items", "period": "last_30_days", "store_id": None, "detail": "top items"}

        # Default to tier 2 for anything complex
        return {"tier": "tier_2", "topic": "general_analysis", "period": "last_30_days", "store_id": None, "detail": lower[:100]}

    def _extract_period(self, text: str) -> str:
        """Extract time period from utterance text."""
        if "today" in text:
            return "today"
        if "this week" in text or "the week" in text:
            return "this_week"
        if "last week" in text:
            return "last_week"
        if "this month" in text:
            return "this_month"
        if "last month" in text:
            return "last_month"
        if "30 day" in text or "month" in text:
            return "last_30_days"
        if "7 day" in text or "week" in text:
            return "last_7_days"
        return "this_week"  # sensible default
