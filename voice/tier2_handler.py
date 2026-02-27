"""Tier 2 handler: progressive response with headline + Sonnet tool-use analysis.

Phase 1: Immediate headline from metrics cache.
Phase 2: Deep analysis via Claude Sonnet with SQL tool-use.
Yields text chunks for progressive TTS streaming.
"""

import json
import logging
import os
import time
from typing import AsyncIterator, Optional

from anthropic import Anthropic

from voice.metrics_cache import MetricsCache
from voice.prompts_voice import TIER2_HEADLINE_TEMPLATE, TIER2_SYSTEM_PROMPT
from voice.response_composer import compose_for_voice
from voice.router import RouterResult
from voice.session_state import SessionState

logger = logging.getLogger(__name__)

ANALYSIS_MODEL = "claude-sonnet-4-6-20250514"
MAX_TOOL_ROUNDS = 3

# Tool definition for Sonnet tool-use
SQL_TOOL = {
    "name": "run_sql",
    "description": (
        "Execute a ClickHouse SQL query against the restaurant analytics database. "
        "All tables are in the 'db' database — always use db.table_name prefix. "
        "Returns rows as JSON. Keep queries focused and use LIMIT when exploring."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The ClickHouse SQL query to execute. Must use db.table_name prefix.",
            },
            "description": {
                "type": "string",
                "description": "Brief description of what this query computes.",
            },
        },
        "required": ["query"],
    },
}


class Tier2Handler:
    """Handle tier 2 (complex analysis) voice responses with progressive delivery."""

    def __init__(self, cache: MetricsCache):
        self._cache = cache
        self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    async def handle(
        self, route: RouterResult, session: SessionState
    ) -> str:
        """Generate a progressive voice response.

        Returns the full response text (headline + analysis combined).
        For streaming pipelines, use handle_stream() instead.
        """
        result_parts = []

        # Phase 1: Immediate headline from cache
        headline = self._get_headline(route, session)
        if headline:
            result_parts.append(headline)

        # Phase 2: Deep analysis via Sonnet with tool-use
        analysis = await self._deep_analysis(route, session)
        if analysis:
            result_parts.append(analysis)

        full_response = " ".join(result_parts)
        session.record_data(f"analysis_{route.topic}", full_response)
        return compose_for_voice(full_response, session.turn_count)

    async def handle_stream(
        self, route: RouterResult, session: SessionState
    ) -> AsyncIterator[str]:
        """Yield progressive text chunks for TTS streaming.

        First yields the cache headline (immediate), then streams
        the tool-use analysis result sentence by sentence.
        """
        # Phase 1: Immediate headline
        headline = self._get_headline(route, session)
        if headline:
            yield compose_for_voice(headline, session.turn_count)

        # Phase 2: Stream analysis with tool-use
        async for chunk in self._stream_analysis(route, session):
            yield chunk

    def _get_headline(self, route: RouterResult, session: SessionState) -> str:
        """Get immediate headline from cache for progressive delivery."""
        store_id = route.store_id or session.active_store_id
        topic = route.topic if route.topic != "general_analysis" else "sales"
        headline = self._cache.get_headline(topic, store_id)

        if headline and "No " not in headline:
            return TIER2_HEADLINE_TEMPLATE.format(headline=headline)
        return "Let me look into that for you."

    async def _deep_analysis(
        self, route: RouterResult, session: SessionState
    ) -> str:
        """Run deep analysis using Claude Sonnet with SQL tool-use."""
        store_id = route.store_id or session.active_store_id
        context = session.get_context_summary() if session.turn_count > 0 else ""

        # Build data context from cache
        metrics = self._cache.get_store_metrics(store_id)
        data_summary = self._build_data_summary(metrics)
        user_message = self._build_analysis_prompt(route, context, data_summary, store_id)

        messages = [{"role": "user", "content": user_message}]

        try:
            # Multi-turn tool-use loop
            for _ in range(MAX_TOOL_ROUNDS):
                response = self._client.messages.create(
                    model=ANALYSIS_MODEL,
                    max_tokens=500,
                    system=TIER2_SYSTEM_PROMPT,
                    tools=[SQL_TOOL],
                    messages=messages,
                )

                # Check if model wants to use a tool
                if response.stop_reason == "tool_use":
                    # Process tool calls and build tool results
                    assistant_content = response.content
                    tool_results = []

                    for block in assistant_content:
                        if block.type == "tool_use":
                            result = self._execute_tool(block.name, block.input)
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            })

                    # Append assistant message and tool results for next round
                    messages.append({"role": "assistant", "content": assistant_content})
                    messages.append({"role": "user", "content": tool_results})
                else:
                    # Model finished — extract text response
                    text_parts = [
                        block.text for block in response.content if block.type == "text"
                    ]
                    return " ".join(text_parts).strip()

            # Exhausted tool rounds — get whatever text was produced
            return "I found some interesting patterns but let me summarize what I have so far."

        except Exception as e:
            logger.error(f"Tier 2 analysis error: {e}")
            return "I'm having trouble running that analysis right now. Could you try asking again?"

    async def _stream_analysis(
        self, route: RouterResult, session: SessionState
    ) -> AsyncIterator[str]:
        """Stream analysis from Sonnet with tool-use, yielding sentence-sized chunks.

        Uses a non-streaming multi-turn tool loop, then yields the final
        response sentence by sentence for TTS pacing.
        """
        store_id = route.store_id or session.active_store_id
        context = session.get_context_summary() if session.turn_count > 0 else ""

        metrics = self._cache.get_store_metrics(store_id)
        data_summary = self._build_data_summary(metrics)
        user_message = self._build_analysis_prompt(route, context, data_summary, store_id)

        messages = [{"role": "user", "content": user_message}]
        filler_yielded = False
        start_time = time.monotonic()

        try:
            # Multi-turn tool-use loop (non-streaming since tool calls need round-trips)
            for round_num in range(MAX_TOOL_ROUNDS):
                response = self._client.messages.create(
                    model=ANALYSIS_MODEL,
                    max_tokens=500,
                    system=TIER2_SYSTEM_PROMPT,
                    tools=[SQL_TOOL],
                    messages=messages,
                )

                if response.stop_reason == "tool_use":
                    # Inject filler if this is taking a while
                    elapsed = time.monotonic() - start_time
                    if elapsed > 4 and not filler_yielded:
                        filler = self._cache.get_tangential_insight(
                            store_id, exclude_topic=route.topic
                        )
                        if filler:
                            filler_yielded = True
                            yield compose_for_voice(
                                f"While I crunch those numbers — by the way, {filler}."
                            )

                    # Execute tool calls
                    assistant_content = response.content
                    tool_results = []
                    for block in assistant_content:
                        if block.type == "tool_use":
                            logger.info(
                                f"Tier 2 SQL (round {round_num + 1}): "
                                f"{block.input.get('description', block.input.get('query', '')[:80])}"
                            )
                            result = self._execute_tool(block.name, block.input)
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            })

                    messages.append({"role": "assistant", "content": assistant_content})
                    messages.append({"role": "user", "content": tool_results})
                else:
                    # Final response — yield sentence by sentence
                    text_parts = [
                        block.text for block in response.content if block.type == "text"
                    ]
                    full_text = " ".join(text_parts).strip()
                    for sentence in self._split_sentences(full_text):
                        yield compose_for_voice(sentence)
                    return

            # Exhausted tool rounds
            yield compose_for_voice(
                "I looked at several angles on this. Let me know if you want me to dig deeper."
            )

        except Exception as e:
            logger.error(f"Tier 2 stream error: {e}")
            yield "I'm having trouble with that analysis. Could you try again?"

    def _execute_tool(self, tool_name: str, tool_input: dict) -> str:
        """Execute a tool call and return the result as a string."""
        if tool_name == "run_sql":
            query = tool_input.get("query", "")
            desc = tool_input.get("description", "")
            logger.info(f"Executing SQL: {desc or query[:80]}")

            try:
                rows = self._cache.run_adhoc_query(query)
                if not rows:
                    return json.dumps({"result": "Query returned 0 rows.", "query": query})

                # Truncate large results for context window efficiency
                truncated = rows[:50]
                result = {
                    "rows": truncated,
                    "total_rows": len(rows),
                    "query": query,
                }
                if len(rows) > 50:
                    result["note"] = f"Showing first 50 of {len(rows)} rows."
                return json.dumps(result)
            except Exception as e:
                logger.error(f"SQL execution error: {e}")
                return json.dumps({"error": str(e), "query": query})
        else:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentence-sized chunks for TTS pacing."""
        sentences = []
        buffer = ""
        for char in text:
            buffer += char
            if char in ".!?" and len(buffer.strip()) > 10:
                sentences.append(buffer.strip())
                buffer = ""
        if buffer.strip():
            sentences.append(buffer.strip())
        return sentences

    def _build_data_summary(self, metrics: dict) -> str:
        """Build a concise data summary for the analysis prompt."""
        if not metrics:
            return "No pre-computed data available."

        parts = []
        for key in [
            "sales_this_week", "sales_last_week", "sales_wow_change_pct",
            "sales_this_month", "sales_last_month", "sales_mom_change_pct",
            "orders_this_week", "orders_last_week",
            "aov_this_week", "aov_last_week",
            "marketing_spend_30d", "marketing_revenue_30d", "marketing_roi_30d",
            "error_rate_30d",
        ]:
            val = metrics.get(key)
            if val is not None:
                label = key.replace("_", " ").title()
                if isinstance(val, float):
                    parts.append(f"{label}: {val:,.2f}")
                else:
                    parts.append(f"{label}: {val}")

        # Top items
        top_items = metrics.get("top_items", [])
        if top_items:
            items_str = ", ".join(f"{it['name']} ({it['count']} orders)" for it in top_items[:3])
            parts.append(f"Top Items: {items_str}")

        # Channel breakdown
        channels = metrics.get("channel_breakdown", [])
        if channels:
            ch_str = ", ".join(f"{ch['channel']} ({ch['orders']} orders)" for ch in channels[:3])
            parts.append(f"Channels: {ch_str}")

        return "\n".join(parts)

    def _build_analysis_prompt(
        self,
        route: RouterResult,
        context: str,
        data_summary: str,
        store_id: Optional[int],
    ) -> str:
        """Build the user message for the analysis LLM call."""
        store_label = f"store {store_id}" if store_id else "all stores"
        period = route.period or "this_week"

        prompt = f"""Question: {route.detail}
Period: {period}
Scope: {store_label}

Pre-computed metrics (from cache — use run_sql tool for deeper analysis):
{data_summary}
"""
        if context:
            prompt += f"\n{context}"

        prompt += """

Use the run_sql tool to query the database if the pre-computed metrics above don't
fully answer the question. Then provide a brief voice-friendly analysis. Lead with
the key finding, add one supporting detail, and end with a suggestion if appropriate.
Keep it under 60 words total."""

        return prompt
