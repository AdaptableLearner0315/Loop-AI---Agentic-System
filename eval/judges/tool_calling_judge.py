"""LLM Judge: Tool Calling Correctness.

Uses Claude to evaluate whether the agent made the right tool calls
with the correct parameters for a given user utterance.

Scores 4 dimensions (1-5 each):
- Tool Selection: Were the right tools chosen?
- Parameter Accuracy: Were correct parameters passed?
- Completeness: Were any necessary tool calls missing?
- Efficiency: Were there unnecessary/redundant calls?
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from anthropic import Anthropic

logger = logging.getLogger(__name__)

JUDGE_MODEL = "claude-sonnet-4-6-20250514"

TOOL_CALLING_JUDGE_PROMPT = """\
You are evaluating a voice data analyst agent for restaurants.

The agent has access to a ClickHouse database with restaurant data. It uses two approaches:
1. **Pre-computed metrics cache**: Instant lookups for common KPIs (sales, orders, AOV, \
marketing ROI, error rates, top items, channel breakdown).
2. **SQL tool (run_sql)**: Ad-hoc ClickHouse queries for deeper analysis.

Tier 1 queries (simple lookups) should be answered from cache alone — no SQL needed.
Tier 2 queries (complex analysis, root cause, trends) should use SQL when cache data \
is insufficient.

Available tables (all prefixed with db.):
- db.order_level_metrics: ~2M rows, order-level finance data (subtotal, commission, \
channel, fulfillment, error_category, item_list, promo/ad fees)
- db.campaign_kpi: ~220K rows, campaign performance (campaign_sales, campaign_cost, \
campaign_orders, campaign_name, campaign_primary_type)
- db.store_details: 465 rows, store dimension (address, brand_id, chain_id)
- db.campaign_order_mapping: ~397K rows, bridge table (campaign_id → order_id)

USER UTTERANCE: "{utterance}"
CONVERSATION CONTEXT: {context}
ROUTER CLASSIFICATION: {router_output}

TOOLS THE AGENT CALLED:
{tool_calls}

TOOL RESULTS:
{tool_results}

FINAL RESPONSE:
"{final_response}"

Score each dimension 1-5 and provide a brief explanation:

1. TOOL_SELECTION: Were the right tools chosen for this intent?
   5 = Perfect tool choices, exactly what's needed
   4 = Correct tools, minor suboptimality
   3 = Mostly right, missed one useful tool or included one unnecessary
   2 = Significant tool selection errors
   1 = Completely wrong tools for the intent

2. PARAMETER_ACCURACY: Were the correct parameters passed?
   5 = All parameters exactly right (correct metric, time range, filters)
   4 = Minor parameter issue (slightly wrong date range but close)
   3 = One significant parameter error
   2 = Multiple parameter errors
   1 = Parameters are nonsensical

3. COMPLETENESS: Were any necessary tool calls missing?
   5 = All needed data was fetched, no gaps
   4 = Very minor gap that doesn't affect answer quality
   3 = One notable missing tool call that would improve the answer
   2 = Significant gaps — answer is incomplete without more data
   1 = Critical data not fetched

4. EFFICIENCY: Were there unnecessary/redundant tool calls?
   5 = No waste — every call contributed
   4 = One minor redundancy
   3 = Noticeable waste
   2 = Multiple redundant calls adding latency
   1 = Egregiously wasteful

Return your evaluation as JSON:
{{
  "tool_selection": {{"score": <1-5>, "explanation": "..."}},
  "parameter_accuracy": {{"score": <1-5>, "explanation": "..."}},
  "completeness": {{"score": <1-5>, "explanation": "..."}},
  "efficiency": {{"score": <1-5>, "explanation": "..."}},
  "summary": "One sentence overall assessment"
}}

Return ONLY valid JSON, no other text.
"""


@dataclass
class ToolCallingScore:
    """Scores from the tool calling correctness judge."""
    tool_selection: int
    parameter_accuracy: int
    completeness: int
    efficiency: int
    explanations: Dict[str, str]
    summary: str

    @property
    def average(self) -> float:
        return (
            self.tool_selection
            + self.parameter_accuracy
            + self.completeness
            + self.efficiency
        ) / 4.0

    @property
    def has_critical_failure(self) -> bool:
        """Any dimension <= 2 is a critical failure."""
        return min(
            self.tool_selection,
            self.parameter_accuracy,
            self.completeness,
            self.efficiency,
        ) <= 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_selection": self.tool_selection,
            "parameter_accuracy": self.parameter_accuracy,
            "completeness": self.completeness,
            "efficiency": self.efficiency,
            "average": round(self.average, 2),
            "has_critical_failure": self.has_critical_failure,
            "explanations": self.explanations,
            "summary": self.summary,
        }


class ToolCallingJudge:
    """Evaluates tool calling correctness using an LLM judge."""

    def __init__(self):
        self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def evaluate(self, turn_trace: Dict[str, Any]) -> ToolCallingScore:
        """Evaluate a single turn's tool calling correctness.

        Args:
            turn_trace: A TurnTrace dict from the trajectory logger.

        Returns:
            ToolCallingScore with scores and explanations.
        """
        utterance = turn_trace.get("user_utterance", "")
        trajectory = turn_trace.get("trajectory", [])
        final_response = turn_trace.get("final_voice_response", "")

        # Extract router output
        router_output = "N/A"
        for step in trajectory:
            if step.get("component") == "router":
                router_output = json.dumps(step.get("output_data", {}), indent=2)
                break

        # Extract tool calls and results
        tool_calls_text = []
        tool_results_text = []
        for step in trajectory:
            for tc in step.get("tool_calls", []):
                tool_calls_text.append(
                    f"- {tc['tool']}({json.dumps(tc['input_params'])})"
                )
                tool_results_text.append(
                    f"- {tc['tool']}: {tc['output_summary'][:500]}"
                )

        if not tool_calls_text:
            tool_calls_text = ["(No tool calls — answered from cache only)"]
            tool_results_text = ["(No tool results)"]

        prompt = TOOL_CALLING_JUDGE_PROMPT.format(
            utterance=utterance,
            context="(first turn)" if turn_trace.get("turn_id", 1) == 1 else "Multi-turn context present",
            router_output=router_output,
            tool_calls="\n".join(tool_calls_text),
            tool_results="\n".join(tool_results_text),
            final_response=final_response,
        )

        try:
            response = self._client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=800,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()

            # Parse JSON response
            json_start = text.find("{")
            json_end = text.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                result = json.loads(text[json_start:json_end])
            else:
                logger.warning(f"Judge returned non-JSON: {text[:200]}")
                return self._default_score("Failed to parse judge response")

            return ToolCallingScore(
                tool_selection=result["tool_selection"]["score"],
                parameter_accuracy=result["parameter_accuracy"]["score"],
                completeness=result["completeness"]["score"],
                efficiency=result["efficiency"]["score"],
                explanations={
                    "tool_selection": result["tool_selection"]["explanation"],
                    "parameter_accuracy": result["parameter_accuracy"]["explanation"],
                    "completeness": result["completeness"]["explanation"],
                    "efficiency": result["efficiency"]["explanation"],
                },
                summary=result.get("summary", ""),
            )

        except Exception as e:
            logger.error(f"Tool calling judge error: {e}")
            return self._default_score(f"Judge error: {e}")

    def _default_score(self, reason: str) -> ToolCallingScore:
        return ToolCallingScore(
            tool_selection=0,
            parameter_accuracy=0,
            completeness=0,
            efficiency=0,
            explanations={
                "tool_selection": reason,
                "parameter_accuracy": reason,
                "completeness": reason,
                "efficiency": reason,
            },
            summary=reason,
        )
