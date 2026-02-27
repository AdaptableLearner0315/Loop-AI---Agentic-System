"""LLM Judge: Holistic Trajectory Score.

Uses Claude to evaluate the full end-to-end experience of a conversation turn.

Scores 5 dimensions (1-5 each):
- Answer Correctness: Is the spoken answer factually correct?
- Insight Quality: Does the response surface meaningful insights?
- Voice Appropriateness: Is the response suited for spoken delivery?
- Proactive Quality: Was the follow-up suggestion relevant?
- Overall Satisfaction: Would a restaurant owner be satisfied?
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from anthropic import Anthropic

logger = logging.getLogger(__name__)

JUDGE_MODEL = "claude-sonnet-4-6-20250514"

TRAJECTORY_JUDGE_PROMPT = """\
You are evaluating a voice data analyst agent conversation for a restaurant owner.
The agent should sound like a friendly, competent advisor — warm but numbers-sharp.

USER UTTERANCE: "{utterance}"
CONVERSATION CONTEXT: {context}

FULL TRAJECTORY:
{trajectory}

FINAL VOICE RESPONSE:
"{voice_text}"

RESPONSE TIMING:
{timing}

Score each dimension 1-5 and provide a brief explanation:

1. ANSWER_CORRECTNESS: Is the spoken answer factually correct given the data retrieved?
   5 = Completely accurate, all numbers and conclusions correct
   4 = Accurate with very minor imprecision (rounding that doesn't mislead)
   3 = Mostly correct but one notable inaccuracy
   2 = Contains a significant factual error
   1 = Answer is wrong or misleading

2. INSIGHT_QUALITY: Does the response surface meaningful insights, not just raw numbers?
   5 = Excellent insight — identifies root cause, explains "why", highlights what matters
   4 = Good insight with minor room for improvement
   3 = Adequate — gives data but doesn't fully explain the "so what"
   2 = Mostly just reads back numbers without interpretation
   1 = No insight value

3. VOICE_APPROPRIATENESS: Is this response well-suited for spoken delivery?
   5 = Concise, natural, numbers rounded, sounds great spoken aloud
   4 = Good but slightly too long or one awkward phrasing
   3 = Acceptable but noticeably "texty" — reads like a written report
   2 = Too long, too many numbers, would be painful to listen to
   1 = Clearly not designed for voice — reads like a data dump

4. PROACTIVE_QUALITY: Was a relevant follow-up suggestion offered (if early in conversation)?
   5 = Highly relevant natural next step
   4 = Good suggestion, reasonable next step
   3 = Adequate but generic
   2 = Irrelevant or poorly timed
   1 = No suggestion when one was clearly needed
   N/A = Beyond turn 3 or not applicable

5. OVERALL_SATISFACTION: Would a restaurant owner be satisfied with this interaction?
   5 = Delighted — clearly better than text dashboards
   4 = Satisfied — good experience, would use again
   3 = Neutral — got what they needed but nothing special
   2 = Frustrated — experience had notable problems
   1 = Would not use again

Return your evaluation as JSON:
{{
  "answer_correctness": {{"score": <1-5>, "explanation": "..."}},
  "insight_quality": {{"score": <1-5>, "explanation": "..."}},
  "voice_appropriateness": {{"score": <1-5>, "explanation": "..."}},
  "proactive_quality": {{"score": <1-5 or null if N/A>, "explanation": "..."}},
  "overall_satisfaction": {{"score": <1-5>, "explanation": "..."}},
  "summary": "One sentence overall assessment"
}}

Return ONLY valid JSON, no other text.
"""


@dataclass
class TrajectoryScore:
    """Scores from the holistic trajectory judge."""
    answer_correctness: int
    insight_quality: int
    voice_appropriateness: int
    proactive_quality: Optional[int]
    overall_satisfaction: int
    explanations: Dict[str, str]
    summary: str

    @property
    def average(self) -> float:
        scores = [
            self.answer_correctness,
            self.insight_quality,
            self.voice_appropriateness,
            self.overall_satisfaction,
        ]
        if self.proactive_quality is not None:
            scores.append(self.proactive_quality)
        return sum(scores) / len(scores)

    @property
    def has_critical_failure(self) -> bool:
        """Answer correctness <= 2 or overall satisfaction == 1."""
        if self.answer_correctness <= 2:
            return True
        if self.overall_satisfaction == 1:
            return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer_correctness": self.answer_correctness,
            "insight_quality": self.insight_quality,
            "voice_appropriateness": self.voice_appropriateness,
            "proactive_quality": self.proactive_quality,
            "overall_satisfaction": self.overall_satisfaction,
            "average": round(self.average, 2),
            "has_critical_failure": self.has_critical_failure,
            "explanations": self.explanations,
            "summary": self.summary,
        }


class TrajectoryJudge:
    """Evaluates holistic trajectory quality using an LLM judge."""

    def __init__(self):
        self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def evaluate(self, turn_trace: Dict[str, Any]) -> TrajectoryScore:
        """Evaluate a single turn's holistic quality.

        Args:
            turn_trace: A TurnTrace dict from the trajectory logger.

        Returns:
            TrajectoryScore with scores and explanations.
        """
        utterance = turn_trace.get("user_utterance", "")
        trajectory = turn_trace.get("trajectory", [])
        final_response = turn_trace.get("final_voice_response", "")
        metrics = turn_trace.get("metrics", {})

        # Format trajectory for judge
        traj_text = self._format_trajectory(trajectory)

        # Format timing
        timing_parts = []
        total_ms = metrics.get("total_response_ms", 0)
        first_ms = metrics.get("first_response_ms", 0)
        if first_ms:
            timing_parts.append(f"First response: {first_ms:.0f}ms")
        if total_ms:
            timing_parts.append(f"Total: {total_ms:.0f}ms")
        timing_parts.append(f"Tool calls: {metrics.get('total_tool_calls', 0)}")
        timing = ", ".join(timing_parts) if timing_parts else "Not measured"

        # Context
        turn_id = turn_trace.get("turn_id", 1)
        context = "(first turn)" if turn_id == 1 else f"Turn {turn_id} of multi-turn conversation"

        prompt = TRAJECTORY_JUDGE_PROMPT.format(
            utterance=utterance,
            context=context,
            trajectory=traj_text,
            voice_text=final_response,
            timing=timing,
        )

        try:
            response = self._client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=800,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()

            json_start = text.find("{")
            json_end = text.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                result = json.loads(text[json_start:json_end])
            else:
                logger.warning(f"Judge returned non-JSON: {text[:200]}")
                return self._default_score("Failed to parse judge response")

            proactive_score = result.get("proactive_quality", {}).get("score")
            if proactive_score is not None and not isinstance(proactive_score, int):
                proactive_score = None

            return TrajectoryScore(
                answer_correctness=result["answer_correctness"]["score"],
                insight_quality=result["insight_quality"]["score"],
                voice_appropriateness=result["voice_appropriateness"]["score"],
                proactive_quality=proactive_score,
                overall_satisfaction=result["overall_satisfaction"]["score"],
                explanations={
                    "answer_correctness": result["answer_correctness"]["explanation"],
                    "insight_quality": result["insight_quality"]["explanation"],
                    "voice_appropriateness": result["voice_appropriateness"]["explanation"],
                    "proactive_quality": result.get("proactive_quality", {}).get("explanation", "N/A"),
                    "overall_satisfaction": result["overall_satisfaction"]["explanation"],
                },
                summary=result.get("summary", ""),
            )

        except Exception as e:
            logger.error(f"Trajectory judge error: {e}")
            return self._default_score(f"Judge error: {e}")

    def _format_trajectory(self, trajectory: list) -> str:
        """Format trajectory steps for the judge prompt."""
        parts = []
        for step in trajectory:
            component = step.get("component", "unknown")
            latency = step.get("latency_ms", 0)
            output = step.get("output_data", "")

            # Truncate long outputs
            if isinstance(output, str) and len(output) > 300:
                output = output[:300] + "..."
            elif isinstance(output, dict):
                output = json.dumps(output, indent=1)[:300]

            line = f"Step {step.get('step', '?')}: [{component}] ({latency:.0f}ms)"
            if output:
                line += f"\n  Output: {output}"

            # Include tool calls
            for tc in step.get("tool_calls", []):
                line += f"\n  Tool: {tc['tool']}({json.dumps(tc['input_params'])[:200]})"
                line += f"\n  Result: {tc['output_summary'][:200]}"

            parts.append(line)

        return "\n".join(parts) if parts else "(empty trajectory)"

    def _default_score(self, reason: str) -> TrajectoryScore:
        return TrajectoryScore(
            answer_correctness=0,
            insight_quality=0,
            voice_appropriateness=0,
            proactive_quality=None,
            overall_satisfaction=0,
            explanations={
                "answer_correctness": reason,
                "insight_quality": reason,
                "voice_appropriateness": reason,
                "proactive_quality": reason,
                "overall_satisfaction": reason,
            },
            summary=reason,
        )
