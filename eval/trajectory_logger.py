"""Structured trajectory logging for voice pipeline evaluation.

Every conversation produces a trace of each pipeline step with:
- Component name, input, output
- Latency in milliseconds
- Tool calls and their results
- Final response and session metadata

Trajectories are stored as JSON files in eval/results/ for judge scoring.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class ToolCallTrace:
    """A single tool call within a pipeline step."""
    tool: str
    input_params: Dict[str, Any]
    output_summary: str
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class StepTrace:
    """A single step in the pipeline trajectory."""
    step: int
    component: str
    input_data: Any = None
    output_data: Any = None
    latency_ms: float = 0.0
    confidence: Optional[float] = None
    model: Optional[str] = None
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnTrace:
    """A single conversation turn with its full trajectory."""
    turn_id: int
    user_utterance: str
    trajectory: List[StepTrace] = field(default_factory=list)
    final_voice_response: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionTrace:
    """Complete session trace for evaluation."""
    session_id: str
    store_id: Optional[int] = None
    turns: List[TurnTrace] = field(default_factory=list)
    session_duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Optional[Path] = None) -> Path:
        """Save trajectory to a JSON file."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        if path is None:
            path = RESULTS_DIR / f"trajectory_{self.session_id}.json"
        path.write_text(self.to_json())
        return path


class TrajectoryLogger:
    """Instruments the voice pipeline to produce structured trajectory logs.

    Usage:
        logger = TrajectoryLogger(session_id="test-001")
        logger.set_store(42)

        # Start a new turn
        logger.start_turn("What's my sales this week?")

        # Log each pipeline step
        logger.start_step("router")
        route = await router.classify(text, session)
        logger.end_step(input_data=text, output_data=route_dict)

        logger.start_step("tier1_handler")
        response = await tier1.handle(route, session)
        logger.end_step(input_data=route_dict, output_data=response)

        # End the turn
        logger.end_turn(response)

        # Get the full session trace
        trace = logger.get_trace()
    """

    def __init__(self, session_id: str = ""):
        import uuid
        self._session_id = session_id or str(uuid.uuid4())[:8]
        self._trace = SessionTrace(session_id=self._session_id)
        self._current_turn: Optional[TurnTrace] = None
        self._current_step: Optional[StepTrace] = None
        self._step_start_time: float = 0.0
        self._turn_start_time: float = 0.0
        self._session_start_time: float = time.monotonic()
        self._step_counter: int = 0

    def set_store(self, store_id: int) -> None:
        self._trace.store_id = store_id

    def start_turn(self, utterance: str) -> None:
        """Begin logging a new conversation turn."""
        turn_id = len(self._trace.turns) + 1
        self._current_turn = TurnTrace(
            turn_id=turn_id,
            user_utterance=utterance,
        )
        self._step_counter = 0
        self._turn_start_time = time.monotonic()

    def start_step(self, component: str, model: Optional[str] = None) -> None:
        """Begin logging a pipeline step within the current turn."""
        self._step_counter += 1
        self._current_step = StepTrace(
            step=self._step_counter,
            component=component,
            model=model,
        )
        self._step_start_time = time.monotonic()

    def add_tool_call(
        self,
        tool: str,
        input_params: Dict[str, Any],
        output_summary: str,
        latency_ms: float = 0.0,
        error: Optional[str] = None,
    ) -> None:
        """Add a tool call trace to the current step."""
        if self._current_step is not None:
            self._current_step.tool_calls.append(
                ToolCallTrace(
                    tool=tool,
                    input_params=input_params,
                    output_summary=output_summary,
                    latency_ms=latency_ms,
                    error=error,
                )
            )

    def end_step(
        self,
        input_data: Any = None,
        output_data: Any = None,
        confidence: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Finish logging the current step and add it to the turn."""
        if self._current_step is None:
            return

        elapsed = (time.monotonic() - self._step_start_time) * 1000
        self._current_step.latency_ms = round(elapsed, 1)
        self._current_step.input_data = input_data
        self._current_step.output_data = output_data
        if confidence is not None:
            self._current_step.confidence = confidence
        if metadata:
            self._current_step.metadata = metadata

        if self._current_turn is not None:
            self._current_turn.trajectory.append(self._current_step)

        self._current_step = None

    def end_turn(self, final_response: str) -> None:
        """Finish logging the current turn."""
        if self._current_turn is None:
            return

        turn_elapsed = (time.monotonic() - self._turn_start_time) * 1000
        self._current_turn.final_voice_response = final_response
        self._current_turn.metrics = {
            "total_response_ms": round(turn_elapsed, 1),
            "step_count": len(self._current_turn.trajectory),
            "total_tool_calls": sum(
                len(s.tool_calls) for s in self._current_turn.trajectory
            ),
        }

        # Compute first-response latency (time to first non-router step output)
        response_steps = [
            s for s in self._current_turn.trajectory
            if s.component not in ("router",)
        ]
        if response_steps:
            first_response_ms = sum(
                s.latency_ms for s in self._current_turn.trajectory
                if s.step <= response_steps[0].step
            )
            self._current_turn.metrics["first_response_ms"] = round(first_response_ms, 1)

        self._trace.turns.append(self._current_turn)
        self._current_turn = None

    def get_trace(self) -> SessionTrace:
        """Get the complete session trace."""
        self._trace.session_duration_ms = round(
            (time.monotonic() - self._session_start_time) * 1000, 1
        )
        return self._trace

    def save(self) -> Path:
        """Save the current trace to disk."""
        return self.get_trace().save()
