"""CI/CD evaluation gate script.

Runs the full eval dataset through the voice pipeline (console mode),
collects trajectory logs, scores with both LLM judges, and applies
pass/fail thresholds.

Usage:
    python eval/run_eval.py                    # Run all cases
    python eval/run_eval.py --category tier_1  # Run only tier 1 cases
    python eval/run_eval.py --limit 10         # Run first 10 cases
    python eval/run_eval.py --no-judge         # Skip LLM judging (dry run)
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from eval.trajectory_logger import TrajectoryLogger
from voice.metrics_cache import MetricsCache
from voice.router import FlashRouter
from voice.session_state import SessionState
from voice.tier1_handler import Tier1Handler
from voice.tier2_handler import Tier2Handler

logger = logging.getLogger(__name__)

DATASET_DIR = Path(__file__).parent / "dataset"
RESULTS_DIR = Path(__file__).parent / "results"

# --- Pass/Fail Thresholds ---
THRESHOLDS = {
    "tool_calling": {
        "tool_selection_avg": 4.0,
        "parameter_accuracy_avg": 4.0,
        "no_critical_failures": True,  # no dimension <= 2
    },
    "trajectory": {
        "answer_correctness_avg": 4.0,
        "overall_satisfaction_avg": 3.5,
        "no_critical_failures": True,  # no correctness <= 2, no satisfaction == 1
    },
}


@dataclass
class CaseResult:
    """Result from evaluating a single test case."""
    case_id: str
    utterance: str
    category: str
    tier_actual: str
    tier_expected: str
    topic_actual: str
    topic_expected: str
    response: str
    latency_ms: float
    tool_calls_count: int
    trajectory: Dict[str, Any] = field(default_factory=dict)
    tool_calling_scores: Optional[Dict[str, Any]] = None
    trajectory_scores: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class EvalReport:
    """Aggregated evaluation report."""
    total_cases: int = 0
    passed: bool = True
    case_results: List[CaseResult] = field(default_factory=list)
    aggregate_scores: Dict[str, float] = field(default_factory=dict)
    threshold_results: Dict[str, bool] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    latency_stats: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "passed": self.passed,
            "aggregate_scores": self.aggregate_scores,
            "threshold_results": self.threshold_results,
            "failures": self.failures,
            "latency_stats": self.latency_stats,
            "case_results": [asdict(r) for r in self.case_results],
        }


def load_dataset(category: Optional[str] = None, limit: Optional[int] = None) -> List[Dict]:
    """Load test cases from the dataset directory."""
    cases = []

    for file_name in ["tier1_cases.json", "tier2_cases.json", "edge_cases.json"]:
        file_path = DATASET_DIR / file_name
        if file_path.exists():
            with open(file_path) as f:
                file_cases = json.load(f)
                cases.extend(file_cases)

    # Multi-turn cases need special handling — flatten to single turns for basic eval
    mt_path = DATASET_DIR / "multi_turn.json"
    if mt_path.exists():
        with open(mt_path) as f:
            mt_cases = json.load(f)
            for mt in mt_cases:
                # Use only the first turn for single-turn eval
                # Full multi-turn eval is handled separately
                first_turn = mt["turns"][0]
                cases.append({
                    "id": mt["id"] + "-t1",
                    "utterance": first_turn["utterance"],
                    "category": "multi_turn",
                    "difficulty": mt.get("difficulty", "moderate"),
                    "expected_tier": first_turn.get("expected_tier", "tier_1"),
                    "expected_topic": first_turn.get("expected_topic", "sales"),
                    "expected_period": first_turn.get("expected_period"),
                    "expected_tools": first_turn.get("expected_tools", []),
                    "notes": mt.get("notes", ""),
                })

    if category:
        cases = [c for c in cases if c.get("category") == category]

    if limit:
        cases = cases[:limit]

    return cases


async def run_single_case(
    case: Dict,
    cache: MetricsCache,
    router: FlashRouter,
    tier1: Tier1Handler,
    tier2: Tier2Handler,
    traj_logger: TrajectoryLogger,
) -> CaseResult:
    """Run a single test case through the pipeline."""
    utterance = case["utterance"]
    session = SessionState()

    traj_logger.start_turn(utterance)

    start = time.monotonic()

    # Step 1: Route
    traj_logger.start_step("router", model="claude-haiku-4-5-20251001")
    route = await router.classify(utterance, session)
    traj_logger.end_step(
        input_data=utterance,
        output_data={
            "tier": route.tier,
            "topic": route.topic,
            "period": route.period,
            "detail": route.detail,
        },
    )
    session.add_user_turn(utterance, topic=route.topic, tier=route.tier)

    # Step 2: Handle
    if route.tier == "tier_1":
        traj_logger.start_step("tier1_handler")
        response = await tier1.handle(route, session)
        traj_logger.end_step(
            input_data={"tier": "tier_1", "topic": route.topic},
            output_data=response,
        )
    else:
        traj_logger.start_step("tier2_handler", model="claude-sonnet-4-6-20250514")
        chunks = []
        async for chunk in tier2.handle_stream(route, session):
            chunks.append(chunk)
        response = " ".join(chunks)
        traj_logger.end_step(
            input_data={"tier": "tier_2", "topic": route.topic, "detail": route.detail},
            output_data=response,
        )

    elapsed = (time.monotonic() - start) * 1000
    traj_logger.end_turn(response)

    # Get trajectory for this turn
    trace = traj_logger.get_trace()
    turn_trace = trace.turns[-1].to_dict() if hasattr(trace.turns[-1], "to_dict") else asdict(trace.turns[-1])

    # Count tool calls
    tool_calls_count = sum(
        len(step.get("tool_calls", []))
        for step in turn_trace.get("trajectory", [])
    )

    return CaseResult(
        case_id=case["id"],
        utterance=utterance,
        category=case.get("category", "unknown"),
        tier_actual=route.tier,
        tier_expected=case.get("expected_tier", ""),
        topic_actual=route.topic,
        topic_expected=case.get("expected_topic", ""),
        response=response,
        latency_ms=round(elapsed, 1),
        tool_calls_count=tool_calls_count,
        trajectory=turn_trace,
    )


async def run_multi_turn_case(
    mt_case: Dict,
    cache: MetricsCache,
    router: FlashRouter,
    tier1: Tier1Handler,
    tier2: Tier2Handler,
    traj_logger: TrajectoryLogger,
) -> List[CaseResult]:
    """Run a multi-turn test case, maintaining session across turns."""
    session = SessionState()
    results = []

    for i, turn in enumerate(mt_case["turns"]):
        utterance = turn["utterance"]
        traj_logger.start_turn(utterance)

        start = time.monotonic()

        traj_logger.start_step("router", model="claude-haiku-4-5-20251001")
        route = await router.classify(utterance, session)
        traj_logger.end_step(
            input_data=utterance,
            output_data={"tier": route.tier, "topic": route.topic, "period": route.period},
        )
        session.add_user_turn(utterance, topic=route.topic, tier=route.tier)

        if route.tier == "tier_1":
            traj_logger.start_step("tier1_handler")
            response = await tier1.handle(route, session)
            traj_logger.end_step(
                input_data={"tier": "tier_1", "topic": route.topic},
                output_data=response,
            )
        else:
            traj_logger.start_step("tier2_handler", model="claude-sonnet-4-6-20250514")
            chunks = []
            async for chunk in tier2.handle_stream(route, session):
                chunks.append(chunk)
            response = " ".join(chunks)
            traj_logger.end_step(
                input_data={"tier": "tier_2", "topic": route.topic},
                output_data=response,
            )

        session.add_assistant_turn(response)
        elapsed = (time.monotonic() - start) * 1000
        traj_logger.end_turn(response)

        trace = traj_logger.get_trace()
        turn_trace = asdict(trace.turns[-1])

        results.append(CaseResult(
            case_id=f"{mt_case['id']}-t{i + 1}",
            utterance=utterance,
            category="multi_turn",
            tier_actual=route.tier,
            tier_expected=turn.get("expected_tier", ""),
            topic_actual=route.topic,
            topic_expected=turn.get("expected_topic", ""),
            response=response,
            latency_ms=round(elapsed, 1),
            tool_calls_count=sum(
                len(s.get("tool_calls", [])) for s in turn_trace.get("trajectory", [])
            ),
            trajectory=turn_trace,
        ))

    return results


def score_results(results: List[CaseResult], use_judge: bool = True) -> EvalReport:
    """Score all results and compute aggregate metrics."""
    report = EvalReport(total_cases=len(results), case_results=results)

    if use_judge:
        from eval.judges.tool_calling_judge import ToolCallingJudge
        from eval.judges.trajectory_judge import TrajectoryJudge

        tc_judge = ToolCallingJudge()
        traj_judge = TrajectoryJudge()

        tc_scores = {"tool_selection": [], "parameter_accuracy": [], "completeness": [], "efficiency": []}
        tj_scores = {"answer_correctness": [], "insight_quality": [], "voice_appropriateness": [], "overall_satisfaction": []}

        for r in results:
            if r.error:
                continue

            # Tool calling judge
            print(f"  Judging {r.case_id} (tool calling)...", end=" ", flush=True)
            tc_score = tc_judge.evaluate(r.trajectory)
            r.tool_calling_scores = tc_score.to_dict()
            if tc_score.tool_selection > 0:
                tc_scores["tool_selection"].append(tc_score.tool_selection)
                tc_scores["parameter_accuracy"].append(tc_score.parameter_accuracy)
                tc_scores["completeness"].append(tc_score.completeness)
                tc_scores["efficiency"].append(tc_score.efficiency)
            print(f"avg={tc_score.average:.1f}")

            # Trajectory judge
            print(f"  Judging {r.case_id} (trajectory)...", end=" ", flush=True)
            tj_score = traj_judge.evaluate(r.trajectory)
            r.trajectory_scores = tj_score.to_dict()
            if tj_score.answer_correctness > 0:
                tj_scores["answer_correctness"].append(tj_score.answer_correctness)
                tj_scores["insight_quality"].append(tj_score.insight_quality)
                tj_scores["voice_appropriateness"].append(tj_score.voice_appropriateness)
                tj_scores["overall_satisfaction"].append(tj_score.overall_satisfaction)
            print(f"avg={tj_score.average:.1f}")

            # Check for critical failures
            if tc_score.has_critical_failure:
                report.failures.append(f"{r.case_id}: Tool calling critical failure")
            if tj_score.has_critical_failure:
                report.failures.append(f"{r.case_id}: Trajectory critical failure")

        # Compute averages
        for key, values in tc_scores.items():
            if values:
                report.aggregate_scores[f"tc_{key}"] = round(sum(values) / len(values), 2)
        for key, values in tj_scores.items():
            if values:
                report.aggregate_scores[f"tj_{key}"] = round(sum(values) / len(values), 2)

        # Check thresholds
        tc_sel = report.aggregate_scores.get("tc_tool_selection", 0)
        tc_par = report.aggregate_scores.get("tc_parameter_accuracy", 0)
        tj_cor = report.aggregate_scores.get("tj_answer_correctness", 0)
        tj_sat = report.aggregate_scores.get("tj_overall_satisfaction", 0)

        report.threshold_results["tool_selection_avg_>=_4.0"] = tc_sel >= 4.0
        report.threshold_results["parameter_accuracy_avg_>=_4.0"] = tc_par >= 4.0
        report.threshold_results["answer_correctness_avg_>=_4.0"] = tj_cor >= 4.0
        report.threshold_results["overall_satisfaction_avg_>=_3.5"] = tj_sat >= 3.5
        report.threshold_results["no_critical_failures"] = len(report.failures) == 0

        report.passed = all(report.threshold_results.values())

    # Compute latency stats
    latencies = [r.latency_ms for r in results if r.latency_ms > 0]
    if latencies:
        latencies.sort()
        report.latency_stats = {
            "p50_ms": round(latencies[len(latencies) // 2], 1),
            "p90_ms": round(latencies[int(len(latencies) * 0.9)], 1),
            "p99_ms": round(latencies[int(len(latencies) * 0.99)], 1),
            "mean_ms": round(sum(latencies) / len(latencies), 1),
            "max_ms": round(max(latencies), 1),
        }

    # Latency by tier
    t1_latencies = [r.latency_ms for r in results if r.tier_actual == "tier_1" and r.latency_ms > 0]
    t2_latencies = [r.latency_ms for r in results if r.tier_actual == "tier_2" and r.latency_ms > 0]
    if t1_latencies:
        t1_latencies.sort()
        report.latency_stats["tier1_p90_ms"] = round(t1_latencies[int(len(t1_latencies) * 0.9)], 1)
    if t2_latencies:
        t2_latencies.sort()
        report.latency_stats["tier2_p90_ms"] = round(t2_latencies[int(len(t2_latencies) * 0.9)], 1)

    return report


def print_report(report: EvalReport) -> None:
    """Print a human-readable evaluation report."""
    print("\n" + "=" * 70)
    print("  EVALUATION REPORT")
    print("=" * 70)
    print(f"\nTotal cases: {report.total_cases}")
    print(f"Overall: {'PASS' if report.passed else 'FAIL'}")

    if report.aggregate_scores:
        print("\n--- Aggregate Scores ---")
        for key, val in sorted(report.aggregate_scores.items()):
            print(f"  {key}: {val:.2f}")

    if report.threshold_results:
        print("\n--- Threshold Checks ---")
        for key, passed in report.threshold_results.items():
            status = "PASS" if passed else "FAIL"
            print(f"  [{status}] {key}")

    if report.latency_stats:
        print("\n--- Latency ---")
        for key, val in report.latency_stats.items():
            print(f"  {key}: {val:.0f}")

    if report.failures:
        print(f"\n--- Critical Failures ({len(report.failures)}) ---")
        for f in report.failures:
            print(f"  - {f}")

    # Per-case summary
    print("\n--- Per-Case Summary ---")
    print(f"{'ID':<14} {'Tier':>6} {'Topic':<18} {'Latency':>10} {'Response':<40}")
    print("-" * 92)
    for r in report.case_results:
        tier_match = "+" if r.tier_actual == r.tier_expected else "X"
        topic_match = "+" if r.topic_actual == r.topic_expected else "~"
        response_preview = r.response[:37] + "..." if len(r.response) > 40 else r.response
        print(
            f"{r.case_id:<14} {tier_match}{r.tier_actual:>5} "
            f"{topic_match}{r.topic_actual:<17} "
            f"{r.latency_ms:>8.0f}ms "
            f"{response_preview:<40}"
        )

    print("\n" + "=" * 70)


async def main():
    parser = argparse.ArgumentParser(description="Run voice pipeline evaluation")
    parser.add_argument("--category", choices=["tier_1", "tier_2", "edge_case", "multi_turn"],
                        help="Run only this category")
    parser.add_argument("--limit", type=int, help="Limit number of cases")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judging")
    parser.add_argument("--multi-turn", action="store_true", help="Run multi-turn cases with session")
    parser.add_argument("--output", type=str, help="Output JSON report path")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    # Initialize pipeline components
    print("Initializing metrics cache...")
    cache = MetricsCache()
    router = FlashRouter()
    tier1 = Tier1Handler(cache)
    tier2 = Tier2Handler(cache)

    print(f"Data loaded: {len(cache.store_ids)} stores")
    if cache.data_date_range[0]:
        print(f"Date range: {cache.data_date_range[0]} to {cache.data_date_range[1]}")

    # Load dataset
    cases = load_dataset(category=args.category, limit=args.limit)
    print(f"\nRunning {len(cases)} test cases...\n")

    # Run cases
    all_results = []
    traj_logger = TrajectoryLogger(session_id="eval-run")

    for i, case in enumerate(cases):
        print(f"  [{i + 1}/{len(cases)}] {case['id']}: {case['utterance'][:50]}...", flush=True)
        try:
            result = await run_single_case(case, cache, router, tier1, tier2, traj_logger)
            all_results.append(result)
            print(f"    → {result.tier_actual}/{result.topic_actual} ({result.latency_ms:.0f}ms)")
        except Exception as e:
            logger.error(f"Error running {case['id']}: {e}")
            all_results.append(CaseResult(
                case_id=case["id"],
                utterance=case["utterance"],
                category=case.get("category", ""),
                tier_actual="error",
                tier_expected=case.get("expected_tier", ""),
                topic_actual="error",
                topic_expected=case.get("expected_topic", ""),
                response="",
                latency_ms=0,
                tool_calls_count=0,
                error=str(e),
            ))
            print(f"    ERROR: {e}")

    # Run multi-turn cases if requested
    if args.multi_turn:
        mt_path = DATASET_DIR / "multi_turn.json"
        if mt_path.exists():
            with open(mt_path) as f:
                mt_cases = json.load(f)
            print(f"\nRunning {len(mt_cases)} multi-turn cases...")
            for mt in mt_cases:
                mt_logger = TrajectoryLogger(session_id=f"eval-{mt['id']}")
                print(f"  Multi-turn: {mt['id']} ({len(mt['turns'])} turns)")
                try:
                    mt_results = await run_multi_turn_case(
                        mt, cache, router, tier1, tier2, mt_logger
                    )
                    all_results.extend(mt_results)
                    for mr in mt_results:
                        print(f"    → {mr.case_id}: {mr.tier_actual}/{mr.topic_actual} ({mr.latency_ms:.0f}ms)")
                except Exception as e:
                    print(f"    ERROR: {e}")

    # Score results
    print("\nScoring results...")
    use_judge = not args.no_judge
    report = score_results(all_results, use_judge=use_judge)

    # Print report
    print_report(report)

    # Save report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = args.output or str(RESULTS_DIR / "eval_report.json")
    with open(output_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2, default=str)
    print(f"\nReport saved to: {output_path}")

    # Save trajectory
    traj_logger.save()
    print(f"Trajectory saved to: {RESULTS_DIR}/")

    # Exit with appropriate code
    if not report.passed and use_judge:
        print("\nEVALUATION FAILED — deployment blocked.")
        sys.exit(1)
    elif use_judge:
        print("\nEVALUATION PASSED.")


if __name__ == "__main__":
    asyncio.run(main())
