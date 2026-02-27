"""Weekly batch monitoring — sample production conversations and detect regressions.

Scans trajectory logs from the past week, runs LLM judges on a sample,
computes aggregate scores, and detects regressions vs the previous period.
Outputs alerts for score drops, critical failures, and latency spikes.

Usage:
    python eval/weekly_monitor.py                    # Run weekly check
    python eval/weekly_monitor.py --sample-pct 20    # Sample 20% of logs
    python eval/weekly_monitor.py --alert-only        # Only show alerts
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"

# Alert thresholds
ALERT_THRESHOLDS = {
    "score_drop_threshold": 0.5,         # Alert if any dimension drops >0.5 WoW
    "critical_failure_rate_pct": 2.0,    # Alert if critical failures exceed 2%
    "p90_latency_ms": 12000,             # Alert if p90 latency exceeds 12s
    "min_correctness_avg": 3.5,          # Alert if correctness avg drops below
    "min_satisfaction_avg": 3.0,         # Alert if satisfaction avg drops below
}


def load_trajectory_logs(
    results_dir: Path = RESULTS_DIR,
    days: int = 7,
) -> List[Dict[str, Any]]:
    """Load trajectory logs from the results directory."""
    logs = []
    cutoff = datetime.now() - timedelta(days=days)

    if not results_dir.exists():
        return logs

    for path in results_dir.glob("trajectory_*.json"):
        try:
            mod_time = datetime.fromtimestamp(path.stat().st_mtime)
            if mod_time >= cutoff:
                with open(path) as f:
                    data = json.load(f)
                    data["_file"] = str(path)
                    data["_mod_time"] = mod_time.isoformat()
                    logs.append(data)
        except Exception as e:
            logger.warning(f"Failed to load {path}: {e}")

    return logs


def sample_turns(logs: List[Dict], sample_pct: float = 10.0) -> List[Dict]:
    """Sample individual turns from trajectory logs for judging."""
    import random
    all_turns = []

    for log in logs:
        for turn in log.get("turns", []):
            turn["_session_id"] = log.get("session_id", "unknown")
            turn["_store_id"] = log.get("store_id")
            all_turns.append(turn)

    if not all_turns:
        return []

    sample_size = max(1, int(len(all_turns) * sample_pct / 100))
    return random.sample(all_turns, min(sample_size, len(all_turns)))


def compute_scores(sampled_turns: List[Dict], use_judge: bool = True) -> Dict[str, Any]:
    """Run judges on sampled turns and compute aggregate scores."""
    results = {
        "total_sampled": len(sampled_turns),
        "judged": 0,
        "tool_calling_scores": {},
        "trajectory_scores": {},
        "critical_failures": 0,
        "latencies": [],
    }

    if not use_judge or not sampled_turns:
        # Just compute latency stats
        for turn in sampled_turns:
            metrics = turn.get("metrics", {})
            lat = metrics.get("total_response_ms", 0)
            if lat > 0:
                results["latencies"].append(lat)
        return results

    from eval.judges.tool_calling_judge import ToolCallingJudge
    from eval.judges.trajectory_judge import TrajectoryJudge

    tc_judge = ToolCallingJudge()
    traj_judge = TrajectoryJudge()

    tc_dims = {"tool_selection": [], "parameter_accuracy": [], "completeness": [], "efficiency": []}
    tj_dims = {"answer_correctness": [], "insight_quality": [], "voice_appropriateness": [], "overall_satisfaction": []}

    for i, turn in enumerate(sampled_turns):
        print(f"  Judging sample {i + 1}/{len(sampled_turns)}...", end=" ", flush=True)

        try:
            tc_score = tc_judge.evaluate(turn)
            if tc_score.tool_selection > 0:
                tc_dims["tool_selection"].append(tc_score.tool_selection)
                tc_dims["parameter_accuracy"].append(tc_score.parameter_accuracy)
                tc_dims["completeness"].append(tc_score.completeness)
                tc_dims["efficiency"].append(tc_score.efficiency)
                if tc_score.has_critical_failure:
                    results["critical_failures"] += 1

            tj_score = traj_judge.evaluate(turn)
            if tj_score.answer_correctness > 0:
                tj_dims["answer_correctness"].append(tj_score.answer_correctness)
                tj_dims["insight_quality"].append(tj_score.insight_quality)
                tj_dims["voice_appropriateness"].append(tj_score.voice_appropriateness)
                tj_dims["overall_satisfaction"].append(tj_score.overall_satisfaction)
                if tj_score.has_critical_failure:
                    results["critical_failures"] += 1

            results["judged"] += 1
            print(f"tc={tc_score.average:.1f} tj={tj_score.average:.1f}")

        except Exception as e:
            print(f"ERROR: {e}")

        # Collect latency
        metrics = turn.get("metrics", {})
        lat = metrics.get("total_response_ms", 0)
        if lat > 0:
            results["latencies"].append(lat)

    # Compute averages
    for key, vals in tc_dims.items():
        if vals:
            results["tool_calling_scores"][key] = round(sum(vals) / len(vals), 2)
    for key, vals in tj_dims.items():
        if vals:
            results["trajectory_scores"][key] = round(sum(vals) / len(vals), 2)

    return results


def load_previous_scores(results_dir: Path = RESULTS_DIR) -> Optional[Dict[str, Any]]:
    """Load the most recent weekly monitoring report for comparison."""
    reports = sorted(results_dir.glob("weekly_report_*.json"), reverse=True)
    if len(reports) >= 2:
        # Skip the current one (index 0), load the previous (index 1)
        with open(reports[1]) as f:
            return json.load(f)
    return None


def detect_alerts(
    current: Dict[str, Any],
    previous: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Detect alerts based on thresholds and regressions."""
    alerts = []

    # Check absolute thresholds
    correctness = current.get("trajectory_scores", {}).get("answer_correctness", 5.0)
    if correctness < ALERT_THRESHOLDS["min_correctness_avg"]:
        alerts.append({
            "level": "critical",
            "message": f"Answer correctness avg ({correctness:.2f}) below threshold ({ALERT_THRESHOLDS['min_correctness_avg']})",
        })

    satisfaction = current.get("trajectory_scores", {}).get("overall_satisfaction", 5.0)
    if satisfaction < ALERT_THRESHOLDS["min_satisfaction_avg"]:
        alerts.append({
            "level": "critical",
            "message": f"Overall satisfaction avg ({satisfaction:.2f}) below threshold ({ALERT_THRESHOLDS['min_satisfaction_avg']})",
        })

    # Critical failure rate
    total = current.get("total_sampled", 1)
    failures = current.get("critical_failures", 0)
    failure_rate = (failures / total * 100) if total > 0 else 0
    if failure_rate > ALERT_THRESHOLDS["critical_failure_rate_pct"]:
        alerts.append({
            "level": "critical",
            "message": f"Critical failure rate ({failure_rate:.1f}%) exceeds threshold ({ALERT_THRESHOLDS['critical_failure_rate_pct']}%)",
        })

    # Latency
    latencies = current.get("latencies", [])
    if latencies:
        latencies.sort()
        p90 = latencies[int(len(latencies) * 0.9)]
        if p90 > ALERT_THRESHOLDS["p90_latency_ms"]:
            alerts.append({
                "level": "warning",
                "message": f"p90 latency ({p90:.0f}ms) exceeds threshold ({ALERT_THRESHOLDS['p90_latency_ms']}ms)",
            })

    # Week-over-week regression
    if previous:
        prev_tj = previous.get("trajectory_scores", {})
        curr_tj = current.get("trajectory_scores", {})
        for dim in ["answer_correctness", "insight_quality", "voice_appropriateness", "overall_satisfaction"]:
            prev_val = prev_tj.get(dim, 0)
            curr_val = curr_tj.get(dim, 0)
            if prev_val > 0 and curr_val > 0:
                drop = prev_val - curr_val
                if drop > ALERT_THRESHOLDS["score_drop_threshold"]:
                    alerts.append({
                        "level": "warning",
                        "message": f"{dim} dropped {drop:.2f} points WoW ({prev_val:.2f} → {curr_val:.2f})",
                    })

    return alerts


def print_monitoring_report(
    scores: Dict[str, Any],
    alerts: List[Dict[str, str]],
) -> None:
    """Print the weekly monitoring report."""
    print("\n" + "=" * 65)
    print("  WEEKLY MONITORING REPORT")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 65)

    print(f"\nSampled: {scores['total_sampled']} turns, Judged: {scores.get('judged', 0)}")
    print(f"Critical failures: {scores.get('critical_failures', 0)}")

    if scores.get("tool_calling_scores"):
        print("\n--- Tool Calling Scores ---")
        for key, val in scores["tool_calling_scores"].items():
            print(f"  {key}: {val:.2f}")

    if scores.get("trajectory_scores"):
        print("\n--- Trajectory Scores ---")
        for key, val in scores["trajectory_scores"].items():
            print(f"  {key}: {val:.2f}")

    latencies = scores.get("latencies", [])
    if latencies:
        latencies.sort()
        print("\n--- Latency ---")
        print(f"  p50: {latencies[len(latencies) // 2]:.0f}ms")
        print(f"  p90: {latencies[int(len(latencies) * 0.9)]:.0f}ms")
        print(f"  max: {max(latencies):.0f}ms")

    if alerts:
        print(f"\n--- ALERTS ({len(alerts)}) ---")
        for alert in alerts:
            icon = "!!" if alert["level"] == "critical" else "--"
            print(f"  [{icon}] {alert['message']}")
    else:
        print("\n--- No alerts ---")

    print("\n" + "=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Weekly batch monitoring")
    parser.add_argument("--sample-pct", type=float, default=10.0, help="Percentage of turns to sample")
    parser.add_argument("--days", type=int, default=7, help="Look back N days")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judging")
    parser.add_argument("--alert-only", action="store_true", help="Only show alerts")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    if not args.no_judge and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set. Use --no-judge for latency-only mode.")
        sys.exit(1)

    # Load trajectory logs
    print(f"Loading trajectory logs from last {args.days} days...")
    logs = load_trajectory_logs(days=args.days)
    print(f"Found {len(logs)} trajectory files")

    if not logs:
        print("No trajectory logs found. Run eval/run_eval.py first to generate logs.")
        return

    # Sample turns
    sampled = sample_turns(logs, sample_pct=args.sample_pct)
    print(f"Sampled {len(sampled)} turns ({args.sample_pct}%)\n")

    if not sampled:
        print("No turns to evaluate.")
        return

    # Score
    scores = compute_scores(sampled, use_judge=not args.no_judge)

    # Load previous for comparison
    previous = load_previous_scores()

    # Detect alerts
    alerts = detect_alerts(scores, previous)

    # Print report
    if not args.alert_only:
        print_monitoring_report(scores, alerts)
    else:
        if alerts:
            for alert in alerts:
                icon = "CRITICAL" if alert["level"] == "critical" else "WARNING"
                print(f"[{icon}] {alert['message']}")
        else:
            print("No alerts.")

    # Save report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"weekly_report_{timestamp}.json"
    report = {
        "timestamp": datetime.now().isoformat(),
        "period_days": args.days,
        "sample_pct": args.sample_pct,
        **scores,
        "alerts": alerts,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
