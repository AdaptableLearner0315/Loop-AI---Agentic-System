"""Latency benchmarking for voice pipeline components.

Measures p50/p90/p99 latency for each pipeline component:
- Router classification (Haiku)
- Tier 1 cache lookup + response
- Tier 2 analysis (Sonnet + SQL tool-use)
- Response composition

Usage:
    python eval/latency_bench.py              # Run full benchmark
    python eval/latency_bench.py --rounds 20  # Custom number of rounds
"""

import argparse
import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from voice.metrics_cache import MetricsCache
from voice.response_composer import compose_for_voice
from voice.router import FlashRouter
from voice.session_state import SessionState
from voice.tier1_handler import Tier1Handler
from voice.tier2_handler import Tier2Handler


# Representative test utterances for each tier
TIER1_UTTERANCES = [
    "What's my sales this week?",
    "How many orders did I get?",
    "What are my top selling items?",
    "How's my marketing ROI?",
    "What's my error rate?",
]

TIER2_UTTERANCES = [
    "Why did sales drop last week?",
    "Which campaigns are performing best?",
    "What's causing high error rates?",
    "Compare my DoorDash and UberEats performance",
    "How has my average order value trended?",
]


@dataclass
class LatencyResult:
    component: str
    latencies_ms: List[float] = field(default_factory=list)

    @property
    def p50(self) -> float:
        if not self.latencies_ms:
            return 0
        s = sorted(self.latencies_ms)
        return s[len(s) // 2]

    @property
    def p90(self) -> float:
        if not self.latencies_ms:
            return 0
        s = sorted(self.latencies_ms)
        return s[int(len(s) * 0.9)]

    @property
    def p99(self) -> float:
        if not self.latencies_ms:
            return 0
        s = sorted(self.latencies_ms)
        return s[min(int(len(s) * 0.99), len(s) - 1)]

    @property
    def mean(self) -> float:
        if not self.latencies_ms:
            return 0
        return sum(self.latencies_ms) / len(self.latencies_ms)


async def bench_router(router: FlashRouter, rounds: int) -> LatencyResult:
    """Benchmark router classification latency."""
    result = LatencyResult(component="router")
    utterances = TIER1_UTTERANCES + TIER2_UTTERANCES

    for i in range(rounds):
        utterance = utterances[i % len(utterances)]
        session = SessionState()

        start = time.monotonic()
        await router.classify(utterance, session)
        elapsed = (time.monotonic() - start) * 1000
        result.latencies_ms.append(elapsed)

    return result


async def bench_tier1(tier1: Tier1Handler, cache: MetricsCache, router: FlashRouter, rounds: int) -> LatencyResult:
    """Benchmark tier 1 handler (cache lookup + response formatting)."""
    result = LatencyResult(component="tier1_handler")

    for i in range(rounds):
        utterance = TIER1_UTTERANCES[i % len(TIER1_UTTERANCES)]
        session = SessionState()
        route = await router.classify(utterance, session)
        session.add_user_turn(utterance, topic=route.topic, tier=route.tier)

        start = time.monotonic()
        await tier1.handle(route, session)
        elapsed = (time.monotonic() - start) * 1000
        result.latencies_ms.append(elapsed)

    return result


async def bench_tier2(tier2: Tier2Handler, cache: MetricsCache, router: FlashRouter, rounds: int) -> LatencyResult:
    """Benchmark tier 2 handler (Sonnet + SQL tool-use)."""
    result = LatencyResult(component="tier2_handler")

    for i in range(rounds):
        utterance = TIER2_UTTERANCES[i % len(TIER2_UTTERANCES)]
        session = SessionState()
        route = await router.classify(utterance, session)
        session.add_user_turn(utterance, topic=route.topic, tier=route.tier)

        start = time.monotonic()
        chunks = []
        async for chunk in tier2.handle_stream(route, session):
            chunks.append(chunk)
        elapsed = (time.monotonic() - start) * 1000
        result.latencies_ms.append(elapsed)

    return result


async def bench_response_composer(rounds: int) -> LatencyResult:
    """Benchmark response composition (no LLM call)."""
    result = LatencyResult(component="response_composer")

    test_texts = [
        "Your sales this week are $47,230.45, up 8.1% from last week. That's about 1,247 orders with an average of $37.85 per order.",
        "Looking at the data, DoorDash orders fell 60% on Thursday and Friday. This accounts for most of the 12% weekly decline.",
        "Your top sellers are **Chicken Wings** with 342 orders, **Classic Burger** with 289 orders.",
    ]

    for i in range(rounds):
        text = test_texts[i % len(test_texts)]
        start = time.monotonic()
        compose_for_voice(text, turn_count=i % 5)
        elapsed = (time.monotonic() - start) * 1000
        result.latencies_ms.append(elapsed)

    return result


def print_results(results: List[LatencyResult], target_map: Dict[str, float]) -> None:
    """Print formatted latency benchmark results."""
    print("\n" + "=" * 75)
    print("  LATENCY BENCHMARK RESULTS")
    print("=" * 75)
    print(f"\n{'Component':<22} {'Rounds':>7} {'Mean':>10} {'P50':>10} {'P90':>10} {'P99':>10} {'Target':>10}")
    print("-" * 85)

    for r in results:
        target = target_map.get(r.component, 0)
        target_str = f"{target:.0f}ms" if target else "N/A"
        p90_status = "PASS" if (target == 0 or r.p90 <= target) else "FAIL"

        print(
            f"{r.component:<22} "
            f"{len(r.latencies_ms):>7} "
            f"{r.mean:>8.0f}ms "
            f"{r.p50:>8.0f}ms "
            f"{r.p90:>8.0f}ms "
            f"{r.p99:>8.0f}ms "
            f"{target_str:>10} [{p90_status}]"
        )

    print("\n" + "=" * 75)


async def main():
    parser = argparse.ArgumentParser(description="Latency benchmark for voice pipeline")
    parser.add_argument("--rounds", type=int, default=10, help="Number of rounds per component (default: 10)")
    parser.add_argument("--skip-tier2", action="store_true", help="Skip tier 2 benchmark (slow)")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    print("Initializing components...")
    cache = MetricsCache()
    router = FlashRouter()
    tier1 = Tier1Handler(cache)
    tier2 = Tier2Handler(cache)

    rounds = args.rounds
    results = []

    # Target latencies (p90)
    targets = {
        "router": 500,
        "tier1_handler": 100,  # cache only, no LLM
        "tier2_handler": 10000,
        "response_composer": 10,
    }

    print(f"\nRunning {rounds} rounds per component...\n")

    # Router
    print("  Benchmarking router...", flush=True)
    results.append(await bench_router(router, rounds))
    print(f"    p90={results[-1].p90:.0f}ms")

    # Tier 1
    print("  Benchmarking tier 1 handler...", flush=True)
    results.append(await bench_tier1(tier1, cache, router, rounds))
    print(f"    p90={results[-1].p90:.0f}ms")

    # Tier 2
    if not args.skip_tier2:
        print("  Benchmarking tier 2 handler (this will take a while)...", flush=True)
        results.append(await bench_tier2(tier2, cache, router, min(rounds, 5)))
        print(f"    p90={results[-1].p90:.0f}ms")

    # Response composer
    print("  Benchmarking response composer...", flush=True)
    results.append(await bench_response_composer(rounds * 10))
    print(f"    p90={results[-1].p90:.0f}ms")

    print_results(results, targets)


if __name__ == "__main__":
    asyncio.run(main())
