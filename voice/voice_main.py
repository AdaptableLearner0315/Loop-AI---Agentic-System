"""Entry point for the voice pipeline.

Loads environment, initializes the metrics cache from parquet data,
and starts the Pipecat voice pipeline.

Usage:
    # WebSocket mode (default) — connect audio client to ws://localhost:8765
    python voice/voice_main.py

    # Custom host/port
    python voice/voice_main.py --host 0.0.0.0 --port 9000

    # Local microphone mode (requires pyaudio)
    python voice/voice_main.py --local
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path so imports work
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env")

from voice.metrics_cache import MetricsCache


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet noisy loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


async def run_websocket_mode(cache: MetricsCache, host: str, port: int) -> None:
    """Run in WebSocket server mode."""
    from voice.pipeline import run_pipeline
    await run_pipeline(cache, host=host, port=port)


async def run_local_mode(cache: MetricsCache) -> None:
    """Run in local microphone mode (requires pyaudio).

    This mode uses the local audio transport for direct microphone/speaker access.
    Falls back to a text-based console mode if pyaudio is not available.
    """
    try:
        import pyaudio  # noqa: F401
        from voice.pipeline_local import run_local_pipeline
        await run_local_pipeline(cache)
    except ImportError:
        print("\npyaudio not available. Running in text console mode instead.")
        print("Install pyaudio for local microphone: pip install pyaudio\n")
        await run_console_mode(cache)


async def run_console_mode(cache: MetricsCache) -> None:
    """Text-based console mode for testing without audio hardware.

    Simulates the voice pipeline: type text → router → handler → printed response.
    """
    from voice.router import FlashRouter
    from voice.session_state import SessionState
    from voice.tier1_handler import Tier1Handler
    from voice.tier2_handler import Tier2Handler

    router = FlashRouter()
    session = SessionState()
    tier1 = Tier1Handler(cache)
    tier2 = Tier2Handler(cache)

    print("\n" + "=" * 60)
    print("  Voice Pipeline — Console Mode (text simulation)")
    print("=" * 60)
    print("Type your questions as if speaking. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Route
        route = await router.classify(user_input, session)
        session.add_user_turn(user_input, topic=route.topic, tier=route.tier)

        print(f"  [Router: {route.tier} | {route.topic} | {route.period}]")

        # Handle
        if route.tier == "tier_1":
            response = await tier1.handle(route, session)
            session.add_assistant_turn(response)
            print(f"\nAssistant: {response}\n")
        else:
            print("\nAssistant: ", end="", flush=True)
            full_response = []
            async for chunk in tier2.handle_stream(route, session):
                print(chunk, end=" ", flush=True)
                full_response.append(chunk)
            print("\n")
            session.add_assistant_turn(" ".join(full_response))


def main():
    parser = argparse.ArgumentParser(description="Voice pipeline for data analyst agent")
    parser.add_argument("--host", default="0.0.0.0", help="WebSocket server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8765, help="WebSocket server port (default: 8765)")
    parser.add_argument("--local", action="store_true", help="Use local microphone/speaker instead of WebSocket")
    parser.add_argument("--console", action="store_true", help="Text console mode (no audio)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    # Validate environment
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set. Copy .env.example to .env and fill in your keys.")
        sys.exit(1)

    if not args.console and not args.local and not os.environ.get("DEEPGRAM_API_KEY"):
        print("ERROR: DEEPGRAM_API_KEY not set. Required for voice mode.")
        print("Use --console flag for text-only testing without Deepgram.")
        sys.exit(1)

    # Initialize metrics cache (loads and pre-aggregates parquet data)
    print("\nInitializing voice pipeline...")
    cache = MetricsCache()

    # Show data summary
    print(f"\nData loaded: {len(cache.store_ids)} stores")
    if cache.data_date_range[0]:
        print(f"Date range: {cache.data_date_range[0]} to {cache.data_date_range[1]}")
    print()

    # Run the selected mode
    if args.console:
        asyncio.run(run_console_mode(cache))
    elif args.local:
        asyncio.run(run_local_mode(cache))
    else:
        asyncio.run(run_websocket_mode(cache, args.host, args.port))


if __name__ == "__main__":
    main()
