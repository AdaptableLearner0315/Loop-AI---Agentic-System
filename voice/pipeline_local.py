"""Local microphone/speaker pipeline using Pipecat's local audio transport.

Same pipeline structure as pipeline.py but uses local audio I/O (via pyaudio)
instead of a WebSocket server. Requires pyaudio to be installed.

Usage:
    python voice/voice_main.py --local
"""

import asyncio
import logging
import os

from deepgram import LiveOptions
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)

from voice.metrics_cache import MetricsCache
from voice.pipeline import VoiceProcessor
from voice.router import FlashRouter
from voice.session_state import SessionState
from voice.tier1_handler import Tier1Handler
from voice.tier2_handler import Tier2Handler

logger = logging.getLogger(__name__)


async def run_local_pipeline(cache: MetricsCache) -> None:
    """Create and run a local audio pipeline using microphone/speakers.

    Args:
        cache: Pre-built MetricsCache instance.
    """
    deepgram_api_key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY environment variable is required")

    # --- Local Audio Transport ---
    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.5,
                    start_secs=0.2,
                    stop_secs=0.8,
                    min_volume=0.4,
                )
            ),
            vad_audio_passthrough=True,
        )
    )

    # --- STT (Deepgram streaming) ---
    stt = DeepgramSTTService(
        api_key=deepgram_api_key,
        live_options=LiveOptions(
            model="nova-2",
            language="en-US",
            smart_format=True,
            punctuate=True,
            interim_results=True,
            utterance_end_ms="1000",
            vad_events=True,
            endpointing=300,
        ),
    )

    # --- TTS (Deepgram streaming) ---
    tts = DeepgramTTSService(
        api_key=deepgram_api_key,
        voice="aura-asteria-en",
        sample_rate=16000,
    )

    # --- Voice Processor (router + handlers) ---
    router = FlashRouter()
    session = SessionState()
    tier1 = Tier1Handler(cache)
    tier2 = Tier2Handler(cache)

    voice_processor = VoiceProcessor(
        cache=cache,
        router=router,
        tier1=tier1,
        tier2=tier2,
        session=session,
    )

    # --- Pipeline Assembly ---
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            voice_processor,
            tts,
            transport.output(),
        ]
    )

    # --- Task with barge-in support ---
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
        ),
    )

    runner = PipelineRunner()

    print("\nLocal voice pipeline ready. Speak into your microphone.")
    print("Press Ctrl+C to stop.\n")

    # Send a greeting when pipeline starts
    welcome = TTSSpeakFrame(
        text="Hey! I'm your restaurant data analyst. Ask me about your sales, orders, or marketing performance."
    )
    await task.queue_frame(welcome)

    try:
        await runner.run(task)
    except KeyboardInterrupt:
        await task.queue_frame(EndFrame())
        print("\nLocal pipeline stopped.")
