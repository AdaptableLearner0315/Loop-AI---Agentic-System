"""Pipecat pipeline assembly: Deepgram STT → Router/Handler → Deepgram TTS.

Assembles the voice pipeline with:
- Deepgram STT (streaming transcription)
- Custom VoiceProcessor (routes to tier 1 or tier 2 handlers)
- Deepgram TTS (streaming synthesis)
- Silero VAD for turn-taking
- Barge-in support via PipelineParams
"""

import asyncio
import logging
import os
from typing import Optional

from deepgram import LiveOptions
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    TextFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transports.websocket.server import (
    WebsocketServerParams,
    WebsocketServerTransport,
)

from voice.metrics_cache import MetricsCache
from voice.router import FlashRouter
from voice.session_state import SessionState
from voice.tier1_handler import Tier1Handler
from voice.tier2_handler import Tier2Handler

logger = logging.getLogger(__name__)


class VoiceProcessor(FrameProcessor):
    """Custom frame processor that routes transcriptions through the voice pipeline.

    Receives TranscriptionFrame from STT, classifies via router,
    dispatches to tier 1 or tier 2 handler, and pushes TTSSpeakFrame downstream.
    """

    def __init__(
        self,
        cache: MetricsCache,
        router: FlashRouter,
        tier1: Tier1Handler,
        tier2: Tier2Handler,
        session: SessionState,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._cache = cache
        self._router = router
        self._tier1 = tier1
        self._tier2 = tier2
        self._session = session
        self._processing = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames from the pipeline."""
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # Only process finalized transcriptions
            if not frame.text or not frame.text.strip():
                return

            text = frame.text.strip()
            logger.info(f"Transcription: {text}")

            # Avoid overlapping processing
            if self._processing:
                logger.debug("Already processing, skipping")
                return

            self._processing = True
            try:
                await self._handle_utterance(text)
            except Exception as e:
                logger.error(f"Error handling utterance: {e}")
                error_frame = TTSSpeakFrame(
                    text="Sorry, I had trouble processing that. Could you try again?"
                )
                await self.push_frame(error_frame, FrameDirection.DOWNSTREAM)
            finally:
                self._processing = False

        elif isinstance(frame, UserStartedSpeakingFrame):
            # User started speaking — barge-in handling
            logger.debug("User started speaking (barge-in)")

        else:
            # Pass through all other frames
            await self.push_frame(frame, direction)

    async def _handle_utterance(self, text: str):
        """Route and handle a user utterance."""
        # Step 1: Classify with router
        route = await self._router.classify(text, self._session)
        logger.info(f"Router: {route}")

        # Update session
        self._session.add_user_turn(text, topic=route.topic, tier=route.tier)
        if route.store_id:
            self._session.set_store(route.store_id)

        # Step 2: Dispatch to appropriate handler
        if route.tier == "tier_1":
            response = await self._tier1.handle(route, self._session)
            self._session.add_assistant_turn(response)
            await self.push_frame(
                TTSSpeakFrame(text=response), FrameDirection.DOWNSTREAM
            )
        else:
            # Tier 2: Use streaming for progressive delivery
            async for chunk in self._tier2.handle_stream(route, self._session):
                if chunk.strip():
                    await self.push_frame(
                        TTSSpeakFrame(text=chunk), FrameDirection.DOWNSTREAM
                    )
            # Record full response in session
            # (individual chunks were already sent to TTS)


def create_pipeline(
    cache: MetricsCache,
    host: str = "0.0.0.0",
    port: int = 8765,
) -> tuple[WebsocketServerTransport, PipelineTask, PipelineRunner]:
    """Create and configure the full voice pipeline.

    Args:
        cache: Pre-built MetricsCache instance.
        host: WebSocket server host.
        port: WebSocket server port.

    Returns:
        Tuple of (transport, task, runner) for lifecycle management.
    """
    deepgram_api_key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not deepgram_api_key:
        raise ValueError("DEEPGRAM_API_KEY environment variable is required")

    # --- Transport (WebSocket server) ---
    transport = WebsocketServerTransport(
        params=WebsocketServerParams(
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
        ),
        host=host,
        port=port,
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

    return transport, task, runner


async def run_pipeline(
    cache: MetricsCache,
    host: str = "0.0.0.0",
    port: int = 8765,
) -> None:
    """Create and run the voice pipeline until shutdown.

    Args:
        cache: Pre-built MetricsCache instance.
        host: WebSocket server host.
        port: WebSocket server port.
    """
    transport, task, runner = create_pipeline(cache, host, port)

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        logger.info("Client connected to voice pipeline")
        # Send a greeting when client connects
        welcome = TTSSpeakFrame(
            text="Hey! I'm your restaurant data analyst. Ask me about your sales, orders, or marketing performance."
        )
        await task.queue_frame(welcome)

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        logger.info("Client disconnected from voice pipeline")
        await task.queue_frame(EndFrame())

    print(f"\nVoice pipeline ready on ws://{host}:{port}")
    print("Connect a WebSocket audio client to start talking.\n")
    print("For local testing, use the companion web client or:")
    print("  pip install pyaudio && python voice/voice_main.py --local\n")

    await runner.run(task)
