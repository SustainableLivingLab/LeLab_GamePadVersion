"""Speech to text for Lesson 7's voice commands, on this computer.

The app records while the student holds the talk button and sends the sound
as 16 kHz mono 16-bit PCM. Whisper (faster-whisper's base.en, int8 on the
CPU) turns it into text; the app then finds the cube and basket colours in
it. The model (about 145 MB) is downloaded from Hugging Face the first time
and stays loaded after that (about 150 MB of RAM). The sound itself never
leaves this computer.
"""

import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "base.en"
SAMPLE_RATE = 16000
# About half a second per command with two threads, and it leaves the rest
# of the CPU to an AI that may be driving the arm from this computer.
CPU_THREADS = 2
MIN_SECONDS = 0.3
MAX_SECONDS = 15
# Quieter than this throughout (RMS, full scale = 1) is no speech at all.
MIN_LOUDNESS = 0.004
# Words to expect, so "blue" isn't written "blew". Single words, not a whole
# command: on a near-silent clip Whisper can repeat its hint, and a hint that
# is a full command would then run that command.
HINT = "Blue. Orange. Cube. Basket."

_model = None
_load_lock = threading.Lock()
_run_lock = threading.Lock()


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def is_loaded() -> bool:
    return _model is not None


def load():
    """Load the model (downloading it the first time); safe to call often."""
    global _model
    with _load_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            logger.info("Loading Whisper %s for voice commands", MODEL_NAME)
            _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
            logger.info("Whisper %s ready", MODEL_NAME)
    return _model


def transcribe(pcm: bytes) -> str:
    """What was said in 16 kHz mono 16-bit little-endian PCM ("" for none)."""
    audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if len(audio) < SAMPLE_RATE * MIN_SECONDS:
        raise ValueError("That was too short. Hold the button down while you speak, then let go.")
    audio = audio[: SAMPLE_RATE * MAX_SECONDS]
    if float(np.sqrt(np.mean(audio**2))) < MIN_LOUDNESS:
        return ""
    model = load()
    with _run_lock:
        # vad_filter drops the parts without speech, so silence and room
        # noise give no words instead of made-up ones.
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            initial_prompt=HINT,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        text = " ".join(segment.text.strip() for segment in segments if segment.no_speech_prob < 0.6)
    logger.info("Voice command heard: %r", text)
    return text.strip()
