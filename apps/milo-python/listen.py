"""Mic capture + silero-vad: yields one full utterance at a time.

Block-callback feeds 512-sample frames @ 16 kHz into VADIterator. When VAD
emits an 'end' event after `silence_ms` of non-speech, we return the speech
section padded a bit on both sides. Output is int16 PCM ready to be written
as a 16 kHz mono WAV for whisper-cli.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable

import numpy as np
import sounddevice as sd

SR = 16000
FRAME = 512                   # silero-vad expected chunk size @ 16 kHz
# Tuned down from 200/800 to shave ~300ms off end-of-speech detection on every
# turn (the single biggest per-turn latency source). "Moderate" setting: back
# off toward 200/800 if it clips slow talkers who pause mid-sentence.
PAD_MS = 150                  # padding before/after speech
SILENCE_MS = 650              # silence that ends an utterance


class OnsetTimeout(TimeoutError):
    """Raised when `onset_timeout` elapses before any speech begins."""


class Stopped(Exception):
    """Raised when the `stop` event is set (a typed line was sent)."""


_vad_model = None


def _get_vad():
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad(onnx=True)
    return _vad_model


def warmup():
    """Load the VAD model now so the first call doesn't lag."""
    _get_vad()


def listen_for_utterance(*, silence_ms: int = SILENCE_MS,
                         max_seconds: float = 30.0,
                         onset_timeout: float | None = None,
                         stop: threading.Event | None = None,
                         hold: Callable[[], bool] | None = None,
                         soft_stop: threading.Event | None = None) -> np.ndarray:
    """Block until one complete speech utterance is captured.

    Returns an int16 mono array at 16 kHz. Raises TimeoutError if no
    speech ends within `max_seconds` after the first speech onset, or
    `OnsetTimeout` if `onset_timeout` is given and no speech begins within
    that many wall-clock seconds.

    `stop`, when set, raises `Stopped` -- even mid-utterance, discarding the
    partial audio, so a typed line sent with Enter always goes first. `hold()`
    returning true restarts the onset clock (typing in progress keeps him awake).
    `soft_stop` raises `Stopped` too, but only between utterances: meeting mode
    uses it so a typed line never cuts off someone mid-sentence.
    """
    from silero_vad import VADIterator

    vad = VADIterator(
        _get_vad(),
        sampling_rate=SR,
        min_silence_duration_ms=silence_ms,
        speech_pad_ms=PAD_MS,
    )

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

    def cb(indata, frames, time_info, status):  # noqa: ARG001
        audio_q.put(indata[:, 0].copy())

    pad_frames = int(SR * PAD_MS / 1000)
    ring: list[np.ndarray] = []         # rolling buffer before speech onset
    speech: list[np.ndarray] = []       # collected speech samples
    in_speech = False
    seconds_waited = 0.0
    started = time.monotonic()

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        blocksize=FRAME, callback=cb):
        while True:
            if stop is not None and stop.is_set():
                raise Stopped("typed input")
            if soft_stop is not None and soft_stop.is_set() and not in_speech:
                raise Stopped("typed input")
            if hold is not None and hold():
                started = time.monotonic()
            if (not in_speech and onset_timeout is not None
                    and time.monotonic() - started > onset_timeout):
                raise OnsetTimeout(
                    f"no speech onset within {onset_timeout:.1f}s")
            try:
                frame = audio_q.get(timeout=1.0)
            except queue.Empty:
                seconds_waited += 1.0
                if in_speech and seconds_waited > max_seconds:
                    raise TimeoutError(
                        f"utterance > {max_seconds:.0f}s without VAD end")
                continue
            seconds_waited = 0.0

            ring.append(frame)
            # cap the pre-speech ring buffer
            total = sum(len(x) for x in ring)
            while total - pad_frames > FRAME and len(ring) > 1:
                total -= len(ring.pop(0))

            if in_speech:
                speech.append(frame)

            event = vad(frame, return_seconds=False)
            if event is None:
                continue

            if "start" in event and not in_speech:
                in_speech = True
                speech.extend(ring)         # include pre-roll
                ring = []
            if "end" in event and in_speech:
                # We've already appended this frame to `speech` above.
                final = np.concatenate(speech)
                vad.reset_states()
                return (np.clip(final, -1.0, 1.0) * 32767).astype(np.int16)
