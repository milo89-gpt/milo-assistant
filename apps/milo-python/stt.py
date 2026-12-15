"""whisper.cpp STT for Milo — warm HTTP server with a cold-CLI fallback.

Primary path is `whisper-server` on 127.0.0.1:8082 (POST /inference, multipart
`file`=WAV, returns `{"text": ...}`). It loads the model once, so there's no
per-utterance process spawn or ~150 ms model reload like the old cold
`whisper-cli.exe` path.

Best-effort: if the server is down or errors, every entry point falls back to
the `whisper-cli.exe` subprocess, so STT keeps working with the server stopped.
Start the server with `start-whisper-server.cmd`.
"""
from __future__ import annotations

import io
import re
import subprocess

import numpy as np
import requests
import soundfile as sf

import counters
import ui

WHISPER_CLI = r"C:\Users\milo\milo\apps\whisper.cpp\build\bin\Release\whisper-cli.exe"
MODEL = r"C:\Users\milo\milo\models\stt\ggml-base.en.bin"
WHISPER_SERVER = "http://127.0.0.1:8082"
SR = 16000  # whisper wants 16 kHz mono; matches listen.SR

# whisper.cpp sometimes emits these markers when audio is silent / non-speech.
_MARKER_RE = re.compile(r"\[[A-Z _]+\]")
_WS_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    """Strip whisper's [SILENCE]-style markers and collapse whitespace."""
    # Both the server path (_post_inference) and the CLI fallback
    # (_transcribe_cli) end here, so this is the single funnel for "how many
    # utterances have I transcribed" — the denominator for the fallback count.
    counters.bump(counters.STT_TRANSCRIPTS)
    text = _MARKER_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def server_available(timeout: float = 0.3) -> bool:
    """True if whisper-server answers on 8082. Cheap liveness check.

    Used by health.py's hearing probe to tell the warm path from the cold
    fallback. (It used to advertise itself as serving a streaming-partials path
    that never shipped, and had no callers at all.)
    """
    try:
        r = requests.get(WHISPER_SERVER + "/", timeout=timeout)
        return r.status_code < 500
    except requests.RequestException:
        return False


def _post_inference(wav_bytes: bytes, timeout: float) -> str:
    """POST WAV bytes to whisper-server /inference and return cleaned text."""
    resp = requests.post(
        WHISPER_SERVER + "/inference",
        files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        data={"response_format": "json", "temperature": "0.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return _clean(resp.json().get("text", ""))


def transcribe_pcm(audio_i16: np.ndarray, *, timeout: float = 10.0) -> str:
    """Transcribe an int16 mono @ 16 kHz array via the warm server, no temp file.

    Wraps the samples into an in-memory WAV and POSTs them. Raises
    requests.RequestException if the server is unreachable/errors — callers that
    want the CLI fallback should use transcribe() instead (or catch and fall back).
    """
    buf = io.BytesIO()
    sf.write(buf, audio_i16, SR, subtype="PCM_16", format="WAV")
    return _post_inference(buf.getvalue(), timeout)


def _transcribe_cli(wav_path: str) -> str:
    """Cold-spawn whisper-cli.exe on a WAV file. The reliable fallback path."""
    # Counted here rather than at the call sites because there are two of them
    # that fall back independently — transcribe() below and the inline copy in
    # loop.capture_and_transcribe — and this is the function both converge on.
    # If this ever becomes a *primary* path, the counter's name becomes a lie.
    counters.bump(counters.STT_CLI_FALLBACK)
    proc = subprocess.run(
        [WHISPER_CLI, "-m", MODEL, "-f", str(wav_path),
         "-l", "en", "--no-timestamps", "-nt"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"whisper-cli rc={proc.returncode}: {proc.stderr[-400:]}")
    return _clean(proc.stdout)


def transcribe(wav_path: str, *, timeout: float = 10.0) -> str:
    """Transcribe a 16 kHz mono PCM16 WAV file. Returns plain text.

    Tries the warm server first; on any connection/HTTP failure falls back to
    the whisper-cli subprocess, so STT works whether or not 8082 is running.
    """
    try:
        with open(wav_path, "rb") as f:
            return _post_inference(f.read(), timeout)
    except requests.RequestException as e:
        ui.warn_once("stt-fallback",
                      "whisper-server is down - falling back to the cold whisper-cli")
        return _transcribe_cli(wav_path)
