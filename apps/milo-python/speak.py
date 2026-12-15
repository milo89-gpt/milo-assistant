"""Milo TTS: ElevenLabs, with local KittenTTS as the fallback.

Three ways to use this:
    - Import:        `from speak import speak; speak("hello")`
    - CLI one-shot:  `python speak.py "hello" [--voice Jasper] [--save out.wav] [--no-play]`
    - Interactive:   `python speak.py`   (no args -> REPL; model loads once)
"""
from __future__ import annotations

import argparse
import atexit
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import requests

import counters
import llm
import ui

# llm owns the .env loader; calling it here means `python speak.py` sees
# ELEVENLABS_API_KEY too, not just the loop. llm doesn't import speak, so no cycle.
llm._load_dotenv()

DEFAULT_VOICE = "Jasper"

# ElevenLabs is the primary voice; KittenTTS is the fallback. No key -> Kitten.
# pcm_24000 is raw 16-bit mono PCM at exactly SAMPLE_RATE, so no decode and no
# resample -- it drops straight into the same float32 pipeline as Kitten.
ELEVEN_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=pcm_24000"
ELEVEN_DEFAULT_VOICE_ID = "nPczCjzI2devNBz1zQrb"   # "Brian", a stock premade voice
ELEVEN_DEFAULT_MODEL = "eleven_flash_v2_5"         # lowest-latency model
ELEVEN_TIMEOUT = (2.0, 8.0)                        # (connect, read)
# A bad key or an empty quota never fixes itself mid-session, so those latch
# ElevenLabs off and every later chunk goes straight to Kitten instead of
# waiting on a doomed request. Anything else (timeout, 5xx) falls back for
# that one chunk and the next chunk tries ElevenLabs again.
_eleven_off: str | None = None
SAMPLE_RATE = 24000


# --- Voice selection (/voice) ---------------------------------------------
# Six fixed choices. `kitten/*` speaks with Kitten only (ElevenLabs is skipped
# entirely, so no API cost); `eleven/*` uses ElevenLabs with Kitten's default
# voice as the per-chunk fallback, exactly as before the selector existed.
@dataclass(frozen=True)
class Voice:
    ref: str            # "eleven/adam" -- what's saved and typed
    backend: str        # "eleven" | "kitten"
    name: str           # display name; for kitten it's also the KittenTTS voice
    eleven_id: str = ""


VOICES: list[Voice] = [
    Voice("eleven/brian", "eleven", "Brian", ELEVEN_DEFAULT_VOICE_ID),
    Voice("eleven/adam", "eleven", "Adam", "pNInz6obpgDQGcFmaJgB"),
    Voice("eleven/rachel", "eleven", "Rachel", "21m00Tcm4TlvDq8ikWAM"),
    Voice("kitten/jasper", "kitten", "Jasper"),
    Voice("kitten/bruno", "kitten", "Bruno"),
    Voice("kitten/luna", "kitten", "Luna"),
    Voice("eleven/funny-robot", "eleven", "Funny Robot", "CGOMbDUL52Yuc7oiDIm8"),
    Voice("eleven/chill-brett", "eleven", "Chill Brett", "7eFTSJ6WtWd9VCU4ZlI1"),
    Voice("eleven/snarky-ed", "eleven", "Snarky Ed", "3IwIPyXc0WRkgKBE8KXP"),
    Voice("eleven/southern-wade", "eleven", "Southern Wade", "9XNfIsDIvdnSURk8DW4z"),
]
VOICE_FILE = Path(__file__).resolve().parents[2] / "data" / "voice"
_voice: Voice = VOICES[0]


def current_voice() -> Voice:
    return _voice


def find_voice(ref: str) -> Voice | None:
    ref = (ref or "").strip().lower()
    return next((v for v in VOICES if v.ref == ref), None)


def set_voice(v: Voice) -> None:
    global _voice
    _voice = v


def save_voice(v: Voice) -> None:
    VOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    VOICE_FILE.write_text(v.ref + "\n", encoding="utf-8")


def reset_voice() -> Voice:
    """Delete the saved pick and go back to the built-in default."""
    try:
        VOICE_FILE.unlink()
    except FileNotFoundError:
        pass
    set_voice(VOICES[0])
    return _voice


def restore_voice() -> Voice | None:
    """Apply the saved pick, if any. Returns it, or None for the default."""
    try:
        v = find_voice(VOICE_FILE.read_text(encoding="utf-8"))
    except OSError:
        return None
    if v:
        set_voice(v)
    return v

# Leading "primer" prepended to each playback session to defeat first-syllable
# clipping on a powered speaker with auto-standby.
#
# A USB/powered speaker's amp sleeps when it sees no signal and takes
# ~100-500 ms to wake once signal returns. The naive fix — prepending *silence*
# (zeros) — does NOT work: zeros are indistinguishable from "no signal," so the
# amp stays asleep straight through the lead-in and only begins waking when the
# real audio arrives, eating the first syllable. (Adding *more* zeros can't help
# for the same reason.)
#
# So the lead-in is instead a faint band of low-level noise: an actual signal,
# quiet enough to be effectively inaudible, that trips the amp's signal detector
# during the lead-in so it is fully awake by the time speech starts. Duration is
# sized to cover the full wake-up range. A short raised-cosine fade top-and-tails
# it so the primer itself doesn't click. Belt-and-suspenders alongside the
# persistent output stream used by loop.py (which keeps the device armed
# *during* a reply; the primer handles the wake at the *start* of each one).
LEAD_PRIMER_S = float(os.environ.get("MILO_LEAD_PRIMER_S", "0.5"))
# RMS level of the primer noise, 0..1 full-scale (Gaussian, so peaks land ~4x
# higher). ~0.004 ≈ -48 dBFS RMS / ~-36 dBFS peak: loud enough to wake a standby
# amp, low enough to be inaudible under normal volume. Bump via env if your amp
# still clips the first syllable; drop it if you can hear the lead-in hiss.
LEAD_PRIMER_AMP = float(os.environ.get("MILO_LEAD_PRIMER_AMP", "0.004"))
MODEL_ID = "KittenML/kitten-tts-mini-0.8"
CACHE_DIR = r"C:\Users\milo\milo\models\tts"

# Available KittenTTS voices: Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki, Leo

# Worker count for the parallel TTS pool used by loop.py:speak_streaming.
# Each worker holds its own KittenTTS instance (the underlying ONNX session
# is NOT thread-safe), so RAM scales linearly: each extra worker ~ 1 extra
# kitten-tts-mini instance. Override at runtime with MILO_TTS_PARALLELISM.
TTS_PARALLELISM = int(os.environ.get("MILO_TTS_PARALLELISM", "2"))


def lead_primer():
    """A short band of faint low-level noise to prepend to each playback session.

    Unlike silence (zeros), this is a real signal, so it wakes a powered
    speaker's auto-standby amp *during* the lead-in instead of letting the amp
    start its wake-up on the first real syllable. Amplitude is set well below
    audibility (see LEAD_PRIMER_AMP); a raised-cosine fade at both ends keeps
    the primer itself from clicking. Mono float32 @ 24 kHz.
    """
    n = int(SAMPLE_RATE * LEAD_PRIMER_S)
    if n <= 0 or LEAD_PRIMER_AMP <= 0:
        return np.zeros(max(n, 0), dtype="float32")
    noise = np.random.default_rng(0).standard_normal(n).astype("float32")
    noise *= LEAD_PRIMER_AMP
    # Raised-cosine fade over the shorter of 50 ms or a third of the primer, at
    # each end, so the primer eases in/out rather than starting on a step.
    fade = min(int(SAMPLE_RATE * 0.05), n // 3)
    if fade > 0:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))).astype("float32")
        noise[:fade] *= ramp
        noise[-fade:] *= ramp[::-1]
    return np.ascontiguousarray(noise, dtype="float32")


# Back-compat alias: older call sites / smoke tests may still import this name.
lead_silence = lead_primer


def open_output_stream():
    """Return a started sounddevice OutputStream configured for Milo's audio
    (mono float32 @ SAMPLE_RATE). Callers write chunks into the one stream and
    stop()/close() it when done, instead of sd.play()/sd.wait() per chunk —
    keeping the device armed so it never re-arms (and clips) mid-speech."""
    import sounddevice as sd
    stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    stream.start()
    return stream


def _new_model():
    """Construct a fresh KittenTTS instance. Used by the singleton path AND
    by each pool worker the first time it synths."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.environ.setdefault("HF_HOME", CACHE_DIR)
    from kittentts import KittenTTS
    return KittenTTS(MODEL_ID)


# Singleton used by speak.py's own CLI / REPL / one-shot `speak()` entrypoint.
# The streaming loop in loop.py uses the pool instead, so the singleton stays
# unloaded inside the loop process.
_model = None


def _get_model():
    global _model
    if _model is None:
        _model = _new_model()
    return _model


# --- Parallel TTS pool ---------------------------------------------------
# KittenTTS calls onnxruntime.InferenceSession.run, which releases the GIL,
# so threading gives real parallelism. The session itself is not safe to
# share, so each worker thread keeps its own model on thread-local storage.

_tls = threading.local()
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()

# Pool health, for health.pool_status(). `_tls.model` is per-thread, so the main
# thread always reads None from it and can never tell whether the workers
# actually loaded — a *module-level set of worker idents* is the smallest thing
# that answers "did the pool come up". Guarded by its own lock so recording
# never contends with executor creation.
_status_lock = threading.Lock()
_workers_loaded: set[int] = set()
_last_worker_error: str | None = None


def _get_thread_model():
    """Return the calling thread's own KittenTTS instance, lazy-loaded."""
    model = getattr(_tls, "model", None)
    if model is None:
        try:
            # Model construction pulls from the HF hub, which warns about
            # anonymous requests straight to stdout.
            with ui.muted():
                model = _new_model()
        except Exception as e:
            _record_worker_error(e)
            raise
        _tls.model = model
        with _status_lock:
            _workers_loaded.add(threading.get_ident())
    return model


def _record_worker_error(e: BaseException) -> None:
    """Remember why a worker failed to load, for the health report."""
    global _last_worker_error
    with _status_lock:
        _last_worker_error = f"{type(e).__name__}: {e}"
    counters.bump(counters.TTS_WORKER_FAIL)


def _eleven_key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


def backend() -> str:
    """One-line description of the active voice, for the startup line."""
    v = _voice
    if v.backend == "kitten":
        return f"KittenTTS {v.name}"
    if not _eleven_key():
        return f"KittenTTS {DEFAULT_VOICE} (no ElevenLabs key)"
    if _eleven_off:
        return f"KittenTTS {DEFAULT_VOICE} (ElevenLabs off: {_eleven_off})"
    return f"ElevenLabs {v.name}, {os.environ.get('ELEVENLABS_MODEL', ELEVEN_DEFAULT_MODEL)}"


def _eleven(text: str):
    """Synth `text` via ElevenLabs -> mono float32 @ SAMPLE_RATE. Raises on failure."""
    global _eleven_off
    voice_id = _voice.eleven_id or ELEVEN_DEFAULT_VOICE_ID
    r = requests.post(
        ELEVEN_URL.format(voice=voice_id),
        headers={"xi-api-key": _eleven_key()},
        json={"text": text,
              "model_id": os.environ.get("ELEVENLABS_MODEL", ELEVEN_DEFAULT_MODEL)},
        timeout=ELEVEN_TIMEOUT,
    )
    if r.status_code in (401, 402) or "quota_exceeded" in r.text[:500]:
        _eleven_off = f"HTTP {r.status_code}"
    if not r.ok:
        # The body says *why* (bad key, unusual activity, quota, permission);
        # raise_for_status alone drops it.
        try:
            d = r.json().get("detail")
            why = d.get("message") or d.get("status") if isinstance(d, dict) else d
        except ValueError:
            why = r.text[:200]
        raise requests.HTTPError(f"HTTP {r.status_code}: {why}", response=r)
    return np.frombuffer(r.content, dtype="<i2").astype("float32") / 32768.0


def _synth(text: str, voice: str | None = None):
    """Synth `text` -- ElevenLabs first, the current thread's KittenTTS model
    as fallback. Module-level so pool workers can reference it directly via
    `executor.submit`. `voice` overrides the Kitten voice; by default it follows
    `/voice`: a `kitten/*` pick skips ElevenLabs entirely, an `eleven/*` pick
    falls back to Kitten's default voice."""
    v = _voice
    if v.backend == "kitten":
        return _kitten(text, voice or v.name)
    voice = voice or DEFAULT_VOICE
    if _eleven_key() and not _eleven_off:
        try:
            return _eleven(text)
        except Exception as e:
            counters.bump(counters.TTS_ELEVEN_FAIL)
            ui.warn_once("tts-eleven",
                         f"ElevenLabs failed, using Kitten: {type(e).__name__}: {e}")
    return _kitten(text, voice)


def _kitten(text: str, voice: str = DEFAULT_VOICE):
    """Synth `text` on the current thread's KittenTTS model."""
    try:
        # KittenTTS.generate() prints 'Generating audio for text: ...' on
        # every call, from a pool worker, while the main thread has a reply
        # line open -- it would land mid-sentence and bypass ui's lock.
        # _synth is the single funnel for all synth, so muting here covers
        # live replies, warmup_pool, and the announcement pre-render alike.
        with ui.muted():
            return _get_thread_model().generate(text, voice=voice)
    except Exception:
        # Count it, then re-raise: the player thread's future.result() must
        # still see the exception or a failed chunk would play as silence.
        counters.bump(counters.TTS_SYNTH_FAIL)
        raise


def pool_status() -> dict:
    """How many pool workers have their model loaded, and the last load error.

    Read by health.py. `loaded < expected` before any synth has run is normal —
    workers load lazily — which is why warmup_pool() exists and why main() calls
    it before the loop starts.
    """
    with _status_lock:
        return {
            "expected": TTS_PARALLELISM,
            "loaded": len(_workers_loaded),
            "last_error": _last_worker_error,
        }


def get_executor() -> ThreadPoolExecutor:
    """Process-wide TTS synth pool. Lazy-created on first call; shut down
    at process exit so daemon threads don't keep the interpreter alive."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=TTS_PARALLELISM,
                thread_name_prefix="tts-synth",
            )
            atexit.register(_executor.shutdown, wait=False)
    return _executor


def warmup_pool() -> None:
    """Spin up every worker thread and pre-load its KittenTTS model.

    Uses a Barrier so the first N tasks must all be running concurrently
    before any can return — otherwise a single fast worker could service
    all warmup tasks and the rest would never instantiate. We follow the
    barrier with a tiny `generate(' ')` so the ONNX session is also warm.
    """
    if TTS_PARALLELISM < 1:
        return
    executor = get_executor()
    barrier = threading.Barrier(TTS_PARALLELISM, timeout=120)

    def warmup_one():
        _get_thread_model()  # loads weights on first call
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            # Another worker timed out; press on with the synth.
            pass
        # A real word — `generate(" ")` raises "need at least one array to
        # concatenate" because the phonemizer emits nothing for whitespace.
        # Kitten directly: the point is a warm fallback, and an ElevenLabs
        # request here would warm nothing.
        return _kitten("warm", DEFAULT_VOICE)

    futures = [executor.submit(warmup_one) for _ in range(TTS_PARALLELISM)]
    for f in futures:
        try:
            f.result()
        except Exception as e:
            ui.warn(f"tts worker warmup failed: {type(e).__name__}: {e}")
            _record_worker_error(e)


def speak(text, voice=DEFAULT_VOICE, save_path=None, play=True):
    """Generate audio for `text` and optionally save and/or play it.

    Returns the raw numpy audio array @ 24 kHz so the future agent loop
    can route it however it wants without re-decoding.
    """
    audio = None
    if _voice.backend == "eleven" and _eleven_key() and not _eleven_off:
        try:
            audio = _eleven(text)
        except Exception as e:
            ui.warn(f"ElevenLabs failed, using Kitten: {type(e).__name__}: {e}")
    if audio is None:
        if _voice.backend == "kitten" and voice == DEFAULT_VOICE:
            voice = _voice.name
        audio = _get_model().generate(text, voice=voice)
    if save_path:
        import soundfile as sf
        sf.write(save_path, audio, SAMPLE_RATE, subtype="PCM_16")
    if play:
        stream = open_output_stream()
        try:
            stream.write(lead_primer())
            stream.write(np.ascontiguousarray(audio, dtype="float32"))
        finally:
            stream.stop()
            stream.close()
    return audio


def _repl(voice):
    print(f"Milo TTS - voice={voice}. Type a line and press Enter to speak.")
    print("Blank line or Ctrl-C to exit.")
    while True:
        try:
            line = input("speak> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            break
        try:
            speak(line, voice=voice)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Milo TTS via KittenTTS")
    parser.add_argument("text", nargs="*",
                        help="text to speak; omit for interactive REPL")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help=f"voice name (default: {DEFAULT_VOICE})")
    parser.add_argument("--save", dest="save_path", default=None,
                        help="path to write WAV (24 kHz mono PCM16)")
    parser.add_argument("--no-play", dest="play", action="store_false",
                        help="skip playback; useful with --save")
    args = parser.parse_args(argv)

    if not args.text:
        _repl(args.voice)
        return 0

    text = " ".join(args.text)
    speak(text, voice=args.voice, save_path=args.save_path, play=args.play)
    return 0


if __name__ == "__main__":
    sys.exit(main())
