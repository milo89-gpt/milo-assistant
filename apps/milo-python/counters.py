"""Process-lifetime tallies of the things that quietly go wrong.

Milo's subsystems are all deliberately best-effort: a 429 gets retried, a dead
whisper-server falls back to the cold CLI, a TTS worker that fails to load just
prints a line. None of that is visible from inside a conversation, so
``check_health`` needs somewhere to read it back from.

This module is the somewhere. It is **stdlib-only and imports nothing from the
project** — that is the whole point. ``llm``, ``stt``, ``speak``, ``tools``, and
``loop`` all write to it; ``health`` reads from it *and* imports ``llm``/``stt``/
``speak``. If the tally lived in ``health`` the import graph would be a cycle
(``llm -> health -> llm``), and it would fail at import time. Keep this module
at the bottom of the DAG.

Error counts are **process-lifetime totals**, not windowed: a rate limit twenty
minutes ago is still a true and interesting fact, and windowing would need a ring
buffer plus a retention policy nobody asked for. Freshness is answered instead by
``last()`` — "last rate limit 12 minutes ago" — which costs one dict entry.

Activity counts (turns, tool calls) are also totals, but ``mark_session()`` lets
a caller snapshot a baseline on the asleep→awake edge so ``session()`` can report
"12 turns since I woke up" alongside the lifetime figure.

Thread safety is not optional: ``_synth`` runs on TTS pool workers,
``tools.dispatch`` runs on a per-call background thread, ``stream_chat`` runs on
the main thread, and ``chat_once_json`` runs on the meeting minute worker.
``dict[key] += 1`` is a read-modify-write across several bytecodes and can
interleave, so every access takes the lock. It costs ~100 ns against a few
thousand bumps a day.
"""
from __future__ import annotations

import threading
import time

# Keys as constants, so a typo is an AttributeError instead of a silent zero.
LLM_REQUESTS = "llm_requests"           # chat requests attempted
LLM_RETRY = "llm_retry"                 # ...that had to be re-POSTed
LLM_RATE_LIMIT = "llm_rate_limit"       # ...specifically because of a 429
LLM_FAIL = "llm_fail"                   # ...that failed for good
LLM_UNREACHABLE = "llm_unreachable"     # ...that never got a response at all
LLM_RATE_WAIT = "llm_rate_wait"         # 429s waited out on Groq in a task (patient)
STT_TRANSCRIPTS = "stt_transcripts"     # utterances transcribed (the denominator)
STT_CLI_FALLBACK = "stt_cli_fallback"   # ...on the slow whisper-cli path
TTS_SYNTH_FAIL = "tts_synth_fail"       # a KittenTTS generate() raised
TTS_WORKER_FAIL = "tts_worker_fail"     # a pool worker never loaded its model
TTS_ELEVEN_FAIL = "tts_eleven_fail"     # an ElevenLabs request failed -> Kitten
TURNS = "turns"                         # spoken turns handled
TOOL_CALLS = "tool_calls"               # tools dispatched
TOOL_ERRORS = "tool_errors"             # ...that raised out of the handler
SKILL_RUNS = "skill_runs"               # skill scripts run
SKILL_RUN_FAIL = "skill_run_fail"       # ...that exited nonzero or timed out

# Every counter that means "something went wrong", for the report's tail line.
ERROR_KEYS = (LLM_RETRY, LLM_FAIL, LLM_UNREACHABLE, STT_CLI_FALLBACK,
              TTS_SYNTH_FAIL, TTS_WORKER_FAIL, TTS_ELEVEN_FAIL, TOOL_ERRORS,
              SKILL_RUN_FAIL)

# Import time is close enough to process start for an "how long have I been
# awake" line, and it measures *Milo's* uptime rather than the interpreter's.
# Preferred over psutil.Process().create_time() because uptime is the one line
# in the report that must still work when psutil is missing.
PROCESS_START = time.time()

_lock = threading.Lock()
_counts: dict[str, int] = {}
_last: dict[str, float] = {}
_session_base: dict[str, int] = {}


def bump(key: str, n: int = 1) -> None:
    """Add `n` to `key` and stamp it. Safe from any thread."""
    with _lock:
        _counts[key] = _counts.get(key, 0) + n
        _last[key] = time.time()


def get(key: str) -> int:
    """Lifetime total for `key`. Missing keys read as 0."""
    with _lock:
        return _counts.get(key, 0)


def last(key: str) -> float | None:
    """Wall-clock time of the most recent bump of `key`, or None if never."""
    with _lock:
        return _last.get(key)


def snapshot() -> dict[str, int]:
    """A copy of every non-zero count, taken atomically."""
    with _lock:
        return dict(_counts)


def mark_session() -> None:
    """Treat the current totals as the start of a new session."""
    with _lock:
        _session_base.clear()
        _session_base.update(_counts)


def session(key: str) -> int:
    """How much `key` has grown since the last mark_session()."""
    with _lock:
        return _counts.get(key, 0) - _session_base.get(key, 0)


def uptime_s() -> float:
    """Seconds since this module was imported."""
    return max(0.0, time.time() - PROCESS_START)


def error_total() -> int:
    """Sum of every "something went wrong" counter."""
    with _lock:
        return sum(_counts.get(k, 0) for k in ERROR_KEYS)


def reset() -> None:
    """Zero everything. For smoke tests only — nothing in the loop calls this."""
    with _lock:
        _counts.clear()
        _last.clear()
        _session_base.clear()
