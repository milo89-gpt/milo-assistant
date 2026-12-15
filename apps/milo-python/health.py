"""Milo's read on his own body: hardware strain, network, and every service.

Every subsystem in the stack is deliberately best-effort and *silent* about it.
Memory disables itself at import, STT falls back to a cold `whisper-cli.exe`
spawn, a TTS worker that fails to load just prints a line, and a 429 gets retried
behind the scenes. From inside a conversation none of that is visible — Milo can
be hearing on the slow path with recall dead and still say he's fine. This module
is how he finds out.

Two-function shape
------------------
``snapshot()`` gathers structured data (numbers, states, no prose).
``render(snap)`` is a **pure** dict → string function.
``report()`` is ``render(snapshot())`` and never raises.

The split is load-bearing for testing: every formatting and degraded-path
assertion in ``_smoke_health.py`` runs fully offline against hand-written dicts,
with no servers, mic, or network involved.

Latency
-------
Probes run concurrently on their own pool behind a **shared absolute deadline**
(``BUDGET_S``). Per-future timeouts would let each probe burn its own budget and
serialize to several seconds; one deadline across the whole collection is what
holds the ~1 s promise. An overrunning probe is reported as ``unknown`` and its
thread is abandoned, never awaited — which is safe only because every probe is
side-effect-free and returns a fresh dict. **Keep new probes that way.**

The pool is deliberately *not* ``speak.get_executor()``. That pool is
``TTS_PARALLELISM`` (2) workers, each holding a KittenTTS ONNX session, and it
sits on the audio critical path — ``tools.dispatch`` runs on a background thread
while ``_play_announcements`` is holding an output stream, so parking blocking
socket reads on both TTS workers would starve live synth and produce audible
gaps. Worker count ≥ probe count is a correctness requirement here, not tuning.

Two things stay off the hot path
--------------------------------
- **Network details.** ``Get-NetConnectionProfile`` / ``Get-NetAdapter`` are the
  only way to read SSID and link speed without admin — ``netsh wlan show
  interfaces`` fails with "requires elevation" behind the Windows 11 location
  gate, so **signal strength is simply unavailable** and is never mentioned. But
  a ``powershell.exe`` spawn costs ~0.5-1.0 s all by itself, which is most of the
  budget, so it's fetched on a daemon thread by ``prime()`` and cached for
  ``NET_CACHE_TTL_S``. The *live* connectivity signal is the measured chat
  round-trip, which is in the parallel set.
- **Nothing else.** In particular the CPU sample does *not* use
  ``cpu_percent(interval=None)``: that reports the average since the previous
  call, which in the loop process is "since Milo booted" — a meaningless flat
  number that also changes meaning depending on who called it last. A blocking
  ``interval=CPU_SAMPLE_S`` reading is honest and costs zero wall clock, because
  it runs concurrently with the network probes.

No GPU section
--------------
There is no discrete GPU on this machine (Intel Iris Xe only, no NVML) and
``-ngl 0`` is hardcoded in both llama-server launchers, so every layer runs on
CPU. WMI's ``AdapterRAM`` reads 2147479552 here, which is a clamped 32-bit
artifact rather than real VRAM. CPU load *is* the whole inference story, so
that's what gets reported, with one honest static line about the absence.
There's also no battery — this is a fanless mini desktop, ``Win32_Battery``
returns nothing — so there's no power section either.

Configuration, all optional, read once at import:

- ``MILO_HEALTH_BUDGET_S``  — total wall-clock ceiling for all probes.
- ``MILO_HEALTH_TIMEOUT_S`` — per-loopback-probe timeout.
"""
from __future__ import annotations

import atexit
import os
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import counters
import llm
import ui
import speak
import stt

# psutil is the one new dependency. Guarded like chromadb in memory.py: a venv
# missing it must degrade one section, not break `import tools` — which would
# take the whole loop down, since loop imports tools.
try:
    import psutil
    _PSUTIL_OK = True
except Exception as _psutil_err:  # pragma: no cover - depends on the venv
    ui.warn_once("psutil",
                 f"psutil unavailable: {type(_psutil_err).__name__}: {_psutil_err}")
    psutil = None  # type: ignore[assignment]
    _PSUTIL_OK = False

# Memory gets its own guarded import rather than reading loop._MEMORY_OK.
# It can't live in memory.py (the thing that fails is memory.py's own top-level
# `import chromadb`, so it's structurally unable to report its own failure), and
# it can't come from loop.py (loop -> tools -> health -> loop is a cycle).
# tools.py and loop.py already each keep a copy of this block; a third is
# consistent, and module caching makes it free when the loop already imported it.
try:
    import memory
    _MEMORY_OK = True
except Exception as _mem_err:
    ui.warn_once("memory-import",
                 f"memory disabled: {type(_mem_err).__name__}: {_mem_err}")
    memory = None  # type: ignore[assignment]
    _MEMORY_OK = False

BUDGET_S = float(os.environ.get("MILO_HEALTH_BUDGET_S", "1.2"))
LOCAL_TIMEOUT_S = float(os.environ.get("MILO_HEALTH_TIMEOUT_S", "0.4"))
# (connect, read). The chat endpoint may be off-machine, so it gets more room
# than the loopback probes.
CHAT_TIMEOUT = (0.5, 1.0)
CPU_SAMPLE_S = 0.1
NET_CACHE_TTL_S = 300.0

# llama.cpp answers /health with 503 + "loading model" while the GGUF loads, and
# binds its port before that finishes — so a bare TCP connect would report a
# cold-starting server as healthy. Hit /health instead.
_EMBED_HEALTH_URL = "http://127.0.0.1:8081/health"
_LOCAL_CHAT_HEALTH_URL = "http://127.0.0.1:8080/health"

# Which local port belongs to which service, for the per-process memory line.
# Both llama-servers share the process name `llama-server`, so the listening
# port is the only thing that distinguishes the embedder from the chat fallback.
_PORT_LABELS = {
    8080: "my local backup model",
    8081: "my embedding server",
    8082: "my transcriber",
}

# Above these, Milo says he's straining rather than just reciting a number.
CPU_BUSY_PCT = 85.0
RAM_BUSY_PCT = 88.0
DISK_LOW_GB = 10.0
SLOW_ROUNDTRIP_MS = 800.0

OK, DEGRADED, UNKNOWN = "ok", "degraded", "unknown"

# Sections whose failure counts toward the "Overall" problem tally. The 8080
# fallback is excluded on purpose: it isn't used by default, so it being down is
# information, not a problem.
_PROBLEM_SECTIONS = ("body", "mind", "hearing", "voice", "embed", "memcount", "audio")

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
          6: "six", 7: "seven", 8: "eight", 9: "nine"}

# Generic device-name heads. When Windows truncates "Microphone (Yeti Stereo
# Microphone)" the useful half is inside the parens; when it truncates
# "SAMSUNG (2- HD Audio Driver for ...)" the useful half is the head. Length
# doesn't distinguish them, but genericness does.
_GENERIC_DEVICE_HEADS = {
    "microphone", "microphone array", "speakers", "speaker", "headphones",
    "headset", "line in", "line out", "digital audio", "stereo mix",
}


# --------------------------------------------------------------------------- #
# Formatting helpers. Everything the model sees is pre-converted, so it never
# has to do arithmetic on a byte count and can't get it wrong.
# --------------------------------------------------------------------------- #
def _gb(n_bytes: float) -> float:
    return round(n_bytes / (1024 ** 3), 1)


def _megs(n_bytes: float) -> str:
    """Resident size in speakable units. Not tools._fmt_size, which caps at MB
    and would render 31.8 GiB as "32505.9 MB"."""
    mb = n_bytes / (1024 ** 2)
    return f"{mb / 1024:.1f} gigabytes" if mb >= 1024 else f"{mb:.0f} megabytes"


def _ms(ms: float) -> str:
    return f"{ms / 1000:.1f} seconds" if ms >= 1000 else f"{ms:.0f} milliseconds"


def ago(seconds: float) -> str:
    """Coarse spoken age. Shares loop._ago's spirit but reads as prose."""
    s = int(max(0, seconds))
    if s < 60:
        return "just now"
    if s < 3600:
        m = s // 60
        return f"{m} minute" + ("s" if m != 1 else "") + " ago"
    if s < 86400:
        h = s // 3600
        return f"{h} hour" + ("s" if h != 1 else "") + " ago"
    d = s // 86400
    return f"{d} day" + ("s" if d != 1 else "") + " ago"


def _dur(seconds: float) -> str:
    """Coarse spoken duration, for uptime."""
    s = int(max(0, seconds))
    if s < 60:
        return "less than a minute"
    if s < 3600:
        m = s // 60
        return f"{m} minute" + ("s" if m != 1 else "")
    if s < 86400:
        h, rm = s // 3600, (s % 3600) // 60
        head = f"{h} hour" + ("s" if h != 1 else "")
        return head + (f" and {rm} minutes" if rm else "")
    d = s // 86400
    return f"{d} day" + ("s" if d != 1 else "")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("s" if n != 1 else "")


def _render_skill_runs(stats: dict) -> str:
    """Tail for the Activity line; empty until a skill script has run, so the
    report doesn't grow a line about something that never happened."""
    runs = stats.get("skill_runs", 0)
    if not runs:
        return ""
    fail = stats.get("skill_run_fail", 0)
    return (f", and I've run {_plural(runs, 'skill script')}"
            + (f" ({fail} failed)" if fail else ""))


def _render_rate_waits(stats: dict) -> str:
    """Tail for the Activity line: rate limits waited out in a task instead of
    dropping to the local model. Empty until one happens."""
    waits = stats.get("llm_rate_wait", 0)
    if not waits:
        return ""
    return f", and I've waited out {_plural(waits, 'rate limit')} mid-task"


def _count_word(n: int) -> str:
    return _WORDS.get(n, str(n))


def _sentence(text: str) -> str:
    """Uppercase the first letter only. str.capitalize() would lowercase the
    rest, turning "since I started" into "since i started"."""
    return text[:1].upper() + text[1:] if text else text


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _device_name(raw: str) -> str:
    """Tidy a PortAudio device name for speech.

    Windows' MME host API truncates device names to exactly 31 characters, which
    routinely leaves a dangling "(" and a chopped word — the real readings here
    are "Microphone (Yeti Stereo Microph" and "SAMSUNG (2- HD Audio Driver for".
    That's the OS, not us. Keep whichever half actually identifies the device
    (the paren interior for the first, the head for the second), then drop the
    chopped tail when the length is exactly 31 — a reliable sign MME cut it.
    """
    name = " ".join(str(raw).split())
    truncated = len(name) == 31
    if name.count("(") > name.count(")"):
        head, _, tail = name.partition("(")
        head, tail = head.strip(), tail.strip()
        name = tail if head.lower() in _GENERIC_DEVICE_HEADS else head
        # Only safe to strip parens on the split path. A balanced but nested
        # name like "Speakers (Realtek(R) Audio)" must keep its closing paren.
        name = name.strip(" -,()")
    else:
        name = name.strip(" -,")
    if truncated and " " in name:
        name = name.rsplit(" ", 1)[0]
    if len(name) > 36:
        name = name[:36].rsplit(" ", 1)[0]
    return name or "an unnamed device"


# --------------------------------------------------------------------------- #
# Probes. Each returns a plain data dict and must stay side-effect-free, because
# an overrunning probe's thread is abandoned rather than awaited.
# --------------------------------------------------------------------------- #
def _probe_body() -> dict:
    if not _PSUTIL_OK:
        return {"state": UNKNOWN, "why": "psutil isn't installed"}
    out: dict = {"state": OK}
    straining = False

    # Blocking sample, not interval=None: see the module docstring.
    out["cpu_pct"] = psutil.cpu_percent(interval=CPU_SAMPLE_S)
    # Report threads, never per-core: this is a hybrid 4 P-core + 8 E-core part,
    # so per-core percentages aren't comparable and would invite a false claim.
    out["threads"] = psutil.cpu_count() or 0
    out["cores"] = psutil.cpu_count(logical=False) or 0
    straining |= out["cpu_pct"] >= CPU_BUSY_PCT

    vm = psutil.virtual_memory()
    out["ram_used_gb"] = _gb(vm.used)
    out["ram_total_gb"] = _gb(vm.total)
    out["ram_pct"] = round(vm.percent)
    straining |= vm.percent >= RAM_BUSY_PCT

    try:
        target = _DATA_DIR if _DATA_DIR.exists() else Path(__file__).resolve().anchor
        du = shutil.disk_usage(str(target))
        out["disk_free_gb"] = _gb(du.free)
        out["disk_total_gb"] = _gb(du.total)
        straining |= (du.free / (1024 ** 3)) <= DISK_LOW_GB
    except OSError:
        pass

    out["servers"] = _server_memory()
    out["uptime_s"] = counters.uptime_s()
    if straining:
        out["state"] = DEGRADED
    return out


def _server_memory() -> list[str]:
    """Resident size of each model server, labelled by the port it listens on.

    Best-effort: psutil can raise AccessDenied on Windows even for the current
    user's own sockets, in which case this line is dropped rather than failing
    the whole section.
    """
    if not _PSUTIL_OK:
        return []
    try:
        conns = psutil.net_connections(kind="inet")
    except (psutil.AccessDenied, PermissionError, OSError):
        return []
    seen: set[int] = set()
    out: list[str] = []
    for c in conns:
        port = getattr(c.laddr, "port", None)
        if c.status != "LISTEN" or port not in _PORT_LABELS or not c.pid:
            continue
        if port in seen:
            continue
        seen.add(port)
        try:
            rss = psutil.Process(c.pid).memory_info().rss
        except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
            continue
        out.append(f"{_PORT_LABELS[port]} is holding {_megs(rss)}")
    return out


def _probe_mind() -> dict:
    """Time a real round-trip to the chat endpoint. Costs no tokens.

    GET /models exists on both Groq and llama-server (so this keeps working if
    MILO_LLM_BASE_URL is flipped to loopback), returns a few KB, and validates
    the API key for real — a 401 here is a genuinely broken key, not a guess.

    Deliberately NOT routed through llm._post: that would honor Retry-After and
    sleep 2-8 s on a 429, blowing the budget for a health check.
    """
    out: dict = {"model": llm.MODEL, "remote": not llm._is_loopback(llm.BASE_URL)}
    t0 = time.perf_counter()
    try:
        r = requests.get(f"{llm.BASE_URL}/models", headers=llm._headers(),
                         timeout=CHAT_TIMEOUT)
    except requests.RequestException as e:
        out.update(state=DEGRADED, reachable=False, why=type(e).__name__)
        return out
    out["ms"] = (time.perf_counter() - t0) * 1000.0
    out["http"] = r.status_code
    out["reachable"] = True
    if r.status_code in (401, 403):
        out.update(state=DEGRADED, why="key refused")
    elif r.status_code == 429:
        out.update(state=DEGRADED, why="throttled")
    elif r.status_code >= 500:
        out.update(state=DEGRADED, why="over capacity")
    else:
        out["state"] = OK
    return out


def _probe_hearing() -> dict:
    """whisper-server on 8082. Down is slow, not broken - the CLI still works.

    Reuses stt.server_available (a GET / returning the server's page, status
    < 500), which until now had no callers anywhere in the repo.
    """
    up = stt.server_available(timeout=LOCAL_TIMEOUT_S)
    return {"state": OK if up else DEGRADED, "server_up": up}


def _probe_embed() -> dict:
    """The embeddings llama-server on 8081. Down means recall is dead."""
    try:
        r = requests.get(_EMBED_HEALTH_URL, timeout=LOCAL_TIMEOUT_S)
    except requests.RequestException:
        return {"state": DEGRADED, "up": False, "loading": False}
    if r.status_code == 503:
        return {"state": DEGRADED, "up": True, "loading": True}
    if r.status_code >= 400:
        return {"state": DEGRADED, "up": True, "loading": False,
                "http": r.status_code}
    return {"state": OK, "up": True, "loading": False}


def _probe_backup() -> dict:
    """The 8080 chat fallback. Informational unless it IS the chat path."""
    try:
        r = requests.get(_LOCAL_CHAT_HEALTH_URL, timeout=LOCAL_TIMEOUT_S)
        up = r.status_code < 400
    except requests.RequestException:
        up = False
    return {"state": OK if up else DEGRADED, "up": up,
            "is_primary": llm._is_loopback(llm.BASE_URL)}


def _probe_audio() -> dict:
    """Presence and names of the mic and speakers.

    Queries the cached PortAudio device list ONLY. Never call
    check_input_settings / check_output_settings, never construct an
    InputStream or OutputStream, never sd.play — listen.py holds the mic during
    capture and _play_announcements holds an output stream *while a tool runs on
    the dispatch thread*, so a second exclusive open could steal the device
    mid-conversation. query_devices opens nothing and takes ~0 ms.
    """
    try:
        import sounddevice as sd
        devices = sd.query_devices()
    except Exception as e:
        return {"state": UNKNOWN, "why": type(e).__name__}
    out: dict = {
        "has_in": any(d.get("max_input_channels", 0) > 0 for d in devices),
        "has_out": any(d.get("max_output_channels", 0) > 0 for d in devices),
    }
    for kind, key in (("input", "in_name"), ("output", "out_name")):
        try:
            out[key] = _device_name(sd.query_devices(kind=kind)["name"])
        except Exception:
            out[key] = ""
    out["state"] = OK if (out["has_in"] and out["has_out"]) else DEGRADED
    return out


def _probe_memcount() -> dict:
    """Hot and cold memory counts.

    Neither count embeds anything, so this never touches 8081 — the embed
    server's liveness is a separate probe. Reads sqlite read-only rather than
    through memory._get_db, which would run the schema bootstrap as a side
    effect of a health check.
    """
    if not _MEMORY_OK:
        return {"state": DEGRADED, "loaded": False}
    out: dict = {"loaded": True, "state": OK}
    try:
        conn = sqlite3.connect(f"file:{memory.SQLITE_PATH}?mode=ro", uri=True)
        try:
            out["hot"] = conn.execute("SELECT COUNT(*) FROM hot_memories").fetchone()[0]
        finally:
            conn.close()
    except Exception:
        pass
    # Only count cold if the Chroma client is already warm. Building a
    # PersistentClient costs 0.1-0.5 s, which would eat the budget in a
    # short-lived process for a number nobody is waiting on.
    if getattr(memory, "_client", None) is not None:
        try:
            out["cold"] = memory.get_cold_collection().count()
        except Exception:
            pass
    if "hot" not in out and "cold" not in out:
        out["state"] = UNKNOWN
    return out


def _probe_voice() -> dict:
    st = speak.pool_status()
    loaded, expected = st.get("loaded", 0), st.get("expected", 0)
    err = st.get("last_error")
    out = {"loaded": loaded, "expected": expected, "last_error": err}
    if expected and loaded >= expected:
        out["state"] = OK
    elif loaded == 0 and not err:
        # Nothing has failed - the pool just hasn't been warmed in this process.
        # That's the normal state for a standalone `python health.py`, and it is
        # genuinely unknown rather than broken, so don't cry wolf.
        out["state"] = UNKNOWN
        out["reason"] = "cold"
    else:
        out["state"] = DEGRADED
    return out


# --------------------------------------------------------------------------- #
# Network: link facts read spawn-free, SSID cached off-thread.
# --------------------------------------------------------------------------- #
_NET_PS = (
    "$p = Get-NetConnectionProfile | Select-Object -First 1; "
    "$a = Get-NetAdapter | Where-Object { $_.Status -eq 'Up' } | Select-Object -First 1; "
    "\"$($p.Name)|$($p.IPv4Connectivity)|$($a.Name)|$($a.LinkSpeed)|$($a.MediaType)\""
)
# CREATE_NO_WINDOW: without it a console window flashes on the desktop every
# time the cache refreshes, which is unacceptable for a background probe.
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_net_cache: dict = {"data": None, "at": 0.0}
_net_lock = threading.Lock()
_net_refreshing = False


def _fetch_net() -> dict:
    """Shell out for SSID / connectivity / link speed. ~0.5-1.0 s, hence the cache.

    String-interpolates rather than using ConvertTo-Json on purpose: the JSON
    form renders IPv4Connectivity as the raw enum int (4), while "$($p.X)"
    gives the readable name ("Internet").
    """
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _NET_PS],
        capture_output=True, text=True, timeout=10, check=False,
        creationflags=_NO_WINDOW,
    )
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return {}
    fields = [f.strip() for f in lines[-1].split("|")]
    if len(fields) < 5:
        return {}
    ssid, conn4, adapter, link, media = fields[:5]
    kind = "wifi" if "802.11" in media else ("ethernet" if "802.3" in media else "")
    return {"ssid": ssid, "conn4": conn4, "adapter": adapter,
            "link": link, "kind": kind or adapter}


def _refresh_net_async() -> None:
    """Kick a cache refresh onto a daemon thread. At most one at a time."""
    global _net_refreshing
    with _net_lock:
        if _net_refreshing:
            return
        _net_refreshing = True

    def run() -> None:
        global _net_refreshing
        try:
            data = _fetch_net()
            with _net_lock:
                _net_cache["data"] = data
                _net_cache["at"] = time.monotonic()
        except Exception as e:
            ui.note(f"health: network lookup failed: {type(e).__name__}: {e}")
        finally:
            with _net_lock:
                _net_refreshing = False

    threading.Thread(target=run, daemon=True, name="health-net").start()


def _local_ip() -> str:
    """The IP the default route would use, without sending a packet.

    A UDP connect() only resolves the routing decision locally — nothing is
    transmitted and it can't block.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def _probe_network() -> dict:
    """Cached SSID/link plus a spawn-free check that a route exists.

    Never blocks: reads the cache and triggers a background refresh if stale.
    """
    with _net_lock:
        data, at = _net_cache["data"], _net_cache["at"]
    if data is None or (time.monotonic() - at) > NET_CACHE_TTL_S:
        _refresh_net_async()
    routed = bool(_local_ip())
    if not data:
        return {"state": OK if routed else DEGRADED, "routed": routed,
                "pending": True}
    return {"state": OK if routed else DEGRADED, "routed": routed,
            "pending": False, **data}


# --------------------------------------------------------------------------- #
# Collection
# --------------------------------------------------------------------------- #
_PROBES = {
    "body": _probe_body,
    "mind": _probe_mind,
    "hearing": _probe_hearing,
    "embed": _probe_embed,
    "backup": _probe_backup,
    "audio": _probe_audio,
    "memcount": _probe_memcount,
}

_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    """Health's own pool. Worker count >= probe count is a correctness
    requirement, not tuning — see the module docstring on why the TTS pool
    must not be reused."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=max(4, len(_PROBES)),
                                           thread_name_prefix="health")
            atexit.register(_executor.shutdown, wait=False)
    return _executor


def _stats() -> dict:
    """Counter values, captured so render() stays pure."""
    rl_at = counters.last(counters.LLM_RATE_LIMIT)
    return {
        "uptime_s": counters.uptime_s(),
        "turns": counters.session(counters.TURNS),
        "turns_total": counters.get(counters.TURNS),
        "tool_calls": counters.session(counters.TOOL_CALLS),
        "skill_runs": counters.get(counters.SKILL_RUNS),
        "skill_run_fail": counters.get(counters.SKILL_RUN_FAIL),
        "llm_rate_wait": counters.get(counters.LLM_RATE_WAIT),
        "transcripts": counters.session(counters.STT_TRANSCRIPTS),
        "llm_requests": counters.get(counters.LLM_REQUESTS),
        "llm_rate_limit": counters.get(counters.LLM_RATE_LIMIT),
        "llm_retry": counters.get(counters.LLM_RETRY),
        "llm_fail": counters.get(counters.LLM_FAIL) + counters.get(counters.LLM_UNREACHABLE),
        "stt_cli_fallback": counters.session(counters.STT_CLI_FALLBACK),
        "tts_synth_fail": counters.get(counters.TTS_SYNTH_FAIL),
        "errors": counters.error_total(),
        "rate_limit_ago_s": (time.time() - rl_at) if rl_at else None,
    }


def snapshot(*, budget_s: float | None = None) -> dict:
    """Run every probe concurrently under one shared wall-clock deadline."""
    budget = BUDGET_S if budget_s is None else budget_s
    snap: dict = {}
    executor = _get_executor()
    futures = {name: executor.submit(fn) for name, fn in _PROBES.items()}
    deadline = time.monotonic() + budget
    for name, fut in futures.items():
        remaining = max(0.0, deadline - time.monotonic())
        try:
            snap[name] = fut.result(timeout=remaining)
        except Exception as e:
            # Abandon the thread rather than wait for it. Safe because probes
            # are side-effect-free; a hung server can't hold up the report.
            snap[name] = {"state": UNKNOWN, "why": type(e).__name__}
    # These two touch no I/O, so they run inline instead of costing a worker.
    snap["voice"] = _probe_voice()
    snap["network"] = _probe_network()
    snap["stats"] = _stats()
    return snap


# --------------------------------------------------------------------------- #
# Rendering. Pure: dict in, speakable string out. No I/O, no clock reads.
# --------------------------------------------------------------------------- #
def _render_body(s: dict) -> str:
    if s.get("state") == UNKNOWN:
        return (f"I can't read my own vitals right now - {s.get('why', 'unknown')}. "
                f"I've been awake {_dur(s.get('uptime_s', 0))}.")
    bits = [f"I've been awake {_dur(s.get('uptime_s', 0))}."]
    if "cpu_pct" in s:
        hot = " and working hard" if s["cpu_pct"] >= CPU_BUSY_PCT else ""
        bits.append(f"My processor is at {s['cpu_pct']:.0f} percent across "
                    f"{s['threads']} threads{hot}.")
    if "ram_used_gb" in s:
        tight = " - I'm running hot" if s["ram_pct"] >= RAM_BUSY_PCT else ""
        bits.append(f"I'm using {s['ram_used_gb']} of {s['ram_total_gb']} "
                    f"gigabytes of memory, {s['ram_pct']} percent{tight}.")
    if "disk_free_gb" in s:
        low = " - that's tight" if s["disk_free_gb"] <= DISK_LOW_GB else ""
        bits.append(f"{s['disk_free_gb']} of {s['disk_total_gb']} gigabytes "
                    f"still free on my disk{low}.")
    bits.append("There's no graphics card in here, so I think entirely on the "
                "processor - that number is the whole story.")
    if s.get("servers"):
        bits.append("Right now " + _join(s["servers"]) + ".")
    return " ".join(bits)


def _render_hearing(s: dict, stats: dict) -> str:
    if s.get("state") == UNKNOWN:
        return f"I couldn't check my transcriber in time, so I don't know."
    fell = stats.get("stt_cli_fallback", 0)
    heard = stats.get("transcripts", 0)
    if s.get("server_up"):
        base = "My fast ear, the transcription server, is up and answering."
        if heard:
            base += f" {_plural(heard, 'thing')} transcribed since I woke up"
            base += (f", {fell} of them on the slow fallback." if fell
                     else ", none of them on the slow fallback.")
        return base
    base = ("My fast ear, the transcription server, is down, so I'm transcribing "
            "on the slow fallback")
    if fell:
        base += (f" - it's had to run {_plural(fell, 'time')} since I woke up, "
                 "and it's why I've felt sluggish")
    return base + "."


def _render_voice(s: dict, stats: dict) -> str:
    if s.get("state") == UNKNOWN:
        if s.get("reason") == "cold":
            return ("My speech workers haven't been warmed up in this process yet, "
                    "so I can't say how my voice is.")
        return "I couldn't check my voice in time, so I don't know."
    loaded, expected = s.get("loaded", 0), s.get("expected", 0)
    fails = stats.get("tts_synth_fail", 0)
    tail = f" {_plural(fails, 'line')} failed to come out." if fails else " No failed words."
    if expected and loaded >= expected:
        # "All 2 of..." reads badly, and 2 is the default TTS_PARALLELISM.
        many = "Both" if expected == 2 else f"All {expected}"
        return f"{many} of my speech workers are loaded and warm.{tail}"
    err = f" - {s['last_error']}" if s.get("last_error") else ""
    if loaded:
        return (f"Only {loaded} of {expected} speech workers loaded{err}. "
                f"My voice may stutter.{tail}")
    return f"My voice hasn't loaded at all{err}, so I may not be able to speak.{tail}"


def _render_mind(s: dict, backup: dict, stats: dict) -> str:
    if s.get("state") == UNKNOWN:
        return "I couldn't reach out to check my own thinking in time."
    where = "off machine" if s.get("remote") else "here on this box"
    if not s.get("reachable"):
        head = (f"I can't reach {s.get('model', 'my chat model')} at all right now "
                f"({s.get('why', 'no response')}), which means I'm running on "
                "borrowed time for this very sentence.")
    else:
        head = f"I'm thinking on {s.get('model')}, {where}."
        if "ms" in s:
            slow = ", slower than I like" if s["ms"] >= SLOW_ROUNDTRIP_MS else ""
            head += f" I reached it in {_ms(s['ms'])}{slow}."
        why = s.get("why")
        if why == "key refused":
            head += " But my key is being refused, so this won't last."
        elif why == "throttled":
            head += " I'm being throttled right now."
        elif why == "over capacity":
            head += " It's over capacity at the moment."

    # Only recite request history once there is any - "none failed outright"
    # on a fresh process is noise, not information.
    if stats.get("llm_requests"):
        hist = [f"{_plural(stats['llm_requests'], 'request')} since I started"]
        if stats.get("llm_rate_limit"):
            item = f"{stats['llm_rate_limit']} rate limited"
            if stats.get("rate_limit_ago_s") is not None:
                item += f", the last one {ago(stats['rate_limit_ago_s'])}"
            hist.append(item)
        if stats.get("llm_retry"):
            hist.append(f"{stats['llm_retry']} retried")
        hist.append(f"{stats['llm_fail']} failed outright"
                    if stats.get("llm_fail") else "none failed outright")
        head += " " + _sentence(_join(hist)) + "."

    if backup.get("state") == UNKNOWN:
        return head
    if backup.get("is_primary"):
        return head
    head += (" My local backup model is up but idle - I'm not using it."
             if backup.get("up")
             else " My local backup model is offline too, so there's nothing to "
                  "fall back on.")
    return head


def _render_memory(embed: dict, mem: dict) -> str:
    if embed.get("state") == UNKNOWN:
        return "I couldn't get a read on my embedding server in time, so I don't know."
    if not mem.get("loaded"):
        return ("My memory system never loaded at all, so I have no recall and "
                "nothing is being written down.")
    counts = []
    if "hot" in mem:
        word = "memory" if mem["hot"] == 1 else "memories"
        counts.append(f"{mem['hot']} {word} top of mind")
    if "cold" in mem:
        counts.append(f"{mem['cold']} in deep storage")
    elif mem.get("loaded"):
        counts.append("and I haven't opened deep storage yet")
    count_txt = (_join(counts) + ".").replace("and and ", "and ") if counts else ""

    if embed.get("loading"):
        return ("My embedding server is still loading its model, so recall isn't "
                "ready yet. " + count_txt).strip()
    if not embed.get("up") or embed.get("http"):
        return ("My embedding server isn't answering, so I can't form new memories "
                "or search my old ones until it's back. " + count_txt).strip()
    return ("My embedding server is up with its model loaded. " + count_txt).strip()


def _render_audio(s: dict) -> str:
    if s.get("state") == UNKNOWN:
        return f"I can't see my audio devices right now ({s.get('why', 'unknown')})."
    mic = s.get("in_name") or "an unnamed device"
    spk = s.get("out_name") or "an unnamed device"
    if s.get("has_in") and s.get("has_out"):
        return f"I'm listening through {mic} and speaking out of {spk}."
    if s.get("has_out"):
        return f"I can speak out of {spk}, but I can't find a microphone at all."
    if s.get("has_in"):
        return f"I can hear through {mic}, but I have nothing to speak out of."
    return "I can't find a microphone or speakers at all."


def _render_network(s: dict) -> str:
    if s.get("state") == UNKNOWN:
        return "I couldn't check my network in time."
    if not s.get("routed"):
        return "I don't have a route out - I don't think I'm connected to anything."
    if s.get("pending"):
        return "I have a route out. I'm still looking up which network I'm on."
    kind = s.get("kind") or "a network"
    ssid = s.get("ssid") or "an unnamed network"
    bits = [f"I'm on {kind}, {ssid}"]
    if s.get("link"):
        bits.append(s["link"].replace("Mbps", "megabits").replace("Gbps", "gigabits"))
    conn4 = s.get("conn4", "")
    bits.append("the internet is reachable" if conn4 == "Internet"
                else f"connectivity is {conn4.lower() or 'unclear'}")
    return _join(bits) + "."


def _render_overall(snap: dict) -> str:
    problems: list[str] = []
    if snap.get("embed", {}).get("state") == DEGRADED:
        problems.append("my embedding server is down")
    if snap.get("hearing", {}).get("state") == DEGRADED:
        problems.append("my transcription server is down")
    if snap.get("voice", {}).get("state") == DEGRADED:
        problems.append("my voice isn't fully loaded")
    mind = snap.get("mind", {})
    if mind.get("state") == DEGRADED:
        problems.append("I'm being throttled" if mind.get("why") == "throttled"
                        else "my chat endpoint is unhappy")
    if snap.get("body", {}).get("state") == DEGRADED:
        problems.append("I'm straining on CPU or memory")
    if snap.get("audio", {}).get("state") == DEGRADED:
        problems.append("an audio device is missing")
    if snap.get("memcount", {}).get("state") == DEGRADED:
        problems.append("my memory system didn't load")

    unknown = [k for k in _PROBLEM_SECTIONS
               if snap.get(k, {}).get("state") == UNKNOWN]
    if not problems and not unknown:
        return "everything I need is working, and I feel fine."
    if not problems:
        return (f"nothing looks broken, but I couldn't get a clear read on "
                f"{_count_word(len(unknown))} thing"
                + ("s" if len(unknown) != 1 else "")
                + ", so I'm not completely sure.")
    head = ("one real problem" if len(problems) == 1
            else f"{_count_word(len(problems))} real problems")
    return f"{head} - {_join(problems)}. Everything else is fine."


def render(snap: dict) -> str:
    """Turn a snapshot into the report Milo reads aloud. Pure and offline."""
    stats = snap.get("stats", {})
    lines = [
        "Here's how I'm doing, head to toe.",
        "Body: " + _render_body(snap.get("body", {})),
        "Hearing: " + _render_hearing(snap.get("hearing", {}), stats),
        "Voice: " + _render_voice(snap.get("voice", {}), stats),
        "Mind: " + _render_mind(snap.get("mind", {}), snap.get("backup", {}), stats),
        "Memory: " + _render_memory(snap.get("embed", {}), snap.get("memcount", {})),
        "Ears and mouth: " + _render_audio(snap.get("audio", {})),
        "Network: " + _render_network(snap.get("network", {})),
        f"Activity: {_plural(stats.get('turns', 0), 'turn')} and "
        f"{_plural(stats.get('tool_calls', 0), 'tool call')} since I woke up"
        + _render_skill_runs(stats) + _render_rate_waits(stats) + ".",
        "Overall: " + _render_overall(snap),
    ]
    return "\n".join(lines)


def report() -> str:
    """The whole health report as one speakable string. Never raises."""
    try:
        return render(snapshot())
    except Exception as e:
        return (f"I tried to check on myself and couldn't: "
                f"{type(e).__name__}: {e}")


def prime() -> None:
    """Start the network-detail lookup. Called once from loop.main().

    That lookup costs ~0.5-1.0 s of powershell.exe startup, so it runs now, on a
    daemon thread, rather than inside the report's deadline. Best-effort - a
    failure here only costs one line of detail.

    Note there is deliberately no CPU priming: the CPU probe takes its own
    blocking sample, which is honest regardless of when it last ran.
    """
    _refresh_net_async()


if __name__ == "__main__":
    prime()
    time.sleep(1.5)  # let the network lookup land so a manual run shows it
    t0 = time.monotonic()
    snap = snapshot()
    elapsed = time.monotonic() - t0
    print(render(snap))
    print(f"\n[health] probes took {elapsed:.2f}s (budget {BUDGET_S}s)")
