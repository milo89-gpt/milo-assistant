"""Streaming chat client for an OpenAI-compatible endpoint.

Default target is **Groq** (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`).
This is the one deliberate exception to Milo's local-only rule — see the
"Chat LLM" section of CLAUDE.md. Everything else (STT, VAD, TTS, embeddings,
memory storage) stays on-device.

Configuration, all optional, read once at import:

    MILO_LLM_BASE_URL   default https://api.groq.com/openai/v1  (must include /v1)
    MILO_LLM_MODEL      default openai/gpt-oss-120b
    GROQ_API_KEY        required for any non-loopback BASE_URL except Wiro's
    WIRO_API_KEY        required when the model is on Wiro (llm.wiro.ai, via /model)
    MILO_LLM_FALLBACK_URL / _MODEL       where a failed Groq turn goes (default the
                        4B on 127.0.0.1:8080); point them at the home 30B instead
    MILO_LLM_BACKGROUND_URL / _MODEL     the endpoint and model for background jobs
                        (memory writer, meeting summaries). Unset = the chat model.

Loopback and the home network (10.x, 172.16-31.x, 192.168.x, *.local) count as
local: no API key and no Groq-only parameters.

Values come from the real environment first, then from a git-ignored `.env` at
the repo root. To go fully local again, point BASE_URL at the vendored
llama-server: MILO_LLM_BASE_URL=http://127.0.0.1:8080/v1

Both request paths go through `_post`, which retries rate limits (429) and brief
upstream unavailability (502/503) -- see RETRY_STATUSES and friends below -- and
then falls back to the local llama-server (MILO_LLM_FALLBACK_URL) for the rest
of the turn if Groq still fails.
"""
from __future__ import annotations

import ipaddress
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

import requests

import counters
import ui

# Repo root: apps/milo-python/llm.py -> apps/milo-python -> apps -> <root>
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def _load_dotenv(path: Path = _ENV_FILE) -> None:
    """Best-effort `KEY=VALUE` loader for the git-ignored repo-root `.env`.

    Uses setdefault so a real environment variable always wins. A missing or
    unreadable file is a no-op — same posture as mail.py and memory.py: config
    problems surface as a friendly message, never an import-time crash.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv()

# NOTE: BASE_URL includes the /v1 suffix (Groq's base path is .../openai/v1),
# so request paths below are just f"{base_url}/chat/completions".
BASE_URL = os.environ.get("MILO_LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.environ.get("MILO_LLM_MODEL", "openai/gpt-oss-120b")
API_KEY = os.environ.get("GROQ_API_KEY", "")
# Wiro's LLM gateway (OpenAI-compatible). An API-key-only project sends the key
# alone as the Bearer value; a signature project would send KEY:SECRET.
WIRO_HOST = "llm.wiro.ai"
WIRO_API_KEY = os.environ.get("WIRO_API_KEY", "")
# Local llama-server (start-llama-server.cmd) that answers when Groq fails.
# Empty disables it. Only used when BASE_URL is remote.
FALLBACK_BASE_URL = os.environ.get("MILO_LLM_FALLBACK_URL", "http://127.0.0.1:8080/v1")
# The model id sent to the fallback. Empty keeps today's behaviour (the chat
# model's id, which a one-model llama-server ignores).
FALLBACK_MODEL = os.environ.get("MILO_LLM_FALLBACK_MODEL", "")
# Background jobs (memory writer, meeting summaries) use these when set, so they
# don't spend the conversation's Groq budget. Either alone is fine: a URL alone
# keeps the chat model id, a model alone keeps the chat endpoint. Both empty =
# background jobs use the chat model exactly as before.
BACKGROUND_BASE_URL = os.environ.get("MILO_LLM_BACKGROUND_URL", "")
BACKGROUND_MODEL = os.environ.get("MILO_LLM_BACKGROUND_MODEL", "")
# Whether MODEL is a reasoning model that takes reasoning_* params. Groq 400s on
# reasoning_format sent to a model that doesn't reason, so /model sets this per
# model (models.py). True matches the default gpt-oss-120b.
REASONING = True

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
# Substrings of a model id that mark a reasoning model (takes reasoning_*).
# models.py uses the same list for live ids; here it decides the background model.
REASONING_HINTS = ("gpt-oss", "qwen3", "r1")

# Read timeout for the streaming call. Streaming means the server starts sending
# almost immediately, so this bounds the gap *between* SSE chunks, not the whole
# reply. chat_once_json takes its own `timeout` argument instead, because a
# non-streaming call has to cover prefill + full generation.
STREAM_TIMEOUT_S = 60
# Read timeout for this machine's own llama-server. It sends no headers until
# prefill is done, and on CPU that runs ~55 t/s: a cold ~2.2k-token prompt is
# ~40 s, more with history, and a turn queued behind the warm-up waits for that
# too. A loopback server that accepted the connection is working, not dead (a
# dead one refuses at once), so give it room rather than failing at 60 s.
LOCAL_READ_TIMEOUT_S = 180

# --- Transient-failure retry ------------------------------------------------
# A single spoken turn can fire four requests in a row (MAX_TOOL_CALLS tool
# iterations plus the forced text-only final pass), which walks straight into
# Groq's per-minute limits. A 429 is transient -- the same request succeeds a few
# seconds later -- so re-POST it instead of killing the turn.
#
# 401/403/400 are deliberately absent: a bad key never fixes itself and must fail
# fast and loudly.
RETRY_STATUSES = {429, 502, 503}
RETRY_ATTEMPTS = 2          # total Groq tries before the local fallback
RETRY_WAIT_S = 2.0          # fallback wait when there's no Retry-After header
RETRY_WAIT_CAP_S = 8.0      # ceiling on any single wait, so Milo isn't stranded
CONNECT_TIMEOUT_S = 3       # remote connect timeout: a dead network falls back fast

# Set once Groq fails within a turn, so the rest of that turn's requests (up to
# four) go straight to local instead of each burning two Groq attempts plus
# waits. loop.reply() clears it via new_turn(), so every turn tries Groq again.
_fallback_turn = False

# --- Patient turns (#8) -------------------------------------------------------
# In conversation silence is worse than a weaker answer, so a 429 gets the short
# RETRY_WAIT_CAP_S wait and then the local fallback. In a task that is a quality
# cliff: Groq's per-minute token window closes within a couple of steps and the
# rest of the job runs on the small local model. A *patient* turn waits out a
# per-minute Retry-After up to TASK_WAIT_CAP_S and retries the same model. A
# per-day limit is never waited on (see _is_daily_limit).
TASK_WAIT_CAP_S = 60.0      # longest single rate-limit wait in a patient turn
WAIT_SLICE_S = 0.2          # a wait checks should_stop this often
# Session-wide switch: a scheduled or quiet session (#3, #7) sets this True and
# every turn is patient, whatever new_turn() is passed.
PATIENT = False
_patient_turn = False
_should_stop = None         # callable -> bool; True ends a rate-limit wait early


class WaitInterrupted(requests.RequestException):
    """A rate-limit wait was cut short by should_stop (Space or Enter).

    Raised before any byte of a reply is read, and never sent to the fallback:
    his friend asked Milo to stop, not to answer on another model.
    """


def new_turn(patient: bool = False, should_stop=None) -> None:
    """Start a turn on the primary endpoint again.

    ``patient`` (or the session-wide PATIENT) waits out per-minute rate limits
    instead of falling back; the loop sets it for a task's later rounds, resume
    turns and mail turns. ``should_stop`` is a no-argument callable polled during
    any retry wait (the loop passes keys.interrupt.is_set; llm can't import keys).
    """
    global _fallback_turn, _patient_turn, _should_stop
    _fallback_turn = False
    _patient_turn = bool(patient or PATIENT)
    _should_stop = should_stop


def set_model(base_url: str, model: str, reasoning: bool) -> None:
    """Switch the chat model for every later request (the /model command).

    Every reader looks BASE_URL / MODEL / REASONING up at call time, so
    reassigning the globals is the whole switch. Run between turns only.
    """
    global BASE_URL, MODEL, REASONING
    BASE_URL, MODEL, REASONING = base_url, model, reasoning
    new_turn()


def probe(base_url: str, model: str, reasoning: bool,
          tools: list | None = None) -> str | None:
    """One 1-token request to check a model works before switching to it.

    Returns a short failure reason, or None if it answered. Goes through
    _post_to with one attempt, never _post, so a failure can't wander off to
    the local fallback and look like success. Catches a bad id, a model that
    rejects tools or reasoning params, and a refused key.
    """
    global REASONING
    payload: dict = {"model": model, "max_completion_tokens": 1,
                     "messages": [{"role": "user", "content": "hi"}]}
    if tools:
        payload["tools"] = tools
    saved, REASONING = REASONING, reasoning  # _post_to reads it for the params
    try:
        _post_to(base_url, payload, stream=False, timeout=STREAM_TIMEOUT_S,
                 attempts=1).close()
    except requests.RequestException as e:
        detail = ""
        resp = getattr(e, "response", None)
        if resp is not None and resp.status_code == 400:
            try:
                detail = ": " + resp.json()["error"]["message"]
            except Exception:
                pass
        return _fail_reason(e) + detail
    finally:
        REASONING = saved
    return None


def _is_local_host(host: str) -> bool:
    """Loopback or the home network: a private address (10.x, 172.16-31.x,
    192.168.x, link-local, IPv6 ULA) or an mDNS ``*.local`` name.

    Decided from the text alone, never by DNS: a lookup would stall the first
    request and a hostile resolver could steer the decision. Any other name
    (``milo-box``, ``example.com``) is remote.
    """
    host = host.lower().rstrip(".")
    if host in _LOOPBACK_HOSTS or host.endswith(".local"):
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def _is_remote(base_url: str) -> bool:
    """True if base_url is off the home network (i.e. needs auth + reasoning params)."""
    return not _is_local_host(urlparse(base_url).hostname or "")


def _is_loopback(base_url: str) -> bool:
    """True if base_url is this machine. Anything else gets a short connect
    timeout, so a home box that's switched off fails as fast as the internet."""
    return (urlparse(base_url).hostname or "") in _LOOPBACK_HOSTS


def configured(base_url: str | None = None) -> str | None:
    """Return a human-readable problem with the LLM config, or None if it's fine.

    Called at startup by loop.py so a missing key fails fast with a readable
    message instead of a bare 401 in the middle of a conversation.
    """
    base_url = base_url or BASE_URL  # read now, not at def time: /model moves it
    if _is_remote(base_url) and not _key_for(base_url):
        name = key_name(base_url)
        return (f"No {name} found, but the chat endpoint is remote ({base_url}).\n"
                f"Add a line `{name}=...` to {_ENV_FILE} (git-ignored), or set\n"
                f"MILO_LLM_BASE_URL=http://127.0.0.1:8080/v1 to use the local llama-server.")
    return None


def _is_wiro(base_url: str) -> bool:
    return urlparse(base_url).hostname == WIRO_HOST


def key_name(base_url: str | None = None) -> str:
    """Which env var holds the key for this endpoint, for error messages."""
    return "WIRO_API_KEY" if _is_wiro(base_url or BASE_URL) else "GROQ_API_KEY"


def _key_for(base_url: str) -> str:
    """The API key for this endpoint. Read at call time, like BASE_URL."""
    return WIRO_API_KEY if _is_wiro(base_url) else API_KEY


def describe(base_url: str | None = None) -> str:
    """One-line summary of the active endpoint, for the startup banner."""
    base_url = base_url or BASE_URL
    where = ("remote" if _is_remote(base_url)
             else "local" if _is_loopback(base_url) else "home network")
    out = f"{MODEL} @ {base_url} ({where})"
    if _fallback_url():
        out += f", fallback: local @ {urlparse(FALLBACK_BASE_URL).netloc}"
        if FALLBACK_MODEL:
            out += f" ({FALLBACK_MODEL})"
    bg = _background()
    if bg:
        out += f", background: {bg[1]} @ {urlparse(bg[0]).netloc}"
    return out


def _fallback_url() -> str:
    """The fallback base URL, or "" when there's nothing to fall back to."""
    return FALLBACK_BASE_URL if FALLBACK_BASE_URL and _is_remote(BASE_URL) else ""


def _background() -> tuple[str, str] | None:
    """(base_url, model) for background jobs, or None to use the chat model.

    Read at call time, like BASE_URL. None also when the setting names exactly
    the chat model, so that case keeps the chat path's fallback.
    """
    if not (BACKGROUND_BASE_URL or BACKGROUND_MODEL):
        return None
    pick = (BACKGROUND_BASE_URL or BASE_URL, BACKGROUND_MODEL or MODEL)
    return None if pick == (BASE_URL, MODEL) else pick


def _warm_target() -> tuple[str, str]:
    """(url, model) of the local server worth warming: the fallback, or the
    chat endpoint itself when that is local (``/model local`` or ``local-30b``).
    ("", "") when there's nothing local to warm."""
    url = _fallback_url()
    if url:
        return url, FALLBACK_MODEL or MODEL
    if not _is_remote(BASE_URL):
        return BASE_URL, MODEL
    return "", ""


def warm_fallback(system: str, tools: list) -> None:
    """Prefill the local server's prompt cache with the system prompt + tools.

    Run on a daemon thread at startup. llama-server reuses the longest cached
    prefix, so a later fallback turn only pays for what changed since. Warms the
    fallback, or the chat model itself when it is local (the 4B or the home
    30B). Not a chat request, so it doesn't touch the counters. Never raises.
    """
    url, model = _warm_target()
    if not url:
        return
    try:
        requests.post(f"{url}/chat/completions", json={
            "model": model, "tools": tools, "max_completion_tokens": 1,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "hi"}],
        }, timeout=(CONNECT_TIMEOUT_S, 300)).raise_for_status()
    except Exception as e:
        ui.warn_once("llm-fallback-warm",
                     f"local fallback at {url} isn't answering ({type(e).__name__})"
                     " - if Groq fails, Milo can't reply")


def _fail_reason(e: Exception) -> str:
    """One short phrase for why a request failed, for the fallback warning."""
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    if code == 429:
        return "429 daily limit reached" if _is_daily_limit(resp) else "429 rate limited"
    if code in (401, 403):
        return f"{code} unauthorized"
    if code:
        return f"HTTP {code}"
    if isinstance(e, requests.Timeout):
        return "timed out"
    return "unreachable"


def _headers(base_url: str | None = None) -> dict:
    base_url = base_url or BASE_URL
    key = _key_for(base_url)
    if not key or not _is_remote(base_url):
        return {}
    return {"Authorization": f"Bearer {key}"}


def _reasoning_params(base_url: str, reasoning: bool | None = None) -> dict:
    """Reasoning controls for the remote endpoint only.

    gpt-oss-120b is a reasoning model. `reasoning_format: "hidden"` keeps its
    chain-of-thought out of the streamed `content` — without it the loop would
    speak the model's thinking aloud (the same hazard llama-server's
    `--reasoning off` guards against). `low` effort protects first-audio latency
    and stops reasoning tokens from eating the whole output budget.

    Skipped for loopback, where llama.cpp has its own `--reasoning-format` flag
    and doesn't accept "hidden" as a request value, and for a non-reasoning
    model (REASONING False), which Groq answers with a 400. Also skipped for
    Wiro, whose gateway takes `reasoning` only on models that support it and
    already streams reasoning in a separate `delta.reasoning` that we drop.

    `reasoning` overrides REASONING for one request (the background model);
    None means the chat model's flag.
    """
    if reasoning is None:
        reasoning = REASONING
    if not _is_remote(base_url) or not reasoning or _is_wiro(base_url):
        return {}
    return {"reasoning_effort": "low", "reasoning_format": "hidden"}


def _retry_wait_s(resp: requests.Response, attempt: int, *,
                  patient: bool = False) -> float | None:
    """How long to wait before re-POSTing, in seconds.

    Prefers the server's own `Retry-After` (Groq sends fractional seconds on a
    429, e.g. `7.66`) because its rate limits are per-minute windows: two flat
    2 s retries would both land inside the same closed window and fail anyway.
    Falls back to a linear `RETRY_WAIT_S * attempt` when the header is missing or
    unparseable, and clamps to RETRY_WAIT_CAP_S either way -- an honest but large
    Retry-After would otherwise leave Milo silent for a minute.

    A patient turn (a task) honors the server's wait up to TASK_WAIT_CAP_S. If the
    server asks for longer than that, returns None: don't wait at all, fall back.
    """
    raw = resp.headers.get("Retry-After")
    wait = RETRY_WAIT_S * attempt
    if raw:
        try:
            wait = float(str(raw).strip())
        except ValueError:
            pass  # HTTP-date form; not worth parsing, the fallback is fine
    if patient:
        return None if wait > TASK_WAIT_CAP_S else max(0.0, wait)
    return max(0.0, min(wait, RETRY_WAIT_CAP_S))


# Groq's 429 body names the window that closed, e.g. "... on tokens per day (TPD):
# Limit 200000 ...". Per-minute windows reopen within a minute; per-day ones don't.
_DAILY_LIMIT_MARKERS = ("per day", "(tpd)", "(rpd)")


def _is_daily_limit(resp) -> bool:
    """Whether a 429 is Groq's per-day cap rather than a per-minute window.

    Matches on the body text, kept here alone so it's one edit when Groq rewords
    it. Never raises: an unreadable body reads as per-minute (today's path).
    """
    try:
        text = (resp.text or "").lower()
    except Exception:
        return False
    return any(m in text for m in _DAILY_LIMIT_MARKERS)


def _wait(seconds: float) -> bool:
    """Sleep `seconds` in WAIT_SLICE_S slices; True if should_stop cut it short.

    Counts the slices slept rather than reading the clock, so a faked
    time.sleep in the smoke test still ends the loop.
    """
    left = seconds
    while left > 0:
        if _should_stop is not None and _should_stop():
            return True
        step = min(WAIT_SLICE_S, left)
        time.sleep(step)
        left -= step
    return _should_stop is not None and bool(_should_stop())


def _post(payload: dict, *, stream: bool = False,
          timeout: float = STREAM_TIMEOUT_S) -> requests.Response:
    """POST to Groq, then to the local fallback if Groq fails for any reason.

    Groq gets RETRY_ATTEMPTS tries (_post_to). Any failure after that -- a
    status, a timeout, no network, a bad key -- prints one warning and re-POSTs
    once to FALLBACK_BASE_URL, and the rest of the turn stays local. Like the
    retry, this all happens before a byte of the body is read, so it can never
    replay audio. If the fallback fails too, its error raises as before.
    """
    global _fallback_turn
    fallback = _fallback_url()
    if not (fallback and _fallback_turn):
        try:
            return _post_to(BASE_URL, payload, stream=stream, timeout=timeout)
        except WaitInterrupted:
            raise  # he was told to stop, not to answer on another model
        except requests.RequestException as e:
            if not fallback:
                raise
            _fallback_turn = True
            who = "wiro" if _is_wiro(BASE_URL) else "groq"
            ui.warn(f"{who} failed ({_fail_reason(e)}) - answering locally this turn")
    return _post_to(fallback, {**payload, "model": FALLBACK_MODEL} if FALLBACK_MODEL else payload,
                    stream=stream, timeout=timeout, attempts=1)


def _post_to(base_url: str, payload: dict, *, stream: bool, timeout: float,
             attempts: int = RETRY_ATTEMPTS,
             reasoning: bool | None = None) -> requests.Response:
    """POST to one endpoint, retrying the statuses in RETRY_STATUSES.

    The retry lives entirely *before* the response body is read, which is what
    makes it safe for the streaming path: `requests.post(stream=True)` returns as
    soon as headers arrive, so a 429 is known before a single SSE byte and
    therefore before the TTS player has spoken anything. A retry can never
    duplicate audio.

    Nothing that fails mid-stream is retried, and neither are ConnectionError /
    Timeout -- a refused endpoint or a dead llama-server should surface right
    away instead of after several seconds of silence.

    After the last attempt the failing status still raises through
    `raise_for_status()`, so callers see the same requests.HTTPError as before.
    """
    url = f"{base_url}/chat/completions"
    payload = {**payload, **_reasoning_params(base_url, reasoning)}
    if not _is_loopback(base_url):
        timeout = (CONNECT_TIMEOUT_S, timeout)
    elif isinstance(timeout, (int, float)):
        timeout = (CONNECT_TIMEOUT_S, max(timeout, LOCAL_READ_TIMEOUT_S))
    # Patience and the daily-cap check are measured on Groq only; Wiro keeps
    # today's path (no Retry-After behaviour measured there).
    groq = _is_remote(base_url) and not _is_wiro(base_url)
    patient = _patient_turn and groq
    for attempt in range(1, attempts + 1):
        # This is the single funnel for both request paths (stream_chat and
        # chat_once_json), so it's the only place the counters need touching.
        counters.bump(counters.LLM_REQUESTS)
        try:
            r = requests.post(url, headers=_headers(base_url), json=payload,
                              stream=stream, timeout=timeout)
        except requests.RequestException:
            counters.bump(counters.LLM_UNREACHABLE)
            raise
        if r.status_code == 429:
            counters.bump(counters.LLM_RATE_LIMIT)
        wait = None
        if (r.status_code in RETRY_STATUSES and attempt < attempts
                and not (groq and r.status_code == 429 and _is_daily_limit(r))):
            wait = _retry_wait_s(r, attempt, patient=patient)
        if wait is None:  # not retryable, last try, a daily cap, or too long to wait
            try:
                r.raise_for_status()
            except requests.HTTPError:
                counters.bump(counters.LLM_FAIL)
                raise
            return r
        counters.bump(counters.LLM_RETRY)
        if patient and r.status_code == 429:
            counters.bump(counters.LLM_RATE_WAIT)
            ui.status(f"waiting {wait:.0f}s for the rate limit")
        else:
            ui.note(f"llm: {r.status_code} from the chat endpoint - retrying in "
                  f"{wait:.1f}s (attempt {attempt}/{attempts})")
        try:
            r.close()  # release the pooled connection before sleeping on it
        except Exception:
            pass  # best-effort cleanup; never fail a retry over it
        if _wait(wait):
            raise WaitInterrupted("rate-limit wait interrupted", response=r)
    raise AssertionError("unreachable: the final attempt always returns or raises")


def stream_chat(messages, *, tools=None, tool_choice=None,
                max_tokens: int = 512, temperature: float = 0.7) -> Iterator[dict]:
    """Yield events from /chat/completions with stream=true.

    Event shapes:
        {"type": "content", "text": str}              -- a content delta
        {"type": "tool_call_delta", "index": int,     -- streamed tool call
         "id": str|None, "name": str|None, "arguments": str|None}
        {"type": "finish", "reason": str}             -- final chunk's stop reason

    Callers accumulate tool_call_delta events by `index` (id/name typically
    arrive on the first delta for that index; arguments stream piecewise).
    Stops when the server sends `data: [DONE]` or the stream closes.

    Only `content` and `tool_calls` are read off each delta, so a reasoning
    model's separate `reasoning` field is dropped rather than spoken.
    """
    payload: dict = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    with _post(payload, stream=True, timeout=STREAM_TIMEOUT_S) as r:
        # SSE is `text/event-stream` with no charset, and requests defaults any
        # charset-less text/* to ISO-8859-1 (RFC 2616). Without this line
        # iter_lines(decode_unicode=True) turns every UTF-8 smart quote into
        # mojibake -- "I’m" arrives as "I\xe2\x80\x99m" and gets spoken as
        # gibberish. The endpoint is really UTF-8; say so.
        r.encoding = "utf-8"
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if not raw.startswith("data: "):
                continue
            data = raw[6:]
            if data == "[DONE]":
                return
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {}) or {}

            content = delta.get("content")
            if content:
                yield {"type": "content", "text": content}

            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                yield {
                    "type": "tool_call_delta",
                    "index": tc.get("index", 0),
                    "id": tc.get("id"),
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments"),
                }

            finish_reason = choice.get("finish_reason")
            if finish_reason:
                yield {"type": "finish", "reason": finish_reason}


def chat_once_json(messages, *,
                   max_tokens: int = 1024, temperature: float = 0.3,
                   timeout: float = 60, background: bool = False) -> dict:
    """One-shot (non-streaming) chat completion forced to JSON-object output.

    Used by the memory writer and meeting summarizer to get structured output.
    Raises json.JSONDecodeError if the model returns malformed JSON — callers
    decide whether to retry or drop.

    `timeout` is the requests read timeout. Because this call is non-streaming,
    the server sends nothing until the whole completion is done, so this bounds
    prefill + full generation. Callers with a large prompt (e.g. the meeting
    final summary rolling up every minute note) should pass a bigger value.

    `background=True` (memory writer, meeting summaries) sends it to
    MILO_LLM_BACKGROUND_URL / _MODEL when set. If that endpoint fails it says
    so in one note and the job runs on the chat model as before, so a home box
    that's switched off costs Groq tokens rather than a lost memory.
    """
    def payload_for(base_url: str, model: str) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        # Wiro's models have no structured-output mode (400 unsupported_capability),
        # so there the prompt alone asks for JSON and _extract_json copes with the rest.
        if not _is_wiro(base_url):
            payload["response_format"] = {"type": "json_object"}
        return payload

    r = None
    bg = _background() if background else None
    if bg:
        url, model = bg
        try:
            reasoning = (REASONING if model == MODEL
                         else any(k in model.lower() for k in REASONING_HINTS))
            r = _post_to(url, payload_for(url, model), stream=False, timeout=timeout,
                         reasoning=reasoning)
        except requests.RequestException as e:
            ui.note(f"llm: background model failed ({_fail_reason(e)}) - using the chat model")
    if r is None:
        r = _post(payload_for(BASE_URL, MODEL), timeout=timeout)
    body = r.json()
    content = body["choices"][0]["message"]["content"]
    return _extract_json(content)


def _extract_json(content: str) -> dict:
    """Parse a JSON object out of a reply that may be fenced or have prose around it.

    A forced-JSON endpoint returns bare JSON and takes the first branch. Raises
    json.JSONDecodeError when there is no object to find, same as before.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(content[start:end + 1])
