"""Smoke test for the chat LLM client (`llm.py`) against its configured endpoint.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_llm.py

Requires:
    - a reachable chat endpoint. Default is Groq, which needs GROQ_API_KEY in
      the repo-root .env. Point MILO_LLM_BASE_URL at http://127.0.0.1:8080/v1
      to run this against the local llama-server instead.

Checks the things the Groq switch can break:
    1. 429/502/503 are retried, and 401 is not (offline, no network needed)
    2. streaming content arrives at all
    3. no chain-of-thought leaks into the spoken text (gpt-oss is a reasoning
       model; leaked reasoning would be read aloud by the TTS chunker)
    4. streamed tool calls still accumulate into a name + valid JSON arguments
    5. forced-JSON mode still yields a parseable object (memory writer path)

Checks 1 and the home-network, 30B-fallback, background-model and prompt-prefix
checks monkeypatch `llm.requests.post` and make no network call; the rest hit
the live endpoint.
"""
from __future__ import annotations

import io
import json
import sys

import requests

import llm
import memory_writer
import tools

# Never the real task list: tools reads it for the prompt's task line (#1).
import tempfile
from pathlib import Path
import tasks
tasks.DB_PATH = Path(tempfile.mkdtemp(prefix="milo-llm-")) / "tasks.db"

# Markers that mean reasoning made it into `content` instead of being hidden.
THINK_MARKERS = ("<think", "</think", "<reasoning", "</reasoning", "<|channel|>", "<|start|>")


def _fake_response(status: int, *, retry_after: str | None = None,
                   body: dict | None = None) -> requests.Response:
    """A real requests.Response with a hand-set status, so raise_for_status()
    and .json() behave exactly as they do against the live endpoint."""
    r = requests.Response()
    r.status_code = status
    r.url = "https://example.invalid/chat/completions"
    if retry_after is not None:
        r.headers["Retry-After"] = retry_after
    r._content = json.dumps(body or {}).encode("utf-8")
    return r


def _check_retry() -> None:
    """Offline: llm._post retries rate limits but not auth failures.

    Milo chains up to MAX_TOOL_CALLS+1 requests per spoken turn, which trips
    Groq's per-minute limits; a 429 used to kill the whole turn silently.
    """
    print("\n[smoke] -- retry on 429 (offline) --")
    real_post, real_wait = llm.requests.post, llm.RETRY_WAIT_S
    llm.RETRY_WAIT_S = 0.01          # keep the test instant
    llm.RETRY_WAIT_CAP_S = 0.01      # ...even when a Retry-After header is honored
    real_cap = 8.0                   # restored below; the module default
    real_fallback = llm.FALLBACK_BASE_URL
    llm.FALLBACK_BASE_URL = ""       # exact call counts; fallback has its own check
    calls: list[int] = []

    def scripted(*statuses: int):
        """Fake requests.post that returns each status in turn, then repeats
        the last one forever."""
        def _post(url, **kw):
            i = len(calls)
            calls.append(i)
            status = statuses[min(i, len(statuses) - 1)]
            return _fake_response(status, retry_after="0.01", body={"ok": True})
        return _post

    try:
        # Retry-After parsing, before the cap is in play.
        llm.RETRY_WAIT_CAP_S = real_cap
        assert llm._retry_wait_s(_fake_response(429, retry_after="0.5"), 1) == 0.5
        assert llm._retry_wait_s(_fake_response(429, retry_after="600"), 1) == real_cap,             "a huge Retry-After must clamp to RETRY_WAIT_CAP_S"
        assert llm._retry_wait_s(_fake_response(429), 2) == llm.RETRY_WAIT_S * 2,             "no Retry-After header should fall back to RETRY_WAIT_S * attempt"
        assert llm._retry_wait_s(_fake_response(429, retry_after="Wed, 21 Oct 2015 07:28:00 GMT"), 1)             == llm.RETRY_WAIT_S, "an HTTP-date Retry-After should fall back, not crash"
        llm.RETRY_WAIT_CAP_S = 0.01

        # 429 then 200 -> recovers, two calls.
        calls.clear()
        llm.requests.post = scripted(429, 200)
        r = llm._post({})
        assert r.status_code == 200, f"expected recovery, got {r.status_code}"
        assert len(calls) == 2, f"expected 2 calls, got {len(calls)}"
        print(f"[smoke] 429 -> 200 recovered in {len(calls)} calls")

        # Persistent 429 -> raises after exactly RETRY_ATTEMPTS calls.
        calls.clear()
        llm.requests.post = scripted(429)
        try:
            llm._post({})
        except requests.HTTPError:
            pass
        else:
            raise AssertionError("a permanent 429 must still raise HTTPError")
        assert len(calls) == llm.RETRY_ATTEMPTS,             f"expected {llm.RETRY_ATTEMPTS} calls, got {len(calls)}"
        print(f"[smoke] permanent 429 raised after {len(calls)} calls")

        # 401 -> fails fast, no retry. A bad key never fixes itself.
        calls.clear()
        llm.requests.post = scripted(401)
        try:
            llm._post({})
        except requests.HTTPError:
            pass
        else:
            raise AssertionError("401 must raise")
        assert len(calls) == 1, f"401 must not be retried, got {len(calls)} calls"
        print("[smoke] 401 failed fast without retrying")
    finally:
        llm.requests.post = real_post
        llm.RETRY_WAIT_S = real_wait
        llm.RETRY_WAIT_CAP_S = real_cap
        llm.FALLBACK_BASE_URL = real_fallback


def _check_patient_wait() -> None:
    """Offline: in a task (patient) a per-minute 429 is waited out on Groq.

    A fake clock stands in for time.sleep: Groq answers 429 until 20 faked
    seconds have passed, then 200. Patient mode waits the whole Retry-After and
    stays on Groq; conversation (impatient) still caps at RETRY_WAIT_CAP_S and
    falls back to local. A per-day 429 is never waited on, and a stop signal
    during the wait ends it at once without touching the fallback.
    """
    print("\n[smoke] -- patient rate-limit wait (offline) --")
    real = (llm.requests.post, llm.time.sleep, llm.BASE_URL, llm.FALLBACK_BASE_URL,
            llm.RETRY_WAIT_CAP_S, llm.ui.warn, llm.ui.status)
    llm.BASE_URL = "https://groq.invalid/openai/v1"
    llm.FALLBACK_BASE_URL = "http://127.0.0.1:8080/v1"
    llm.RETRY_WAIT_CAP_S = 8.0
    clock = [0.0]
    urls: list[str] = []
    warns: list[str] = []
    statuses: list[str] = []
    daily_body = {"error": {"message": "Rate limit reached for model `openai/gpt-oss-120b` "
                            "on tokens per day (TPD): Limit 200000, Used 199500, "
                            "Requested 3700. Please try again in 7m3.5s.",
                            "type": "tokens", "code": "rate_limit_exceeded"}}

    def fake_sleep(s: float) -> None:
        clock[0] += s

    def per_minute(url, **kw):
        """429 with Retry-After: 20 until the fake clock reaches 20 s."""
        urls.append(url)
        if "groq" in url and clock[0] < 20.0:
            return _fake_response(429, retry_after="20", body={"error": {
                "message": "Rate limit reached ... on tokens per minute (TPM)"}})
        return _fake_response(200, body={"ok": True})

    def per_day(url, **kw):
        urls.append(url)
        if "groq" in url:
            return _fake_response(429, retry_after="20", body=daily_body)
        return _fake_response(200, body={"ok": True})

    def too_long(url, **kw):
        urls.append(url)
        if "groq" in url:
            return _fake_response(429, retry_after=str(llm.TASK_WAIT_CAP_S + 30),
                                  body={"ok": True})
        return _fake_response(200, body={"ok": True})

    def reset() -> None:
        clock[0] = 0.0
        urls.clear()
        warns.clear()
        statuses.clear()

    groq = "https://groq.invalid/openai/v1/chat/completions"
    local = "http://127.0.0.1:8080/v1/chat/completions"
    try:
        llm.time.sleep = fake_sleep
        llm.ui.warn = lambda t: (warns.append(t), real[5](t))
        llm.ui.status = lambda t: (statuses.append(t), real[6](t))

        # patient mode retries Groq after a 20 s Retry-After
        reset()
        llm.requests.post = per_minute
        llm.new_turn(patient=True)
        waits0 = llm.counters.get(llm.counters.LLM_RATE_WAIT)
        r = llm._post({"model": "m"})
        assert r.status_code == 200
        assert urls == [groq, groq], f"patient must stay on groq, got {urls}"
        assert abs(clock[0] - 20.0) < 0.01, f"expected a 20 s wait, slept {clock[0]:.2f}"
        assert any("waiting 20s for the rate limit" in s for s in statuses), statuses
        assert llm.counters.get(llm.counters.LLM_RATE_WAIT) == waits0 + 1, \
            "a patient wait must be counted for check_health"
        print(f"[smoke] patient: waited {clock[0]:.0f}s, retried groq, no fallback")

        # impatient (conversation) with the same header: 8 s cap, then local
        reset()
        llm.new_turn()
        r = llm._post({"model": "m"})
        assert r.status_code == 200
        assert urls == [groq] * llm.RETRY_ATTEMPTS + [local], urls
        assert abs(clock[0] - llm.RETRY_WAIT_CAP_S) < 0.01, clock[0]
        print(f"[smoke] impatient: capped at {clock[0]:.0f}s, then local")

        # patient, but the server asks for longer than TASK_WAIT_CAP_S: no wait, local
        reset()
        llm.requests.post = too_long
        llm.new_turn(patient=True)
        llm._post({"model": "m"})
        assert urls == [groq, local] and clock[0] == 0.0, (urls, clock[0])
        print("[smoke] patient: a wait past TASK_WAIT_CAP_S falls back at once")

        # a per-day 429 falls back at once in both modes, with one status line
        llm.requests.post = per_day
        for patient in (True, False):
            reset()
            llm.new_turn(patient=patient)
            r = llm._post({"model": "m"})
            assert r.status_code == 200
            assert urls == [groq, local], f"patient={patient}: {urls}"
            assert clock[0] == 0.0, f"a daily cap must not be waited on ({clock[0]}s)"
            assert len(warns) == 1 and "daily" in warns[0], warns
        print(f"[smoke] daily cap: straight to local in both modes ({warns[0]!r})")

        # a stop signal during the wait returns promptly, without the fallback
        reset()
        llm.requests.post = per_minute
        llm.new_turn(patient=True, should_stop=lambda: clock[0] >= 1.0)
        try:
            llm._post({"model": "m"})
        except llm.WaitInterrupted:
            pass
        else:
            raise AssertionError("a stop during the wait must raise WaitInterrupted")
        assert clock[0] < 1.5, f"the wait must end promptly, slept {clock[0]:.2f}s"
        assert urls == [groq], f"an interrupted wait must not retry or fall back: {urls}"
        print(f"[smoke] stop during the wait ended it after {clock[0]:.1f}s")

        # a scheduled / quiet session turns patience on for every turn
        reset()
        llm.PATIENT = True
        llm.new_turn()
        r = llm._post({"model": "m"})
        assert urls == [groq, groq] and r.status_code == 200, urls
        print("[smoke] llm.PATIENT makes every turn patient")
    finally:
        (llm.requests.post, llm.time.sleep, llm.BASE_URL, llm.FALLBACK_BASE_URL,
         llm.RETRY_WAIT_CAP_S, llm.ui.warn, llm.ui.status) = real
        if hasattr(llm, "PATIENT"):
            llm.PATIENT = False
        llm.new_turn()


def _check_fallback() -> None:
    """Offline: Groq fails twice -> local llama-server, sticky for the turn."""
    print("\n[smoke] -- fallback to local (offline) --")
    real_post, real_wait, real_fb = llm.requests.post, llm.RETRY_WAIT_S, llm.FALLBACK_BASE_URL
    real_base = llm.BASE_URL
    llm.RETRY_WAIT_S, llm.RETRY_WAIT_CAP_S = 0.01, 0.01
    llm.BASE_URL = "https://groq.invalid/openai/v1"
    llm.FALLBACK_BASE_URL = "http://127.0.0.1:8080/v1"
    seen: list[tuple[str, dict, dict]] = []

    def fake(url, **kw):
        seen.append((url, kw.get("json") or {}, kw.get("headers") or {}))
        status = 429 if "groq" in url else 200
        return _fake_response(status, retry_after="0.01", body={"ok": True})

    try:
        llm.requests.post = fake
        llm.new_turn()
        r = llm._post({"model": "m"})
        assert r.status_code == 200
        urls = [u for u, _, _ in seen]
        assert urls == (["https://groq.invalid/openai/v1/chat/completions"] * llm.RETRY_ATTEMPTS
                        + ["http://127.0.0.1:8080/v1/chat/completions"]), urls
        _, local_payload, local_headers = seen[-1]
        assert "reasoning_format" not in local_payload, "local must not get reasoning params"
        assert "Authorization" not in local_headers, "never send the Groq key to local"
        print(f"[smoke] groq x{llm.RETRY_ATTEMPTS} -> local")

        seen.clear()
        llm._post({"model": "m"})
        assert [u for u, _, _ in seen] == ["http://127.0.0.1:8080/v1/chat/completions"]
        print("[smoke] rest of the turn stays local")

        seen.clear()
        llm.new_turn()
        llm._post({"model": "m"})
        assert "groq" in seen[0][0], "a new turn must try Groq first"
        print("[smoke] next turn tries groq again")
    finally:
        llm.requests.post = real_post
        llm.RETRY_WAIT_S, llm.RETRY_WAIT_CAP_S = real_wait, 8.0
        llm.FALLBACK_BASE_URL, llm.BASE_URL = real_fb, real_base
        llm.new_turn()

_HOME = "http://192.168.1.20:8080/v1"


def _check_home_network() -> None:
    """Offline: a model on the home network is local - no key, no Groq-only params."""
    print("\n[smoke] -- home network counts as local (offline) --")
    import socket
    real_post, real_key, real_gai = llm.requests.post, llm.API_KEY, socket.getaddrinfo
    seen: list[tuple[str, dict]] = []

    def no_dns(*a, **kw):
        raise AssertionError("the local/remote decision must not do DNS")

    def fake(url, **kw):
        seen.append((url, kw))
        return _fake_response(200, body={"ok": True})

    try:
        socket.getaddrinfo = no_dns
        for host in ("127.0.0.1", "localhost", "10.0.0.5", "172.16.0.1", "172.31.255.254",
                     "192.168.1.20", "milo-box.local", "Milos-Mac.local.", "fd12::1"):
            assert llm._is_local_host(host), f"{host} should be local"
        for host in ("172.32.0.1", "8.8.8.8", "api.groq.com", "llm.wiro.ai", "milo-box",
                     "local", "evil.local.example.com"):
            assert not llm._is_local_host(host), f"{host} should be remote"
        socket.getaddrinfo = real_gai

        llm.API_KEY = ""
        assert llm.configured(_HOME) is None, "home network must not ask for an API key"
        assert llm.configured("http://milo-box.local:8080/v1") is None
        assert llm.configured("https://api.groq.com/openai/v1"), "Groq still needs a key"
        print("[smoke] 192.168.1.20 passes configured() with no key")

        llm.API_KEY = "gsk-test"         # a key in .env must still not reach the LAN
        llm.requests.post = fake
        llm._post_to(_HOME, {"model": "m"}, stream=False, timeout=5)
        url, kw = seen[-1]
        assert url == f"{_HOME}/chat/completions", url
        assert "reasoning_format" not in kw["json"] and "reasoning_effort" not in kw["json"], kw["json"]
        assert "Authorization" not in (kw.get("headers") or {}), "never send the Groq key to the LAN"
        assert kw["timeout"] == (llm.CONNECT_TIMEOUT_S, 5), \
            "a home box gets the short connect timeout, so one that's off fails fast"
        llm._post_to("http://127.0.0.1:8080/v1", {"model": "m"}, stream=False, timeout=5)
        assert seen[-1][1]["timeout"] == (llm.CONNECT_TIMEOUT_S, llm.LOCAL_READ_TIMEOUT_S), \
            "loopback gets room for a CPU prefill (no headers until it's done)"
        print("[smoke] home network: no reasoning_format, no key, short connect timeout")
    finally:
        socket.getaddrinfo = real_gai
        llm.requests.post, llm.API_KEY = real_post, real_key


def _check_fallback_30b() -> None:
    """Offline: with the fallback set to the home 30B, a Groq 429 lands there."""
    print("\n[smoke] -- fallback to the home 30B (offline) --")
    saved = (llm.requests.post, llm.RETRY_WAIT_S, llm.RETRY_WAIT_CAP_S, llm.BASE_URL,
             llm.MODEL, llm.API_KEY, llm.FALLBACK_BASE_URL, llm.FALLBACK_MODEL)
    llm.RETRY_WAIT_S, llm.RETRY_WAIT_CAP_S = 0.01, 0.01
    llm.BASE_URL, llm.MODEL, llm.API_KEY = "https://groq.invalid/openai/v1", "openai/gpt-oss-120b", "k"
    llm.FALLBACK_BASE_URL, llm.FALLBACK_MODEL = "http://192.168.1.20:8083/v1", "qwen3-30b-a3b"
    seen: list[tuple[str, dict, dict]] = []

    def fake(url, **kw):
        seen.append((url, kw.get("json") or {}, kw.get("headers") or {}))
        return _fake_response(429 if "groq" in url else 200, retry_after="0.01", body={"ok": True})

    try:
        llm.requests.post = fake
        llm.new_turn()
        assert llm._post({"model": llm.MODEL}).status_code == 200
        url, payload, headers = seen[-1]
        assert url == "http://192.168.1.20:8083/v1/chat/completions", url
        assert payload["model"] == "qwen3-30b-a3b", payload
        assert "reasoning_format" not in payload and "Authorization" not in headers
        print("[smoke] groq 429 -> qwen3-30b-a3b @ 192.168.1.20:8083")

        seen.clear()
        llm.warm_fallback("system", [])
        assert seen and seen[0][0].startswith("http://192.168.1.20:8083/v1"), seen
        assert seen[0][1]["model"] == "qwen3-30b-a3b"
        print("[smoke] warm-up goes to the 30B fallback")

        seen.clear()                     # primary on the home network: it is warmed itself
        llm.BASE_URL, llm.MODEL = _HOME, "qwen3-30b-a3b"
        llm.warm_fallback("system", [])
        assert [u for u, _, _ in seen] == [f"{_HOME}/chat/completions"], seen
        print("[smoke] warm-up goes to a local-30b primary")

        def sse(url, **kw):              # llama-server splits Qwen3's thinking out
            r = _fake_response(200)
            lines = [{"reasoning_content": "<think>the user wants"}, {"content": "Hi there."}]
            r.raw = io.BytesIO("".join(
                f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n" for d in lines
            ).encode("utf-8") + b"data: [DONE]\n\n")
            return r
        llm.requests.post = sse
        said = "".join(e["text"] for e in llm.stream_chat([{"role": "user", "content": "hi"}])
                       if e["type"] == "content")
        assert said == "Hi there.", f"the 30B's thinking must never reach his voice: {said!r}"
        print("[smoke] local-30b: reasoning_content is dropped, only content is spoken")
    finally:
        (llm.requests.post, llm.RETRY_WAIT_S, llm.RETRY_WAIT_CAP_S, llm.BASE_URL,
         llm.MODEL, llm.API_KEY, llm.FALLBACK_BASE_URL, llm.FALLBACK_MODEL) = saved
        llm.new_turn()


def _check_background() -> None:
    """Offline: the memory writer uses the background model when it is set."""
    print("\n[smoke] -- background model (offline) --")
    saved = (llm.requests.post, llm.BASE_URL, llm.MODEL, llm.API_KEY,
             llm.FALLBACK_BASE_URL, llm.BACKGROUND_BASE_URL, llm.BACKGROUND_MODEL)
    llm.BASE_URL, llm.MODEL, llm.API_KEY = "https://groq.invalid/openai/v1", "openai/gpt-oss-120b", "k"
    llm.FALLBACK_BASE_URL = ""
    summary = {"topics": ["birthday"], "instructions": [], "learnings": ["mom: March 14"],
               "score": 0.6}
    body = {"choices": [{"message": {"content": json.dumps(summary)}}]}
    history = [{"role": "user", "content": "My mom's birthday is March 14."},
               {"role": "assistant", "content": "Got it, March 14."}]
    seen: list[tuple[str, dict]] = []
    down: set[str] = set()

    def fake(url, **kw):
        seen.append((url, kw.get("json") or {}))
        if any(url.startswith(d) for d in down):
            raise requests.ConnectionError("box is off")
        r = _fake_response(200, body=body)
        if kw.get("stream"):
            r.raw = io.BytesIO(b"data: [DONE]\n\n")
        return r

    try:
        llm.requests.post = fake
        # Unset: today's behaviour, the chat model on the chat endpoint.
        llm.BACKGROUND_BASE_URL = llm.BACKGROUND_MODEL = ""
        assert memory_writer._generate_summary(history)["topics"] == ["birthday"]
        assert [(u, p["model"]) for u, p in seen] == [
            ("https://groq.invalid/openai/v1/chat/completions", "openai/gpt-oss-120b")], seen
        print("[smoke] unset: memory writer on the chat model")

        seen.clear()
        llm.BACKGROUND_BASE_URL, llm.BACKGROUND_MODEL = _HOME, "qwen3-30b-a3b"
        assert memory_writer._generate_summary(history)["topics"] == ["birthday"]
        assert [(u, p["model"]) for u, p in seen] == [
            (f"{_HOME}/chat/completions", "qwen3-30b-a3b")], seen
        assert seen[0][1]["response_format"] == {"type": "json_object"}
        assert "reasoning_format" not in seen[0][1]
        print("[smoke] set: memory writer on qwen3-30b-a3b @ the home network")

        seen.clear()                     # conversation never uses the background model
        list(llm.stream_chat([{"role": "user", "content": "hi"}]))
        assert seen[0][0].startswith("https://groq.invalid"), seen
        assert seen[0][1]["model"] == "openai/gpt-oss-120b"

        seen.clear()                     # model alone, on the chat endpoint, decides its own params
        llm.BACKGROUND_BASE_URL, llm.BACKGROUND_MODEL = "", "llama-3.1-8b-instant"
        llm.chat_once_json([{"role": "user", "content": "x"}], background=True)
        assert seen[0][1]["model"] == "llama-3.1-8b-instant"
        assert "reasoning_format" not in seen[0][1], \
            "a non-reasoning background model must not get reasoning params (Groq 400s)"
        print("[smoke] model alone: chat endpoint, own reasoning params")

        seen.clear()                     # box off: the job still runs, on the chat model
        llm.BACKGROUND_BASE_URL, llm.BACKGROUND_MODEL = _HOME, "qwen3-30b-a3b"
        down.add(_HOME)
        assert memory_writer._generate_summary(history)["topics"] == ["birthday"]
        assert [u for u, _ in seen] == [f"{_HOME}/chat/completions",
                                        "https://groq.invalid/openai/v1/chat/completions"], seen
        assert seen[-1][1]["model"] == "openai/gpt-oss-120b"
        print("[smoke] background box off -> chat model, memory kept")
    finally:
        (llm.requests.post, llm.BASE_URL, llm.MODEL, llm.API_KEY,
         llm.FALLBACK_BASE_URL, llm.BACKGROUND_BASE_URL, llm.BACKGROUND_MODEL) = saved
        llm.new_turn()


def _check_prompt_prefix() -> None:
    """Offline: two turns a minute apart share the system prompt up to the clock line,
    so a local server's prompt cache reuses the whole stable part."""
    print("\n[smoke] -- stable prompt prefix (offline) --")
    from datetime import datetime as _dt
    import loop

    class _Clock(_dt):
        at = _dt(2026, 12, 15, 14, 41)

        @classmethod
        def now(cls, tz=None):
            return cls.at

    real_dt, real_mem = loop.datetime, loop._memory_block
    real_earlier = loop.sessions.prompt_block
    try:
        loop.datetime = _Clock
        loop._memory_block = "Things I remember:\n- his mom's birthday is March 14"
        # #6's last sessions; their ages move by the minute, like the clock line.
        loop.sessions.prompt_block = lambda: f"Earlier:\n- {_Clock.at.minute}m ago (voice): we talked"
        first = loop._system_message()
        _Clock.at = _dt(2026, 12, 15, 14, 42)
        second = loop._system_message()
        assert first != second, "the clock line should move"
        cut = first.rindex("\n\nNow ")
        assert first[:cut] == second[:cut], "everything before the clock line must match"
        assert first.startswith(loop.SYSTEM_PROMPT)
        assert loop._memory_block in first[:cut], "the memory block belongs in the stable part"
        tail = first[cut + 2:].split("\n\n")
        assert len(tail) <= 2 and all(t.startswith("Earlier:") for t in tail[1:]), \
            "the clock / tasks / working-on line comes last, but for #6's Earlier: lines"
        print(f"[smoke] {cut} of {len(first)} chars shared a minute apart")
    finally:
        loop.datetime, loop._memory_block = real_dt, real_mem
        loop.sessions.prompt_block = real_earlier


def _check_config() -> None:
    print(f"[smoke] endpoint : {llm.BASE_URL}")
    print(f"[smoke] model    : {llm.MODEL}")
    print(f"[smoke] api key  : {'present' if llm.API_KEY else 'ABSENT'}")
    err = llm.configured()
    assert err is None, f"llm.configured() rejected the setup:\n{err}"


def _check_stream_text() -> None:
    print("\n[smoke] -- streaming text --")
    messages = [
        {"role": "system", "content": "You are Milo. Answer in one short sentence."},
        {"role": "user", "content": "Say hello and name one planet."},
    ]
    parts: list[str] = []
    finish = None
    for ev in llm.stream_chat(messages, max_tokens=256):
        if ev["type"] == "content":
            parts.append(ev["text"])
        elif ev["type"] == "finish":
            finish = ev["reason"]
    text = "".join(parts)
    print(f"[smoke] finish_reason={finish!r}")
    print(f"[smoke] text: {text!r}")

    assert text.strip(), "no content deltas streamed back"
    lowered = text.lower()
    leaked = [m for m in THINK_MARKERS if m in lowered]
    assert not leaked, (
        f"reasoning leaked into spoken content: {leaked}\n"
        "Milo would read this aloud - check reasoning_format in llm._reasoning_params."
    )


def _check_stream_tool_call() -> None:
    print("\n[smoke] -- streaming tool call --")
    messages = [
        {"role": "system", "content": "You are Milo. Use your tools when they apply."},
        {"role": "user", "content": "What time is it right now?"},
    ]
    # Same accumulation logic loop.reply() uses, kept deliberately parallel.
    acc: dict[int, dict] = {}
    for ev in llm.stream_chat(messages, tools=tools.TOOLS_SCHEMA, max_tokens=256):
        if ev["type"] != "tool_call_delta":
            continue
        tc = acc.setdefault(ev.get("index", 0), {"id": None, "name": "", "arguments": ""})
        if ev.get("id"):
            tc["id"] = ev["id"]
        if ev.get("name"):
            tc["name"] += ev["name"]
        if ev.get("arguments"):
            tc["arguments"] += ev["arguments"]

    print(f"[smoke] tool_calls: {acc}")
    assert acc, "model emitted no tool call for 'what time is it'"
    names = {tc["name"] for tc in acc.values()}
    assert "check_time" in names, f"expected check_time, got {names}"
    for tc in acc.values():
        # Empty arguments is fine for a no-arg tool; malformed JSON is not.
        if tc["arguments"].strip():
            json.loads(tc["arguments"])

    # Prove the accumulated call actually dispatches.
    result = tools.dispatch("check_time", "{}")
    print(f"[smoke] dispatch check_time -> {result!r}")
    assert result, "check_time dispatch returned nothing"


def _check_forced_json() -> None:
    print("\n[smoke] -- forced JSON (memory writer path) --")
    transcript = (
        "user: Remind me my mom's birthday is March 14.\n"
        "assistant: Got it, March 14.\n"
    )
    messages = [
        {"role": "system", "content": memory_writer.SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]
    obj = llm.chat_once_json(messages)
    print(f"[smoke] json: {obj}")
    assert isinstance(obj, dict), f"expected a dict, got {type(obj).__name__}"
    assert obj, "forced-JSON call returned an empty object"


def main() -> int:
    _check_retry()
    _check_patient_wait()
    _check_fallback()
    _check_home_network()
    _check_fallback_30b()
    _check_background()
    _check_prompt_prefix()
    _check_config()
    _check_stream_text()
    _check_stream_tool_call()
    _check_forced_json()
    print("\n[ok] llm smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
