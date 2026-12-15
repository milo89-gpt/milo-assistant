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

Check 1 monkeypatches `llm.requests.post` and makes no network call; the rest
hit the live endpoint.
"""
from __future__ import annotations

import json
import sys

import requests

import llm
import memory_writer
import tools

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
    _check_config()
    _check_stream_text()
    _check_stream_tool_call()
    _check_forced_json()
    print("\n[ok] llm smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
