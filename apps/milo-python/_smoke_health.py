"""Smoke test for Milo's health check (counters.py + health.py + check_health).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_health.py

Fully offline by default: no servers, no mic, no network, no LLM. Every probe is
monkeypatched before it can run, the same trick _smoke_docs.py uses for DOCS_DIR
and _smoke_meeting.py uses for chat_once_json.

The offline coverage is possible because health.py splits snapshot() (gathers
data) from render() (pure dict -> string). Every formatting and degraded-path
assertion below runs against hand-written dicts.

Set MILO_SMOKE_LIVE=1 to also run one real snapshot() against whatever servers
happen to be up, and print it.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time

import counters
import health
import tools

FAILED: list[str] = []


def check(cond: bool, label: str) -> None:
    if cond:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}")
        FAILED.append(label)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _stats(**over) -> dict:
    base = {
        "uptime_s": 1_814_400.0, "turns": 12, "turns_total": 12, "tool_calls": 3,
        "transcripts": 47, "llm_requests": 96, "llm_rate_limit": 0,
        "llm_retry": 0, "llm_fail": 0, "stt_cli_fallback": 0,
        "tts_synth_fail": 0, "errors": 0, "rate_limit_ago_s": None,
    }
    base.update(over)
    return base


def healthy() -> dict:
    return {
        "body": {"state": health.OK, "cpu_pct": 18.0, "threads": 16, "cores": 12,
                 "ram_used_gb": 15.9, "ram_total_gb": 31.8, "ram_pct": 50,
                 "disk_free_gb": 362.3, "disk_total_gb": 475.8,
                 "servers": ["my embedding server is holding 1.2 gigabytes"],
                 "uptime_s": 1_814_400.0},
        "hearing": {"state": health.OK, "server_up": True},
        "voice": {"state": health.OK, "loaded": 2, "expected": 2, "last_error": None},
        "mind": {"state": health.OK, "model": "openai/gpt-oss-120b", "remote": True,
                 "reachable": True, "ms": 214.0, "http": 200},
        "embed": {"state": health.OK, "up": True, "loading": False},
        "backup": {"state": health.OK, "up": True, "is_primary": False},
        "memcount": {"state": health.OK, "loaded": True, "hot": 40, "cold": 115},
        "audio": {"state": health.OK, "has_in": True, "has_out": True,
                  "in_name": "Yeti Stereo", "out_name": "SAMSUNG"},
        "network": {"state": health.OK, "routed": True, "pending": False,
                    "ssid": "somewhere", "conn4": "Internet", "kind": "wifi",
                    "link": "585 Mbps", "adapter": "Wi-Fi"},
        "stats": _stats(),
    }


def degraded() -> dict:
    snap = healthy()
    snap["embed"] = {"state": health.DEGRADED, "up": False, "loading": False}
    snap["hearing"] = {"state": health.DEGRADED, "server_up": False}
    snap["mind"] = {"state": health.DEGRADED, "model": "openai/gpt-oss-120b",
                    "remote": True, "reachable": True, "ms": 1900.0,
                    "http": 429, "why": "throttled"}
    snap["body"]["state"] = health.DEGRADED
    snap["body"]["cpu_pct"] = 91.0
    snap["body"]["ram_pct"] = 94
    snap["stats"] = _stats(llm_rate_limit=14, llm_retry=11, llm_fail=1,
                           stt_cli_fallback=6, rate_limit_ago_s=120.0, errors=18)
    return snap


def unknowns() -> dict:
    snap = healthy()
    for key in ("body", "hearing", "mind", "embed", "audio", "memcount"):
        snap[key] = {"state": health.UNKNOWN, "why": "TimeoutError"}
    snap["voice"] = {"state": health.UNKNOWN, "reason": "cold",
                     "loaded": 0, "expected": 2, "last_error": None}
    snap["stats"] = _stats(llm_requests=0)
    return snap


SECTIONS = ["Body:", "Hearing:", "Voice:", "Mind:", "Memory:",
            "Ears and mouth:", "Network:", "Activity:", "Overall:"]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_counters() -> None:
    print("== counters ==")
    counters.reset()

    def worker() -> None:
        for _ in range(2000):
            counters.bump("x")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # The whole reason for the lock: dict[k] += 1 is a read-modify-write.
    check(counters.get("x") == 8000, f"8000 bumps from 4 threads (got {counters.get('x')})")

    counters.mark_session()
    counters.bump("x", 5)
    check(counters.get("x") == 8005, "lifetime total keeps growing past mark_session")
    check(counters.session("x") == 5, "session() counts only since mark_session")
    check(counters.session("never_bumped") == 0, "session() of an unseen key is 0")
    check(counters.last("x") is not None, "last() stamps the most recent bump")
    check(counters.last("never_bumped") is None, "last() of an unseen key is None")

    counters.reset()
    counters.bump(counters.LLM_FAIL, 2)
    counters.bump(counters.TURNS, 9)
    check(counters.error_total() == 2, "error_total sums only error keys, not turns")
    counters.reset()


def test_render_healthy() -> None:
    print("== render, healthy ==")
    out = health.render(healthy())
    for label in SECTIONS:
        check(label in out, f"has section {label!r}")
    positions = [out.index(label) for label in SECTIONS if label in out]
    check(positions == sorted(positions), "sections render in the documented order")
    check("feel fine" in out, "healthy verdict says he feels fine")
    check("21 days" in out, "uptime renders as coarse days")
    check("214 milliseconds" in out, "round-trip renders in milliseconds")
    check("40 memories top of mind" in out, "hot count pluralizes correctly")
    check("115 in deep storage" in out, "cold count renders")
    check("no graphics card" in out.lower(), "states the no-GPU fact honestly")
    check("rate limit" not in out.split("Activity:")[1].split("\n")[0],
          "no rate-limit waits, no Activity tail")
    _assert_speakable(out, "healthy")
    snap = healthy()
    snap["stats"]["llm_rate_wait"] = 2
    waited = health.render(snap)
    check("waited out 2 rate limits mid-task" in waited.split("Activity:")[1].split("\n")[0],
          "rate-limit waits show in the Activity line (#8)")
    _assert_speakable(waited, "healthy with rate-limit waits")


def test_render_degraded() -> None:
    print("== render, degraded ==")
    out = health.render(degraded())
    check("embedding server" in out, "names the dead embedding server")
    check("slow fallback" in out, "explains the cold STT path")
    check("throttled" in out.lower(), "surfaces the throttling")
    check("1.9 seconds" in out, "a slow round-trip renders in seconds, not ms")
    check("2 minutes ago" in out, "last rate limit renders as an age")
    check("running hot" in out, "high RAM is called out, not just numbered")
    overall = out.split("Overall:")[1]
    check("real problems" in overall, "overall reports multiple problems")
    check("embedding server is down" in overall, "overall names the embed failure")
    _assert_speakable(out, "degraded")


def test_render_unknown() -> None:
    print("== render, unknown ==")
    out = health.render(unknowns())
    check(len(out.splitlines()) == len(SECTIONS) + 1,
          "an all-unknown snapshot still renders every line")
    check("haven't been warmed up" in out, "a cold TTS pool reads as cold, not broken")
    check("couldn't get a clear read" in out, "overall admits the uncertainty")
    # The real risk with unknowns is inventing numbers to fill the gaps.
    for invented in ("percent", "gigabytes", "milliseconds"):
        check(invented not in out, f"invents no {invented} value when unknown")
    _assert_speakable(out, "unknown")


def _assert_speakable(out: str, label: str) -> None:
    """The invariants that matter because this text is read aloud verbatim."""
    check("http" not in out.lower(), f"[{label}] speaks no URLs")
    check(not re.search(r"[*#|\[\]_`]", out), f"[{label}] speaks no markdown")
    check("\\" not in out and "C:" not in out, f"[{label}] speaks no file paths")
    check(not re.search(r"\b\d{7,}\b", out), f"[{label}] speaks no raw byte counts")
    check(not re.search(r"\b808[012]\b", out), f"[{label}] speaks no port numbers")
    check("\t" not in out, f"[{label}] has no tabs")
    check("  " not in out, f"[{label}] has no doubled spaces")
    # str.capitalize() lowercases the tail, which produced "since i started".
    check(not re.search(r"\bi\b", out), f"[{label}] never writes a lowercase 'i'")


def test_budget() -> None:
    """The guarantee that a hung server can never stall the live loop."""
    print("== budget ==")
    real_probes = health._PROBES
    real_net = health._probe_network
    health._PROBES = {
        "body": lambda: (time.sleep(1.5), {"state": health.OK})[1],
        "hearing": lambda: {"state": health.OK, "server_up": True},
    }
    health._probe_network = lambda: {"state": health.OK, "routed": True,
                                     "pending": True}
    try:
        t0 = time.monotonic()
        snap = health.snapshot(budget_s=0.4)
        elapsed = time.monotonic() - t0
        check(elapsed < 0.9, f"snapshot honored a 0.4s budget (took {elapsed:.2f}s)")
        check(snap["body"]["state"] == health.UNKNOWN,
              "the overrunning probe is reported as unknown")
        check(snap["hearing"]["state"] == health.OK,
              "a fast probe still returns alongside a hung one")
        check(isinstance(health.render(snap), str), "a timed-out snapshot renders")
    finally:
        health._PROBES = real_probes
        health._probe_network = real_net


def test_missing_deps() -> None:
    print("== missing dependencies ==")
    real_psutil, real_ok = health.psutil, health._PSUTIL_OK
    health.psutil, health._PSUTIL_OK = None, False
    try:
        body = health._probe_body()
        check(body["state"] == health.UNKNOWN, "no psutil -> body is unknown")
        check(health._server_memory() == [], "no psutil -> no per-process line")
        snap = healthy()
        snap["body"] = body
        out = health.render(snap)
        check("can't read my own vitals" in out, "no psutil renders an honest line")
        check(isinstance(out, str) and out, "no psutil still renders a full report")
    finally:
        health.psutil, health._PSUTIL_OK = real_psutil, real_ok

    real_mem_ok = health._MEMORY_OK
    health._MEMORY_OK = False
    try:
        mem = health._probe_memcount()
        check(mem["state"] == health.DEGRADED, "no memory module -> degraded")
        check(mem["loaded"] is False, "no memory module is recorded as not loaded")
        out = health._render_memory({"state": health.OK, "up": True}, mem)
        check("never loaded" in out, "a dead memory module says so plainly")
    finally:
        health._MEMORY_OK = real_mem_ok


def test_device_names() -> None:
    """Windows MME truncates to 31 chars; both halves can be the useful one."""
    print("== device names ==")
    cases = [
        ("Microphone (Yeti Stereo Microph", "Yeti Stereo"),
        ("SAMSUNG (2- HD Audio Driver for", "SAMSUNG"),
        ("Speakers (Realtek(R) Audio)", "Speakers (Realtek(R) Audio)"),
        ("", "an unnamed device"),
    ]
    for raw, want in cases:
        got = health._device_name(raw)
        check(got == want, f"{raw!r} -> {got!r} (wanted {want!r})")


def test_dispatch() -> None:
    """check_health must route, and must never surface the dispatch catch-all."""
    print("== dispatch ==")
    real_probes = health._PROBES
    real_net, real_voice = health._probe_network, health._probe_voice
    fixture = healthy()
    health._PROBES = {k: (lambda v=fixture[k]: v) for k in real_probes}
    health._probe_network = lambda: fixture["network"]
    health._probe_voice = lambda: fixture["voice"]
    try:
        check("check_health" in tools._HANDLERS, "check_health is registered")
        names = [t["function"]["name"] for t in tools.TOOLS_SCHEMA]
        check("check_health" in names, "check_health is in TOOLS_SCHEMA")
        check(len(names) == len(set(names)), "no duplicate tool names")
        out = tools.dispatch("check_health", {})
        check(isinstance(out, str) and out.strip() != "", "dispatch returns text")
        check(not out.startswith("Tool "), f"dispatch didn't hit the catch-all: {out[:60]!r}")
        check(out.startswith("Here's how I'm doing"), "dispatch returns the report")
        out2 = tools.dispatch("check_health", "{}")
        check(out2.startswith("Here's how"), "a JSON-string arg is tolerated too")
    finally:
        health._PROBES = real_probes
        health._probe_network = real_net
        health._probe_voice = real_voice


def test_report_never_raises() -> None:
    print("== report() is total ==")
    real = health.snapshot
    health.snapshot = lambda **_: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        out = health.report()
        check(isinstance(out, str) and "couldn't" in out,
              "report() swallows a broken snapshot instead of raising")
    finally:
        health.snapshot = real


def test_live() -> None:
    print("== live (MILO_SMOKE_LIVE=1) ==")
    if os.environ.get("MILO_SMOKE_LIVE") != "1":
        print("  skip (set MILO_SMOKE_LIVE=1 to run)")
        return
    health.prime()
    t0 = time.monotonic()
    snap = health.snapshot()
    elapsed = time.monotonic() - t0
    check(elapsed < health.BUDGET_S + 0.4, f"real snapshot took {elapsed:.2f}s")
    print(health.render(snap))


def main() -> int:
    for test in (test_counters, test_render_healthy, test_render_degraded,
                 test_render_unknown, test_budget, test_missing_deps,
                 test_device_names, test_dispatch, test_report_never_raises,
                 test_live):
        test()
    print()
    if FAILED:
        print(f"[smoke] {len(FAILED)} FAILED:")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("[smoke] all health checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
