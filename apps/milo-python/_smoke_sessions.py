"""Offline smoke for Milo's session log (sessions.py) and its wiring.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_sessions.py

No network, no LLM, no embed server: the memory writer's LLM call and memory
store are faked, and sessions.DB_PATH / loop.LAST_WAKE_FILE point at a temp dir.
Asserts the real data/sessions.db is untouched.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import counters
import history
import sessions

REAL_DB = sessions.DB_PATH
REAL_HISTORY = history.DB_PATH
_hist_existed = REAL_HISTORY.exists()
_hist_mtime = REAL_HISTORY.stat().st_mtime if _hist_existed else None
_real_existed = REAL_DB.exists()
_real_mtime = REAL_DB.stat().st_mtime if _real_existed else None

TMP = Path(tempfile.mkdtemp(prefix="milo-sessions-"))
sessions.DB_PATH = TMP / "sessions.db"
history.DB_PATH = TMP / "history.db"   # the loop hooks now keep session words too

FAILS = 0


def check(ok: bool, label: str) -> None:
    global FAILS
    print(f"  {'OK ' if ok else 'BAD'} {label}")
    if not ok:
        FAILS += 1


def session(trigger: str, start: float, *, mins: float = 5, turns: int = 1, steps: int = 0,
            summary: str = "", task: str = "", tools_used=()) -> int | None:
    sessions.open(trigger, now=start)
    counters.bump(counters.TURNS, turns)
    if steps:
        counters.bump(counters.TOOL_CALLS, steps)
    return sessions.close(summary, task=task, tools_used=tools_used, now=start + mins * 60)


# Noon today, so "today" never straddles midnight while the test runs.
NOON = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0).timestamp()

print("== open / close, three triggers ==")
a = session("friend_voice", NOON - 3 * 3600, summary="I read Sam's email and sent the route list back.")
b = session("email", NOON - 2 * 3600, summary="I answered Pat's question about Friday.")
c = session("friend_typed", NOON - 1 * 3600, steps=3, task="tidy the desktop",
            tools_used=["check_files", "move_items", "move_items"])
check(all(isinstance(x, int) for x in (a, b, c)), "three sessions stored")
rows = sessions.recent(3)
check([r["trigger"] for r in rows] == ["friend_typed", "email", "friend_voice"],
      "recent() is newest first")
check(rows[2]["summary_by"] == "me" and rows[2]["turns"] == 1, "his own line kept, turns counted")
check(sessions.current() is None, "nothing open after close")

print("== code-written line ==")
code = rows[0]
check(code["summary_by"] == "code", "no summary -> code writes one")
check(code["summary"].startswith("My friend typed to me; 1 turn, 3 steps (check_files, move_items)")
      and "I was on: tidy the desktop." in code["summary"], f"plain line: {code['summary']!r}")
check(code["steps"] == 3 and code["task"] == "tidy the desktop", "steps + task stored")

print("== prompt block ==")
block = sessions.prompt_block(now=NOON)
lines = block.splitlines()
check(lines[0] == "Earlier:" and len(lines) == 4, f"header + three lines ({len(lines)})")
check("(typed)" in lines[1] and "(email)" in lines[2] and "(voice)" in lines[3],
      "newest first, trigger shown")
check(lines[1].startswith("- 55m ago") and lines[3].startswith("- 2h55m ago"),
      f"coarse age like the clock line: {lines[1][:12]!r} {lines[3][:14]!r}")
long = session("reminder", NOON - 1800, summary="x " * 200)
lines = sessions.prompt_block(now=NOON).splitlines()
check(all(len(x) <= sessions.LINE_CHARS for x in lines[1:]), "each line cut to LINE_CHARS")
check(len(lines) == 1 + sessions.SESSIONS_IN_PROMPT, "only SESSIONS_IN_PROMPT lines")
full = "Earlier:\n" + "\n".join("-" * sessions.LINE_CHARS for _ in range(3))
print(f"      block budget: at most {len(full)} chars (~{len(full) // 4} tokens at 4 chars/token)")

print("== zero turns is not logged ==")
n_before = len(sessions.search(30, now=NOON))
check(session("friend_voice", NOON - 600, turns=0) is None, "zero-turn session returns None")
check(len(sessions.search(30, now=NOON)) == n_before, "and stores nothing")
check(sessions.close("anything") is None, "close with nothing open is a no-op")

print("== open while open closes the old one ==")
sessions.open("own_timer", now=NOON - 500)
counters.bump(counters.TURNS)
sessions.open("friend_voice", now=NOON - 400)
check(sessions.recent(1)[0]["ending"] == "reopened", "left-open session closed on reopen")
sessions.close(now=NOON - 300)   # zero turns since: dropped

print("== my_sessions filters by day ==")
session("friend_voice", NOON - 3 * 86400, summary="I helped my friend plan Sam's birthday.")
session("meeting", NOON - 2 * 86400, summary=sessions.meeting_line(["budget", "hiring"]))
today = sessions.tool_answer(1, now=NOON)
check("birthday" not in today and "Sam's email" in today, "days=1 is today only")
week = sessions.tool_answer(7, now=NOON)
wk = " ".join(r["summary"] for r in sessions.search(7, now=NOON))
check("birthday" in wk and "topics: budget, hiring" in wk, "days=7 reaches back")
check(len(week.splitlines()) == sessions.TOOL_RESULTS + 1 and week.endswith("more."),
      f"five dated lines plus '...and N more' ({len(week.splitlines())} lines)")
about = sessions.tool_answer(7, "Sam", now=NOON)
check(len(about.splitlines()) == 2 and "birthday" in about, f"about filters: {about!r}")
check(sessions.tool_answer(1, "zebra", now=NOON) == "Nothing in my log for today about zebra.",
      "nothing found says so")
day3 = (datetime.fromtimestamp(NOON) - timedelta(days=3)).date()
check(len(sessions.on_day(day3)) == 1, "on_day finds one day's sessions")
check(sessions.meeting_line([]).startswith("I sat in on a meeting"), "meeting with no topics")

print("== keep window ==")
cutoff = NOON - sessions.SESSIONS_KEEP_DAYS * 86400
n_old = "SELECT COUNT(*) AS n FROM sessions WHERE started_at < ?"
session("friend_voice", NOON - 100 * 86400, summary="ancient")
session("friend_voice", NOON - 95 * 86400, summary="also old")
check(sessions._rows(n_old, (cutoff,))[0]["n"] == 2, "two rows past the window")
session("friend_voice", NOON - 60, summary="fresh")
check(sessions._rows(n_old, (cutoff,))[0]["n"] == 0, "the next close prunes them")
check(any(r["summary"] == "fresh" for r in sessions.search(1, now=NOON)), "the new row stays")
check(sessions.prune(now=NOON) == 0, "nothing left to prune")
check(sessions.prune(1, now=NOON) > 0, "prune(keep_days) drops what's older")

print("== tools_from_history ==")
hist = [{"role": "user", "content": "hi"},
        {"role": "assistant", "content": "done", "trail":
         "read_email(n=3) -> 3 messages; send_email(to=sam) -> Sent; x"}]
check(sessions.tools_from_history(hist) == ["read_email", "send_email"], "tool names from trail")

print("== memory writer: session_line from the same call ==")
import memory          # noqa: E402  (chromadb stub)
import memory_writer   # noqa: E402

calls: list[list[dict]] = []
stored: list[tuple] = []


def fake_chat(messages, **_kw):
    calls.append(messages)
    return {"topics": ["email"], "instructions": [], "learnings": ["Sam wants the route list"],
            "score": 0.4, "session_line": "  I read Sam's email\nand sent the route list back. "}


memory_writer.chat_once_json = fake_chat
memory.store_cold = lambda mem_id, content, meta: stored.append((mem_id, content, meta))
memory.promote = lambda mem_id: None
mem_id, line = memory_writer.summarize_store_and_line(hist)
check(len(calls) == 1, "one LLM call, no extra request")
check(line == "I read Sam's email and sent the route list back.", f"line cleaned: {line!r}")
check(mem_id is not None and stored and "session_line" not in stored[-1][2],
      "memory stored without the session line")
check("session_line" not in stored[-1][1], "line not in the memory's content")
check("(What I did: read_email(n=3)" in calls[0][-1]["content"], "transcript carries the tool trail")
check("session_line" in memory_writer.SUMMARY_SYSTEM_PROMPT, "prompt asks for session_line")
check(memory_writer.summarize_and_store(hist) is not None, "summarize_and_store unchanged")


def no_line(messages, **_kw):
    return {"topics": [], "instructions": [], "learnings": ["x"], "score": 0.1}


memory_writer.chat_once_json = no_line
check(memory_writer.summarize_store_and_line(hist)[1] == "", "missing key -> empty line")
memory_writer.chat_once_json = fake_chat


def boom(*_a):
    raise RuntimeError("embed server down")


memory.store_cold = boom
with redirect_stdout(io.StringIO()):
    got = memory_writer.summarize_store_and_line(hist)
check(got[0] is None and got[1].startswith("I read Sam's"), "memory write fails, line survives")
check(memory_writer.summarize_store_and_line(hist[:1]) == (None, ""), "too short -> nothing")
memory.store_cold = lambda mem_id, content, meta: stored.append((mem_id, content, meta))

def last_row() -> dict:
    return sessions._rows("SELECT * FROM sessions ORDER BY id DESC LIMIT 1")[0]


print("== loop wiring ==")
import loop   # noqa: E402
import tools  # noqa: E402

loop.LAST_WAKE_FILE = TMP / "last_wake"
import tasks  # noqa: E402
tasks.DB_PATH = TMP / "tasks.db"   # sleep and wake touch the task store (#1)
loop._MEMORY_OK = True
loop.memory_writer = memory_writer
loop._mark_wake("friend_typed")
check(sessions.current()["trigger"] == "friend_typed", "_mark_wake opens a session")
counters.bump(counters.TURNS, 2)
loop._history = list(hist)
loop._on_sleep_or_exit()
top = last_row()
check(top["summary"] == "I read Sam's email and sent the route list back."
      and top["summary_by"] == "me" and top["ending"] == "slept",
      "sleep closes it with his own line")
check(loop._history == [] and sessions.current() is None, "history drained, session closed")

loop._MEMORY_OK = False
loop._mark_wake("email")
counters.bump(counters.TURNS)
loop._history = list(hist)
loop._on_sleep_or_exit("shutdown")
top = last_row()
check(top["summary_by"] == "code" and top["summary"].startswith("An email woke me")
      and top["ending"] == "shutdown", "memory off -> code line")

loop._MEMORY_OK = True


def ctrl_c(_h):
    raise KeyboardInterrupt


memory_writer.summarize_store_and_line, real_sl = ctrl_c, memory_writer.summarize_store_and_line
loop._mark_wake("friend_voice")
counters.bump(counters.TURNS)
loop._history = list(hist)
try:
    loop._on_sleep_or_exit("shutdown")
    check(False, "Ctrl-C propagates")
except KeyboardInterrupt:
    top = last_row()
    check(top["summary_by"] == "code" and top["trigger"] == "friend_voice",
          "Ctrl-C mid-summary still logs a code line")
memory_writer.summarize_store_and_line = real_sl

msg = loop._system_message()
clock = msg.find("\n\nNow ")
earlier = msg.find("\n\nEarlier:\n")
check(0 < clock < earlier, "Earlier: block sits after the clock line")
base_prompt = msg[:clock]
check("Earlier:" not in base_prompt, "cached prefix untouched")

print("== tool + slash ==")
names = [t["function"]["name"] for t in tools.TOOLS_SCHEMA]
check("my_sessions" in names and "my_sessions" in tools._HANDLERS
      and "my_sessions" in loop.TOOL_LABEL_TEXTS, "my_sessions in schema, handlers, labels")
out = tools.dispatch("my_sessions", json.dumps({"days": 7, "about": "Sam"}))
check("route list" in out, f"dispatch: {out.splitlines()[0]!r}")
check(not tools.dispatch("my_sessions", "{}").startswith("Tool "), "no args works")
import ui  # noqa: E402

buf = io.StringIO()
ui.refresh(out=buf, color=False, ascii_only=False, verbose=False)
loop._slash_command("/sessions 7")
loop._slash_command("/sessions")
ui.refresh(out=sys.stdout)
printed = " ".join(buf.getvalue().split())
check("route list" in printed and "turns" in printed, "/sessions prints dated lines")
check(any("/sessions" in h for h in loop.SLASH_HELP), "/sessions in /help")

print("== real file untouched ==")
check(REAL_DB.exists() == _real_existed
      and (not _real_existed or REAL_DB.stat().st_mtime == _real_mtime),
      f"{REAL_DB} untouched")
check(REAL_HISTORY.exists() == _hist_existed
      and (not _hist_existed or REAL_HISTORY.stat().st_mtime == _hist_mtime),
      f"{REAL_HISTORY} untouched")

print()
print("all OK" if not FAILS else f"{FAILS} FAILED")
sys.exit(1 if FAILS else 0)
