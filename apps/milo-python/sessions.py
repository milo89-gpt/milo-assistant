"""Milo's session log: one row for each time he was awake, and what he did.

A session opens on the asleep -> awake edge (``open``) and closes when he goes
back to sleep, starts a meeting, or the process exits (``close``). Each closed
session keeps when it started and ended, what woke him, the task he was on, how
many turns, steps (tool calls) and chat requests it took, how it ended, and a
one or two line summary in his own first-person words.

This is a **log, not memory**. It lives in its own SQLite file, nothing in it
decays or gets promoted, and it never touches ``memory.db`` or Chroma. Rows older
than ``SESSIONS_KEEP_DAYS`` are pruned on close.

**Stdlib only.** The only project imports are ``counters`` and ``ui``, both
stdlib-only leaf modules, so this can never pull ``memory`` (and chromadb) in.
Every public call is best-effort: a locked or broken file warns once and
returns an empty answer, because a log must never cost Milo a turn or a sleep.

A row is written only at ``close``, so a session with zero turns (a mishear that
woke him, then nothing) is never stored, and a crash leaves no half-open row.
``current()`` gives the session that is open right now.

``trigger`` is one of ``TRIGGERS``. Keep the set small: later features (his own
timers, history search, "what happened while I was away") read it.

Configuration, optional, read once at import:

- ``MILO_SESSIONS_DB`` -- path to the database file. Default: ``data/sessions.db``.
"""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import counters
import ui

# Override with MILO_SESSIONS_DB. The smoke test redirects this symbol directly,
# which works because every function reads the global at call time.
DB_PATH = Path(os.environ.get("MILO_SESSIONS_DB")
               or (Path(__file__).resolve().parents[2] / "data" / "sessions.db")).expanduser()

SESSIONS_IN_PROMPT = 3      # lines under "Earlier:" in his prompt
SESSIONS_KEEP_DAYS = 90     # rows older than this are pruned on close
LINE_CHARS = 120            # each prompt line is cut to this
SUMMARY_MAX_CHARS = 300     # what a stored summary may hold
TOOL_RESULTS = 5            # dated lines my_sessions returns

# What woke him. The values are stored, so never rename one; add new ones here.
TRIGGERS: dict[str, str] = {
    "friend_voice": "voice",     # his friend said "Milo"
    "friend_typed": "typed",     # his friend typed to him
    "email": "email",            # mail from a contact
    "reminder": "reminder",      # a reminder came due
    "own_timer": "my timer",     # he woke himself: his own timer, or a script he started finished
    "meeting": "meeting",        # a meeting (the whole meeting is one session)
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL NOT NULL,      -- epoch seconds
    ended_at    REAL NOT NULL,
    day         TEXT NOT NULL,      -- local YYYY-MM-DD of started_at
    trigger     TEXT NOT NULL,
    task        TEXT NOT NULL DEFAULT '',
    turns       INTEGER NOT NULL DEFAULT 0,
    steps       INTEGER NOT NULL DEFAULT 0,
    requests    INTEGER NOT NULL DEFAULT 0,
    ending      TEXT NOT NULL DEFAULT '',
    summary     TEXT NOT NULL DEFAULT '',
    summary_by  TEXT NOT NULL DEFAULT 'me'   -- 'me' (the memory writer) or 'code'
);
CREATE INDEX IF NOT EXISTS sessions_day ON sessions(day);
CREATE INDEX IF NOT EXISTS sessions_started ON sessions(started_at);
"""

# Keyed by path, like contacts._SCHEMA_READY, so a redirected DB_PATH gets its own schema.
_SCHEMA_READY: set[str] = set()

# The session that is open right now, or None while he's asleep.
_open: dict[str, Any] | None = None

_WS_RE = re.compile(r"\s+")
_TOOL_RE = re.compile(r"(?:^|; |…)([a-z_]+)\(")


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _init_schema() -> None:
    key = str(DB_PATH)
    if key in _SCHEMA_READY:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(key)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()
    _SCHEMA_READY.add(key)


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    """Short-lived connection per call, same shape as contacts._get_db."""
    _init_schema()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _rows(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    if not DB_PATH.exists():
        return []   # nothing logged yet; a read never creates the file
    try:
        with _get_db() as conn:
            return [dict(r) for r in conn.execute(sql, params)]
    except (sqlite3.Error, OSError) as e:
        ui.warn_once("sessions-read", f"session log unreadable: {type(e).__name__}: {e}")
        return []


# ---------------------------------------------------------------------------
# Open / close
# ---------------------------------------------------------------------------


def open(trigger: str, *, now: float | None = None, why: str = "") -> dict[str, Any]:  # noqa: A001
    """Start a session. A session still open is closed first with a code line.
    ``why`` is what his own timer was for (#7); it leads the stored summary.

    Snapshots the counters, so ``close`` can tell how many turns, steps and chat
    requests this session took without loop.py counting anything itself.
    """
    global _open
    if trigger not in TRIGGERS:
        ui.warn_once(f"sessions-trigger-{trigger}", f"unknown session trigger {trigger!r}")
    if _open is not None:
        close(ending="reopened", now=now)
    _open = {
        "started_at": time.time() if now is None else now,
        "trigger": trigger,
        "why": clean(why),
        "base": {k: counters.get(k) for k in
                 (counters.TURNS, counters.TOOL_CALLS, counters.LLM_REQUESTS)},
    }
    return dict(_open)


def current() -> dict[str, Any] | None:
    """The open session (started_at, trigger), or None while he's asleep."""
    return None if _open is None else {"started_at": _open["started_at"],
                                       "trigger": _open["trigger"]}


def close(summary: str = "", *, task: str = "", ending: str = "slept",
          tools_used: Iterable[str] = (), turns: int | None = None,
          steps: int | None = None, now: float | None = None) -> int | None:
    """Close the open session and store it. Returns the row id, or None when
    nothing was stored: no session open, zero turns, or the file failed.

    ``summary`` is his own line from the memory writer. Empty means memory is
    off or had nothing, and code writes a plain line from the step log instead.
    ``turns`` / ``steps`` override the counter diff (a meeting counts its
    recorded lines as turns).
    """
    global _open
    sess, _open = _open, None
    if sess is None:
        return None
    base = sess["base"]
    if turns is None:
        turns = counters.get(counters.TURNS) - base[counters.TURNS]
    if steps is None:
        steps = counters.get(counters.TOOL_CALLS) - base[counters.TOOL_CALLS]
    requests = counters.get(counters.LLM_REQUESTS) - base[counters.LLM_REQUESTS]
    if turns <= 0:
        return None   # woken by a mishear, then nothing: not worth a line
    task = clean(task)[:SUMMARY_MAX_CHARS]
    summary = clean(summary)
    by = "me"
    if not summary:
        summary = plain_line(sess["trigger"], task=task, turns=turns, steps=steps,
                             tools_used=tools_used)
        by = "code"
    if sess.get("why"):
        summary = f"My timer was for: {sess['why']}. {summary}"
    summary = summary[:SUMMARY_MAX_CHARS]
    started = sess["started_at"]
    ended = max(started, time.time() if now is None else now)
    try:
        with _get_db() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (started_at, ended_at, day, trigger, task, turns,"
                " steps, requests, ending, summary, summary_by)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (started, ended, _day(started), sess["trigger"], task, turns, steps,
                 requests, ending, summary, by))
            row_id = cur.lastrowid
        prune(now=ended)
        return row_id
    except (sqlite3.Error, OSError) as e:
        ui.warn_once("sessions-write", f"session not logged: {type(e).__name__}: {e}")
        return None


def prune(keep_days: int | None = None, *, now: float | None = None) -> int:
    """Drop rows that started more than ``keep_days`` ago. Returns how many."""
    keep = SESSIONS_KEEP_DAYS if keep_days is None else keep_days
    cutoff = (time.time() if now is None else now) - keep * 86400
    try:
        with _get_db() as conn:
            return conn.execute("DELETE FROM sessions WHERE started_at < ?",
                                (cutoff,)).rowcount
    except (sqlite3.Error, OSError) as e:
        ui.warn_once("sessions-prune", f"session log not pruned: {type(e).__name__}: {e}")
        return 0


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def recent(n: int = SESSIONS_IN_PROMPT) -> list[dict[str, Any]]:
    """The last ``n`` closed sessions, newest first."""
    return _rows("SELECT * FROM sessions ORDER BY started_at DESC, id DESC LIMIT ?",
                 (max(0, int(n)),))


def on_day(day: date | str) -> list[dict[str, Any]]:
    """Every session that started on ``day`` (local), newest first."""
    key = day if isinstance(day, str) else day.isoformat()
    return _rows("SELECT * FROM sessions WHERE day = ? ORDER BY started_at DESC, id DESC",
                 (key,))


def search(days: int = 1, about: str = "", *, now: float | None = None) -> list[dict[str, Any]]:
    """Sessions from the last ``days`` local days (1 = today), newest first.

    ``about`` keeps rows whose summary or task mentions any of its words.
    """
    days = max(1, min(int(days or 1), SESSIONS_KEEP_DAYS))
    today = datetime.fromtimestamp(time.time() if now is None else now).date()
    first = (today - timedelta(days=days - 1)).isoformat()
    rows = _rows("SELECT * FROM sessions WHERE day >= ? ORDER BY started_at DESC, id DESC",
                 (first,))
    words = [w for w in re.findall(r"\w+", (about or "").casefold()) if len(w) > 2]
    if words:
        rows = [r for r in rows
                if any(w in f"{r['summary']} {r['task']}".casefold() for w in words)]
    return rows


# ---------------------------------------------------------------------------
# Rendering (pure)
# ---------------------------------------------------------------------------


def clean(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "")).strip()


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts).date().isoformat()


def ago(seconds: float) -> str:
    """Coarse age, the same wording as loop._ago (the clock line)."""
    mins = int(seconds // 60)
    if mins < 1:
        return "just now"
    if mins < 60:
        return f"{mins}m ago"
    hours, mins = divmod(mins, 60)
    if hours < 24:
        return f"{hours}h{mins}m ago" if mins else f"{hours}h ago"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours}h ago" if hours else f"{days}d ago"


def _length(row: dict[str, Any]) -> str:
    mins = int((row["ended_at"] - row["started_at"]) // 60)
    if mins < 1:
        return "<1 min"
    if mins < 60:
        return f"{mins} min"
    return f"{mins // 60}h{mins % 60:02d}"


def _when(ts: float) -> str:
    """'Mon Dec 14 2:41 PM', built by hand: %#d / %-d differ by OS."""
    dt = datetime.fromtimestamp(ts)
    hour = dt.hour % 12 or 12
    return f"{dt:%a %b} {dt.day} {hour}:{dt:%M %p}"


def plain_line(trigger: str, *, task: str = "", turns: int = 0, steps: int = 0,
               tools_used: Iterable[str] = ()) -> str:
    """The line code writes when there's no summary of his own."""
    woke = {
        "friend_voice": "My friend woke me by voice",
        "friend_typed": "My friend typed to me",
        "email": "An email woke me",
        "reminder": "A reminder woke me",
        "own_timer": "I woke myself",
        "meeting": "I sat in on a meeting",
    }.get(trigger, "I woke up")
    line = f"{woke}; {turns} turn{'s' if turns != 1 else ''}"
    if steps:
        line += f", {steps} step{'s' if steps != 1 else ''}"
        names = list(dict.fromkeys(t for t in tools_used if t))
        if names:
            line += " (" + ", ".join(names[:4]) + (", ..." if len(names) > 4 else "") + ")"
    line += "."
    if task:
        line += f" I was on: {task}."
    return line


def meeting_line(topics: Iterable[str]) -> str:
    """A meeting's summary: its topics line, no transcript text."""
    topics = [clean(t) for t in topics if clean(t)]
    return ("I sat in on a meeting; topics: " + ", ".join(topics) + "."
            if topics else "I sat in on a meeting; no clear topics came out of it.")


def tools_from_history(history: Iterable[dict[str, Any]]) -> list[str]:
    """Tool names, in order, from the ``trail`` loop._append_assistant keeps."""
    out: list[str] = []
    for turn in history:
        out += _TOOL_RE.findall(turn.get("trail") or "")
    return out


def prompt_block(n: int = SESSIONS_IN_PROMPT, *, now: float | None = None) -> str:
    """'Earlier:' and his last ``n`` sessions, newest first, for his prompt.

    Each line is cut to LINE_CHARS. Empty when there's nothing logged yet.
    """
    rows = recent(n) if n > 0 else []
    if not rows:
        return ""
    t = time.time() if now is None else now
    lines = [_cut(f"- {ago(t - r['ended_at'])} ({TRIGGERS.get(r['trigger'], r['trigger'])}): "
                  f"{r['summary']}", LINE_CHARS) for r in rows]
    return "Earlier:\n" + "\n".join(lines)


def dated_line(row: dict[str, Any], *, extra: bool = False) -> str:
    """'Mon Dec 14 2:41 PM, 12 min, voice: I read Sam's email ...'"""
    line = (f"{_when(row['started_at'])}, {_length(row)}, "
            f"{TRIGGERS.get(row['trigger'], row['trigger'])}: {row['summary']}")
    if extra:
        bits = [f"{row['turns']} turns", f"{row['steps']} steps",
                f"{row['requests']} requests"]
        if row.get("ending"):
            bits.append(row["ending"])
        line += f" [{', '.join(bits)}]"
    return line


def tool_answer(days: int = 1, about: str = "", *, now: float | None = None) -> str:
    """What my_sessions returns: up to TOOL_RESULTS dated lines."""
    try:
        days = int(days or 1)
    except (TypeError, ValueError):
        days = 1
    rows = search(days, about, now=now)
    span = "today" if days <= 1 else f"the last {min(days, SESSIONS_KEEP_DAYS)} days"
    if not rows:
        return f"Nothing in my log for {span}" + (f" about {about.strip()}." if about.strip() else ".")
    lines = [dated_line(r) for r in rows[:TOOL_RESULTS]]
    if len(rows) > TOOL_RESULTS:
        lines.append(f"...and {len(rows) - TOOL_RESULTS} more.")
    return "\n".join(lines)
