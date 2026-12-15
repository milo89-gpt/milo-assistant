"""Milo's history: the exact words of past meetings and conversations, searchable.

Memory keeps what mattered; this finds what was actually said. Two kinds of
record go in:

- **Meetings:** each transcript in ``data/meetings/*.txt`` (written live by
  ``loop.run_meeting_mode``). Indexed when a meeting stops, and every transcript
  already on disk is indexed once at start (``backfill_meetings``), keyed by file
  name in the ``meta`` table so nothing is indexed twice.
- **Conversations:** a session's friend-and-reply pairs, kept when the session
  closes and tied to its row in the session log (``sessions.py``). Only the
  spoken/typed words are kept: the tool trail is left out, because it can hold
  recall results, and nothing from the memory store belongs here.

This is **an index, not memory**: its own SQLite file (``data/history.db``), no
scores, no decay, no promotion, and it never touches ``memory.db`` or Chroma.
Rows older than ``HISTORY_KEEP_DAYS`` are pruned when something new is indexed.
The meeting ``.txt`` files themselves are never deleted.

Search uses SQLite's FTS5 when this Python's SQLite has it, and a plain table
searched with ``LIKE`` when it doesn't (one warning). Which one a file uses is
decided when the file is made and stored in ``meta``, so the same file always
reads the same way.

**Stdlib only.** The only project import is ``ui``. Every public call is
best-effort: a broken file warns once and returns an empty answer, because
history must never cost Milo a turn or a sleep.

Configuration, optional:

- ``MILO_HISTORY_DB`` -- path to the database file (read at import). Default: ``data/history.db``.
- ``MILO_HISTORY_KEEP_DAYS`` -- days kept (read at call time, so ``.env`` applies). Default 365.
"""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import time
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import ui

# Override with MILO_HISTORY_DB. The smoke test redirects this symbol directly,
# which works because every function reads the global at call time.
DB_PATH = Path(os.environ.get("MILO_HISTORY_DB")
               or (Path(__file__).resolve().parents[2] / "data" / "history.db")).expanduser()

HISTORY_KEEP_DAYS = 365     # default; MILO_HISTORY_KEEP_DAYS overrides
RESULTS = 3                 # excerpts search_history returns
EXCERPT_CHARS = 300         # about this long each
CHUNK_CHARS = 600           # meeting lines are grouped up to this
FTS_WINDOW = 200            # FTS candidates re-ranked per query

KINDS = {"meeting": "a meeting", "session": "a conversation"}

_MEETING_NAME_RE = re.compile(r"meeting-(\d{8}-\d{6})")
_WS_RE = re.compile(r"\s+")
# Dropped only when the strict (all words) search finds nothing and we retry
# with any word: "the" alone must not make every chunk a hit.
_STOP = frozenset("""a an and are about did does for from had has have how i in is it
me my of on or said say says that the this to was we were what when where which
who why with you your our out his her him he she they them their milo friend""".split())


def _probe_fts5() -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            return True
        finally:
            conn.close()
    except sqlite3.Error:
        return False


# Checked once at import. The smoke test sets this False to drive the LIKE path.
HAS_FTS5 = _probe_fts5()

_SCHEMA_META = """
CREATE TABLE IF NOT EXISTS meta (
    key    TEXT PRIMARY KEY,     -- 'mode', 'meeting:<file name>', 'session:<id>'
    value  TEXT NOT NULL DEFAULT '',
    at     REAL
);
"""
_SCHEMA_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    text, kind UNINDEXED, session_id UNINDEXED, at UNINDEXED, source UNINDEXED
);
"""
_SCHEMA_PLAIN = """
CREATE TABLE IF NOT EXISTS chunks (
    text        TEXT NOT NULL,
    kind        TEXT NOT NULL,      -- 'meeting' or 'session'
    session_id  INTEGER,            -- sessions.id, when known
    at          REAL NOT NULL,      -- epoch seconds the meeting/session started
    source      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS chunks_at ON chunks(at);
"""

# Path -> 'fts5' or 'like', so a redirected DB_PATH gets its own schema.
_MODE: dict[str, str] = {}


def keep_days() -> int:
    try:
        return max(1, int(os.environ.get("MILO_HISTORY_KEEP_DAYS") or HISTORY_KEEP_DAYS))
    except ValueError:
        return HISTORY_KEEP_DAYS


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _init_schema() -> str:
    key = str(DB_PATH)
    if key in _MODE:
        return _MODE[key]
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(key)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA_META)
        row = conn.execute("SELECT value FROM meta WHERE key = 'mode'").fetchone()
        mode = row[0] if row else ("fts5" if HAS_FTS5 else "like")
        if mode == "fts5" and not HAS_FTS5:
            ui.warn_once("history-fts5-gone",
                         "history: this file was made with FTS5, which this Python's SQLite lacks")
        if mode == "like":
            ui.warn_once("history-like",
                         "history: SQLite has no FTS5 here, searching with LIKE instead")
        conn.executescript(_SCHEMA_FTS if mode == "fts5" else _SCHEMA_PLAIN)
        conn.execute("INSERT OR IGNORE INTO meta (key, value, at) VALUES ('mode', ?, ?)",
                     (mode, time.time()))
        conn.commit()
    finally:
        conn.close()
    _MODE[key] = mode
    return mode


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    """Short-lived connection per call, same shape as sessions._get_db."""
    _init_schema()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def mode() -> str:
    """'fts5' or 'like': how the current file is searched."""
    return _init_schema()


def _store(key: str | None, chunks: list[str], *, kind: str, at: float,
           session_id: int | None, source: str) -> int:
    """Insert ``chunks`` and the ``key`` meta row in one transaction. Returns
    how many were added; 0 when ``key`` was already indexed (no duplicates)."""
    if not chunks:
        return 0
    with _get_db() as conn:
        if key is not None:
            cur = conn.execute("INSERT OR IGNORE INTO meta (key, value, at) VALUES (?, ?, ?)",
                               (key, str(len(chunks)), time.time()))
            if cur.rowcount == 0:
                return 0
        conn.executemany(
            "INSERT INTO chunks (text, kind, session_id, at, source) VALUES (?, ?, ?, ?, ?)",
            [(c, kind, session_id, float(at), source) for c in chunks])
    return len(chunks)


def prune(keep: int | None = None, *, now: float | None = None) -> int:
    """Drop chunks older than ``keep`` days (default ``keep_days()``). The meta
    rows stay, so a pruned meeting file isn't backfilled again."""
    cutoff = (time.time() if now is None else now) - (keep or keep_days()) * 86400
    try:
        with _get_db() as conn:
            return conn.execute("DELETE FROM chunks WHERE at < ?", (cutoff,)).rowcount
    except (sqlite3.Error, OSError) as e:
        ui.warn_once("history-prune", f"history not pruned: {type(e).__name__}: {e}")
        return 0


def count() -> int:
    """How many chunks are indexed (for tests and /health-style checks)."""
    if not DB_PATH.exists():
        return 0
    try:
        with _get_db() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except (sqlite3.Error, OSError):
        return 0


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------


def clean(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "")).strip()


def meeting_started(path: Path) -> float:
    """When a meeting started, from its file name (meeting-YYYYMMDD-HHMMSS.txt),
    else the file's modified time."""
    m = _MEETING_NAME_RE.search(path.name)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S").timestamp()
        except ValueError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return time.time()


def transcript_lines(text: str) -> list[str]:
    """The spoken lines of a meeting file: after the 'Meeting transcript - ...'
    header, up to the blank line before the summary appended at the end."""
    lines = text.splitlines()
    if lines and lines[0].startswith("Meeting transcript"):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    out: list[str] = []
    for line in lines:
        if not line.strip():
            break           # the summary/minutes tail starts after a blank line
        out.append(clean(line))
    return out


def meeting_chunks(lines: Iterable[str]) -> list[str]:
    """Consecutive lines grouped up to CHUNK_CHARS. The transcript has no minute
    stamps, so grouping is by size."""
    out: list[str] = []
    cur = ""
    for line in (clean(x) for x in lines):
        if not line:
            continue
        if cur and len(cur) + 1 + len(line) > CHUNK_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur} {line}".strip()
    if cur:
        out.append(cur)
    return out


def session_chunks(history: Iterable[dict[str, Any]]) -> list[str]:
    """One chunk per friend-and-reply pair, from loop._history. Only ``content``
    is kept: the ``trail`` (tool calls and results) can hold recalled memories."""
    out: list[str] = []
    said = ""
    for turn in history:
        text = clean(turn.get("content"))
        if not text:
            continue
        if turn.get("role") == "user":
            if said:
                out.append(f"Friend: {said}")
            said = text
        elif turn.get("role") == "assistant":
            out.append((f"Friend: {said} / " if said else "") + f"Me: {text}")
            said = ""
    if said:
        out.append(f"Friend: {said}")
    return out


def index_meeting(path: Path | str, lines: Iterable[str] | None = None, *,
                  session_id: int | None = None) -> int:
    """Index one meeting. ``lines`` are the transcript lines when the caller has
    them (the live meeting); otherwise the file is read. Keyed by file name, so a
    second call for the same meeting adds nothing. Returns chunks added."""
    path = Path(path)
    try:
        if lines is None:
            lines = transcript_lines(path.read_text(encoding="utf-8", errors="replace"))
        at = meeting_started(path)
        if at < time.time() - keep_days() * 86400:
            # Past keeping: mark it seen so it isn't read again, store nothing.
            with _get_db() as conn:
                conn.execute("INSERT OR IGNORE INTO meta (key, value, at) VALUES (?, '0', ?)",
                             (f"meeting:{path.name}", time.time()))
            return 0
        chunks = meeting_chunks(lines)
        added = _store(f"meeting:{path.name}", chunks, kind="meeting", at=at,
                       session_id=session_id, source=path.name)
        if added:
            prune()
        return added
    except Exception as e:   # never cost a meeting its ending
        ui.warn_once("history-meeting", f"meeting not indexed: {type(e).__name__}: {e}")
        return 0


def index_session(session_id: int | None, history: Iterable[dict[str, Any]], *,
                  started_at: float | None = None) -> int:
    """Keep a closed session's words, tied to its session-log row. Returns
    chunks added (0 for an empty session or one already indexed)."""
    try:
        chunks = session_chunks(history)
        key = None if session_id is None else f"session:{session_id}"
        added = _store(key, chunks, kind="session",
                       at=time.time() if started_at is None else started_at,
                       session_id=session_id, source="")
        if added:
            prune()
        return added
    except Exception as e:   # never cost a sleep
        ui.warn_once("history-session", f"session words not kept: {type(e).__name__}: {e}")
        return 0


def backfill_meetings(folder: Path | str) -> int:
    """Index every transcript in ``folder`` not indexed yet. Safe to run at every
    start: each file is keyed by name. Returns how many files were added."""
    folder = Path(folder)
    try:
        files = sorted(folder.glob("meeting-*.txt"))
    except OSError:
        return 0
    added = 0
    for f in files:
        if index_meeting(f) > 0:
            added += 1
    return added


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _words(about: str) -> list[str]:
    """Spoken words, each with at least one letter or digit."""
    return [w for w in (about or "").split() if re.search(r"\w", w)]


def _word_re(word: str) -> re.Pattern[str]:
    """A word as FTS5 reads a quoted phrase: its letter/digit runs, in order."""
    toks = re.findall(r"\w+", word.casefold())
    return re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, toks)) + r"(?!\w)")


def _fts_query(words: list[str], joiner: str) -> str:
    # Each word in double quotes (doubled inside) so an apostrophe, dash or
    # FTS5 keyword in speech can't raise a syntax error.
    return f" {joiner} ".join('"' + w.replace('"', '""') + '"' for w in words)


def _cutoff(days: int | None, now: float) -> float:
    keep = keep_days()
    days = keep if days is None else max(1, min(int(days), keep))
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    return (today - timedelta(days=days - 1)).timestamp()


def _candidates(words: list[str], strict: bool, since: float) -> list[dict[str, Any]]:
    md = mode()
    with _get_db() as conn:
        if md == "fts5":
            # bm25 is best-first (lower); rounding lets "equally good" fall to newest.
            sql = ("SELECT text, kind, session_id, at, round(bm25(chunks), 1) AS score "
                   "FROM chunks WHERE chunks MATCH ? AND at >= ? "
                   "ORDER BY score, at DESC LIMIT ?")
            return [dict(r) for r in conn.execute(
                sql, (_fts_query(words, "AND" if strict else "OR"), since, FTS_WINDOW))]
        # LIKE: prefilter in SQL on each word's longest run, confirm in Python.
        likes, params = [], []
        for w in words:
            tok = max(re.findall(r"\w+", w), key=len)
            likes.append("text LIKE ? ESCAPE '\\'")
            params.append("%" + re.sub(r"([%_\\])", r"\\\1", tok) + "%")
        sql = ("SELECT text, kind, session_id, at FROM chunks WHERE at >= ? AND ("
               + (" AND " if strict else " OR ").join(likes) + ")")
        rows = [dict(r) for r in conn.execute(sql, (since, *params))]
    pats = [_word_re(w) for w in words]
    out = []
    for r in rows:
        low = r["text"].casefold()
        hits = [len(p.findall(low)) for p in pats]
        found = sum(1 for h in hits if h)
        if found == 0 or (strict and found < len(pats)):
            continue
        r["score"] = (-found, -sum(hits))
        out.append(r)
    out.sort(key=lambda r: r["at"], reverse=True)
    out.sort(key=lambda r: r["score"])   # stable: newest first among equals
    return out


def excerpt(text: str, words: Iterable[str], n: int = EXCERPT_CHARS) -> str:
    """About ``n`` characters of ``text`` with the first matched word near the middle."""
    text = clean(text)
    pos, length = -1, 0
    for w in words:
        m = _word_re(w).search(text.casefold())
        if m and (pos < 0 or m.start() < pos):
            pos, length = m.start(), m.end() - m.start()
    if len(text) <= n:
        return text
    if pos < 0:
        pos = 0
    start = max(0, min(pos - (n - length) // 2, len(text) - n))
    end = start + n
    if start > 0:
        sp = text.find(" ", start, pos if pos > start else start + 20)
        start = sp + 1 if sp != -1 else start
    if end < len(text):
        sp = text.rfind(" ", max(pos + length, end - 20), end)
        end = sp if sp != -1 else end
    return ("…" if start > 0 else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def search(about: str, days: int | None = None, *, now: float | None = None,
           limit: int = RESULTS) -> list[dict[str, Any]]:
    """Up to ``limit`` hits for ``about`` from the last ``days`` local days
    (1 = today; None = everything kept), best first, newest first when equally
    good. Every word must match; when none do, any word that isn't a filler word
    may. Each hit: at, kind, session_id, excerpt."""
    words = _words(about)
    if not words or not DB_PATH.exists():
        return []
    since = _cutoff(days, time.time() if now is None else now)
    try:
        rows = _candidates(words, True, since)
        if not rows:
            loose = [w for w in words
                     if any(len(t) > 2 and t not in _STOP
                            for t in re.findall(r"\w+", w.casefold()))]
            if loose and (len(loose) > 1 or loose != words):
                rows = _candidates(loose, False, since)
    except (sqlite3.Error, OSError) as e:
        ui.warn_once("history-read", f"history unreadable: {type(e).__name__}: {e}")
        return []
    return [{"at": r["at"], "kind": r["kind"], "session_id": r["session_id"],
             "excerpt": excerpt(r["text"], words)} for r in rows[:limit]]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _when(ts: float, now: float) -> str:
    """'Tue Dec 8 2:41 PM' (year added when it isn't this year), built by hand:
    %#d / %-d differ by OS."""
    dt = datetime.fromtimestamp(ts)
    hour = dt.hour % 12 or 12
    year = f" {dt.year}" if dt.year != datetime.fromtimestamp(now).year else ""
    return f"{dt:%a %b} {dt.day}{year} {hour}:{dt:%M %p}"


def tool_answer(about: str, days: Any = None, *, now: float | None = None) -> str:
    """What search_history returns: up to RESULTS dated excerpts, or a plain
    'nothing found'."""
    about = clean(about)
    if not _words(about):
        return "Say what to look for: a name, a number or a few words."
    try:
        days = int(days) if days not in (None, "") else None
        if days is not None and days < 1:
            days = None
    except (TypeError, ValueError):
        days = None
    t = time.time() if now is None else now
    hits = search(about, days, now=t)
    if not hits:
        span = ("today" if days == 1 else f"in the last {days} days") if days else "in my notes"
        return f"Nothing found about {about} {span}."
    return "\n".join(f"{_when(h['at'], t)}, {KINDS.get(h['kind'], h['kind'])}: {h['excerpt']}"
                     for h in hits)
