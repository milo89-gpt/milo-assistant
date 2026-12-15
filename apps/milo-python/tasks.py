"""Milo's task store: one SQLite file at ``data/tasks.db``.

Replaces ``data/tasks.json``. The old file is read once, on the first start
that finds it, and renamed to ``tasks.json.migrated`` so nothing is lost and it
is never read twice (a ``meta`` row guards that too, in case the rename fails).

**Stdlib only, and zero project imports**, the rule ``contacts.py`` and
``counters.py`` follow: this module must never import ``memory`` or ``loop``. A
task lookup runs on every prompt build and has no business failing because an
embedding server is down. It also prints nothing; ``tools.py`` does the talking.

The shape is the whole task record, so later work (reminders, scheduled jobs, a
plan before acting) hangs off it without a schema change:

- ``tasks``: one row per task. ``status`` is ``open``, ``working``, ``blocked``
  or ``done``. A done task stays (``closed_at`` set), so finishing never loses
  what was done. ``position`` orders the list; it is a REAL so a task can go in
  front of the others without renumbering.
- ``steps``: a task's ordered steps, ``n`` from 1. ``done`` marks a ticked one.
  ``planned`` marks a step of his plan (``plan_task``), as against a note of
  something done; ``fails`` counts the failures while it was the next step.
- ``questions``: what Milo asked to get a stuck task going again (#12), and the
  answer once it came. A task with an open question (no ``answered_at``) is
  **waiting**: ``_row`` reports ``status = 'waiting'`` and ``waiting = True``. It
  is kept apart from ``blocked`` in its own table rather than as a new status
  value, because the ``tasks.status`` CHECK can't take one without rebuilding the
  table; done tasks' questions go with them (cascade).
- ``meta``: small key/value state: the JSON migration flag, and ``set_task_id``,
  the task ``set_task`` last made current (the one a later ``set_task`` rewords),
  and ``plan_nudged:<id>`` for a task already asked to write a plan.

Closing a task with ``close`` needs a one-line result, and a task with unticked
steps can't be closed without saying why. ``finish`` is the quiet close for code
paths (a task code seeded and then saw finished). Done tasks older than
``KEEP_DONE_DAYS`` are pruned at startup, so the record of recent work stays small.

Short-lived connection per call, same as ``contacts._get_db``: ``tools.dispatch``
runs each tool call on its own thread.

Configuration, optional, read once at import:

- ``MILO_TASKS_DB`` -- path to the database file. Default: ``data/tasks.db`` at
  the repo root, next to where ``tasks.json`` always lived.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Where the task store lives. The smoke tests redirect this symbol directly,
# which works because every function reads the global at call time. The old
# tasks.json is looked for next to it, so a redirect moves both.
DB_PATH = Path(os.environ.get("MILO_TASKS_DB")
               or (Path(__file__).resolve().parents[2] / "data" / "tasks.db")).expanduser()

STATUSES = ("open", "working", "blocked", "done")
KEEP_DONE_DAYS = 30      # finished tasks kept this long, for "what did I get done"


class TaskError(RuntimeError):
    """A close the rules refuse: no result, or unticked steps with no reason.
    The message is meant to be read by the model, so it says what to do."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id             INTEGER PRIMARY KEY,
    text           TEXT    NOT NULL,
    done_when      TEXT    NOT NULL DEFAULT '',
    status         TEXT    NOT NULL DEFAULT 'open'
                   CHECK (status IN ('open', 'working', 'blocked', 'done')),
    origin         TEXT    NOT NULL DEFAULT 'friend',
    fails          INTEGER NOT NULL DEFAULT 0,
    blocked_reason TEXT    NOT NULL DEFAULT '',
    result         TEXT    NOT NULL DEFAULT '',
    position       REAL    NOT NULL,
    created_at     TEXT    NOT NULL,
    closed_at      TEXT
);
CREATE INDEX IF NOT EXISTS tasks_by_status ON tasks (status, position);
CREATE TABLE IF NOT EXISTS steps (
    task_id INTEGER NOT NULL REFERENCES tasks (id) ON DELETE CASCADE,
    n       INTEGER NOT NULL,
    text    TEXT    NOT NULL,
    done    INTEGER NOT NULL DEFAULT 0,
    planned INTEGER NOT NULL DEFAULT 0,
    fails   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (task_id, n)
);
CREATE TABLE IF NOT EXISTS questions (
    id          INTEGER PRIMARY KEY,
    task_id     INTEGER NOT NULL REFERENCES tasks (id) ON DELETE CASCADE,
    text        TEXT    NOT NULL,
    asked_at    TEXT    NOT NULL,
    answer      TEXT    NOT NULL DEFAULT '',
    answered_at TEXT
);
CREATE INDEX IF NOT EXISTS questions_by_task ON questions (task_id, answered_at);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_SCHEMA_READY: set[str] = set()

# What the last schema bootstrap did with tasks.json, for tools.py to report:
# (tasks carried over, where the old file went). None when there was no file.
last_migration: tuple[int, str] | None = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def legacy_json_path() -> Path:
    return DB_PATH.with_name("tasks.json")


def _migrated_name(src: Path) -> Path:
    """tasks.json.migrated, or .migrated.2, .3 ... so an older copy is never overwritten."""
    dst = src.with_name(src.name + ".migrated")
    n = 2
    while dst.exists():
        dst = src.with_name(f"{src.name}.migrated.{n}")
        n += 1
    return dst


def _migrate_json(conn: sqlite3.Connection) -> int | None:
    """Copy tasks.json into the tables, once. Returns how many tasks came over,
    or None when there was nothing to do. Runs inside the bootstrap transaction:
    a failure part-way leaves the database as it was and the file in place."""
    src = legacy_json_path()
    if not src.exists():
        return None
    if conn.execute("SELECT 1 FROM meta WHERE key = 'json_migrated'").fetchone():
        return None
    try:
        raw = json.loads(src.read_text("utf-8"))
    except (OSError, ValueError):
        raw = []        # unreadable: the old code treated it as empty too; the file is kept
    items = [t for t in raw if isinstance(t, dict) and t.get("text")] \
        if isinstance(raw, list) else []
    pos = conn.execute("SELECT COALESCE(MAX(position), 0) FROM tasks").fetchone()[0]
    now = _now_iso()
    for t in items:
        pos += 1
        blocked = bool(t.get("blocked"))
        cur = conn.execute(
            "INSERT INTO tasks (text, status, fails, position, created_at) VALUES (?, ?, ?, ?, ?)",
            (str(t["text"]), "blocked" if blocked else "open",
             int(t.get("fails") or 0), pos, now))
        done = [str(s) for s in (t.get("done") or []) if str(s).strip()]
        conn.executemany("INSERT INTO steps (task_id, n, text, done) VALUES (?, ?, ?, 1)",
                         [(cur.lastrowid, n, s) for n, s in enumerate(done, 1)])
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('json_migrated', ?)", (now,))
    return len(items)


def _add_step_columns(conn: sqlite3.Connection) -> None:
    """A store made before plans has steps without ``planned`` and ``fails``."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(steps)")}
    for col in ("planned", "fails"):
        if col not in have:
            conn.execute(f"ALTER TABLE steps ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")


def _init_schema() -> None:
    """Bootstrap the DB file once per *path* per process, like contacts.py: the
    smoke tests redirect DB_PATH, and a bool would hand the new path an empty file."""
    global last_migration
    key = str(DB_PATH)
    if key in _SCHEMA_READY:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(key)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")    # the prune below takes a task's steps with it
        conn.executescript(_SCHEMA)
        _add_step_columns(conn)
        moved = _migrate_json(conn)
        cutoff = datetime.now(timezone.utc).timestamp() - KEEP_DONE_DAYS * 86400
        cutoff_iso = datetime.fromtimestamp(cutoff, timezone.utc).isoformat(timespec="seconds")
        conn.execute("DELETE FROM tasks WHERE status = 'done' AND closed_at < ?", (cutoff_iso,))
        conn.execute("DELETE FROM meta WHERE key LIKE 'plan_nudged:%' AND CAST(substr(key, 13) "
                     "AS INTEGER) NOT IN (SELECT id FROM tasks WHERE status <> 'done')")
        conn.commit()
    finally:
        conn.close()
    _SCHEMA_READY.add(key)
    if moved is not None:
        src = legacy_json_path()
        try:
            dst = _migrated_name(src)
            src.rename(dst)
            last_migration = (moved, str(dst))
        except OSError:
            last_migration = (moved, str(src))   # the meta row keeps it from coming in twice


@contextlib.contextmanager
def _get_db() -> Iterator[sqlite3.Connection]:
    _init_schema()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _row(conn: sqlite3.Connection, r: sqlite3.Row) -> dict[str, Any]:
    t = dict(r)
    t["blocked"] = t["status"] == "blocked"
    t["steps"] = [dict(s) for s in conn.execute(
        "SELECT n, text, done, planned, fails FROM steps WHERE task_id = ? ORDER BY n", (t["id"],))]
    t["done"] = [s["text"] for s in t["steps"] if s["done"]]
    q = [dict(r) for r in conn.execute(
        "SELECT id, text, answer, answered_at FROM questions WHERE task_id = ? ORDER BY id",
        (t["id"],))]
    open_q = next((x for x in q if x["answered_at"] is None), None)
    t["waiting"] = open_q is not None and t["status"] in ("open", "working")
    t["question"] = open_q["text"] if open_q else ""
    t["question_id"] = open_q["id"] if open_q else None
    # The newest answer, for the prompt while he carries on ("" when unparked by hand).
    answered = [x for x in q if x["answered_at"] is not None]
    t["answered"] = answered[-1] if answered else None
    if t["waiting"]:
        t["status"] = "waiting"
    return t


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def listed() -> list[dict[str, Any]]:
    """Every task that isn't done, in list order (blocked ones included)."""
    with _get_db() as conn:
        rows = conn.execute("SELECT * FROM tasks WHERE status <> 'done' "
                            "ORDER BY position, id").fetchall()
        return [_row(conn, r) for r in rows]


def get(task_id: int) -> dict[str, Any] | None:
    with _get_db() as conn:
        r = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return _row(conn, r) if r else None


def recent_done(days: int = 7) -> list[dict[str, Any]]:
    """Tasks finished in the last `days`, newest first, with their results."""
    since = datetime.fromtimestamp(datetime.now(timezone.utc).timestamp() - days * 86400,
                                   timezone.utc).isoformat(timespec="seconds")
    with _get_db() as conn:
        rows = conn.execute("SELECT * FROM tasks WHERE status = 'done' AND closed_at >= ? "
                            "ORDER BY closed_at DESC, id DESC", (since,)).fetchall()
        return [_row(conn, r) for r in rows]


def get_meta(key: str) -> str | None:
    with _get_db() as conn:
        r = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r["value"] if r else None


def set_meta(key: str, value: str | None) -> None:
    with _get_db() as conn:
        if value is None:
            conn.execute("DELETE FROM meta WHERE key = ?", (key,))
        else:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def count() -> int:
    with _get_db() as conn:
        return conn.execute("SELECT COUNT(*) FROM tasks WHERE status <> 'done'").fetchone()[0]


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def add(texts: Sequence[str], origin: str = "friend") -> list[int]:
    """Append tasks to the end of the list, in order. Returns their ids."""
    ids = []
    with _get_db() as conn:
        pos = conn.execute("SELECT COALESCE(MAX(position), 0) FROM tasks").fetchone()[0]
        now = _now_iso()
        for text in texts:
            pos += 1
            cur = conn.execute(
                "INSERT INTO tasks (text, origin, position, created_at) VALUES (?, ?, ?, ?)",
                (text, origin, pos, now))
            ids.append(cur.lastrowid)
    return ids


def create(text: str, origin: str = "friend", done_when: str = "", front: bool = False,
           status: str = "open") -> int:
    """One new task, at the end of the list or, with `front`, ahead of every other."""
    with _get_db() as conn:
        agg = "MIN(position), 1) - 1" if front else "MAX(position), 0) + 1"
        pos = conn.execute(f"SELECT COALESCE({agg} FROM tasks").fetchone()[0]
        cur = conn.execute(
            "INSERT INTO tasks (text, done_when, status, origin, position, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", (text, done_when, status, origin, pos, _now_iso()))
        return cur.lastrowid


def update(task_id: int, **fields: Any) -> None:
    """Change text, done_when, status or origin on one task."""
    allowed = {"text", "done_when", "status", "origin"}
    sets = {k: v for k, v in fields.items() if k in allowed and v is not None}
    if not sets:
        return
    with _get_db() as conn:
        conn.execute(f"UPDATE tasks SET {', '.join(f'{k} = ?' for k in sets)} WHERE id = ?",
                     (*sets.values(), task_id))


def to_front(task_id: int) -> None:
    with _get_db() as conn:
        pos = conn.execute("SELECT COALESCE(MIN(position), 1) - 1 FROM tasks").fetchone()[0]
        conn.execute("UPDATE tasks SET position = ? WHERE id = ?", (pos, task_id))


def close(task_id: int, result: str, why: str = "") -> dict[str, Any]:
    """Finish a task the way Milo finishes one: with a one-line result, and a
    reason when steps are left unticked. Raises TaskError otherwise. Returns
    the closed task."""
    result = " ".join((result or "").split())
    why = " ".join((why or "").split())
    with _get_db() as conn:
        r = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if r is None or r["status"] == "done":
            raise TaskError("That task isn't open any more.")
        t = _row(conn, r)
        if not result:
            raise TaskError(f"To finish '{t['text']}', say what came of it in one line "
                            "(the result).")
        left = [s["text"] for s in t["steps"] if not s["done"]]
        if left and not why:
            raise TaskError(f"'{t['text']}' has {len(left)} step{'s' if len(left) != 1 else ''} "
                            f"not ticked ({'; '.join(left[:3])}). Say why it's done anyway (why).")
        if left:
            result = f"{result} (left {len(left)} step{'s' if len(left) != 1 else ''}: {why})"
        conn.execute("UPDATE tasks SET status = 'done', result = ?, closed_at = ? WHERE id = ?",
                     (result, _now_iso(), task_id))
        t.update(status="done", result=result)
        return t


def finish(task_ids: Sequence[int], result: str = "") -> int:
    """Mark tasks done. The rows stay. Returns how many were open."""
    with _get_db() as conn:
        cur = conn.executemany(
            "UPDATE tasks SET status = 'done', result = ?, closed_at = ? "
            "WHERE id = ? AND status <> 'done'",
            [(result, _now_iso(), i) for i in task_ids])
        return cur.rowcount


def strike(task_id: int, max_fails: int, reason: str = "") -> bool:
    """One more failure against a task. Returns True if that blocked it; the
    blocking strike stores `reason` (what failed) on the task."""
    with _get_db() as conn:
        conn.execute("UPDATE tasks SET fails = fails + 1 WHERE id = ?", (task_id,))
        conn.execute("UPDATE tasks SET status = 'blocked', blocked_reason = ? "
                     "WHERE id = ? AND fails >= ? AND status <> 'done'",
                     (reason or "no progress", task_id, max_fails))
        r = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return bool(r) and r["status"] == "blocked"


def unblock(task_id: int) -> None:
    with _get_db() as conn:
        conn.execute("UPDATE tasks SET status = 'open', fails = 0, blocked_reason = '' "
                     "WHERE id = ? AND status = 'blocked'", (task_id,))


def ask(task_id: int, text: str) -> int:
    """Park a task on a question. Returns the question's id."""
    with _get_db() as conn:
        return conn.execute("INSERT INTO questions (task_id, text, asked_at) VALUES (?, ?, ?)",
                            (task_id, text, _now_iso())).lastrowid


def answer(task_id: int, text: str) -> bool:
    """Answer a task's open question, which ends its wait. False if it had none."""
    with _get_db() as conn:
        return conn.execute("UPDATE questions SET answer = ?, answered_at = ? "
                            "WHERE task_id = ? AND answered_at IS NULL",
                            (text, _now_iso(), task_id)).rowcount > 0


def waiting_count() -> int:
    """Open tasks parked on a question."""
    with _get_db() as conn:
        return conn.execute("SELECT COUNT(DISTINCT q.task_id) FROM questions q JOIN tasks t "
                            "ON t.id = q.task_id WHERE q.answered_at IS NULL "
                            "AND t.status IN ('open', 'working')").fetchone()[0]


def add_steps(task_id: int, texts: Sequence[str]) -> None:
    """Planned steps, unticked, after any the task already has."""
    with _get_db() as conn:
        _append_planned(conn, task_id, texts)


def _append_planned(conn: sqlite3.Connection, task_id: int, texts: Sequence[str]) -> None:
    n = conn.execute("SELECT COALESCE(MAX(n), 0) FROM steps WHERE task_id = ?",
                     (task_id,)).fetchone()[0]
    conn.executemany("INSERT INTO steps (task_id, n, text, done, planned) VALUES (?, ?, ?, 0, 1)",
                     [(task_id, n + i, t) for i, t in enumerate(texts, 1)])


def replan(task_id: int, texts: Sequence[str]) -> None:
    """A new plan: every step not done yet goes, `texts` follow the done ones.
    What's done stays, so replanning never loses history."""
    with _get_db() as conn:
        conn.execute("DELETE FROM steps WHERE task_id = ? AND done = 0", (task_id,))
        _append_planned(conn, task_id, texts)


def tick(task_id: int, n: int) -> bool:
    """Tick step `n`. False if it was already ticked (or isn't there)."""
    with _get_db() as conn:
        return conn.execute("UPDATE steps SET done = 1 WHERE task_id = ? AND n = ? AND done = 0",
                            (task_id, n)).rowcount > 0


def step_failed(task_id: int, n: int) -> int:
    """One more failure on step `n`. Returns its count."""
    with _get_db() as conn:
        conn.execute("UPDATE steps SET fails = fails + 1 WHERE task_id = ? AND n = ?", (task_id, n))
        r = conn.execute("SELECT fails FROM steps WHERE task_id = ? AND n = ?",
                         (task_id, n)).fetchone()
        return r["fails"] if r else 0


def add_done_step(task_id: int, text: str, cap: int) -> list[str]:
    """Record a finished step (once), keep the newest `cap`, and return the
    task's finished steps in order. A planned step with the same text is
    ticked rather than added again. The cap counts notes only: a ticked plan
    step is never trimmed, or the plan's count would go wrong."""
    with _get_db() as conn:
        ticked = conn.execute("UPDATE steps SET done = 1 WHERE task_id = ? AND text = ? "
                              "AND done = 0", (task_id, text)).rowcount
        if not ticked and not conn.execute(
                "SELECT 1 FROM steps WHERE task_id = ? AND text = ? AND done = 1",
                (task_id, text)).fetchone():
            n = conn.execute("SELECT COALESCE(MAX(n), 0) + 1 FROM steps WHERE task_id = ?",
                             (task_id,)).fetchone()[0]
            conn.execute("INSERT INTO steps (task_id, n, text, done) VALUES (?, ?, ?, 1)",
                         (task_id, n, text))
            done = [r["n"] for r in conn.execute(
                "SELECT n FROM steps WHERE task_id = ? AND done = 1 AND planned = 0 ORDER BY n",
                (task_id,))]
            if len(done) > cap:
                conn.executemany("DELETE FROM steps WHERE task_id = ? AND n = ?",
                                 [(task_id, n) for n in done[:len(done) - cap]])
        return [r["text"] for r in conn.execute(
            "SELECT text FROM steps WHERE task_id = ? AND done = 1 ORDER BY n", (task_id,))]


# ---------------------------------------------------------------------------
# Schedule: things that happen at a time (reminders and scheduled tasks)
# ---------------------------------------------------------------------------
#
# Its own table in the same tasks.db, created on first use, so the tasks table
# and its bootstrap stay as they are. A row is one entry on Milo's schedule:
#
# - ``kind``: ``reminder`` (only said aloud), ``task`` (worked as a task) or
#   ``self`` (one of Milo's own timers, #7: a quiet session; see selfwake.py).
# - ``due``: the next time it fires, **UTC** ISO text with seconds, so text order
#   is time order. ``schedule.py`` turns it into the local time he speaks.
# - ``repeat``: ``""`` (once), ``daily``, ``weekdays``, ``weekly:<0-6>`` (Monday
#   is 0) or ``monthly:<1-31>``. The weekday or date lives here, not in ``due``,
#   so a monthly-on-the-31st that fell on the 28th comes back to the 31st.
# - ``status``: ``pending`` until a one-off fires or the entry is cancelled. A
#   repeat stays pending; firing moves ``due`` on and counts ``fired``.
# - ``task_id``: the task the last firing of a ``task`` entry made.
#
# ``schedule_claim`` is the only way an entry fires, and it is conditional on
# the due time it was queued with, so an entry cancelled or already fired in
# between is never said or worked twice.

_SCHEDULE_SCHEMA = """
CREATE TABLE IF NOT EXISTS schedule (
    id         INTEGER PRIMARY KEY,
    kind       TEXT    NOT NULL CHECK (kind IN ('reminder', 'task', 'self')),
    text       TEXT    NOT NULL,
    due        TEXT    NOT NULL,
    repeat     TEXT    NOT NULL DEFAULT '',
    origin     TEXT    NOT NULL DEFAULT 'friend',
    status     TEXT    NOT NULL DEFAULT 'pending'
               CHECK (status IN ('pending', 'done', 'cancelled')),
    fired      INTEGER NOT NULL DEFAULT 0,
    task_id    INTEGER,
    created_at TEXT    NOT NULL,
    closed_at  TEXT
);
CREATE INDEX IF NOT EXISTS schedule_by_due ON schedule (status, due);
"""

_SCHEDULE_READY: set[str] = set()


def _allow_self_kind(conn: sqlite3.Connection) -> None:
    """A schedule table made before #7 only allows 'reminder' and 'task'. SQLite
    can't change a CHECK in place, so rebuild it once with the same rows."""
    r = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'schedule'"
                     ).fetchone()
    if r is None or "'self'" in r["sql"]:
        return
    conn.execute("ALTER TABLE schedule RENAME TO schedule_before_self")
    conn.execute("DROP INDEX IF EXISTS schedule_by_due")
    conn.executescript(_SCHEDULE_SCHEMA)
    conn.execute("INSERT INTO schedule SELECT * FROM schedule_before_self")
    conn.execute("DROP TABLE schedule_before_self")


@contextlib.contextmanager
def _schedule_db() -> Iterator[sqlite3.Connection]:
    with _get_db() as conn:
        key = str(DB_PATH)
        if key not in _SCHEDULE_READY:
            _allow_self_kind(conn)
            conn.executescript(_SCHEDULE_SCHEMA)
            cutoff = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() - KEEP_DONE_DAYS * 86400,
                timezone.utc).isoformat(timespec="seconds")
            conn.execute("DELETE FROM schedule WHERE status <> 'pending' AND closed_at < ?",
                         (cutoff,))
            _SCHEDULE_READY.add(key)
        yield conn


def schedule_add(kind: str, text: str, due: str, repeat: str = "",
                 origin: str = "friend") -> int:
    """One new entry. `due` is UTC ISO text (schedule.py makes it). Returns its id."""
    with _schedule_db() as conn:
        cur = conn.execute(
            "INSERT INTO schedule (kind, text, due, repeat, origin, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", (kind, text, due, repeat, origin, _now_iso()))
        return cur.lastrowid


def schedule_pending() -> list[dict[str, Any]]:
    """Every entry still to fire, soonest first. The tools number them in this order."""
    with _schedule_db() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM schedule WHERE status = 'pending' ORDER BY due, id")]


def schedule_due(by: str) -> list[dict[str, Any]]:
    """Pending entries due at or before `by` (UTC ISO text), oldest first."""
    with _schedule_db() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM schedule WHERE status = 'pending' AND due <= ? ORDER BY due, id",
            (by,))]


def schedule_get(entry_id: int) -> dict[str, Any] | None:
    with _schedule_db() as conn:
        r = conn.execute("SELECT * FROM schedule WHERE id = ?", (entry_id,)).fetchone()
        return dict(r) if r else None


def schedule_cancel(entry_ids: Sequence[int]) -> int:
    """Cancel pending entries. Returns how many were still pending."""
    with _schedule_db() as conn:
        cur = conn.executemany(
            "UPDATE schedule SET status = 'cancelled', closed_at = ? "
            "WHERE id = ? AND status = 'pending'", [(_now_iso(), i) for i in entry_ids])
        return cur.rowcount


def schedule_claim(entry_id: int, was_due: str, next_due: str | None) -> bool:
    """Fire one entry: a repeat moves on to `next_due`, a one-off is done. Only
    if it is still pending at `was_due`; False means someone got there first
    (cancelled, or already fired), so the caller says and does nothing."""
    with _schedule_db() as conn:
        if next_due:
            cur = conn.execute(
                "UPDATE schedule SET due = ?, fired = fired + 1 "
                "WHERE id = ? AND due = ? AND status = 'pending'", (next_due, entry_id, was_due))
        else:
            cur = conn.execute(
                "UPDATE schedule SET status = 'done', fired = fired + 1, closed_at = ? "
                "WHERE id = ? AND due = ? AND status = 'pending'", (_now_iso(), entry_id, was_due))
        return cur.rowcount == 1


def schedule_link_task(entry_id: int, task_id: int) -> None:
    """Remember the task a scheduled-task entry made when it last fired."""
    with _schedule_db() as conn:
        conn.execute("UPDATE schedule SET task_id = ? WHERE id = ?", (task_id, entry_id))


def schedule_of_kind(kind: str) -> list[dict[str, Any]]:
    """Every entry of one kind that wasn't cancelled (pending or fired), by due time."""
    with _schedule_db() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM schedule WHERE kind = ? AND status <> 'cancelled' ORDER BY due, id",
            (kind,))]


def wait_on_friend(task_id: int, question: str) -> None:
    """Block a task until his friend answers `question` (#7). Unblocking it, by an
    answer or by unblock_task, works as for any blocked task."""
    with _get_db() as conn:
        conn.execute("UPDATE tasks SET status = 'blocked', blocked_reason = ? "
                     "WHERE id = ? AND status <> 'done'",
                     (f"waiting on my friend: {question}"[:300], task_id))
