"""Offline smoke for the task store (tasks.py) and the task tools on top of it.

Redirects tasks.DB_PATH to a temp dir, so the real data/tasks.db (and any real
tasks.json next to it) is never read or written. No network, no LLM.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tasks

REAL_DB = tasks.DB_PATH
REAL_STAT = REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


def redirect() -> Path:
    """A new, empty store in its own temp dir. Returns the dir."""
    d = Path(tempfile.mkdtemp())
    tasks.DB_PATH = d / "tasks.db"
    return d


def restart() -> None:
    """What a process restart does to the store: forget the schema bootstrap."""
    tasks._SCHEMA_READY.clear()


print("== migrate tasks.json ==")
d = redirect()
sample = [
    {"text": "email three people", "fails": 1, "blocked": False, "done": ["sent to Ann", "sent to Bob"]},
    {"text": "tidy desktop", "fails": 3, "blocked": True},
    {"text": ""},                      # the old loader skipped these
    "not a task",
    {"text": "back up photos", "fails": 0, "blocked": False, "done": []},
]
(d / "tasks.json").write_text(json.dumps(sample), "utf-8")
got = tasks.listed()
check("every real task came over, in order",
      [t["text"] for t in got] == ["email three people", "tidy desktop", "back up photos"],
      [t["text"] for t in got])
check("strikes and blocked kept", (got[0]["fails"], got[0]["blocked"], got[1]["fails"], got[1]["blocked"])
      == (1, False, 3, True), got[:2])
check("blocked status", got[1]["status"] == "blocked" and got[0]["status"] == "open")
check("finished steps kept, in order", got[0]["done"] == ["sent to Ann", "sent to Bob"], got[0]["done"])
check("old file kept as tasks.json.migrated",
      not (d / "tasks.json").exists() and json.loads((d / "tasks.json.migrated").read_text("utf-8")) == sample)
check("reported once", tasks.last_migration == (3, str(d / "tasks.json.migrated")), tasks.last_migration)

print("== migrated once ==")
(d / "tasks.json").write_text(json.dumps([{"text": "a stray copy"}]), "utf-8")
restart()
check("a second tasks.json isn't read", [t["text"] for t in tasks.listed()][-1] == "back up photos")
check("and is left alone", (d / "tasks.json").exists())

print("== a failed rename doesn't import twice ==")
d = redirect()
(d / "tasks.json").write_text(json.dumps([{"text": "only once"}]), "utf-8")
(d / "tasks.json.migrated").write_text("older copy", "utf-8")
check("imported", [t["text"] for t in tasks.listed()] == ["only once"])
check("older .migrated not overwritten", (d / "tasks.json.migrated").read_text("utf-8") == "older copy"
      and (d / "tasks.json.migrated.2").exists())

print("== unreadable tasks.json ==")
d = redirect()
(d / "tasks.json").write_text("{not json", "utf-8")
check("empty list, file kept", tasks.listed() == [] and (d / "tasks.json.migrated").read_text("utf-8") == "{not json")

print("== no tasks.json ==")
d = redirect()
tasks.last_migration = None
check("fresh store is empty", tasks.listed() == [] and tasks.last_migration is None)
check("file made in the redirected dir", (d / "tasks.db").exists())

print("== store ==")
ids = tasks.add(["first", "second", "third"])
check("added in order", [t["text"] for t in tasks.listed()] == ["first", "second", "third"] and tasks.count() == 3)
check("default origin and status", tasks.get(ids[0])["origin"] == "friend" and tasks.get(ids[0])["status"] == "open")
check("finish keeps the row", tasks.finish([ids[0]]) == 1 and tasks.get(ids[0])["status"] == "done"
      and tasks.get(ids[0])["closed_at"] and [t["text"] for t in tasks.listed()] == ["second", "third"])
check("finishing twice counts once", tasks.finish([ids[0]]) == 0)
check("strike below the cap", tasks.strike(ids[1], 2) is False and tasks.get(ids[1])["fails"] == 1)
check("strike at the cap blocks", tasks.strike(ids[1], 2) is True and tasks.get(ids[1])["blocked"])
tasks.unblock(ids[1])
check("unblock resets", tasks.get(ids[1])["status"] == "open" and tasks.get(ids[1])["fails"] == 0)
tasks.add_done_step(ids[1], "a", 3)
tasks.add_done_step(ids[1], "a", 3)
for s in "bcd":
    steps = tasks.add_done_step(ids[1], s, 3)
check("steps: once each, newest kept", steps == ["b", "c", "d"], steps)
restart()
check("survives a restart", tasks.get(ids[1])["done"] == ["b", "c", "d"])

print("== the real store ==")
check("data/tasks.db untouched", (REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None) == REAL_STAT)

print("all OK")
