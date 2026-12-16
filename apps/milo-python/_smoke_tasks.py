"""Offline smoke for the task store (tasks.py) and the task tools on top of it.

Redirects tasks.DB_PATH to a temp dir, so the real data/tasks.db (and any real
tasks.json next to it) is never read or written. No network, no LLM.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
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

print("== closing needs a result ==")
redirect()
tid = tasks.create("write the report")
try:
    tasks.close(tid, "  ")
    check("close without a result is refused", False)
except tasks.TaskError as e:
    check("close without a result is refused", "result" in str(e) and tasks.get(tid)["status"] == "open", str(e))
tasks.add_steps(tid, ["outline", "draft", "send"])
tasks.add_done_step(tid, "outline", 25)
check("a planned step is ticked, not added", [(s["text"], s["done"]) for s in tasks.get(tid)["steps"]]
      == [("outline", 1), ("draft", 0), ("send", 0)])
try:
    tasks.close(tid, "report written")
    check("unticked steps need a reason", False)
except tasks.TaskError as e:
    check("unticked steps need a reason", "2 steps not ticked" in str(e) and tasks.get(tid)["status"] == "open", str(e))
t = tasks.close(tid, "report written", why="he said not to send it")
check("closed with the reason in the result", t["status"] == "done"
      and tasks.get(tid)["result"] == "report written (left 2 steps: he said not to send it)", tasks.get(tid)["result"])
try:
    tasks.close(tid, "again")
    check("can't close twice", False)
except tasks.TaskError:
    check("can't close twice", True)
check("recent work lists it", [t["text"] for t in tasks.recent_done()] == ["write the report"])

print("== finished tasks kept 30 days ==")
old = tasks.create("ancient job")
tasks.close(old, "done long ago")
with sqlite3.connect(str(tasks.DB_PATH)) as c:
    c.execute("UPDATE tasks SET closed_at = '2000-01-01T00:00:00+00:00' WHERE id = ?", (old,))
restart()
check("pruned on the next start", tasks.get(old) is None and tasks.get(tid) is not None)

# --- the tools and the loop on top of the store --------------------------------
import loop   # noqa: E402  (after the store tests: importing it is slow)
import tools  # noqa: E402
import memory  # noqa: E402
# set_task saves "I am currently working on ..." as a memory: never the real store.
memory.SQLITE_PATH = Path(tempfile.mkdtemp(prefix="milo-tasks-mem-")) / "memory.db"
memory.CHROMA_DIR = memory.SQLITE_PATH.parent / "chroma"

print("== set a task, two steps, sleep, restart ==")
redirect()
check("set", tools._tool_set_task({"task": "tidy the desktop into folders",
                                    "done_when": "no loose files on the desktop"})
      == "Noted: tidy the desktop into folders")
tools._tool_note_progress({"step": "made Projects folder"})
tools._tool_note_progress({"step": "moved the PDFs"})
before = loop._system_message()
check("prompt before", "Working on: tidy the desktop into folders. Done when: no loose files on the desktop. "
      "Done so far: made Projects folder; moved the PDFs." in before, before[-300:])
loop._history.clear()
loop._on_sleep_or_exit()
check("still current after sleep", tools.get_task() == "tidy the desktop into folders"
      and tools.progress_line().endswith("Done so far: made Projects folder; moved the PDFs."))
probe = (
    "import sys, tasks; from pathlib import Path; tasks.DB_PATH = Path(sys.argv[1]); "
    "import tools; print(tools.get_task()); print(tools.progress_line()); print(tools.tasks_line())")
out = subprocess.run([sys.executable, "-c", probe, str(tasks.DB_PATH)], capture_output=True, text=True,
                     cwd=str(Path(__file__).resolve().parent), timeout=120).stdout.splitlines()
check("still current after a restart (new process)", out[:2] == [
    "tidy the desktop into folders",
    "Done when: no loose files on the desktop. Done so far: made Projects folder; moved the PDFs."], out)
check("the prompt is no longer than before: no list line for one task", out[2:3] == [""], out)

print("== close without a result is refused ==")
r = tools._tool_set_task({"task": ""})
check("refused", r.startswith("Not cleared.") and tools.get_task() == "tidy the desktop into folders", r)
r = tools._tool_clear_tasks({"numbers": [1]})
check("refused by number too", r.startswith("Nothing cleared") and tools.get_task() != "", r)
r = tools._tool_set_task({"task": "", "result": "desktop sorted into 4 folders"})
check("closed with a result", r == "Cleared. Nothing in progress." and tools.get_task() == "", r)
check("the result is kept", tasks.recent_done()[0]["result"] == "desktop sorted into 4 folders")

print("== the third strike stores a reason (questions full: still a bare block) ==")
tools._tool_add_task({"tasks": ["back up photos"]})
# Since #12 the third strike parks a task on a question; with MAX_OPEN_QUESTIONS
# already waiting it falls back to the block these checks were written for.
fillers = [tasks.create(f"waiting job {i}") for i in range(tools.MAX_OPEN_QUESTIONS)]
for f in fillers:
    tasks.ask(f, "which one?")
real = tools._HANDLERS.get("check_time")
tools._HANDLERS["check_time"] = lambda a: 1 / 0
tools.dispatch("check_time", {})
tools._HANDLERS["check_time"] = real
check("a tool failure is remembered", tools._last_error == "check_time failed: ZeroDivisionError: division by zero",
      tools._last_error)
for n in range(1, tools.TASK_MAX_FAILS + 1):
    blocked = tools.fail_task("back up photos")
    check(f"strike {n}", blocked == (n == tools.TASK_MAX_FAILS))
t = tasks.listed()[0]
check("blocked with the last tool error", t["blocked"] and t["blocked_reason"]
      == "check_time failed: ZeroDivisionError: division by zero", t["blocked_reason"])
check("unblock_task shows it", "It was blocked by: check_time failed" in tools._tool_unblock_task({"number": 1}))
for n in range(tools.TASK_MAX_FAILS):
    tools.fail_task("back up photos")
check("no tool error: 'no progress'", tasks.listed()[0]["blocked_reason"] == "no progress")

print("== plan first ==")
redirect()
check("no task, no plan", tools._tool_plan_task({"steps": ["a"]}).startswith("No task in progress"))
tools._tool_set_task({"task": "pay the October invoices"})
check("too many steps refused", tools._tool_plan_task({"steps": [f"s{i}" for i in range(tools.PLAN_MAX_STEPS + 1)]})
      .startswith("No plan saved") and not tasks.listed()[0]["steps"])
check("empty plan refused", tools._tool_plan_task({"steps": [" ", ""]}).startswith("No plan saved"))
plan = ["find the October invoices", "total them", "check the total against the bank",
        "write the summary", "email the summary to Sam", "file the invoices"]
r = tools._tool_plan_task({"steps": plan})
check("planned", r == "Planned. Plan: 0 of 6 done. Next: step 1, find the October invoices.", r)
check("stored in order, unticked", [(s["text"], s["done"], s["planned"]) for s in tasks.listed()[0]["steps"]]
      == [(t, 0, 1) for t in plan])
check("prompt: count and next step only", tools.progress_line()
      == "Plan: 0 of 6 done. Next: step 1, find the October invoices." and "file the invoices" not in loop._system_message())
r = tools._tool_note_progress({"step": "1"})
check("tick by number", r == "Ticked step 1. Plan: 1 of 6 done. Next: step 2, total them.", r)
r = tools._tool_note_progress({"step": "totalled the invoices: 4,210 dollars"})
check("tick by most of the words: Next moves to step 3", r.startswith("Ticked step 2.")
      and tools.progress_line() == "Plan: 2 of 6 done. Next: step 3, check the total against the bank.", r)
check("a tick by 'step 2' again says so, doesn't fail", tools._tool_note_progress({"step": "step 2"})
      .startswith("Already ticked step 2"))
r = tools._tool_note_progress({"step": "called the bank about a fee"})
check("no match: kept as a note, outside the plan", r.startswith("Noted, outside the plan.")
      and tools.progress_line().endswith("Next: step 3, check the total against the bank. "
                                         "Done so far: called the bank about a fee."), tools.progress_line())
check("out-of-range number: says so, stores nothing, never an error", tools._tool_note_progress({"step": "9"})
      .startswith("Nothing ticked: my plan has steps 1 to 6."))
r = tools._tool_plan_task({"steps": ["ask Sam for the bank statement", "check the total against it",
                                     "email the summary to Sam"]})
check("replan keeps the two done steps", r == "Replanned. Plan: 2 of 5 done. Next: step 3, ask Sam for the bank statement.", r)
check("done steps and notes untouched", [s["text"] for s in tasks.listed()[0]["steps"] if s["done"]]
      == ["find the October invoices", "total them", "called the bank about a fee"])
report = tools.tasks_report()
check("/tasks prints the plan", "[x] 1. find the October invoices" in report
      and "[ ] 3. ask Sam for the bank statement" in report, report)
check("/tasks runs", loop._slash_command("/tasks") is None)
for k in (3, 4, 5):
    tools._tool_note_progress({"step": str(k)})
check("all done", tools.progress_line().startswith("Plan: all 5 steps done."), tools.progress_line())
# Five done steps: since #11 the first close asks for one look first.
check("a finished plan needs no reason (only the one look, #11)",
      tools._tool_set_task({"task": "", "result": "paid"}).startswith("Not cleared. Before I call"))
check("then it closes", tools._tool_set_task({"task": "", "result": "paid, it's in the bank app"})
      .startswith("Cleared"))

print("== check before done ==")
redirect()
tools._last_tool = None
tools._tool_set_task({"task": "sort the invoices into folders", "done_when": "every invoice is in a month folder"})
for i in range(6):
    tools._tool_note_progress({"step": f"moved batch {i}"})
r = tools._tool_set_task({"task": "", "result": "sorted"})
check("a six-step task: the first close asks for one look",
      r.startswith("Not cleared. Before I call 'sort the invoices into folders' done, I take one look to check: "
                   "every invoice is in a month folder.") and tools.get_task() == "sort the invoices into folders", r)
r = tools._tool_set_task({"task": "", "result": "sorted; listed the folders, all 12 months there"})
# #4's (PR #40) learn offer may follow: six steps and no skill read for it.
check("the second close goes through", r.split(" That took ")[0] == "Cleared. Nothing in progress."
      and tools.get_task() == "", r)
check("with his result as said", tasks.recent_done()[0]["result"] == "sorted; listed the folders, all 12 months there")

tools._tool_set_task({"task": "rename two files"})
tools._tool_note_progress({"step": "renamed a"})
tools._tool_note_progress({"step": "renamed b"})
check("a two-step task closes at once", tools._tool_set_task({"task": "", "result": "both renamed"})
      == "Cleared. Nothing in progress.")

real_send = tools._HANDLERS["send_email"]
tools._HANDLERS["send_email"] = lambda a: "Sent to sam@example.com."
tools._tool_set_task({"task": "email Sam the October total"})
for i in range(5):
    tools._tool_note_progress({"step": f"step {i}"})
tools.dispatch("send_email", {"to": "sam@example.com"})
tools._tool_note_progress({"step": "emailed Sam"})   # bookkeeping after it doesn't hide the proof
r = tools._tool_set_task({"task": "", "result": "Sam has the total"})
check("last step a successful send_email: closes at once",
      r.split(" That took ")[0] == "Cleared. Nothing in progress.", r)   # #4's learn offer may follow
check("the result says what was checked", tasks.recent_done()[0]["result"]
      == "Sam has the total Checked: Sent to sam@example.com.", tasks.recent_done()[0]["result"])

tools._HANDLERS["send_email"] = lambda a: "Not sent: no such address."
tools._tool_set_task({"task": "email Ann the total"})
for i in range(5):
    tools._tool_note_progress({"step": f"step {i}"})
tools.dispatch("send_email", {"to": "ann@example.com"})
check("a send that didn't go out proves nothing", tools._tool_set_task({"task": "", "result": "sent"})
      .startswith("Not cleared. Before I call"))
tools._HANDLERS["send_email"] = real_send
check("closed on the second try", tools._tool_set_task({"task": "", "result": "it never sent; told Ann"})
      .startswith("Cleared"))
tools._tool_set_task({"task": "back up the photos"})
for i in range(4):
    tools._tool_note_progress({"step": f"copied folder {i}"})
r = tools._tool_set_task({"task": ""})
check("a close without a result is refused by the store first", "say what came of it" in r, r)
check("so the check is still asked once", tools._tool_set_task({"task": "", "result": "backed up"})
      .startswith("Not cleared. Before I call 'back up the photos' done"))
check("and the next close goes through", tools._tool_set_task({"task": "", "result": "backed up, 4 folders on the drive"})
      .startswith("Cleared"))

tools._tool_add_task({"tasks": ["tidy the downloads folder"]})
for i in range(4):
    tools._tool_note_progress({"step": f"moved {i}"})
r = tools._tool_clear_tasks({"numbers": [1], "result": "tidy"})
check("clear_tasks asks too, and leaves it open", "Before I call 'tidy the downloads folder' done" in r
      and tools.get_task() == "tidy the downloads folder", r)
check("then clears", tools._tool_clear_tasks({"numbers": [1], "result": "listed it: 4 folders, no loose files"})
      == "Cleared 1. 0 left.")

print("== ask when stuck ==")
redirect()
check("no task: nothing to park", tools._tool_ask_friend({"question": "which one?"}).startswith("No task"))
tools._tool_set_task({"task": "pay the gas bill"})
check("empty question refused", tools._tool_ask_friend({"question": " "}).startswith("Nothing asked"))
r = tools._tool_ask_friend({"question": "Is it the March bill or the April one?"})
check("ask_friend sets waiting", r.startswith("Parked 'pay the gas bill' until my friend answers. I ask it now")
      and tasks.listed()[0]["status"] == "waiting" and tools.get_task() == "", r)
check("/tasks shows it", "[waiting on my friend]" in tools.tasks_report()
      and "asked: Is it the March bill or the April one?" in tools.tasks_report(), tools.tasks_report())
check("a waiting task isn't struck", tools.fail_task("pay the gas bill") is False and tasks.listed()[0]["fails"] == 0)
check("it survives a restart", (restart(), tasks.listed()[0]["waiting"])[1])
check("questions built in code", tools._question_from("tidy", "no progress")
      == "I've tried 'tidy' 3 times and I'm getting nowhere. What am I missing?"
      and tools._question_from("tidy", "move_items failed: DocsError: Tidy is not a folder")
      == "I couldn't move things 3 times on 'tidy': Tidy is not a folder. How should I go on?")

print("== a store from before plans gets the new columns ==")
d = redirect()
with sqlite3.connect(str(tasks.DB_PATH)) as c:
    c.executescript("""
        CREATE TABLE tasks (id INTEGER PRIMARY KEY, text TEXT NOT NULL, done_when TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'open', origin TEXT NOT NULL DEFAULT 'friend',
            fails INTEGER NOT NULL DEFAULT 0, blocked_reason TEXT NOT NULL DEFAULT '',
            result TEXT NOT NULL DEFAULT '', position REAL NOT NULL, created_at TEXT NOT NULL, closed_at TEXT);
        CREATE TABLE steps (task_id INTEGER NOT NULL, n INTEGER NOT NULL, text TEXT NOT NULL,
            done INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (task_id, n));
        INSERT INTO tasks (text, position, created_at) VALUES ('old job', 1, '2026-12-01T00:00:00+00:00');
        INSERT INTO steps (task_id, n, text, done) VALUES (1, 1, 'did a thing', 1);""")
restart()
t = tasks.listed()[0]
check("old steps read as notes", t["steps"] == [{"n": 1, "text": "did a thing", "done": 1, "planned": 0, "fails": 0}],
      t["steps"])

print("== the set_task memory is one row, gone when the task clears ==")
redirect()
rows: dict = {}


class _FakeMemory:   # never the real data/memory.db
    @staticmethod
    def store_hot(mem_id, content, score, metadata=None, embedding=None):
        rows[mem_id] = content

    @staticmethod
    def delete_hot(mem_id):
        rows.pop(mem_id, None)


real_memory, real_ok = getattr(tools, "memory", None), tools._MEMORY_OK
tools.memory, tools._MEMORY_OK = _FakeMemory, True
try:
    tools.dispatch("set_task", {"task": "first job"})
    tools.dispatch("set_task", {"task": "second job"})
    check("a new task replaces the old row, not beside it",
          list(rows) == [tools.TASK_MEMORY_ID] and "second job" in rows[tools.TASK_MEMORY_ID], rows)
    out = tools.dispatch("set_task", {"task": "", "result": "done"})
    check("clearing the task deletes its row", rows == {}, (out, rows))
    tools.dispatch("add_task", {"tasks": ["a", "b"]})
    check("add_task writes no memory rows (tasks.db is the record)", rows == {}, rows)
    tools.dispatch("clear_tasks", {"numbers": [1, 2]})
finally:
    tools.memory, tools._MEMORY_OK = real_memory, real_ok

print("== the real store ==")
check("data/tasks.db untouched", (REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None) == REAL_STAT)

print("all OK")
