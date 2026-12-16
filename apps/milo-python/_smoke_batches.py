"""Offline smoke for task rounds in loop._reply.

Fakes the LLM stream, TTS, announcements, and tool dispatch, so there's no
network, no audio, and no tool actually runs (set_task excepted - it only
touches the task store, redirected to a temp dir).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import loop
import tasks
import tools
import tempfile
import history
history.DB_PATH = Path(tempfile.mkdtemp()) / "history.db"   # sleep keeps session words
tasks.DB_PATH = Path(tempfile.mkdtemp()) / "tasks.db"   # never the real list


def fresh_list() -> None:
    """An empty task list: a new store file (the old tools._tasks.clear())."""
    tasks.DB_PATH = Path(tempfile.mkdtemp()) / "tasks.db"


def reopen() -> None:
    """Forget the bootstrapped store, as a restart would (the old _tasks_loaded = False)."""
    tasks._SCHEMA_READY.clear()


def listed() -> list[dict]:
    return tasks.listed()

# Never the real contact book (#9's group pick reads it) or memory store.
import contacts
import memory
_SANDBOX = Path(tempfile.mkdtemp(prefix="milo-batches-"))
contacts.DB_PATH = _SANDBOX / "contacts.db"
memory.SQLITE_PATH, memory.CHROMA_DIR = _SANDBOX / "memory.db", _SANDBOX / "chroma"

N, B = tools.MAX_TOOL_CALLS, loop.TASK_BATCHES


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


calls: list[dict] = []        # one per stream_chat call: messages + whether tools were offered
dispatched: list[str] = []
new_turns = [0]
patient_rounds: list[bool] = []   # the patient flag each round's new_turn got (#8)
# script(call_index, tools_offered) -> (tool name, args) for a tool pass
script = [lambda i, offered: ("check_time", {})]
dispatch_result = ["ok"]
on_dispatch = [lambda name: None]


def fake_stream_chat(messages, tools=None, max_tokens=512):
    i = len(calls)
    calls.append({"messages": [dict(m) for m in messages], "tools": tools is not None})
    step = script[0](i, True) if tools is not None else None
    if step is not None:
        name, args = step
        yield {"type": "tool_call_delta", "index": 0, "id": f"c{i}", "name": name,
               "arguments": json.dumps(args)}
        yield {"type": "finish", "reason": "tool_calls"}
    else:
        yield {"type": "content", "text": "Round done."}
        yield {"type": "finish", "reason": "stop"}


heard: list[str] = []   # everything "spoken", in order


def fake_speak(gen, spoken=None):
    for t in gen:
        heard.append(t)
        if spoken is not None:
            spoken.append(t)


def fake_dispatch(name, args):
    dispatched.append(name)
    on_dispatch[0](name)
    if name == "set_task":
        return tools._tool_set_task(json.loads(args or "{}"))
    if name == "ask_friend":
        return tools._tool_ask_friend(json.loads(args or "{}"))
    return dispatch_result[0]


def fake_new_turn(patient=False, should_stop=None):
    new_turns[0] += 1
    patient_rounds.append(patient)


loop.stream_chat = fake_stream_chat
loop.speak_streaming = fake_speak
stalls = [0]   # "Let me think..." plays as (stall, label); a label alone is one arg


def fake_announce(*a):
    if len(a) == 2:
        stalls[0] += 1


loop._play_announcements = fake_announce
tools.dispatch = fake_dispatch
loop.llm.new_turn = fake_new_turn


def reset(task: str = "") -> None:
    calls.clear()
    dispatched.clear()
    new_turns[0] = 0
    patient_rounds.clear()
    loop._history.clear()
    fresh_list()   # tasks persist now, so each case starts from an empty store
    tools.forget_asked()   # and no question asked aloud yet this "session"
    tools.set_task_text(task)
    loop.keys.interrupt.clear()
    loop._resumes, loop._resume_blocked = 0, False
    script[0] = lambda i, offered: ("check_time", {})
    dispatch_result[0] = "ok"
    on_dispatch[0] = lambda name: None


def fill_questions() -> list[int]:
    """MAX_OPEN_QUESTIONS waiting tasks at the end of the list, so a third strike
    falls back to a bare block (#12): the checks written for blocking still hold."""
    ids = [tasks.create(f"waiting job {i}") for i in range(tools.MAX_OPEN_QUESTIONS)]
    for i in ids:
        tasks.ask(i, "which one?")
    return ids


def text_calls() -> list[int]:
    return [i for i, c in enumerate(calls) if not c["tools"]]


print("== _next_batch ==")
check("no task stops", not loop._next_batch(1, "", 5, 0))
check("task with progress continues", loop._next_batch(1, "x", 5, 0))
check("last round stops", not loop._next_batch(B, "x", 5, 0))
check("all failed stops", not loop._next_batch(1, "x", 5, 5))

print("== full run ==")
reset("checking the time a lot")
loop._reply("check the time twenty times")
check("dispatches", len(dispatched) == B * N, len(dispatched))
check("stream calls", len(calls) == B * (N + 1), len(calls))
check("new_turn per round", new_turns[0] == B - 1, new_turns[0])
check("later rounds wait out rate limits", patient_rounds == [True] * (B - 1), patient_rounds)
check("one history pair", [m["role"] for m in loop._history] == ["user", "assistant"],
      loop._history)
check("all check-ins recorded", loop._history[1]["content"].count("Round done.") == B,
      loop._history[1]["content"])

print("== check-in nudge ==")
tc = text_calls()
check("first check-in nudged", calls[tc[0]]["messages"][-1]["content"] == loop.BATCH_CHECKIN_NUDGE)
check("last round not nudged", calls[tc[-1]]["messages"][-1]["content"] != loop.BATCH_CHECKIN_NUDGE)

print("== rebuilt list ==")
r2 = calls[tc[0] + 1]["messages"]
check("small list", len(r2) == 1 + 1 + 2, len(r2))   # system + transcript + note + nudge
check("carries the log", "What I did so far" in r2[-2]["content"], r2[-2])
# Round 2 of a job with no plan also asks for one (#10); every later round is the
# continue nudge alone.
check("ends with continue nudge (+ the plan nudge, round 2 only)",
      r2[-1]["content"] == loop.CONTINUE_NUDGE + " " + loop.PLAN_NUDGE, r2[-1]["content"])
r3 = calls[tc[1] + 1]["messages"]
check("round 3 ends with the continue nudge alone", r3[-1]["content"] == loop.CONTINUE_NUDGE)

print("== plan first: the round-2 nudge, exactly once ==")
first_of = [(r - 1) * (N + 1) for r in range(1, B + 1)]   # each round's first request
has_nudge = [any(loop.PLAN_NUDGE in str(m.get("content")) for m in calls[i]["messages"])
             for i in first_of]
check("round 2 carries it, no other round does", has_nudge == [False, True] + [False] * (B - 2), has_nudge)
check("no plan_task needed: the job ran every round anyway", len(dispatched) == B * N)
calls.clear()
loop._reply("check the time some more")   # same task, still no plan: the flag holds
check("not asked again on the same task", not any(loop.PLAN_NUDGE in str(m.get("content"))
                                                 for c in calls for m in c["messages"]))

print("== a quick request never sees the plan nudge ==")
reset("a quick job")
script[0] = lambda i, offered: ("check_time", {}) if i < 2 else None
loop._reply("what time is it, twice")
check("one round, no nudge", len(calls) == 3 and not any(
    loop.PLAN_NUDGE in str(m.get("content")) for c in calls for m in c["messages"]))

print("== a planned job isn't nudged; the check-in says where the plan is ==")
reset("sort the invoices")
tools._tool_plan_task({"steps": ["find the October invoices", "total them", "email Sam"]})
tools._tool_note_progress({"step": "1"})
script[0] = lambda i, offered: ("check_time", {}) if i < N + 2 else None
loop._reply("sort the invoices")
check("into round 2", new_turns[0] == 1, new_turns[0])
check("no plan nudge", not any(loop.PLAN_NUDGE in str(m.get("content")) for c in calls for m in c["messages"]))
tc = text_calls()
check("check-in carries the count", calls[tc[0]]["messages"][-1]["content"]
      == loop.BATCH_CHECKIN_NUDGE + " (My plan: 1 of 3 steps done.)", calls[tc[0]]["messages"][-1]["content"])
check("prompt shows the next step, not the list",
      "Plan: 1 of 3 done. Next: step 2, total them." in calls[0]["messages"][0]["content"]
      and "email Sam" not in calls[0]["messages"][0]["content"])

print("== a step that fails twice says so ==")
reset("sort the invoices")
tools._tool_plan_task({"steps": ["find the October invoices", "total them"]})
dispatch_result[0] = "Tool 'check_time' failed: boom"
script[0] = lambda i, offered: ("check_time", {}) if i < 2 else None
loop._reply("sort the invoices")
tool_msgs = [m["content"] for m in calls[2]["messages"] if m["role"] == "tool"]
check("first failure: no warning", "failed 2 times" not in tool_msgs[0], tool_msgs)
check("second failure: change the plan or ask", tool_msgs[1].endswith(
    "(Step 1 of my plan has failed 2 times. I don't try it again the same way: I change the plan "
    "with plan_task, or ask my friend with ask_friend.)"), tool_msgs[1])
first = len(calls)
script[0] = lambda i, offered: None
loop._resume_task()
check("the resume nudge says it too", calls[first]["messages"][-1]["content"]
      == loop.CONTINUE_NUDGE + " " + tools.stuck_line() and "Step 1" in tools.stuck_line(),
      calls[first]["messages"][-1]["content"])
tools._tool_plan_task({"steps": ["look in the Archive folder instead", "total them"]})
check("a new plan starts the count over", tools.stuck_line() == "")
dispatch_result[0] = "ok"

print("== no task -> one round ==")
reset()
script[0] = lambda i, offered: ("set_task", {"task": ""}) if i == 0 else ("check_time", {})
loop._reply("do a bunch of stuff")
# The bare set_task step is free (tools.FREE_TOOLS), so N work steps follow it.
check("one round", len(calls) == N + 2 and new_turns[0] == 0, (len(calls), new_turns[0]))
check("a bookkeeping-only step is free", loop._spends_budget(["set_task"], 0) is False
      and loop._spends_budget(["set_task", "web_search"], 0) is True)

print("== a short job gets no task ==")
reset()
script[0] = lambda i, offered: ("check_time", {}) if i < 2 else None   # 2 calls, then "done"
loop._reply("read the file and email it to me")
check("no task seeded", tools.get_task() == "" and len(dispatched) == 2, (tools.get_task(), dispatched))
check("nothing to resume", not loop._can_resume(tools.get_task(), 0, False))

print("== a job out of steps is seeded, then cleared when it finishes ==")
reset()
script[0] = lambda i, offered: ("check_time", {}) if i < N + 2 else None   # into round 2, then "done"
loop._reply("tidy the whole desktop")
check("went on to round 2", new_turns[0] == 1, new_turns[0])
check("seeded task cleared on finish", tools.get_task() == "" and loop._seeded_task == "",
      (tools.get_task(), loop._seeded_task))

print("== a seeded task survives the last round ==")
reset()
loop._reply("check the time forever")
check("kept for resume", tools.get_task() == "check the time forever", tools.get_task())
reset()

print("== his own task stays until he clears it ==")
reset("his own job")
script[0] = lambda i, offered: ("check_time", {}) if i < 2 else None
loop._reply("do it")
check("still set", tools.get_task() == "his own job")
reset()

print("== cleared mid-run ==")
reset("a job")
round2_first = N + 1
script[0] = lambda i, offered: (("set_task", {"task": "", "result": "job done"}) if i == round2_first
                                else ("check_time", {}))
loop._reply("do the job")
# Round 2's bare set_task step is free (tools.FREE_TOOLS): one extra call, same rounds.
check("stops after round 2", len(calls) == 2 * (N + 1) + 1 and new_turns[0] == 1,
      (len(calls), new_turns[0]))

print("== all failing ==")
reset("a doomed job")
dispatch_result[0] = "Tool 'check_time' failed: boom"
loop._reply("try it")
check("one round", len(calls) == N + 1 and new_turns[0] == 0, (len(calls), new_turns[0]))

print("== interrupt ==")
reset("a job")
on_dispatch[0] = lambda name: loop.keys.interrupt.set()
loop._reply("go")
check("stops at first dispatch", len(dispatched) == 1 and len(calls) == 1,
      (len(dispatched), len(calls)))
loop.keys.interrupt.clear()

print("== clear words clear ==")
for word in ("cleared", "Cleared.", "(cleared)", "done", "None", "task complete", ""):
    tools.set_task_text("a job")
    check(f"{word!r} clears", tools.set_task_text(word) == "" and tools.get_task() == "")
check("a real task stays", tools.set_task_text("clearing out the desktop") == "clearing out the desktop")
check("the tool won't clear without a result", tools._tool_set_task({"task": "cleared"}).startswith("Not cleared.")
      and tools.get_task() == "clearing out the desktop")
check("tool reply says cleared", tools._tool_set_task({"task": "cleared", "result": "desktop tidy"})
      == "Cleared. Nothing in progress.")

print("== _can_resume ==")
check("task resumes", loop._can_resume("x", 0, False))
check("no task sleeps", not loop._can_resume("", 0, False))
check("cap sleeps", not loop._can_resume("x", loop.MAX_RESUMES, False))
check("blocked sleeps", not loop._can_resume("x", 0, True))

# One tool call, then an answer: a short turn that leaves the task set.
def one_call(i, offered):
    return ("check_time", {}) if i % 2 == 0 else None

print("== resume folds into the last reply ==")
reset("a long job")
script[0] = one_call
stalls[0] = 0
loop._friend_turn("start the long job")
first = len(calls)
loop._resume_task()
check("resume nudge sent", calls[first]["messages"][-1]["content"] == loop.CONTINUE_NUDGE,
      calls[first]["messages"][-1])
check("still one history pair", [m["role"] for m in loop._history] == ["user", "assistant"],
      loop._history)
check("both replies kept", loop._history[1]["content"].count("Round done.") == 2,
      loop._history[1]["content"])
check("both trails kept", loop._history[1]["trail"].count("check_time") == 2,
      loop._history[1].get("trail"))
check("nudge never in history", all(loop.CONTINUE_NUDGE != m["content"] for m in loop._history))
check("counted", loop._resumes == 1 and not loop._resume_blocked,
      (loop._resumes, loop._resume_blocked))
check("no stall phrase on resume", stalls[0] == 1, stalls[0])
prior = calls[first]["messages"][-2]
check("resume carries the run's steps", prior["role"] == "assistant"
      and "What I did so far: check_time" in prior["content"], prior)

print("== friend speaking resets the budget ==")
loop._friend_turn("how's it going")
check("reset", loop._resumes == 0)

print("== resume with no progress stops resuming (questions full: blocked) ==")
reset("a long job")
fill_questions()
script[0] = lambda i, offered: None   # just talks
loop._resume_task()
check("a strike, not stopped yet", not loop._resume_blocked and listed()[0]["fails"] == 1)
for _ in range(tools.TASK_MAX_FAILS - 1):
    loop._resume_task()
check("blocked", loop._resume_blocked and listed()[0]["blocked"] and tools.get_task() == "")
check("with the reason", listed()[0]["blocked_reason"] == "no progress", listed()[0]["blocked_reason"])

print("== Space stops resuming ==")
reset("a long job")
on_dispatch[0] = lambda name: loop.keys.interrupt.set()
loop._friend_turn("go")
check("blocked after interrupt", loop._resume_blocked)

print("== task list ==")
reset()
check("add in order", tools._tool_add_task({"tasks": ["first", "second", "third"]}).endswith("first"))
check("first is current", tools.get_task() == "first")
check("listed", tools.tasks_line() == "My task list: 1. (current); 2. second; 3. third.", tools.tasks_line())
check("set_task on the same job doesn't add one", tools._tool_set_task({"task": "first"}) == "Noted: first"
      and len(listed()) == 3)
check("set_task on a new job puts it in front", tools._tool_set_task({"task": "side job"}) == "Noted: side job"
      and tools.get_task() == "side job" and [t["text"] for t in listed()] == ["side job", "first", "second", "third"])
check("the list waits behind it", tools.tasks_line() == "My task list: 1. (current); 2. first; 3. second; 4. third.",
      tools.tasks_line())
check("set_task rewords its own task", tools.set_task_text("side job, done properly") == "side job, done properly"
      and len(listed()) == 4)
check("clearing set_task falls back to the list", tools.set_task_text("") == "" and tools.get_task() == "first")
tools.set_task_text("ad hoc")
tools._tool_add_task({"tasks": []})
check("empty add keeps set_task", tools.get_task() == "ad hoc")
check("empty set_task without a result clears nothing", tools._tool_set_task({"task": ""}).startswith("Not cleared")
      and tools.get_task() == "ad hoc")
check("with one it does", tools._tool_set_task({"task": "", "result": "done ad hoc"}) == "Cleared. Next up: first"
      and tools.get_task() == "first")
check("empty clear_tasks clears nothing", tools._tool_clear_tasks({"numbers": []}).startswith("Say which")
      and len(listed()) == 3)
check("out-of-range clears nothing", tools._tool_clear_tasks({"numbers": [7]}).startswith("Say which"))
check("clear_tasks without a result clears nothing", tools._tool_clear_tasks({"numbers": [1]}).startswith("Nothing cleared")
      and len(listed()) == 3)
check("clear_tasks by number finishes it", tools._tool_clear_tasks({"numbers": [1], "result": "first done"})
      == "Cleared 1. 2 left." and tools.get_task() == "second")
check("saved", [r[0] for r in __import__("sqlite3").connect(str(tasks.DB_PATH)).execute(
    "SELECT text FROM tasks WHERE status <> 'done' ORDER BY position")] == ["second", "third"])
check("result kept on the done task", [r[0] for r in __import__("sqlite3").connect(str(tasks.DB_PATH)).execute(
    "SELECT result FROM tasks WHERE text = 'first'")] == ["first done"])
reopen()
check("reloads from disk", tools.get_task() == "second")
check("can't block by hand", "block_task" not in tools._HANDLERS)

print("== stuck resumes block a task (questions full) ==")
script[0] = lambda i, offered: None   # just talks: no progress
fillers = fill_questions()
for n in range(1, tools.TASK_MAX_FAILS + 1):
    loop._resumes, loop._resume_blocked = 0, False
    if n == tools.TASK_MAX_FAILS:   # a tool failed before the last strike (dispatch is faked here)
        tools._last_error = "check_files failed: DocsError: outside my documents folder"
    loop._resume_task()
    if n < tools.TASK_MAX_FAILS:
        check(f"strike {n} keeps him working, not blocked",
              not loop._resume_blocked and loop._resumes == 0
              and tools.get_task() == "second" and listed()[0]["fails"] == n)
check("blocked on the last strike", listed()[0]["blocked"])
check("the reason is what failed", listed()[0]["blocked_reason"].startswith("check_files failed"),
      listed()[0]["blocked_reason"])
check("moves on to the next", tools.get_task() == "third" and not loop._resume_blocked
      and loop._resumes == 0)
check("blocked shows in the list", "1. second (blocked)" in tools.tasks_line(), tools.tasks_line())
check("unblock shows why", tools._tool_unblock_task({"number": 1})
      == "Unblocked: second. It was blocked by: check_files failed: DocsError: outside my documents folder.")
check("unblocked is current again", tools.get_task() == "second" and listed()[0]["fails"] == 0
      and listed()[0]["blocked_reason"] == "")
check("unblock a non-blocked", "isn't blocked" in tools._tool_unblock_task({"number": 2}))
check("unblock out of range", tools._tool_unblock_task({"number": 9}).startswith("No task"))
tasks.finish(fillers)

print("== interrupted resume isn't a strike ==")
loop._resumes, loop._resume_blocked = 0, False
on_dispatch[0] = lambda name: loop.keys.interrupt.set()
script[0] = lambda i, offered: ("check_time", {})
loop._resume_task()
check("no strike", listed()[0]["fails"] == 0)
on_dispatch[0] = lambda name: None
loop.keys.interrupt.clear()

print("== a set_task task is struck like any other ==")
tools.set_task_text("ad hoc job")
script[0] = lambda i, offered: None
loop._resumes, loop._resume_blocked = 0, False
loop._resume_task()
check("strike on it, not on the list behind it", listed()[0]["text"] == "ad hoc job" and listed()[0]["fails"] == 1
      and all(t["fails"] == 0 for t in listed()[1:]))
tools.set_task_text("")
check("add_task leaves the current task current", tools.set_task_text("ad hoc") and
      tools._tool_add_task({"tasks": ["fourth"]}) == "Added 1. Working on: ad hoc"
      and [t["text"] for t in listed()][-1] == "fourth")
tasks.finish([listed()[-1]["id"]])   # take "fourth" back off
tools.set_task_text("")

print("== a resume turn's new task is Milo's own ==")
with tools.task_origin("milo"):
    tools._tool_add_task({"tasks": ["mine"]})
check("origin milo", listed()[-1]["origin"] == "milo" and listed()[0]["origin"] == "friend")
tasks.finish([listed()[-1]["id"]])

print("== mail turn parks the list ==")
token = tools.park_tasks("email from Will")
check("parked", tools.get_task() == "" and tools.tasks_line() != "")
check("set_task works as before", tools._tool_set_task({"task": "reply to Will"}) == "Noted: reply to Will")
check("the email task is the sender's", listed()[0]["origin"] == "email from Will")
check("clearing doesn't touch the list", tools.set_task_text("") == "" and len(listed()) == 2)
tools.unpark_tasks(token)
check("back", tools.get_task() == "second")
token = tools.park_tasks("email from Will")
tools._tool_set_task({"task": "find the invoice and reply to Will"})
tools.unpark_tasks(token)
check("an unfinished email task stays current", tools.get_task() == "find the invoice and reply to Will"
      and [t["text"] for t in listed()][1:] == ["second", "third"])
tools._tool_set_task({"task": "", "result": "sent Will the total"})
check("then the friend's is back", tools.get_task() == "second")

print("== clear_tasks ==")
check("by number", tools._tool_clear_tasks({"numbers": [2], "result": "done"}) == "Cleared 1. 1 left.")
check("last one", tools._tool_clear_tasks({"numbers": [1], "result": "done"}) == "Cleared 1. 0 left."
      and tools.get_task() == "")

print("== sleep keeps the task ==")
tools._tool_add_task({"tasks": ["keep me"]})
tools.set_task_text("ad hoc")
loop._history.clear()
loop._on_sleep_or_exit()
check("set_task task kept, list kept", tools.get_task() == "ad hoc"
      and [t["text"] for t in listed()] == ["ad hoc", "keep me"])
fresh_list()

print("== progress notes ==")
check("no task, nothing noted", tools._tool_note_progress({"step": "x"}).startswith("No task"))
tools._tool_add_task({"tasks": ["email three people", "tidy desktop"]})
check("empty step refused", tools._tool_note_progress({"step": " "}).startswith("Nothing noted"))
check("noted on the list task", "1 step done" in tools._tool_note_progress({"step": "sent to Ann"}))
tools._tool_note_progress({"step": "sent to Ann"})   # a repeat isn't stored twice
tools._tool_note_progress({"step": "sent to Bob"})
check("shown in the prompt", tools.progress_line() == "Done so far: sent to Ann; sent to Bob."
      and "Done so far: sent to Ann; sent to Bob." in loop._system_message(), tools.progress_line())
check("working", listed()[0]["status"] == "working")
reopen()
check("saved with the list", tools.progress_line() == "Done so far: sent to Ann; sent to Bob.")
tools._tool_clear_tasks({"numbers": [1], "result": "all three emailed"})
check("next task starts clean", tools.get_task() == "tidy desktop" and tools.progress_line() == "")
fresh_list()
tools.set_task_text("a job")
tools._tool_note_progress({"step": "made folder"})
check("set_task task notes", tools.progress_line() == "Done so far: made folder.")
token = tools.park_tasks("email from Ann")   # the mail turn
tools.unpark_tasks(token)
check("mail park keeps notes", tools.progress_line() == "Done so far: made folder.")
for i in range(tools.MAX_NOTES + 5):
    tools._tool_note_progress({"step": f"s{i}"})
done = listed()[0]["done"]
check("capped, newest kept", len(done) == tools.MAX_NOTES and done[-1] == f"s{tools.MAX_NOTES + 4}")
tools.set_task_text("")
check("clearing closes it, steps go with it", tools.get_task() == "" and tools.progress_line() == "")
tools.set_task_text("a job")
check("same task again starts clean", tools.progress_line() == "")
tools._tool_note_progress({"step": "y"})
loop._on_sleep_or_exit()
check("sleep keeps the steps", tools.progress_line() == "Done so far: y.")
check("done when shows with them", tools.set_task_text("a job", "the folder exists")
      and tools.progress_line() == "Done when: the folder exists. Done so far: y.", tools.progress_line())

print("== ask when stuck: ask_friend parks the job ==")
reset("find the budget file")
tools._tool_add_task({"tasks": ["water the plants"]})
script[0] = lambda i, offered: (("ask_friend", {"question": "Is the budget in Archive or in Taxes?"})
                                if i == 0 else None)
loop._friend_turn("find the budget")
t = listed()[0]
check("waiting, with the question", t["waiting"] and t["status"] == "waiting"
      and t["question"] == "Is the budget in Archive or in Taxes?", t)
check("waiting isn't failing: not blocked, no strike", not t["blocked"] and t["fails"] == 0)
check("the next task is current", tools.get_task() == "water the plants")
check("he listens before resuming", tools.take_just_asked() and not tools.take_just_asked())
check("the list shows the wait", "find the budget file (waiting: I asked my friend: "
      "Is the budget in Archive or in Taxes?)" in tools.tasks_line(), tools.tasks_line())
tasks.finish([listed()[1]["id"]])
check("only the waiting job left: nothing to resume, he sleeps normally",
      tools.get_task() == "" and not loop._can_resume(tools.get_task(), 0, False))

print("== the next thing his friend says is the answer ==")
first = len(calls)
script[0] = lambda i, offered: None
loop._friend_turn("It's in Taxes, under 2026.")
t = tasks.get(t["id"])
check("stored on the task", not t["waiting"] and t["answered"]["answer"] == "It's in Taxes, under 2026.", t)
check("the task is current again", tools.get_task() == "find the budget file")
check("he carries on with the answer in front of him",
      'I asked my friend: "Is the budget in Archive or in Taxes?" The answer: "It\'s in Taxes, under 2026."'
      in calls[first]["messages"][0]["content"], calls[first]["messages"][0]["content"][-300:])
loop._friend_turn("thanks")
check("only the next thing", tasks.get(t["id"])["answered"]["answer"] == "It's in Taxes, under 2026.")

print("== unanswered: his first line on the next wake ==")
reset("find the budget file")
script[0] = lambda i, offered: ("ask_friend", {"question": "Archive or Taxes?"}) if i == 0 else None
loop._friend_turn("find the budget")
loop._history.clear()
loop._on_sleep_or_exit()        # slept with no answer
heard.clear()
script[0] = lambda i, offered: None
loop._friend_turn("what's the weather")
check("he asks it first", heard[:1] == ["Archive or Taxes?"], heard)
check("what woke him isn't the answer", tools.get_task() == "" and listed()[0]["waiting"])
check("it's in what he said", loop._history[-1]["content"].startswith("Archive or Taxes? "), loop._history[-1])
heard.clear()
loop._friend_turn("Taxes")
check("the next thing is", listed()[0]["answered"]["answer"] == "Taxes"
      and tools.get_task() == "find the budget file" and "Archive or Taxes?" not in heard)

print("== the third strike parks it with a question ==")
reset("open the budget")
script[0] = lambda i, offered: None
for n in range(tools.TASK_MAX_FAILS):
    if n == tools.TASK_MAX_FAILS - 1:   # a tool failed before the last strike
        tools._last_error = "read_file failed: FileNotFoundError: Budget.xlsx"
    heard.clear()
    loop._resume_task()
t = listed()[0]
q = "I couldn't open the file 3 times on 'open the budget': Budget.xlsx. How should I go on?"
check("waiting with a question built from the failure, not a bare block",
      t["waiting"] and not t["blocked"] and t["question"] == q, t)
check("said aloud, since his friend is here", q in heard, heard)
check("nothing left to resume", loop._resume_blocked and tools.get_task() == "")
loop._friend_turn("It's on the desktop now.")
check("the answer restarts it", tools.get_task() == "open the budget"
      and listed()[0]["answered"]["answer"] == "It's on the desktop now.")

print("== a fourth open question is refused ==")
reset()
for i in range(tools.MAX_OPEN_QUESTIONS):
    tools.set_task_text(f"job {i}")
    check(f"question {i + 1} parks", tools._tool_ask_friend({"question": f"q{i}?"}).startswith("Parked"))
tools.set_task_text("job 3")
r = tools._tool_ask_friend({"question": "q3?"})
check("the fourth is refused, the task stays current", r.startswith("Not parked") and tools.get_task() == "job 3", r)
r = tools._tool_unblock_task({"number": 4})
check("unblock_task clears a wait", r == "Unparked: job 0. I'd asked: q0?" and tools.get_task() == "job 0", r)

print("== an email job asks its sender ==")
reset()
token = tools.park_tasks("email from Sam")
tools._tool_set_task({"task": "send Sam the invoice total"})
r = tools._tool_ask_friend({"question": "The March invoice or the April one?"})
check("by email, to Sam", "It came from Sam's email, so I reply to that email with send_email" in r, r)
check("not asked aloud", not tools.take_just_asked())
tools.unpark_tasks(token)
heard.clear()
script[0] = lambda i, offered: None
loop._friend_turn("hello")
check("his friend's words don't answer it, and it isn't raised to them",
      listed()[0]["waiting"] and "The March invoice or the April one?" not in heard)
first = len(calls)
loop._mail_turn({"contact": {"name": "Sam"}, "msg": {"from": "Sam", "from_email": "sam@example.com",
                                                    "subject": "Re: invoices", "body": "The April one."}})
t = listed()[0]
check("Sam's mail is the answer", t["answered"]["answer"] == "The April one." and not t["waiting"], t)
check("the mail turn works on that job", "Working on: send Sam the invoice total." in calls[first]["messages"][0]["content"]
      and "answers the question I asked Sam" in calls[first]["messages"][-1]["content"])

print("== long job keeps early facts (#5) ==")
summary_calls: list[list[dict]] = []


summary_kw: list[dict] = []


def fake_facts(messages, **kw):
    """Stands in for the summary request: pulls 'customer NNNN' out of the steps."""
    summary_calls.append([dict(m) for m in messages])
    summary_kw.append(kw)
    text = " ".join(m["content"] for m in messages)
    return {"facts": [f"The customer's id is {n}" for n in re.findall(r"customer (\d+)", text)][:1]}


def long_results(name):
    k = len(dispatched)
    dispatch_result[0] = ("Found customer 4412 in the CRM, open order count 3." if k == 1 else
                          f"Read page {k} of the report: " + "lorem ipsum dolor " * 12 + f"(page {k} ok)")


def round_first(r: int) -> list[dict]:
    return calls[(r - 1) * (N + 1)]["messages"]   # the first request of round r


def carried_note(msgs: list[dict]) -> str:
    return msgs[-2]["content"].split("\n(", 1)[1][:-1]   # "(...)" after the check-ins


loop.chat_once_json = fake_facts
reset("update the customer's records")
on_dispatch[0] = long_results
loop._friend_turn("go through the report and update the records")
r6 = round_first(6)
check("4412 still sent in round 6", any("4412" in (m.get("content") or "") for m in r6),
      carried_note(r6)[:300])
check("carried note under the cap", len(carried_note(r6)) <= loop.TASK_LOG_MAX_CHARS,
      len(carried_note(r6)))
last_note = carried_note(round_first(B))
check("still under the cap in the last round", len(last_note) <= loop.TASK_LOG_MAX_CHARS,
      len(last_note))
check("the newest step is kept word for word", f"(page {(B - 1) * N} ok)" in last_note,
      last_note[-200:])
check("summary is small: no system prompt, no tools",
      summary_calls and all(len(c) == 1 and c[0]["role"] == "user" for c in summary_calls),
      summary_calls[:1])
check("summary only at round boundaries", 0 < len(summary_calls) < B, len(summary_calls))
check("summary goes to the background model (#20)",
      summary_kw and all(k.get("background") is True for k in summary_kw), summary_kw[:1])
check("full job ran", len(dispatched) == B * N, len(dispatched))
check("facts never reach _history",
      all("customer's id" not in (m["content"] + m.get("trail", "")) for m in loop._history))
script[0] = lambda i, offered: ("check_time", {}) if i % 2 == 0 else None
before = len(calls)
loop._resume_task()
check("facts stick through a resume turn",
      any("4412" in (m.get("content") or "") for m in calls[before]["messages"]))
loop._friend_turn("something new")
check("a new request starts with no facts", loop._run_facts == [], loop._run_facts)

print("== summary failing falls back to the tail cut ==")


def failing_facts(messages, **kw):
    summary_calls.append(messages)
    raise RuntimeError("429 rate limited")


summary_calls.clear()
loop.chat_once_json = failing_facts
reset("update the customer's records")
on_dispatch[0] = long_results
loop._friend_turn("go through the report and update the records")
check("job carries on", len(dispatched) == B * N and len(calls) == B * (N + 1),
      (len(dispatched), len(calls)))
check("summary was tried", len(summary_calls) > 0)
last_note = carried_note(round_first(B))
check("tail cut under the cap", len(last_note) <= loop.TASK_LOG_MAX_CHARS
      and last_note.startswith("What I did so far: …"), last_note[:80])
check("no facts", loop._run_facts == [])

print("== compress_old on its own ==")
items = [f"item {i} " + "y" * 40 for i in range(20)]
facts, n = loop.compress_old(items, 300, ["Old fact"], lambda old: ["New fact", "old FACT"],
                             facts_max=100)
check("folds the oldest half", n == 10, n)
check("dedupes by lowercase, old first", facts == ["Old fact", "New fact"], facts)
check("fits: nothing folded", loop.compress_old(items[:2], 300, [], lambda old: ["x"]) == ([], 0))
check("failure: nothing folded",
      loop.compress_old(items, 300, ["a"], lambda old: 1 / 0) == (["a"], 0))
facts, _ = loop.compress_old(items, 300, [f"fact {i}" for i in range(30)],
                             lambda old: ["newest"], facts_max=60)
check("facts capped, oldest dropped", len("; ".join(facts)) <= 60 and facts[-1] == "newest", facts)

print("== trail keeps the end of a long result ==")
item = loop._trail_item("search_mail", "{}", "Searched 40 threads from the last week " + "x" * 200
                        + " and the invoice is INV-0093", False)
check("head kept", "Searched 40 threads" in item, item)
check("tail kept", "INV-0093" in item, item)
check("short result untouched", loop._trail_item("a", "{}", "ok", False) == "a() -> ok")

loop._history.clear()
loop._on_sleep_or_exit()
check("sleep forgets facts", loop._run_facts == [])

reset()
print("all OK")
