"""Offline smoke for Milo's schedule: reminders and scheduled tasks (schedule.py,
the schedule table in tasks.py, the four tools, and the loop's delivery), and
his own timers and "needs you" email (selfwake.py, wake_me / tell_friend, the
quiet session; #7).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_schedule.py

No network, no LLM, no mic, no speaker. The clock is faked (schedule.now), the
local timezone is pinned (UTC-5, like Indianapolis in winter), tasks.DB_PATH,
docs.DOCS_DIR and the meeting folder go to a temp dir, and speaking, email and
the LLM turn are recorded instead of run. sessions.DB_PATH and the last-wake
stamp go to the temp dir too.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tasks

_TMP = Path(tempfile.mkdtemp(prefix="milo-schedule-smoke-"))
REAL_DB = tasks.DB_PATH
REAL_STAT = REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None
tasks.DB_PATH = _TMP / "tasks.db"

import docs      # noqa: E402
import loop      # noqa: E402
import mail      # noqa: E402
import schedule  # noqa: E402
import selfwake  # noqa: E402
import sessions  # noqa: E402
import tools     # noqa: E402

docs.DOCS_DIR = _TMP / "docs"
loop.MEETING_DIR = _TMP / "meetings"
REAL_SESSIONS = sessions.DB_PATH
REAL_SESSIONS_STAT = REAL_SESSIONS.stat().st_mtime_ns if REAL_SESSIONS.exists() else None
sessions.DB_PATH = _TMP / "sessions.db"
loop.LAST_WAKE_FILE = _TMP / "last_wake"
import history  # noqa: E402
history.DB_PATH = _TMP / "history.db"   # sleep indexes the session's words (#15)
loop._MEMORY_OK = False

UTC = timezone.utc
LOCAL = timezone(timedelta(hours=-5))
schedule.LOCAL_TZ = LOCAL
CLOCK = [datetime(2026, 12, 15, 15, 0, tzinfo=LOCAL).astimezone(UTC)]   # Tue Dec 15, 3 PM local
schedule.now = lambda: CLOCK[0]

FAILS = 0
PASSES = 0


def check(label: str, cond: bool, detail: object = "") -> None:
    global FAILS, PASSES
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if cond:
        PASSES += 1
    else:
        FAILS += 1


def local(y, mo, d, h, mi=0) -> datetime:
    return datetime(y, mo, d, h, mi, tzinfo=LOCAL)


def fresh() -> None:
    """An empty store and an empty queue."""
    tasks.DB_PATH = Path(tempfile.mkdtemp(dir=_TMP)) / "tasks.db"
    schedule.drain()
    schedule._queued.clear()


def set_clock(dt: datetime) -> None:
    CLOCK[0] = dt.astimezone(UTC)


# --------------------------------------------------------------------------- #
print("== parse_when: the listed forms ==")
now = local(2026, 12, 15, 15, 0)   # Tuesday 3 PM
cases = {
    "3pm": local(2026, 12, 16, 15),            # 3 PM has just come: tomorrow
    "4pm": local(2026, 12, 15, 16),
    "at 3:30 p.m.": local(2026, 12, 15, 15, 30),
    "tomorrow 9am": local(2026, 12, 16, 9),
    "9 AM tomorrow": local(2026, 12, 16, 9),
    "in 20 minutes": local(2026, 12, 15, 15, 20),
    "in an hour": local(2026, 12, 15, 16),
    "in twenty minutes": local(2026, 12, 15, 15, 20),
    "Monday 8am": local(2026, 12, 21, 8),
    "on Tuesday at 8am": local(2026, 12, 22, 8),   # today's 8 AM is gone: next week
    "noon": local(2026, 12, 16, 12),
    "15:45": local(2026, 12, 15, 15, 45),
}
for text, want in cases.items():
    try:
        got = schedule.parse_when(text, now.astimezone(UTC))
    except schedule.WhenError as e:
        got = e
    check(f"{text!r} -> {want:%a %b %d %H:%M}", got == want.astimezone(UTC), got)
check("returned in UTC", schedule.parse_when("tomorrow 9am", now).tzinfo == UTC)

print("== parse_when: unclear is refused with an example, never guessed ==")
for text in ("sometime later", "tomorrow", "Friday", "tomorrow at 9", "9:30", "later today",
             "today 2pm", "", "the day after tomorrow"):
    try:
        schedule.parse_when(text, now)
        check(f"{text!r} refused", False, "accepted")
    except schedule.WhenError as e:
        check(f"{text!r} refused", True)
        if text == "sometime later":
            check("refusal gives an example", '"tomorrow 9am"' in str(e), str(e))

print("== parse_repeat ==")
mon8 = local(2026, 12, 21, 8).astimezone(UTC)
for text, want in {"": "", "daily": "daily", "every weekday": "weekdays",
                   "weekly": "weekly:0", "weekly on Friday": "weekly:4", "every Monday": "weekly:0",
                   "monthly": "monthly:21", "monthly on the 31st": "monthly:31"}.items():
    check(f"{text!r} -> {want!r}", schedule.parse_repeat(text, mon8) == want,
          schedule.parse_repeat(text, mon8))
try:
    schedule.parse_repeat("now and then", mon8)
    check("'now and then' refused", False)
except schedule.WhenError:
    check("'now and then' refused", True)

print("== next_due ==")
due = local(2026, 12, 28, 8).astimezone(UTC)   # Monday Dec 28
check("weekly rolls across the month (and year) end",
      schedule.next_due(due, "weekly:0", due + timedelta(seconds=30)) == local(2027, 1, 4, 8).astimezone(UTC),
      schedule.next_due(due, "weekly:0", due + timedelta(seconds=30)))
jan31 = local(2027, 1, 31, 9).astimezone(UTC)
feb = schedule.next_due(jan31, "monthly:31", jan31)
check("monthly on the 31st lands on Feb 28", feb == local(2027, 2, 28, 9).astimezone(UTC), feb)
check("... and back on Mar 31", schedule.next_due(feb, "monthly:31", feb) == local(2027, 3, 31, 9).astimezone(UTC))
fri = local(2026, 12, 18, 7).astimezone(UTC)
check("weekdays skip the weekend", schedule.next_due(fri, "weekdays", fri) == local(2026, 12, 21, 7).astimezone(UTC))
week_later = local(2026, 12, 22, 12).astimezone(UTC)
check("missed days are skipped, not fired one by one",
      schedule.next_due(local(2026, 12, 15, 9).astimezone(UTC), "daily", week_later)
      == local(2026, 12, 23, 9).astimezone(UTC))
check("no repeat: None", schedule.next_due(due, "", due) is None)
try:
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("America/Indiana/Indianapolis")
except Exception:
    tz = None
if tz is not None:
    schedule.LOCAL_TZ = tz
    before = datetime(2027, 3, 8, 8, tzinfo=tz).astimezone(UTC)   # Monday before DST starts
    after = schedule.next_due(before, "weekly:0", before)
    check("weekly 8 AM stays 8 AM local across the DST change",
          after.astimezone(tz).hour == 8 and after - before == timedelta(days=7, hours=-1), after)
    schedule.LOCAL_TZ = LOCAL
else:
    print("  (no tz database here: DST check skipped)")

print("== stored in UTC, spoken in local ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
e = schedule.add("reminder", "call Mom", "tomorrow 9am")
row = tasks.schedule_get(e["id"])
check("due stored as UTC text", row["due"] == "2026-12-16T14:00:00+00:00", row["due"])
check("spoken local", schedule.spoken_when(e["due_at"]) == "tomorrow at 9 AM",
      schedule.spoken_when(e["due_at"]))
e2 = schedule.add("task", "do the morning briefing", "tomorrow 8am", "every Monday")
check("repeat aligns the first time to its day",
      e2["due_at"] == local(2026, 12, 21, 8).astimezone(UTC) and e2["repeat"] == "weekly:0", e2["due"])
check("soonest is the reminder", schedule.soonest()["id"] == e["id"])

print("== a reminder due in the past is queued once ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
e = schedule.add("reminder", "stretch", "in 5 minutes")
check("not due yet: nothing queued", schedule.poll_once() == 0 and schedule.inbox.empty())
set_clock(local(2026, 12, 15, 15, 10))
check("due: queued", schedule.poll_once() == 1 and schedule.arrived.is_set())
check("still waiting (as in a meeting): not queued again", schedule.poll_once() == 0
      and schedule.inbox.qsize() == 1)
item = schedule.inbox.get_nowait()
check("claimed once", schedule.claim(item))
check("a second claim is refused", not schedule.claim(item))
check("done: never queued again", schedule.poll_once() == 0
      and tasks.schedule_get(e["id"])["status"] == "done")
schedule.arrived.clear()

print("== a repeat rolls on when it fires ==")
fresh()
set_clock(local(2026, 12, 28, 7, 59))
e = schedule.add("reminder", "standup", "8am", "every Monday")
set_clock(local(2026, 12, 28, 8, 0, ))
schedule.poll_once()
item = schedule.inbox.get_nowait()
schedule.claim(item)
row = tasks.schedule_get(e["id"])
check("next Monday, across the month end", schedule.from_iso(row["due"]) == local(2027, 1, 4, 8).astimezone(UTC)
      and row["status"] == "pending" and row["fired"] == 1, row)
schedule.arrived.clear()

print("== a cancelled entry that was already queued is dropped ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
e = schedule.add("reminder", "feed the cat", "in 1 minute")
set_clock(local(2026, 12, 15, 15, 2))
schedule.poll_once()
schedule.cancel([e["id"]])
check("claim refuses a cancelled one", not schedule.claim(schedule.inbox.get_nowait()))
schedule.arrived.clear()

# --------------------------------------------------------------------------- #
# Loop side: speaking, the LLM turn and email are recorded, not run.
SAID: list[str] = []
PLAYED: list[object] = []
REPLIES: list[str] = []
SENT: list[tuple] = []
IN_MEETING = [False]
SAID_IN_MEETING: list[str] = []


def fake_speak(gen, spoken=None):
    for t in gen:
        SAID.append(t)
        if IN_MEETING[0]:
            SAID_IN_MEETING.append(t)


def fake_play(*audios):
    PLAYED.extend(a for a in audios if a is not None)
    if IN_MEETING[0] and loop._REMINDER_AUDIO in audios:
        SAID_IN_MEETING.append("Reminder.")


PATIENT_REPLIES: list[bool] = []


def fake_reply(text, *, resume=False, patient=False):
    REPLIES.append(text)
    PATIENT_REPLIES.append(patient)
    return None


loop.speak_streaming = fake_speak
loop._play_announcements = fake_play
loop.reply = fake_reply
loop._REMINDER_AUDIO = "<Reminder. audio>"
mail.send = lambda to, subject, body, *a, **k: SENT.append((to, subject, body))

print("== tools: remind, list_schedule, cancel_schedule ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
out = tools.dispatch("remind", {"what": "call Mom", "when": "tomorrow 9am"})
check("remind sets it and says the local time", out.startswith("Reminder set for tomorrow at 9 AM: call Mom"), out)
out = tools.dispatch("remind", {"what": "call Mom", "when": "sometime later"})
check("unclear time refused with an example", out.startswith("Not scheduled.") and "tomorrow 9am" in out, out)
out = tools.dispatch("schedule_task", {"task": "do the morning briefing", "when": "Monday 8am",
                                       "repeat": "weekly"})
check("schedule_task with a repeat", "then every Monday" in out, out)
out = tools.dispatch("list_schedule", {})
check("list_schedule numbers them, soonest first",
      out.startswith("1. Reminder tomorrow at 9 AM: call Mom") and "\n2. Task Monday at 8 AM, then every Monday"
      in out, out)
out = tools.dispatch("cancel_schedule", {"numbers": [1]})
check("cancel by number", out.startswith("Cancelled 1: call Mom") and len(schedule.upcoming()) == 1, out)
out = tools.dispatch("cancel_schedule", {"numbers": [9]})
check("a bad number cancels nothing", out.startswith("Say which") and len(schedule.upcoming()) == 1, out)

print("== only his friend schedules ==")
with tools.mail_turn():
    out = tools.dispatch("remind", {"what": "pay Bob", "when": "in 10 minutes"})
    check("remind refused inside a mail turn", out.startswith("Not scheduled: only my friend"), out)
    out = tools.dispatch("schedule_task", {"task": "wire money", "when": "in 10 minutes"})
    check("schedule_task refused inside a mail turn", out.startswith("Not scheduled: only my friend"), out)
check("nothing was added", len(schedule.upcoming()) == 1)
tid = tasks.create("answer Bob's email", origin="email from Bob", front=True)
out = tools.dispatch("remind", {"what": "pay Bob", "when": "in 10 minutes"})
check("refused while resuming a task an email started", out.startswith("Not scheduled"), out)
tasks.finish([tid])
out = tools.dispatch("remind", {"what": "stretch", "when": "in 10 minutes"})
check("his friend's ask works again after", out.startswith("Reminder set"), out)
check("the mail-turn flag is off again", not tools._in_mail_turn)

print("== next_input: due items come between utterances ==")
seen = {}


def fake_capture(**kw):
    seen.update(kw)
    return "hello"


real_capture = loop.capture_and_transcribe
loop.capture_and_transcribe = fake_capture
fresh()
set_clock(local(2026, 12, 15, 15, 0))
schedule.add("reminder", "stretch", "in 1 minute")
set_clock(local(2026, 12, 15, 15, 1))
schedule.poll_once()
check("the consent path never takes due items", loop.next_input() == ("voice", "hello", False))
check("... and listens without a soft_stop", seen["soft_stop"] is None)
kind, item, _ = loop.next_input(take_mail=True, take_due=True)
check("main takes it as 'due'", kind == "due" and item["text"] == "stretch")
check("arrived cleared", not schedule.arrived.is_set())
loop.next_input(take_due=True)
check("due alone: soft_stop is schedule.arrived", seen["soft_stop"] is schedule.arrived)
loop.next_input(take_mail=True, take_due=True)
schedule.arrived.set()
check("both: either event ends a capture", seen["soft_stop"].is_set())
schedule.arrived.clear()
loop.next_input(take_mail=True)
check("mail alone: unchanged", seen["soft_stop"] is loop.mailwatch.arrived)
loop.capture_and_transcribe = real_capture

print("== asleep: a due reminder is said, no chime ==")
SAID.clear(), PLAYED.clear()
loop._due_turn(item)
check("'Reminder.' then its words", PLAYED == ["<Reminder. audio>"] and SAID == ["stretch"], (PLAYED, SAID))
check("no wake chime played", not any(a in loop._WAKE_AUDIO for a in PLAYED if a) if loop._WAKE_AUDIO else True)
check("it's in the conversation", loop._history[-1] == {"role": "assistant", "content": "Reminder: stretch"})
SAID.clear()
loop._due_turn(item)
check("the same occurrence isn't said twice", SAID == [])

print("== snooze ==")
SAID.clear()
set_clock(local(2026, 12, 15, 15, 2))
check("'snooze that' heard", bool(loop.SNOOZE_RE.search("Milo, snooze that")))
check("snoozed", loop._snooze_last())
up = schedule.upcoming()
check(f"back in {schedule.SNOOZE_MIN} minutes", len(up) == 1 and up[0]["text"] == "stretch"
      and up[0]["due_at"] == CLOCK[0] + timedelta(minutes=schedule.SNOOZE_MIN), up)
check("says when", SAID and "3:12 PM" in SAID[-1], SAID)
check("nothing left to snooze", not loop._snooze_last())

print("== a due scheduled task is announced, then worked ==")
fresh()
SAID.clear(), REPLIES.clear()
set_clock(local(2026, 12, 21, 7, 59))
e = schedule.add("task", "do the morning briefing", "8am", "weekdays")
set_clock(local(2026, 12, 21, 8, 0))
schedule.poll_once()
loop._due_turn(schedule.inbox.get_nowait())
check("announced in one line", SAID == ["Scheduled task: do the morning briefing. Starting now."], SAID)
check("it's the current task", tools.get_task() == "do the morning briefing", tools.get_task())
check("one working turn started with the scheduled nudge",
      len(REPLIES) == 1 and "do the morning briefing" in REPLIES[0] and "schedule" in REPLIES[0])
check("the scheduled job's turn is patient (#8)", PATIENT_REPLIES[-1:] == [True], PATIENT_REPLIES)
check("the repeat rolled to tomorrow", schedule.soonest()["due_at"] == local(2026, 12, 22, 8).astimezone(UTC))
check("an unfinished one carries on through the resume path",
      loop._can_resume(tools.get_task(), loop._resumes, False))
schedule.arrived.clear()

print("== meeting: held, then said and emailed after 'Meeting ended' ==")
fresh()
SAID.clear(), SENT.clear(), SAID_IN_MEETING.clear(), REPLIES.clear()
set_clock(local(2026, 12, 15, 14, 0))
schedule.add("reminder", "call the bank", "2:10pm")
lines = iter(["we went over the budget", "and the hiring plan", "Milo stop meeting"])


def meeting_capture(**kw):
    # Twenty minutes pass each utterance; the watcher ticks as it would.
    set_clock(CLOCK[0] + timedelta(minutes=20))
    schedule.poll_once()
    return next(lines)


loop.capture_and_transcribe = meeting_capture
loop._summarize_minute = lambda seg, prior=None: "[2:20 PM]\nKey Ideas: budget\nDecisions Made: None\nQ&A: None"
loop._summarize_meeting = lambda minutes, transcript="": {"topics": ["Budget"], "action_items": []}
loop._write_report = lambda minutes, transcript: ""
real_play = fake_play


def meeting_play(*audios):
    # MEETING_START plays as the meeting begins, MEETING_END as it ends.
    if "<start>" in audios:
        IN_MEETING[0] = True
    if "<end>" in audios:
        IN_MEETING[0] = False
    real_play(*audios)


loop._play_announcements = meeting_play
loop._MEETING_START_AUDIO, loop._MEETING_END_AUDIO = "<start>", "<end>"
loop.run_meeting_mode()
loop._play_announcements = fake_play
check("nothing said during the meeting", SAID_IN_MEETING == [], SAID_IN_MEETING)
check("said after it ended", SAID == ["call the bank"], SAID)
held = [s for s in SENT if s[1] == "Reminders held during the meeting"]
check("the held list emailed to the meeting address",
      len(held) == 1 and held[0][0] == mail.friend_address() and "call the bank" in held[0][2], SENT)
check("no scheduled work started in the meeting", REPLIES == [])
check("done in the store", tasks.schedule_pending() == [])

print("== a scheduled task due in a meeting waits for the main loop ==")
fresh()
SAID.clear(), SENT.clear(), SAID_IN_MEETING.clear(), REPLIES.clear()
set_clock(local(2026, 12, 15, 14, 0))
schedule.add("task", "tidy the desktop", "2:10pm")
lines = iter(["notes", "Milo stop meeting"])
loop._play_announcements = meeting_play
loop.run_meeting_mode()
loop._play_announcements = fake_play
check("not worked in or right after the meeting", REPLIES == [])
check("back on the queue for the main loop", schedule.inbox.qsize() == 1 and schedule.arrived.is_set())
check("listed in the email as starting now", SENT and "tidy the desktop (scheduled task" in SENT[-1][2], SENT)
loop.capture_and_transcribe = real_capture
schedule.drain()

print("== missed while off: said once, oldest first, capped ==")
fresh()
SAID.clear()
set_clock(local(2026, 12, 10, 8, 0))
for i in range(7):
    schedule.add("reminder", f"thing {i}", f"in {i + 1} hours")
schedule.add("task", "back up photos", "in 30 minutes")
schedule.add("reminder", "water plants", "9am", "daily")
schedule.add("reminder", "not yet", "in 10 days")
set_clock(local(2026, 12, 15, 15, 0))   # Milo was off for five days
loop._announce_missed()
check("one line said", len(SAID) == 1, SAID)
said = SAID[0] if SAID else ""
check("oldest first", said.startswith(loop.MISSED_SAID_TEXT + " Scheduled task, now on my list: back up photos. "
                                      "Reminder: thing 0"), said)
check(f"capped at {schedule.MISSED_MAX} with 'and N more'", said.endswith("And 4 more."), said)
check("a missed one-off task went on the list", any(t["text"] == "back up photos" for t in tasks.listed()))
daily = next(e for e in schedule.upcoming() if e["text"] == "water plants")
check("a missed daily repeat rolled to its next time, once",
      daily["due_at"] == local(2026, 12, 16, 9).astimezone(UTC) and tasks.schedule_get(daily["id"])["fired"] == 1)
check("the future one is untouched", any(e["text"] == "not yet" for e in schedule.upcoming()))
SAID.clear()
loop._announce_missed()
check("a restart doesn't say them again", SAID == [])

print("== /schedule ==")
shown = []
real_result = loop.ui.result
loop.ui.result = lambda text, **kw: shown.append(text)
check("/schedule is a command, not a wake", loop._slash_command("/schedule") is None)
loop.ui.result = real_result
check("prints what's coming", any("not yet" in t for t in shown), shown)


# --------------------------------------------------------------------------- #
# #7: his own timer (wake_me), the quiet session, the "needs you" email.
import counters  # noqa: E402
import json      # noqa: E402
import os        # noqa: E402
import sqlite3   # noqa: E402
import skills    # noqa: E402

FRIEND = mail.friend_address()

print("== wake_me: a reason or a task, and the leash ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
out = tools.dispatch("wake_me", {"when": "in 30 minutes", "why": ""})
check("no task and no reason: refused", out.startswith("Not set: say why"), out)
check("... nothing stored", selfwake.upcoming() == [])
out = tools.dispatch("wake_me", {"when": "in 30 minutes", "why": "check for the invoice reply"})
check("with a reason: set, local time said", out == "My own timer is set for today at 3:30 PM: "
      "check for the invoice reply.", out)
out = tools.dispatch("list_schedule", {})
check("in the same list, marked as his", "My own timer today at 3:30 PM: check for the invoice reply"
      in out, out)
out = tools.dispatch("wake_me", {"when": "in 5 minutes", "why": "too soon"})
check(f"closer than {selfwake.SELF_WAKE_MIN_GAP_MIN} minutes from now: refused",
      out.startswith("Not set: my own timer has to be at least"), out)
out = tools.dispatch("wake_me", {"when": "3:35pm", "why": "too close"})
check("within the gap of another timer: refused", out.startswith("Not set: I already have a timer at"), out)
out = tools.dispatch("wake_me", {"when": "sometime later", "why": "vague"})
check("a time it can't read: refused with an example", out.startswith("Not set.") and "tomorrow 9am" in out, out)
for when in ("3:50pm",) + tuple(f"in {h} hours" for h in range(1, 9)):   # 3:50, 4 PM .. 11 PM
    out = tools.dispatch("wake_me", {"when": when, "why": f"look at {when}"})
    check(f"timer at {when} set", out.startswith("My own timer is set"), out)
check(f"{selfwake.SELF_WAKES_PER_DAY} on the day", len(selfwake.upcoming()) == selfwake.SELF_WAKES_PER_DAY)
out = tools.dispatch("wake_me", {"when": "11:30pm", "why": "one too many"})
check("the eleventh in a day: refused", out.startswith(f"Not set: I already have "
      f"{selfwake.SELF_WAKES_PER_DAY} of my own timers that day"), out)
out = tools.dispatch("wake_me", {"when": "tomorrow 9am", "why": "new day"})
check("the next day has its own ten", out.startswith("My own timer is set for tomorrow at 9 AM"), out)
tid = tasks.create("chase the Acme invoice")
out = tools.dispatch("wake_me", {"when": "tomorrow 10am", "why": "", "task_number": 1})
e = next(e for e in selfwake.upcoming() if e["text"] == "chase the Acme invoice")
check("a task number alone is reason enough, and the timer is tied to it",
      out.endswith("chase the Acme invoice.") and e["task_id"] == tid, (out, e))
out = tools.dispatch("wake_me", {"when": "tomorrow 11am", "why": "x", "task_number": 7})
check("a task number that isn't there: refused", out.startswith("Not set: no task 7"), out)
check("wake_me / tell_friend wired: schema, handler, label",
      all(n in tools._HANDLERS and n in loop.TOOL_LABEL_TEXTS
          and any(t["function"]["name"] == n for t in tools.TOOLS_SCHEMA)
          for n in ("wake_me", "tell_friend")))

print("== a schedule table from before #7 takes the 'self' kind in place ==")
old_db = Path(tempfile.mkdtemp(dir=_TMP)) / "tasks.db"
conn = sqlite3.connect(old_db)
conn.executescript(tasks._SCHEDULE_SCHEMA.replace(", 'self'", ""))
conn.execute("INSERT INTO schedule (kind, text, due, created_at) VALUES "
             "('reminder', 'old one', '2026-12-20T14:00:00+00:00', '2026-12-01T00:00:00+00:00')")
conn.commit()
conn.close()
tasks.DB_PATH = old_db
try:
    new_id = tasks.schedule_add("self", "after", "2026-12-21T14:00:00+00:00", "", "milo")
    check("a self row goes in", tasks.schedule_get(new_id)["kind"] == "self")
    check("the old row is kept", [r["text"] for r in tasks.schedule_pending()] == ["old one", "after"])
except sqlite3.Error as err:
    check("a self row goes in", False, err)

print("== missed while off: his own timer isn't said, it stays due ==")
fresh()
SAID.clear()
set_clock(local(2026, 12, 15, 15, 0))
selfwake.set_timer("in 30 minutes", "look again")
set_clock(local(2026, 12, 15, 18, 0))
loop._announce_missed()
check("nothing said at startup", SAID == [], SAID)
check("still pending, so the thread runs it quietly", len(selfwake.upcoming()) == 1
      and schedule.poll_once() == 1)
schedule.drain()

# A quiet session, as main() runs one: _mark_wake, _due_turn, then sleep.
OUTS: list[str] = []
DURING: list[tuple] = []
SCRIPT: list = []


QUIET_STATE: list[tuple] = []   # (llm.PATIENT, tools.friend_present) during the turn
REPLY_CTX: list = []            # #18's reply context for his friend during the turn


def scripted_reply(text, *, resume=False, patient=False):
    REPLIES.append(text)
    counters.bump(counters.TURNS)
    DURING.append((loop._silent, selfwake.quiet(), tools.get_task()))
    QUIET_STATE.append((loop.llm.PATIENT, tools.friend_present))
    REPLY_CTX.append(tools.reply_context_for(FRIEND))
    for step in SCRIPT:
        OUTS.append(step())
    if tools._sleep_requested:
        tools._sleep_requested = False
        return "sleep"
    return None


def run_quiet(entry):
    """main(): a due self entry while asleep."""
    loop._mark_wake("own_timer", why=entry["text"])
    loop._begin_quiet()
    go = loop._due_turn(entry)
    loop._on_sleep_or_exit()
    return go


loop.reply = scripted_reply
print("== a quiet session: no chime, nothing said, one timer, one email ==")
fresh()
SAID.clear(), PLAYED.clear(), SENT.clear(), REPLIES.clear(), OUTS.clear(), DURING.clear()
set_clock(local(2026, 12, 15, 15, 0))
tid = tasks.create("chase the Acme invoice")
tasks.create("tidy the desktop", front=True)
selfwake.set_timer("in 30 minutes", "check for the Acme reply", tasks.get(tid))
set_clock(local(2026, 12, 15, 15, 31))
schedule.poll_once()
entry = schedule.inbox.get_nowait()
schedule.arrived.clear()
SCRIPT[:] = [
    lambda: tools.dispatch("wake_me", {"when": "in 1 hour", "why": "look again"}),
    lambda: tools.dispatch("wake_me", {"when": "in 2 hours", "why": "and again"}),
    lambda: tools.dispatch("send_email", {"to": "stranger@example.com", "subject": "hi",
                                          "body": "hello", "confirmed": True}),
    lambda: tools.dispatch("tell_friend", {"kind": "needs", "subject": "which invoice to pay",
                                           "did": "Found two invoices from Acme",
                                           "need": "to know which one to pay",
                                           "next": "pay it once you say"}),
    lambda: tools.dispatch("tell_friend", {"kind": "done", "subject": "again", "did": "x",
                                           "next": "y"}),
]
was_silent = loop._silent
go = run_quiet(entry)
check("one turn, off the self-wake nudge", len(REPLIES) == 1 and REPLIES[0].startswith(
      "(My own timer: check for the Acme reply. Nobody is here."), REPLIES)
check("silent and quiet for the whole turn", DURING and DURING[0][:2] == (True, True), DURING)
check("the task the timer is for is current", DURING and DURING[0][2] == "chase the Acme invoice", DURING)
check("no chime, nothing said by code", PLAYED == [] and SAID == [], (PLAYED, SAID))
check("voice back after, as it was", loop._silent == was_silent and not selfwake.quiet())
check("patient, and nobody present, during the quiet turn (#8, #12)",
      QUIET_STATE[-1:] == [(True, False)], QUIET_STATE)
check("both back after", (loop.llm.PATIENT, tools.friend_present) == (False, True))
check("first timer of the session set", OUTS[0].startswith("My own timer is set"), OUTS[0])
check("a second timer in one quiet session: refused", OUTS[1].startswith("Not set: I've already set one"), OUTS[1])
check("email to anyone else: refused", OUTS[2].startswith("Not sent: nobody is here"), OUTS[2])
check("tell_friend sends, then stops", OUTS[3].startswith("Emailed my friend") and go == "sleep", (OUTS[3], go))
check("a second email in the session: refused", OUTS[4].startswith("Not sent: I've already emailed"), OUTS[4])
check("exactly one email, to his friend's address", len(SENT) == 1 and SENT[0][0] == FRIEND, SENT)
subj, body = (SENT[0][1], SENT[0][2]) if SENT else ("", "")
check("subject: 'Milo needs you: ...' with the task id",
      subj == f"Milo needs you: which invoice to pay [task {tid}]", subj)
check("body: what I did, what I need, what I'll do next",
      "What I did:\nFound two invoices from Acme" in body and "What I need:\nto know which one to pay"
      in body and "What I'll do next:\npay it once you say" in body, body)
t = tasks.get(tid)
check("the task waits on his friend", t["status"] == "blocked"
      and t["blocked_reason"].startswith("waiting on my friend"), t)
row = sessions.recent(1)
check("logged as a session: my own timer, with the why",
      row and row[0]["trigger"] == "own_timer"
      and row[0]["summary"].startswith("My timer was for: check for the Acme reply."), row)

print("== next friend wake: his first line is what's waiting ==")
SAID.clear()
loop._friend_back()
check("'While you were away I ... and I need ...'",
      SAID == ["While you were away I found two invoices from Acme, and I need to know which one "
               "to pay."], SAID)
check("it's in the conversation", loop._history[-1]["content"] == (SAID[0] if SAID else None))
check("the waiting task is picked back up, in front",
      tasks.get(tid)["status"] == "open" and tools.get_task() == "chase the Acme invoice", tools.get_task())
SAID.clear()
loop._friend_back()
check("said once", SAID == [], SAID)
loop._on_sleep_or_exit()

print("== an emailed answer picks the waiting task back up ==")
SENT.clear(), REPLIES.clear(), SAID.clear(), DURING.clear()
SCRIPT[:] = []
set_clock(local(2026, 12, 15, 16, 0))
selfwake.begin_quiet()
selfwake.tell("needs", "which invoice to pay", "found two invoices", "to know which one", "pay it",
              tasks.get(tid))
selfwake.end_quiet()
SENT.clear()
reply_msg = {"from_email": FRIEND.upper(), "from": "Will",
             "subject": f"Re: Milo needs you: which invoice to pay [task {tid}]",
             "body": "Pay the March one."}
check("matched to its task", (selfwake.answered_task(reply_msg) or {}).get("id") == tid)
check("no tag: not an answer", selfwake.answered_task({**reply_msg, "subject": "Re: lunch"}) is None)
check("someone else: not an answer",
      selfwake.answered_task({**reply_msg, "from_email": "bob@example.com"}) is None)
loop._mark_wake("email")
loop._mail_turn({"contact": {"name": "Will"}, "msg": reply_msg})
check("not announced, nothing said", SAID == [] and PLAYED == [], SAID)
check("one turn with the answer, not the contact-mail nudge",
      len(REPLIES) == 1 and "Pay the March one." in REPLIES[0] and "chase the Acme invoice" in REPLIES[0]
      and "An email just arrived" not in REPLIES[0], REPLIES)
check("worked quietly, on that task", DURING and DURING[0] == (True, True, "chase the Acme invoice"), DURING)
check("no longer waiting", tasks.get(tid)["status"] == "open" and selfwake.waiting() == [])
check("a send_email to his friend in that turn threads under the answer (#18)",
      REPLY_CTX and (REPLY_CTX[-1] or {}).get("subject") == reply_msg["subject"], REPLY_CTX[-1:])
check("... and only in that turn", tools.reply_context_for(FRIEND) is None)
loop._on_sleep_or_exit()
check("nothing more emailed", SENT == [], SENT)
print("== an emailed answer also answers an ask_friend question (#12 x #7) ==")
SENT.clear(), REPLIES.clear(), DURING.clear()
qid = tasks.create("book the van", front=True)
loop._begin_quiet()
asked = tools.dispatch("ask_friend", {"question": "Which day suits you?"})
check("in a quiet session ask_friend parks for later, not 'out loud'",
      "out loud" not in asked and "when they're next here" in asked, asked)
check("parked", tasks.get(qid)["status"] != "done"
      and any(t["id"] == qid and t["waiting"] for t in tools._load_tasks()))
loop._end_quiet(send=False)
ans = {"from_email": FRIEND, "from": "Will", "subject": f"Re: Milo needs you: day [task {qid}]",
       "body": "Thursday."}
loop._mark_wake("email")
loop._mail_turn({"contact": {"name": "Will"}, "msg": ans})
check("the question is answered, so the task is current for the turn",
      DURING and DURING[-1][2] == "book the van", DURING)
check("no longer waiting", not any(t["id"] == qid and t["waiting"] for t in tools._load_tasks()))
loop._on_sleep_or_exit()

os.environ["FRIEND_EMAIL"] = "friend@example.com"
try:
    import contacts   # noqa: E402
    import mailwatch  # noqa: E402
    contacts.DB_PATH = _TMP / "contacts.db"
    mailwatch._last_reply.clear()
    tagged = {"from_email": "friend@example.com", "subject": f"Re: x [task {tid}]", "body": "ok"}
    check("FRIEND_EMAIL in .env moves the address", mail.friend_address() == "friend@example.com")
    check("mailwatch lets his friend's answer through, even if not a contact",
          mailwatch._check(tagged, 0.0) is not None)
    mailwatch._last_reply.clear()
    check("... but not his friend's other mail from a non-contact",
          mailwatch._check({**tagged, "subject": "lunch?"}, 0.0) is None)
finally:
    del os.environ["FRIEND_EMAIL"]

print("== an unapproved script in a quiet session waits, and becomes the email ==")
fresh()
SAID.clear(), SENT.clear(), REPLIES.clear(), OUTS.clear()
set_clock(local(2026, 12, 15, 15, 0))
tid = tasks.create("back up the photos", front=True)
selfwake.set_timer("in 20 minutes", "run the backup", tasks.get(tid))
set_clock(local(2026, 12, 15, 15, 21))
schedule.poll_once()
entry = schedule.inbox.get_nowait()
schedule.arrived.clear()
DENIED = []


class _Pending:
    skill, script, key = "backup", "run-backup.py", "backup/run-backup.py"


real_pending, real_deny = skills.pending_approval, skills.deny
skills.pending_approval = lambda skill, script: _Pending()
skills.deny = lambda p, why: DENIED.append(why)
SCRIPT[:] = [lambda: loop._confirm_script(json.dumps({"skill": "backup", "script": "run-backup.py"}))]
try:
    run_quiet(entry)
finally:
    skills.pending_approval, skills.deny = real_pending, real_deny
check("not asked aloud, not waited on", SAID == [] and DENIED == ["no-answer"], (SAID, DENIED))
check("the refusal says it waits for his friend", OUTS and OUTS[0].startswith("Nobody is here to okay"), OUTS)
check("the session ends with exactly one email, to his friend",
      len(SENT) == 1 and SENT[0][0] == FRIEND and SENT[0][1].startswith("Milo needs you: your okay")
      and SENT[0][1].endswith(f"[task {tid}]"), SENT)
check("the task waits on his friend", tasks.get(tid)["status"] == "blocked")

print("== the daily email cap, and friend-only ==")
fresh()
set_clock(local(2026, 12, 15, 15, 0))
try:
    selfwake.tell("done", "x", "did it", "", "nothing", None)
    check("outside a quiet session: refused (his friend is here)", False)
except selfwake.Refused as err:
    check("outside a quiet session: refused (his friend is here)", "my friend is here" in str(err), err)
for _ in range(selfwake.NEED_EMAILS_PER_DAY):
    selfwake._count_sent()
selfwake.begin_quiet()
SENT.clear()
try:
    selfwake.tell("done", "x", "did it", "", "nothing", None)
    check(f"the {selfwake.NEED_EMAILS_PER_DAY + 1}th email in a day: refused", False)
except selfwake.Refused as err:
    check(f"the {selfwake.NEED_EMAILS_PER_DAY + 1}th email in a day: refused",
          f"{selfwake.NEED_EMAILS_PER_DAY} times today" in str(err) and SENT == [], err)
selfwake.end_quiet()
set_clock(local(2026, 12, 16, 9, 0))
check("a new day starts the count again", selfwake.sent_today() == 0)

print("== quiet hours ==")
for (h, mi), want in {(23, 0): True, (6, 59): True, (7, 0): False, (15, 0): False, (22, 0): True}.items():
    check(f"{h:02d}:{mi:02d} quiet: {want}", selfwake.in_quiet_hours(local(2026, 12, 15, h, mi)) == want)

print("== a self-wake due in a meeting waits until it ends ==")
fresh()
SAID.clear(), SENT.clear(), SAID_IN_MEETING.clear(), REPLIES.clear()
set_clock(local(2026, 12, 15, 14, 0))
selfwake.set_timer("2:10pm", "check the build")
lines = iter(["notes", "Milo stop meeting"])
loop.capture_and_transcribe = meeting_capture
loop._play_announcements = meeting_play
loop.run_meeting_mode()
loop._play_announcements = fake_play
loop.capture_and_transcribe = real_capture
check("not worked in the meeting", REPLIES == [] and SAID_IN_MEETING == [], (REPLIES, SAID_IN_MEETING))
check("back on the queue for after", schedule.inbox.qsize() == 1 and schedule.arrived.is_set()
      and schedule.inbox.queue[0]["kind"] == "self")
check("not in his friend's held-reminders email", not any("check the build" in s[2] for s in SENT), SENT)
schedule.drain()

print("== his friend stays in charge: cancel your timers, /timers ==")
fresh()
SAID.clear()
set_clock(local(2026, 12, 15, 15, 0))
selfwake.set_timer("in 30 minutes", "one")
selfwake.set_timer("in 1 hour", "two")
schedule.add("reminder", "call Mom", "5pm")
check("'Milo, cancel your timers' heard", bool(loop.CANCEL_TIMERS_RE.search("Milo, cancel your timers")))
check("... not 'cancel my reminder'", not loop.CANCEL_TIMERS_RE.search("cancel my reminder"))
shown = []
loop.ui.result = lambda text, **kw: shown.append(text)
check("/timers is a command, not a wake", loop._slash_command("/timers") is None)
loop.ui.result = real_result
check("/timers lists only his own", len(shown) == 2 and all(t.startswith("My own timer") for t in shown), shown)
loop._cancel_timers()
check("cancelled, and said so", SAID == ["Okay, I cancelled 2 of my timers."], SAID)
check("his friend's reminder stays", [e["text"] for e in schedule.upcoming()] == ["call Mom"])
selfwake.set_timer("in 2 hours", "three")
loop._slash_command("/timers cancel")
check("/timers cancel", selfwake.upcoming() == [])

print("== real store untouched ==")
check("data/tasks.db not written", (REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None) == REAL_STAT)
check("data/sessions.db not written",
      (REAL_SESSIONS.stat().st_mtime_ns if REAL_SESSIONS.exists() else None) == REAL_SESSIONS_STAT)

shutil.rmtree(_TMP, ignore_errors=True)
print(f"\n{PASSES} passed, {FAILS} failed")
sys.exit(1 if FAILS else 0)
