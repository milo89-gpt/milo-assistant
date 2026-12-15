"""Offline smoke for Milo's schedule: reminders and scheduled tasks (schedule.py,
the schedule table in tasks.py, the four tools, and the loop's delivery).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_schedule.py

No network, no LLM, no mic, no speaker. The clock is faked (schedule.now), the
local timezone is pinned (UTC-5, like Indianapolis in winter), tasks.DB_PATH,
docs.DOCS_DIR and the meeting folder go to a temp dir, and speaking, email and
the LLM turn are recorded instead of run.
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
import tools     # noqa: E402

docs.DOCS_DIR = _TMP / "docs"
loop.MEETING_DIR = _TMP / "meetings"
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


def fake_reply(text, *, resume=False):
    REPLIES.append(text)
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
      len(held) == 1 and held[0][0] == loop.MEETING_EMAIL_TO and "call the bank" in held[0][2], SENT)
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

print("== real store untouched ==")
check("data/tasks.db not written", (REAL_DB.stat().st_mtime_ns if REAL_DB.exists() else None) == REAL_STAT)

shutil.rmtree(_TMP, ignore_errors=True)
print(f"\n{PASSES} passed, {FAILS} failed")
sys.exit(1 if FAILS else 0)
