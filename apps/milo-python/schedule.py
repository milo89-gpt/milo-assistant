"""Milo's schedule: reminders and scheduled tasks that happen at a time.

Two kinds of entry, both rows in the ``schedule`` table of the task store
(``tasks.py``, ``data/tasks.db``):

- a **reminder** is only said aloud ("Reminder: call Mom");
- a **scheduled task** is announced in one line, then worked like any task,
  through the normal rounds and resume path and every rule they carry.

Modelled on ``mailwatch.py``: a daemon thread wakes every ``TICK_S`` seconds,
queues whatever has come due on ``inbox`` and sets ``arrived``, which ends a
capture between utterances (listen's ``soft_stop``). It never speaks or works
anything itself. The loop's main thread takes items through
``next_input(take_due=True)`` and calls ``claim`` before it says or does a
thing, so an entry cancelled in between is dropped, and none fires twice.
Meeting mode never takes from ``inbox``, so whatever comes due in a meeting
waits there until it ends.

**Times are stored in UTC and spoken in local time.** The model never writes a
timestamp: it passes the words his friend said ("tomorrow 9am"), and
``parse_when`` reads them in code from a small set of forms, refusing anything
else with an example rather than guessing. Repeats are worked out on the local
wall clock (``next_due``), so "every Monday 8am" stays at 8am across a
daylight-saving change, then stored back in UTC.

API for other code (the self-wake work in #7 builds on this; keep it small):

- ``add(kind, text, when, repeat="", origin="friend") -> dict``: parse and
  store one entry. ``kind`` is ``"reminder"`` or ``"task"``. Raises
  ``WhenError`` (a sentence for the model) on a time or repeat it can't read.
- ``upcoming() -> list[dict]``: pending entries, soonest first (``list_schedule``
  numbers them in this order).
- ``cancel(ids) -> int``: cancel pending entries by id.
- ``soonest() -> dict | None``: the next entry to come due.
- ``parse_when(text, now)`` / ``parse_repeat(text, due)`` / ``next_due(due,
  repeat, now)``: the pure time functions, ``now`` and ``due`` aware datetimes.

Each entry dict is the table row plus ``due_at`` (an aware UTC datetime).

Stdlib only; imports ``tasks`` and ``ui``, never ``loop`` or ``tools``.
"""
from __future__ import annotations

import calendar
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone, tzinfo
from queue import Queue
from typing import Any

import tasks
import ui

TICK_S = 20.0       # how often the schedule is checked
MISSED_MAX = 5      # at startup, entries missed while off are said up to this many
SNOOZE_MIN = 10     # "Milo, snooze that" moves the reminder this many minutes on

# The local timezone times are read and spoken in. None is the machine's own
# (with its daylight-saving rules); the smoke test pins a fixed one.
LOCAL_TZ: tzinfo | None = None

KINDS = ("reminder", "task", "self")   # "self": one of his own timers (selfwake.py, #7)

inbox: Queue[dict[str, Any]] = Queue()   # due entries, oldest first
arrived = threading.Event()              # set after every put, like mailwatch.arrived

_queued: set[tuple[int, str]] = set()    # (id, due) already on inbox, so a held one isn't re-queued
_lock = threading.Lock()
_started = False


class WhenError(ValueError):
    """A time or repeat the parser won't guess at. The message is for the
    model, so it says how to put it."""


WHEN_EXAMPLE = '"3pm", "tomorrow 9am", "in 20 minutes" or "Monday 8am"'
REPEAT_EXAMPLE = '"daily", "weekdays", "weekly on Monday" or "monthly on the 1st"'


def now() -> datetime:
    """The current time, aware UTC. The smoke test swaps this for a fake clock."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Local <-> UTC. Arithmetic happens on naive local wall-clock times.
# ---------------------------------------------------------------------------


def _local(dt: datetime) -> datetime:
    """Aware -> naive local wall-clock time."""
    return dt.astimezone(LOCAL_TZ).replace(tzinfo=None)


def _utc(local: datetime) -> datetime:
    """Naive local wall-clock time -> aware UTC."""
    if LOCAL_TZ is None:
        return local.astimezone(timezone.utc)   # Python reads a naive time as the machine's
    return local.replace(tzinfo=LOCAL_TZ).astimezone(timezone.utc)


def iso(dt: datetime) -> str:
    """The stored form: UTC ISO text with seconds, so text order is time order."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def from_iso(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Parsing what his friend said
# ---------------------------------------------------------------------------

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY_RE = r"(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day|nesday|rsday|urday|sday)?"
_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
    "fortyfive": 45, "fifty": 50, "sixty": 60, "ninety": 90,
}
_UNITS = {"minute": 1, "min": 1, "hour": 60, "hr": 60, "day": 1440, "week": 10080}
_NUM = r"(\d{1,4}|" + "|".join(sorted((re.escape(k) for k in _NUMBERS), key=len, reverse=True)) + r")"
_UNIT = r"(minute|min|hour|hr|day|week)s?"
_REL_RE = re.compile(rf"^in\s+(?:(half\s+an?\s+hour)|{_NUM}\s+{_UNIT}"
                     rf"(?:\s+and\s+(?:(a\s+half)|{_NUM}\s+{_UNIT}))?)$")
_TIME_RE = re.compile(r"\b(?:(noon|midday|midnight)|"
                      r"(\d{1,2}|" + "|".join(k for k in _NUMBERS if _NUMBERS[k] <= 12
                                               and k not in ("a", "an")) + r")"
                      r"(?::(\d{2}))?\s*(am|pm)|(\d{1,2}):(\d{2}))\b")
_DATE_RE = re.compile(r"\b(?:(today|tonight)|(tomorrow)|(next\s+)?" + _DAY_RE +
                      r"|(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)(?:\s+of\s+(?:the|this)\s+month)?)\b")
_FILLER_RE = re.compile(r"\b(?:at|on|by|o'?clock)\b")


def _norm(text: str) -> str:
    t = (text or "").lower().strip()
    t = re.sub(r"\b([ap])\.?\s?m\b\.?", r"\1m", t)     # a.m. / p.m. / a m -> am / pm
    t = re.sub(r"[,!?;]|\.(?!\d)", " ", t)
    return " ".join(t.split())


def _num(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBERS[word]


def _day_index(abbrev: str) -> int:
    return next(i for i, d in enumerate(_DAYS) if d.startswith(abbrev[:3]))


def parse_when(text: str, now_: datetime) -> datetime:
    """When something should happen, read from his friend's words. Returns an
    aware UTC datetime after `now_`, or raises WhenError.

    Forms: "in 20 minutes" / "in an hour" / "in 2 hours and 30 minutes";
    a time ("3pm", "3:30 pm", "15:00" or "08:00", "noon"), alone or with a day: "today",
    "tonight", "tomorrow", a weekday ("Monday", "next Monday"), or a date in this
    month ("the 15th"), in either order, "at" / "on" optional. A time alone that
    has passed today is tomorrow; a weekday is the coming one. A day with no
    time, an hour with no am/pm, or anything else is refused."""
    t = _norm(text)
    if not t:
        raise WhenError(f"Say when, like {WHEN_EXAMPLE}.")
    if t.endswith(" from now") and not t.startswith("in "):
        t = "in " + t[:-len(" from now")]          # "20 minutes from now"
    m = _REL_RE.match(t)
    if m:
        half, n1, u1, half2, n2, u2 = m.groups()
        minutes = 30 if half else _num(n1) * _UNITS[u1]
        if half2:
            minutes += _UNITS[u1] // 2
        elif n2:
            minutes += _num(n2) * _UNITS[u2]
        if minutes <= 0:
            raise WhenError(f"Say how long from now, like {WHEN_EXAMPLE}.")
        return (now_ + timedelta(minutes=minutes)).astimezone(timezone.utc).replace(microsecond=0)

    tm = list(_TIME_RE.finditer(t))
    dm = list(_DATE_RE.finditer(t))
    rest = _TIME_RE.sub(" ", t)
    rest = _DATE_RE.sub(" ", rest)
    rest = _FILLER_RE.sub(" ", rest).strip()
    if re.fullmatch(_NUM + r"(?::\d{2})?", rest) and not tm:
        raise WhenError(f"Say am or pm with \"{text}\", like \"tomorrow 9am\" or \"Monday 8pm\".")
    if rest or len(tm) > 1 or len(dm) > 1:
        raise WhenError(f"I can't read \"{text}\" as a time. Say it like {WHEN_EXAMPLE}.")
    if not tm:
        raise WhenError(f"Say a time too, like \"tomorrow 9am\" - \"{text}\" has no clock time.")
    word, hour, minute, ampm, h24, m24 = tm[0].groups()
    if word:
        h, mi = (0, 0) if word == "midnight" else (12, 0)
    elif h24 is not None:
        h, mi = int(h24), int(m24)
        if 1 <= h <= 12 and not h24.startswith("0"):    # "9:30" could be either
            raise WhenError(f"Say am or pm with \"{text}\", like \"tomorrow 9:30am\".")
    else:
        h, mi = _num(hour), int(minute or 0)
        if not 1 <= h <= 12:
            raise WhenError(f"\"{text}\" isn't a time on a 12-hour clock. Say it like {WHEN_EXAMPLE}.")
        h = h % 12 + (12 if ampm == "pm" else 0)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise WhenError(f"\"{text}\" isn't a real time. Say it like {WHEN_EXAMPLE}.")

    local_now = _local(now_)
    today = local_now.date()
    at = lambda d: datetime.combine(d, datetime.min.time()).replace(hour=h, minute=mi)  # noqa: E731
    if not dm:
        when = at(today)
        if _utc(when) <= now_:
            when = at(today + timedelta(days=1))
        return _utc(when)
    today_w, tomorrow_w, nxt, day_abbrev, dom = dm[0].groups()
    if today_w:
        when = at(today)
        if _utc(when) <= now_:
            raise WhenError(f"{_clock(h, mi)} today has already passed. Say \"tomorrow {_clock(h, mi)}\" "
                            "if that's what's meant.")
        return _utc(when)
    if tomorrow_w:
        return _utc(at(today + timedelta(days=1)))
    if day_abbrev:
        ahead = (_day_index(day_abbrev) - today.weekday()) % 7
        when = at(today + timedelta(days=ahead))
        if nxt and ahead == 0 or _utc(when) <= now_:
            when += timedelta(days=7)
        return _utc(when)
    day = int(dom)
    if not 1 <= day <= 31:
        raise WhenError(f"\"{text}\" isn't a date. Say it like {WHEN_EXAMPLE}.")
    y, mo = today.year, today.month
    for _ in range(13):
        if day <= calendar.monthrange(y, mo)[1]:
            when = at(date(y, mo, day))
            if _utc(when) > now_:
                return _utc(when)
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    raise WhenError(f"I can't read \"{text}\" as a time. Say it like {WHEN_EXAMPLE}.")


_REPEAT_NONE = {"", "none", "no", "once", "one time", "just once", "never", "no repeat", "false"}
_REPEAT_RE = re.compile(
    r"^(?:(?:every|each)\s+)?(?:"
    r"(day|daily|days|night|nightly)|"
    r"(weekdays?|workdays?|week\s*days?|working\s+days?|weekdays\s+only)|"
    r"(week|weekly)(?:\s+on\s+" + _DAY_RE + r")?|"
    r"" + _DAY_RE.replace("(", "(?P<wd>", 1) + r"s?|"
    r"(month|monthly)(?:\s+on\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th))?|"
    r"(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)(?:\s+of\s+(?:every|each|the)\s+month)?"
    r")$")


def parse_repeat(text: str, due: datetime) -> str:
    """The stored repeat for his friend's words, taking the weekday or date from
    `due` where the words don't say one: "" (once), "daily", "weekdays",
    "weekly:<0-6>" (Monday 0) or "monthly:<1-31>". Raises WhenError."""
    t = _norm(text)
    if t in _REPEAT_NONE:
        return ""
    m = _REPEAT_RE.match(t)
    if not m:
        raise WhenError(f"I can't read \"{text}\" as a repeat. Say {REPEAT_EXAMPLE}, or leave it out.")
    g = m.groups()
    daily, weekdays, weekly, weekly_day, wd, monthly, monthly_dom, dom = g
    local_due = _local(due)
    if daily:
        return "daily"
    if weekdays:
        return "weekdays"
    if weekly:
        return f"weekly:{_day_index(weekly_day) if weekly_day else local_due.weekday()}"
    if wd:
        return f"weekly:{_day_index(wd)}"
    day = int(monthly_dom or dom or 0) if (monthly_dom or dom) else local_due.day
    if not 1 <= day <= 31:
        raise WhenError(f"\"{text}\" isn't a day of the month. Say {REPEAT_EXAMPLE}.")
    return f"monthly:{day}"


def _matches(d: date, repeat: str) -> bool:
    kind, _, arg = repeat.partition(":")
    if kind == "daily":
        return True
    if kind == "weekdays":
        return d.weekday() < 5
    if kind == "weekly":
        return d.weekday() == int(arg)
    if kind == "monthly":
        return d.day == min(int(arg), calendar.monthrange(d.year, d.month)[1])
    raise ValueError(f"unknown repeat {repeat!r}")


def _first_on_or_after(d: date, repeat: str) -> date:
    """The first day from `d` on that the repeat lands on. A monthly date the
    month doesn't have (the 31st) lands on its last day."""
    kind, _, arg = repeat.partition(":")
    if kind == "monthly":
        target = min(int(arg), calendar.monthrange(d.year, d.month)[1])
        if d.day <= target:
            return d.replace(day=target)
        y, mo = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
        return date(y, mo, min(int(arg), calendar.monthrange(y, mo)[1]))
    for i in range(7):
        if _matches(d + timedelta(days=i), repeat):
            return d + timedelta(days=i)
    raise ValueError(f"repeat {repeat!r} never lands")


def align(due: datetime, repeat: str) -> datetime:
    """The first time on or after `due` that `repeat` allows, at due's clock
    time: "tomorrow 9am" with "every Monday" starts on the coming Monday."""
    if not repeat:
        return due
    local = _local(due)
    d = _first_on_or_after(local.date(), repeat)
    return _utc(datetime.combine(d, local.time()))


def next_due(due: datetime, repeat: str, now_: datetime) -> datetime | None:
    """The next time a repeating entry fires after it fired at `due`: the first
    occurrence after both `due` and `now_`, at due's local clock time. Missed
    occurrences (Milo was off for a week) are skipped, not fired one by one.
    None when it doesn't repeat."""
    if not repeat:
        return None
    local = _local(due)
    d = max(local.date() + timedelta(days=1), _local(now_).date())
    while True:
        d = _first_on_or_after(d, repeat)
        when = _utc(datetime.combine(d, local.time()))
        if when > now_ and when > due:
            return when
        d += timedelta(days=1)


# ---------------------------------------------------------------------------
# Saying times
# ---------------------------------------------------------------------------


def _clock(h: int, mi: int) -> str:
    """3 PM, 3:30 PM, noon, midnight. No strftime: %#I is Windows-only, %-I POSIX-only."""
    if (h, mi) == (12, 0):
        return "noon"
    if (h, mi) == (0, 0):
        return "midnight"
    return f"{h % 12 or 12}{f':{mi:02d}' if mi else ''} {'PM' if h >= 12 else 'AM'}"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def spoken_when(due: datetime, now_: datetime | None = None) -> str:
    """Local, for saying aloud: "today at 3 PM", "tomorrow at 9 AM", "Monday at
    8 AM" (this week), "Monday, December 28 at 8 AM"."""
    now_ = now_ or now()
    local, today = _local(due), _local(now_).date()
    clock = _clock(local.hour, local.minute)
    days = (local.date() - today).days
    if days == 0:
        day = "today"
    elif days == 1:
        day = "tomorrow"
    elif 1 < days < 7:
        day = _DAYS[local.weekday()].capitalize()
    else:
        day = f"{_DAYS[local.weekday()].capitalize()}, {calendar.month_name[local.month]} {local.day}"
    return f"{day} at {clock}"


def spoken_repeat(repeat: str) -> str:
    kind, _, arg = repeat.partition(":")
    if kind == "daily":
        return "every day"
    if kind == "weekdays":
        return "every weekday"
    if kind == "weekly":
        return f"every {_DAYS[int(arg)].capitalize()}"
    if kind == "monthly":
        return f"every month on the {_ordinal(int(arg))}"
    return ""


def describe(entry: dict[str, Any], now_: datetime | None = None) -> str:
    """One entry in a line: "Reminder tomorrow at 9 AM: call Mom" /
    "Task Monday at 8 AM, then every Monday: morning briefing"."""
    head = {"reminder": "Reminder", "self": "My own timer"}.get(entry["kind"], "Task")
    rep = spoken_repeat(entry.get("repeat") or "")
    when = spoken_when(_due_at(entry), now_)
    return f"{head} {when}{', then ' + rep if rep else ''}: {entry['text']}"


# ---------------------------------------------------------------------------
# The store, through tasks.py
# ---------------------------------------------------------------------------


def _due_at(entry: dict[str, Any]) -> datetime:
    return entry["due_at"] if "due_at" in entry else from_iso(entry["due"])


def _entry(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["due_at"] = from_iso(row["due"])
    return row


def add(kind: str, text: str, when: str, repeat: str = "",
        origin: str = "friend") -> dict[str, Any]:
    """Parse `when` and `repeat` (his friend's words) and store one entry.
    Returns it. Raises WhenError on anything it can't read."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    text = " ".join((text or "").split())
    if not text:
        raise WhenError("Say what it's for.")
    t = now()
    due = parse_when(when, t)
    rep = parse_repeat(repeat, due)
    due = align(due, rep)
    entry_id = tasks.schedule_add(kind, text, iso(due), rep, origin)
    return _entry(tasks.schedule_get(entry_id))


def add_at(kind: str, text: str, due: datetime, repeat: str = "",
           origin: str = "friend") -> dict[str, Any]:
    """Store one entry at a time code already worked out (a snooze, a self-wake)."""
    entry_id = tasks.schedule_add(kind, text, iso(due), repeat, origin)
    return _entry(tasks.schedule_get(entry_id))


def upcoming() -> list[dict[str, Any]]:
    return [_entry(r) for r in tasks.schedule_pending()]


def soonest() -> dict[str, Any] | None:
    rows = tasks.schedule_pending()
    return _entry(rows[0]) if rows else None


def cancel(ids: list[int]) -> int:
    return tasks.schedule_cancel(ids)


def snooze(entry: dict[str, Any], minutes: int = SNOOZE_MIN) -> dict[str, Any]:
    """Say this reminder again `minutes` from now: a one-off copy, so a
    repeating reminder keeps its own time."""
    return add_at("reminder", entry["text"], now().replace(microsecond=0)
                  + timedelta(minutes=minutes), "", entry.get("origin") or "friend")


# ---------------------------------------------------------------------------
# Firing
# ---------------------------------------------------------------------------


def claim(entry: dict[str, Any]) -> bool:
    """Fire `entry` in the store before it is said or worked: a repeat rolls on,
    a one-off is done. False means it was cancelled or already fired since it
    was queued, so the caller drops it."""
    with _lock:
        _queued.discard((entry["id"], entry["due"]))
    nxt = next_due(_due_at(entry), entry.get("repeat") or "", now())
    return tasks.schedule_claim(entry["id"], entry["due"], iso(nxt) if nxt else None)


def poll_once(at: datetime | None = None) -> int:
    """Queue every entry due by `at` (default now) that isn't queued already.
    Returns how many were queued."""
    rows = tasks.schedule_due(iso(at or now()))
    n = 0
    for row in rows:
        key = (row["id"], row["due"])
        with _lock:
            if key in _queued:
                continue
            _queued.add(key)
        inbox.put(_entry(row))
        arrived.set()   # after the put: see `arrived`
        n += 1
    return n


def take_missed(at: datetime | None = None) -> list[dict[str, Any]]:
    """At startup, before the thread runs: everything that came due while Milo
    wasn't running, oldest first, each claimed so a restart loop never says it
    again. The caller says them (up to MISSED_MAX). His own timers are left
    pending, so they come due on the thread as usual. A missed one-off scheduled
    task goes on the task list rather than starting by itself; a missed repeat
    just rolls on to its next time."""
    rows = tasks.schedule_due(iso(at or now()))
    missed = []
    for row in rows:
        if row["kind"] == "self":
            continue   # his own timer isn't said: it stays due, and the thread runs it quietly
        entry = _entry(row)
        if claim(entry):
            missed.append(entry)
            if entry["kind"] == "task" and not entry.get("repeat"):
                tid = tasks.create(entry["text"], origin=entry.get("origin") or "friend")
                tasks.schedule_link_task(entry["id"], tid)
    return missed


def drain() -> list[dict[str, Any]]:
    """Everything on `inbox` now, oldest first (after a meeting)."""
    out = []
    arrived.clear()
    while not inbox.empty():
        out.append(inbox.get_nowait())
    return out


def _run() -> None:
    while True:
        try:
            poll_once()
        except Exception as e:
            ui.warn_once("schedule", f"schedule check failed: {type(e).__name__}: {e} - still trying")
        time.sleep(TICK_S)


def start() -> bool:
    """Start checking on a daemon thread. Call take_missed first."""
    global _started
    if _started:
        return True
    _started = True
    threading.Thread(target=_run, name="schedule", daemon=True).start()
    return True
