"""Milo's own timers and his "needs you" email (#7).

**His own timer.** ``set_timer`` (the ``wake_me`` tool) puts a row on the
schedule from #3 with ``kind = "self"``: the same table, the same thread, the
same queue, and it shows in ``list_schedule`` marked as his. There is no second
timer system. When it comes due, ``loop`` runs a **quiet session**: no chime,
replies printed but never spoken, logged as a session (#6) with the trigger
``own_timer`` and the timer's reason. A meeting holds it like a reminder.

**The leash, in code.** The model ignores prompt-only rules, so every limit is
checked here and refused with a sentence that says why:

- at most ``SELF_WAKES_PER_DAY`` timers on one day, at least
  ``SELF_WAKE_MIN_GAP_MIN`` minutes from now and from each other;
- at most one new timer in a quiet session;
- a timer needs a reason or an open task;
- ``tell`` (the ``tell_friend`` tool) works only in a quiet session, once per
  session, at most ``NEED_EMAILS_PER_DAY`` a day (needs and done count
  together), and only ever to ``mail.friend_address()``: the model never gives
  the address.

**What's waiting.** Every email ``tell`` sends is also kept (``meta`` row
``friend_waiting`` in the task store), so the next time his friend wakes him his
first line is what's waiting (``take_waiting_line``). A "needs" email blocks its
task ("waiting on my friend: ..."). The answer picks it back up: a reply to the
email (its subject carries ``[task N]``; ``answered_task``) or saying the
waiting line in person unblocks it.

**Code-noticed needs.** In a quiet session nobody can okay a script and a stuck
task has nobody to ask, so ``loop`` notes those (``note_need``). If the session
ends without an email, ``end_quiet`` sends one "needs you" email for them.

**Quiet hours.** Between ``QUIET_FROM`` and ``QUIET_TO`` any wake he starts
himself is a quiet session; anything for his friend goes by email only.

Quiet-session state belongs to the loop's main thread; tool handlers read it
from their dispatch thread while the main thread waits on them.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, time, timedelta
from typing import Any

import mail
import schedule
import tasks
import ui

SELF_WAKES_PER_DAY = 10      # his own timers on one day
SELF_WAKE_MIN_GAP_MIN = 10   # minutes from now, and between two of his timers
NEED_EMAILS_PER_DAY = 5      # "Milo needs you" and "Milo finished" together
QUIET_FROM = time(22, 0)     # 10 PM ...
QUIET_TO = time(7, 0)        # ... to 7 AM: he may work, never speaks
WAITING_SHOWN = 3            # items said in the waiting line before "and N more"

KIND = "self"
KINDS = ("needs", "done")
SUBJECTS = {"needs": "Milo needs you", "done": "Milo finished"}
TASK_TAG_RE = re.compile(r"\[task (\d+)\]", re.IGNORECASE)

_WAITING_KEY = "friend_waiting"   # tasks meta: JSON list of waiting items
_SENT_KEY = "friend_emails"       # tasks meta: {"day": "YYYY-MM-DD", "n": sent that day}


class Refused(ValueError):
    """A timer or email the leash refuses. The message is for the model."""


# ---------------------------------------------------------------------------
# Quiet session state
# ---------------------------------------------------------------------------

_quiet = False
_timers_set = 0                       # timers set in this quiet session
_emailed = False                      # tell sent its one email this session
_needs: list[tuple[str, int | None]] = []   # (what he needs, task id) noticed by code


def begin_quiet() -> None:
    """A quiet session starts (or carries on: a second wake inside one keeps it)."""
    global _quiet, _timers_set, _emailed
    if not _quiet:
        _quiet, _timers_set, _emailed = True, 0, False
        _needs.clear()


def quiet() -> bool:
    return _quiet


def stopped() -> bool:
    """The session has emailed his friend: it's over, he sleeps."""
    return _quiet and _emailed


def note_need(what: str, task_id: int | None = None) -> None:
    """Something only his friend can give (an okay, help with a stuck task),
    noticed by code in a quiet session. Kept for the end of the session."""
    what = " ".join((what or "").split())
    if _quiet and what and (what, task_id) not in _needs:
        _needs.append((what, task_id))


def end_quiet(send: bool = True) -> str:
    """End the quiet session. With `send` (nobody came), code-noticed needs that
    no email covered go out as one "needs you" email; without it (his friend took
    over) they are kept for the waiting line. Returns what happened, for the log."""
    global _quiet
    if not _quiet:
        return ""
    needs, done = list(_needs), _emailed
    _quiet = False
    _needs.clear()
    if not needs or done:
        return ""
    task_id = next((t for _, t in needs if t is not None), None)
    task = tasks.get(task_id) if task_id is not None else None
    need = "; ".join(n for n, _ in needs)
    did = f"worked on {task['text']}" if task else "worked on my own"
    if not send:
        _keep_waiting("needs", did, need, task_id)
        if task_id is not None:
            tasks.wait_on_friend(task_id, need)
        return "kept for the waiting line"
    try:
        return _send("needs", need, did, need, "I'll pick it back up when you answer.",
                     task)
    except Refused as e:
        _keep_waiting("needs", did, need, task_id)   # over the cap: said in person instead
        return str(e)


def in_quiet_hours(at: datetime | None = None) -> bool:
    t = schedule._local(at or schedule.now()).time()
    if QUIET_FROM <= QUIET_TO:
        return QUIET_FROM <= t < QUIET_TO
    return t >= QUIET_FROM or t < QUIET_TO


# ---------------------------------------------------------------------------
# His own timer
# ---------------------------------------------------------------------------


def set_timer(when: str, why: str, task: dict[str, Any] | None = None) -> dict[str, Any]:
    """wake_me: a timer for himself at `when` (his words, read by
    schedule.parse_when), for `why` or the open `task`. Returns the entry.
    Raises Refused (or schedule.WhenError) with the reason."""
    global _timers_set
    why = " ".join((why or "").split())
    if not why and task is None:
        raise Refused("Not set: say why - name an open task (task_number) or give a reason.")
    why = why or task["text"]
    if _quiet and _timers_set >= 1:
        raise Refused("Not set: I've already set one timer this time I woke. One is enough; "
                      "I'll set the next one then.")
    now = schedule.now()
    due = schedule.parse_when(when, now)
    gap = timedelta(minutes=SELF_WAKE_MIN_GAP_MIN)
    if due - now < gap:
        raise Refused(f"Not set: my own timer has to be at least {SELF_WAKE_MIN_GAP_MIN} "
                      f"minutes out. Say \"in {SELF_WAKE_MIN_GAP_MIN} minutes\" or later.")
    mine = tasks.schedule_of_kind(KIND)
    day = schedule._local(due).date()
    if sum(schedule._local(schedule.from_iso(r["due"])).date() == day for r in mine) \
            >= SELF_WAKES_PER_DAY:
        raise Refused(f"Not set: I already have {SELF_WAKES_PER_DAY} of my own timers that "
                      "day, which is my limit.")
    near = next((r for r in mine if abs(schedule.from_iso(r["due"]) - due) < gap), None)
    if near is not None:
        raise Refused(f"Not set: I already have a timer at "
                      f"{schedule.spoken_when(schedule.from_iso(near['due']), now)}, and mine "
                      f"have to be {SELF_WAKE_MIN_GAP_MIN} minutes apart.")
    entry = schedule.add_at(KIND, why, due, "", origin="milo")
    if task is not None:
        tasks.schedule_link_task(entry["id"], task["id"])
        entry["task_id"] = task["id"]
    if _quiet:
        _timers_set += 1
    return entry


def upcoming() -> list[dict[str, Any]]:
    """His own timers still to come, soonest first."""
    return [e for e in schedule.upcoming() if e["kind"] == KIND]


def cancel_all() -> int:
    """"Milo, cancel your timers" / "/timers cancel". Returns how many."""
    return schedule.cancel([e["id"] for e in upcoming()])


# ---------------------------------------------------------------------------
# The "needs you" email
# ---------------------------------------------------------------------------


def _today() -> str:
    return schedule._local(schedule.now()).date().isoformat()


def sent_today() -> int:
    try:
        v = json.loads(tasks.get_meta(_SENT_KEY) or "{}")
    except ValueError:
        return 0
    return int(v.get("n") or 0) if v.get("day") == _today() else 0


def _count_sent() -> None:
    tasks.set_meta(_SENT_KEY, json.dumps({"day": _today(), "n": sent_today() + 1}))


def subject_for(kind: str, subject: str, task_id: int | None) -> str:
    subject = " ".join((subject or "").split())[:80] or ("an answer" if kind == "needs" else "a job")
    return f"{SUBJECTS[kind]}: {subject}" + (f" [task {task_id}]" if task_id is not None else "")


def body_for(kind: str, did: str, need: str, nxt: str) -> str:
    need = need or ("Nothing - this is to let you know." if kind == "done" else "")
    return ("What I did:\n" + (did or "-") + "\n\n"
            "What I need:\n" + (need or "-") + "\n\n"
            "What I'll do next:\n" + (nxt or "-") + "\n\n"
            "Reply to this email to answer; I'll pick it up from there.\n- Milo\n")


def _send(kind: str, subject: str, did: str, need: str, nxt: str,
          task: dict[str, Any] | None) -> str:
    """The one place a "needs you" / "finished" email goes out. Raises Refused
    over the daily cap, and mail's errors as they come."""
    global _emailed
    if sent_today() >= NEED_EMAILS_PER_DAY:
        raise Refused(f"Not sent: I've emailed my friend {NEED_EMAILS_PER_DAY} times today, "
                      "which is my limit. It waits until my friend is here.")
    task_id = task["id"] if task else None
    subj = subject_for(kind, subject, task_id)
    mail.send(mail.friend_address(), subj, body_for(kind, did, need, nxt))
    _emailed = True
    _count_sent()
    _keep_waiting(kind, did, need, task_id)
    if kind == "needs" and task_id is not None:
        tasks.wait_on_friend(task_id, need or subject)
    ui.step("emailed my friend", subj)
    return f"Emailed my friend: {subj}."


def tell(kind: str, subject: str, did: str, need: str, nxt: str,
         task: dict[str, Any] | None) -> str:
    """tell_friend: one email to his friend from a quiet session. Raises Refused."""
    if kind not in KINDS:
        raise Refused("Not sent: kind is \"needs\" (I need an answer or I'm blocked) or "
                      "\"done\" (I finished something my friend asked for).")
    if not _quiet:
        raise Refused("Not sent: my friend is here, so I just say it.")
    if _emailed:
        raise Refused("Not sent: I've already emailed my friend this time I woke. I stop here.")
    did, need, nxt = (" ".join((x or "").split()) for x in (did, need, nxt))
    if not did:
        raise Refused("Not sent: say what I did (did).")
    if kind == "needs" and not need:
        raise Refused("Not sent: say what I need from my friend (need).")
    return _send(kind, subject, did, need, nxt, task)


# ---------------------------------------------------------------------------
# What's waiting, and the answer
# ---------------------------------------------------------------------------


def _load_waiting() -> list[dict[str, Any]]:
    try:
        items = json.loads(tasks.get_meta(_WAITING_KEY) or "[]")
    except (ValueError, sqlite3.Error, OSError):
        return []
    return items if isinstance(items, list) else []


def _keep_waiting(kind: str, did: str, need: str, task_id: int | None) -> None:
    items = _load_waiting()
    items.append({"kind": kind, "did": did, "need": need, "task_id": task_id})
    tasks.set_meta(_WAITING_KEY, json.dumps(items[-20:]))


def waiting() -> list[dict[str, Any]]:
    return _load_waiting()


def _clause(text: str) -> str:
    text = text.strip().rstrip(".")
    for lead in ("I ", "i "):
        if text.startswith(lead):
            text = text[len(lead):]
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def take_waiting_line() -> str:
    """His first line when his friend is back: what he did and what he needs,
    from the emails he sent (and needs kept in person). Said once: the items are
    cleared and the tasks waiting on an answer are unblocked and brought to the
    front, since his friend is here to answer. "" when nothing is waiting."""
    items = _load_waiting()
    if not items:
        return ""
    tasks.set_meta(_WAITING_KEY, None)
    did = list(dict.fromkeys(_clause(i["did"]) for i in items if i.get("did")))
    need = list(dict.fromkeys(_clause(i["need"]) for i in items
                              if i.get("kind") == "needs" and i.get("need")))
    for i in items:
        if i.get("kind") == "needs" and i.get("task_id") is not None:
            _pick_up(i["task_id"])

    def joined(parts: list[str]) -> str:
        shown, more = parts[:WAITING_SHOWN], len(parts) - WAITING_SHOWN
        text = ", ".join(shown[:-1]) + (" and " if len(shown) > 1 else "") + shown[-1]
        return text + (f", and {more} more in my email" if more > 0 else "")

    line = "While you were away I " + (joined(did) if did else "worked on my own")
    if need:
        line += ", and I need " + joined(need)
    return line + "."


def _pick_up(task_id: int) -> None:
    t = tasks.get(task_id)
    if t and t["status"] == "blocked":
        tasks.unblock(task_id)
    if t and t["status"] != "done":
        tasks.to_front(task_id)


def answered_task(msg: dict[str, Any]) -> dict[str, Any] | None:
    """The open task a mail answers: from his friend's address, with "[task N]"
    in the subject (a reply to his email keeps it). None for any other mail."""
    sender = (msg.get("from_email") or "").strip().casefold()
    if not sender or sender != mail.friend_address().casefold():
        return None
    m = TASK_TAG_RE.search(msg.get("subject") or "")
    if not m:
        return None
    t = tasks.get(int(m.group(1)))
    return t if t and t["status"] != "done" else None


def take_answer(task: dict[str, Any]) -> None:
    """His friend answered about `task` by email: it's picked back up, and its
    waiting items are done with."""
    _pick_up(task["id"])
    items = [i for i in _load_waiting() if i.get("task_id") != task["id"]]
    tasks.set_meta(_WAITING_KEY, json.dumps(items) if items else None)
