"""Milo's mail watcher: polls his Gmail inbox and hands mail from contacts to
the loop, which announces it and replies.

Polling, not Gmail push: push needs a Pub/Sub topic in the Google Cloud project
plus a public HTTPS endpoint, and this machine has neither. One history.list call
a minute is far inside Gmail's quota and uses the token mail.py already has.

The poller only decides *what* is worth a reply and queues it. The loop's main
thread owns the mic, the speaker, and the LLM, so it does the talking:
`next_input(take_mail=True)` picks items off `inbox`, and `arrived` ends a capture
between utterances (listen's soft_stop) so mail is noticed promptly.
"""
from __future__ import annotations

import re
import threading
import time
from queue import Queue
from typing import Any

import contacts
import mail
import ui

POLL_S = 60.0       # how often the inbox is checked
COOLDOWN_S = 120.0  # one auto-reply per sender per this window: stops two bots ping-ponging
_SEEN_MAX = 500

inbox: Queue[dict[str, Any]] = Queue()   # {"contact": row, "msg": fetch_full dict}
arrived = threading.Event()              # set after every put, so a get after clear() can't miss one

_last_reply: dict[str, float] = {}       # sender address (casefolded) -> monotonic time queued
_seen: list[str] = []
_started = False
_TASK_TAG_RE = re.compile(r"\[task \d+\]", re.IGNORECASE)   # same tag as selfwake.TASK_TAG_RE


def _check(msg: dict[str, Any], now: float) -> dict[str, Any] | None:
    """What to do with one new message: the queue item, or None (logged) to skip.
    Pure apart from the contact lookup and the cooldown table, for the smoke test."""
    who = msg.get("from") or msg.get("from_email") or "someone"
    if msg.get("auto"):
        ui.note(f"mail from {who} is automated - ignored")
        return None
    contact = contacts.find_by_email(msg.get("from_email") or "")
    if (contact is None and _TASK_TAG_RE.search(msg.get("subject") or "")
            and (msg.get("from_email") or "").casefold() == mail.friend_address().casefold()):
        # His friend answering one of his "needs you" emails, even if not in the book.
        contact = {"name": "my friend", "emails": [msg.get("from_email")]}
    if contact is None:
        ui.status(f"mail from {who} - not a contact, ignored")
        return None
    key = (msg.get("from_email") or "").casefold()
    last = _last_reply.get(key)
    if last is not None and now - last < COOLDOWN_S:
        ui.status(f"mail from {contact['name']} within {COOLDOWN_S:.0f}s of the last reply - not replying")
        return None
    _last_reply[key] = now
    return {"contact": contact, "msg": msg}


def poll_once(start_id: str) -> str:
    """Queue every new contact mail since `start_id`; returns the next start id."""
    try:
        ids, next_id = mail.new_inbox(start_id)
    except mail.HistoryGone:
        ui.note("mail history expired - taking a new baseline")
        return mail.history_id()
    for mid in ids:
        if mid in _seen:
            continue
        _seen.append(mid)
        del _seen[:-_SEEN_MAX]
        item = _check(mail.fetch_full(mid), time.monotonic())
        if item is not None:
            inbox.put(item)
            arrived.set()  # after the put: see `arrived`
    return next_id


def _run() -> None:
    start_id = None
    while True:
        try:
            # Baseline at startup: mail that came in while I was off is never
            # auto-answered, so a restart can't fire off a burst of replies.
            start_id = mail.history_id() if start_id is None else poll_once(start_id)
        except Exception as e:
            ui.warn_once("mailwatch", f"mail watch failed: {type(e).__name__}: {e} - still trying")
        time.sleep(POLL_S)


def start() -> bool:
    """Start polling on a daemon thread. False (and nothing started) when Gmail
    isn't set up."""
    global _started
    if _started:
        return True
    if not mail.is_configured():
        return False
    _started = True
    threading.Thread(target=_run, name="mailwatch", daemon=True).start()
    return True
