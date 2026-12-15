"""Smoke test for the mail watcher (mailwatch.py + mail.py's watch helpers).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_mailwatch.py

Fully offline: Gmail is faked, and contacts.DB_PATH points at a temp dir (the
fresh book is seeded with one contact, which is the "known sender" here).
Covers sender filtering (automated / unknown / known / cooldown), the history
re-baseline, body extraction and quote stripping, and next_input's mail path.
"""
from __future__ import annotations

import base64
import shutil
import tempfile
from pathlib import Path

import contacts
import mail
import mailwatch

_TMP = Path(tempfile.mkdtemp(prefix="milo-mailwatch-smoke-"))
contacts.DB_PATH = _TMP / "contacts.db"
KNOWN = contacts.SEED["email"]


def _msg(addr: str, auto: bool = False, mid: str = "m1") -> dict:
    return {"id": mid, "from": "Someone", "from_email": addr, "subject": "hi",
            "snippet": "hi", "body": "hello there", "auto": auto}


def test_filters() -> None:
    mailwatch._last_reply.clear()
    assert mailwatch._check(_msg(KNOWN, auto=True), 0.0) is None, "automated mail answered"
    assert mailwatch._check(_msg("stranger@example.com"), 0.0) is None, "unknown sender answered"
    item = mailwatch._check(_msg(KNOWN.upper()), 0.0)
    assert item and item["contact"]["emails"] == [KNOWN], "contact match should ignore case"
    assert mailwatch._check(_msg(KNOWN), mailwatch.COOLDOWN_S - 1) is None, "cooldown not applied"
    assert mailwatch._check(_msg(KNOWN), mailwatch.COOLDOWN_S + 1), "cooldown never ends"
    print("ok  filters: automated, unknown, known, cooldown")


def test_poll_and_rebaseline() -> None:
    mailwatch._last_reply.clear()
    mailwatch._seen.clear()
    real = (mail.new_inbox, mail.fetch_full, mail.history_id)
    try:
        mail.new_inbox = lambda start: (["a", "b", "a"], "200")
        mail.fetch_full = lambda mid: _msg(KNOWN if mid == "a" else "x@example.com", mid=mid)
        assert mailwatch.poll_once("100") == "200"
        assert mailwatch.inbox.qsize() == 1 and mailwatch.arrived.is_set()
        assert mailwatch.inbox.get_nowait()["msg"]["id"] == "a"
        assert mailwatch.poll_once("200") == "200" and mailwatch.inbox.empty(), "seen id re-queued"

        def gone(start):
            raise mail.HistoryGone("404")
        mail.new_inbox = gone
        mail.history_id = lambda: "999"
        assert mailwatch.poll_once("1") == "999"
    finally:
        mail.new_inbox, mail.fetch_full, mail.history_id = real
        mailwatch.arrived.clear()
    print("ok  poll: queues contacts once, re-baselines on expired history")


def test_body() -> None:
    text = "Sure, Tuesday works.\r\n\r\nOn Mon, Oct 6, 2026 at 9:00 AM Milo <m@x.com> wrote:\r\n> earlier"
    data = base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")
    payload = {"mimeType": "multipart/alternative", "parts": [
        {"mimeType": "text/html", "body": {"data": "PGI-aGk8L2I-"}},
        {"mimeType": "text/plain", "body": {"data": data}}]}
    assert mail._strip_quoted(mail._plain_text(payload)) == "Sure, Tuesday works."
    assert mail._strip_quoted("x" * 5000).endswith(" …")
    assert mail._is_auto([{"name": "Auto-Submitted", "value": "auto-replied"}])
    assert mail._is_auto([{"name": "List-Id", "value": "<news.example.com>"}])
    assert not mail._is_auto([{"name": "Auto-Submitted", "value": "no"}])
    print("ok  body: plain part, quotes cut, capped; auto headers")


def test_next_input() -> None:
    import loop  # heavy (numpy / sounddevice), so only here

    seen = {}

    def fake_capture(**kw):
        seen.update(kw)
        return "hello"
    real = loop.capture_and_transcribe
    loop.capture_and_transcribe = fake_capture
    try:
        mailwatch.inbox.put({"contact": {"name": "W"}, "msg": _msg(KNOWN)})
        mailwatch.arrived.set()
        assert loop.next_input() == ("voice", "hello", False), "consent path took mail"
        assert seen["soft_stop"] is None
        kind, item, _ = loop.next_input(take_mail=True)
        assert kind == "mail" and item["contact"]["name"] == "W"
        assert not mailwatch.arrived.is_set()
        assert loop.next_input(take_mail=True) == ("voice", "hello", False)
        assert seen["soft_stop"] is mailwatch.arrived
    finally:
        loop.capture_and_transcribe = real
    print("ok  next_input: mail only with take_mail, soft_stop wired")


if __name__ == "__main__":
    try:
        test_filters()
        test_poll_and_rebaseline()
        test_body()
        test_next_input()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    print("all mailwatch smoke checks passed")
