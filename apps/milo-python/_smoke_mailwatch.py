"""Smoke test for the mail watcher (mailwatch.py + mail.py's watch helpers).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_mailwatch.py

Fully offline: Gmail is faked, and contacts.DB_PATH points at a temp dir (the
fresh book is seeded with one contact, which is the "known sender" here).
Covers sender filtering (automated / unknown / known / cooldown), the history
re-baseline, body extraction and quote stripping, next_input's mail path, and
reply threading (#18): fetch_full's thread ids, a single "Re:", and a mail
turn's send_email to the sender landing in the same thread while a send to
anyone else stays a fresh email.
"""
from __future__ import annotations

import base64
import email
import email.policy
import shutil
import tempfile
from pathlib import Path

import contacts
import mail
import mailwatch

_TMP = Path(tempfile.mkdtemp(prefix="milo-mailwatch-smoke-"))
contacts.DB_PATH = _TMP / "contacts.db"
import tasks  # noqa: E402
tasks.DB_PATH = _TMP / "tasks.db"   # a mail turn parks and restores tasks (#1, #12)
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


# --------------------------------------------------------------------------- #
# Reply threading (#18): Gmail is faked at mail._service, so nothing is sent.
# --------------------------------------------------------------------------- #
THREAD, PARENT, OLDER = "t-routes", "<abc@mail.example.com>", "<older@mail.example.com>"


class _Req:
    def __init__(self, result):
        self.result = result

    def execute(self):
        return self.result


class _FakeGmail:
    """Just enough of the Gmail service for fetch_full and send. Each send is
    recorded as (body dict, parsed email.message.Message)."""

    def __init__(self, full: dict | None = None):
        self.full = full or {}
        self.sent: list[tuple[dict, email.message.Message]] = []

    def users(self): return self
    def messages(self): return self

    def get(self, **kw):
        return _Req(self.full)

    def send(self, userId, body, media_body=None):
        raw = (media_body.data if media_body is not None
               else base64.urlsafe_b64decode(body["raw"]))
        self.sent.append((dict(body), email.message_from_bytes(raw, policy=email.policy.default)))
        return _Req({"id": "sent"})


class _Media:
    """Stands in for googleapiclient.http.MediaIoBaseUpload: keeps the bytes."""

    def __init__(self, fh, mimetype=None, resumable=False):
        self.data = fh.getvalue()


def _original() -> dict:
    """A fetch_full dict for a contact's mail that is already a reply in a thread."""
    return {"id": "m9", "from": "Will", "from_email": KNOWN, "subject": "Re: Re: Routes",
            "snippet": "s", "body": "Can you send the route list?", "auto": False,
            "thread_id": THREAD, "message_id": PARENT, "references": OLDER}


def test_fetch_full_ids() -> None:
    fake = _FakeGmail({"id": "m9", "threadId": THREAD, "snippet": "hi", "payload": {
        "mimeType": "text/plain", "body": {"data": base64.urlsafe_b64encode(b"hi").decode()},
        "headers": [{"name": "From", "value": f"Will <{KNOWN}>"},
                    {"name": "Subject", "value": "Re: Routes"},
                    {"name": "Message-Id", "value": f" {PARENT} "},
                    {"name": "References", "value": f"{OLDER}\r\n {PARENT}"}]}})
    real = mail._service
    mail._service = lambda: fake
    try:
        m = mail.fetch_full("m9")
    finally:
        mail._service = real
    assert m["thread_id"] == THREAD, m
    assert m["message_id"] == PARENT, "Message-ID header is case-insensitive and trimmed"
    assert m["references"] == f"{OLDER} {PARENT}", "folded References joined on one line"
    print("ok  fetch_full: thread id, Message-ID and References")


def test_reply_subject() -> None:
    assert mail.reply_subject("Re: Re: Routes") == "Re: Routes"
    assert mail.reply_subject("RE: re:Routes") == "Re: Routes"
    assert mail.reply_subject("Re[2]: Routes") == "Re: Routes"
    assert mail.reply_subject("Routes") == "Re: Routes"
    assert mail.reply_subject("Fwd: Routes") == "Re: Fwd: Routes"
    assert mail.reply_subject("Rerouting") == "Re: Rerouting", "a word starting with re is kept"
    assert mail.reply_subject("") == "Re: your email"
    print("ok  reply_subject: one Re: however many the thread piled up")


def test_mail_turn_threads() -> None:
    import googleapiclient.http as ghttp
    import keys
    import loop
    import tools

    fake = _FakeGmail()
    results: list[str] = []
    seen_ctx: list = []

    def fake_reply(nudge, **_kw):  # _mail_turn passes patient=True (#8)
        assert 'subject "Re: Routes"' in nudge, "nudge's reply subject not normalized"
        seen_ctx.append(tools._reply_ctx)
        send = tools._HANDLERS["send_email"]
        # The model's subject and case don't matter: the sender's address does.
        results.append(send({"to": f"Will <{KNOWN.upper()}>", "subject": "Routes!",
                             "body": "Here is the list.", "confirmed": True}))
        results.append(send({"to": "someone.else@example.com", "subject": "Hello",
                             "body": "A fresh one.", "confirmed": True}))
        results.append(send({"to": f"{KNOWN}, someone.else@example.com", "subject": "Both",
                             "body": "Not reply-all.", "confirmed": True}))

    real = (mail._service, loop.reply, loop.speak_streaming, ghttp.MediaIoBaseUpload)
    mail._service = lambda: fake
    loop.reply = fake_reply
    loop.speak_streaming = lambda chunks: list(chunks)
    ghttp.MediaIoBaseUpload = _Media
    keys.interrupt.clear()
    try:
        loop._mail_turn({"contact": {"name": "Will", "emails": [KNOWN]}, "msg": _original()})
        assert seen_ctx and seen_ctx[0]["thread_id"] == THREAD, "context not set during the turn"
        assert tools._reply_ctx is None, "reply context left set after the turn"

        (body, reply), (body2, fresh), (body3, both) = fake.sent
        assert body.get("threadId") == THREAD, body
        assert reply["In-Reply-To"] == PARENT
        assert reply["References"].split() == [OLDER, PARENT]
        assert reply["Subject"] == "Re: Routes", reply["Subject"]
        assert results[0].endswith("as a reply in the same thread."), results[0]
        for b, m, subj in ((body2, fresh, "Hello"), (body3, both, "Both")):
            assert "threadId" not in b, b
            assert m["In-Reply-To"] is None and m["References"] is None
            assert m["Subject"] == subj
        assert results[1] == "Sent to someone.else@example.com.", results[1]

        # After the turn a send to the same sender is a fresh email again.
        fake.sent.clear()
        tools._HANDLERS["send_email"]({"to": KNOWN, "subject": "Later", "body": "x",
                                       "confirmed": True})
        assert "threadId" not in fake.sent[0][0] and fake.sent[0][1]["In-Reply-To"] is None

        # The attachment path (a media upload) threads too.
        fake.sent.clear()
        mail.send(KNOWN, "ignored", "see attached", [("routes.txt", b"route 1")],
                  reply_to=_original())
        body, m = fake.sent[0]
        assert body == {"threadId": THREAD}, body
        assert m["In-Reply-To"] == PARENT and m["Subject"] == "Re: Routes"
        assert [p.get_filename() for p in m.iter_attachments()] == ["routes.txt"]

        # A turn that blows up still clears the context.
        def boom(nudge, **_kw):
            raise RuntimeError("model fell over")
        loop.reply = boom
        try:
            loop._mail_turn({"contact": {"name": "Will"}, "msg": _original()})
        except RuntimeError:
            pass
        assert tools._reply_ctx is None, "reply context survived a crashed turn"
    finally:
        mail._service, loop.reply, loop.speak_streaming, ghttp.MediaIoBaseUpload = real
        tools.set_reply_context(None)
    print("ok  threading: a mail turn's reply to the sender threads (plain and attached); "
          "others stay fresh")


if __name__ == "__main__":
    try:
        test_filters()
        test_poll_and_rebaseline()
        test_body()
        test_next_input()
        test_fetch_full_ids()
        test_reply_subject()
        test_mail_turn_threads()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    print("all mailwatch smoke checks passed")
