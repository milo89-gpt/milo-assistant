"""Gmail send / read / search for Milo, over the Gmail API + OAuth.

Milo stays fully local except this one component, which talks to Google's API.
The mailbox is Milo's own (milobot89@gmail.com) - his inbox, his to send from.

Auth model
----------
The OAuth *client secret* (``client_secret_*.json`` at the repo root) only
identifies the app. Actually reaching the mailbox needs a one-time interactive
consent flow that produces a refresh token, saved to ``token.json``. That flow
lives in ``auth_gmail.py`` and must be run once by hand (it opens a browser) —
it can't run inside Milo's voice loop. After that, ``_creds()`` silently
refreshes short-lived access tokens from the stored refresh token forever.

Scope is ``gmail.modify``: send, read, search, label, mark read/unread, trash —
everything except *permanent* delete.
"""
from __future__ import annotations

import base64
import io
import mimetypes
import os
import re
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# Repo root is two levels up from apps/milo-python/mail.py.
REPO_ROOT = Path(__file__).resolve().parents[2]
TOKEN_PATH = REPO_ROOT / "token.json"
SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]

_MAX_RESULTS = 20

# His friend's address: where meeting summaries, held reminders and his "needs
# you" emails go. One setting, FRIEND_EMAIL in .env, read at call time (llm
# loads .env after this module may be imported). The default is the address
# meeting mode always used, which is also the seeded contact.
_FRIEND_EMAIL_DEFAULT = "william.rice@promazo.com"


def friend_address() -> str:
    return (os.environ.get("FRIEND_EMAIL") or _FRIEND_EMAIL_DEFAULT).strip()


class MailConfigError(RuntimeError):
    """Raised when Gmail credentials are missing or can't be refreshed."""


def _client_secret_path() -> Path:
    """Locate the OAuth client secret at the repo root (glob avoids hardcoding
    the long Google-generated filename)."""
    matches = sorted(REPO_ROOT.glob("client_secret_*.json"))
    if not matches:
        raise MailConfigError(
            f"No client_secret_*.json found in {REPO_ROOT}. "
            "Download the OAuth Desktop client secret from Google Cloud."
        )
    return matches[0]


# Public alias for auth_gmail.py (single source of truth for the path).
def client_secret_path() -> Path:
    return _client_secret_path()


def _creds() -> Credentials:
    """Load stored credentials, refreshing the access token if expired.

    Raises MailConfigError (never a raw Google error) so tool handlers can
    apologize gracefully instead of crashing the loop.
    """
    if not TOKEN_PATH.exists():
        raise MailConfigError(
            "Gmail isn't authorized yet. Run auth_gmail.py once to sign in."
        )
    try:
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    except Exception as e:
        raise MailConfigError(f"token.json is unreadable ({e}). Re-run auth_gmail.py.")

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
        except Exception as e:
            raise MailConfigError(
                f"Couldn't refresh Gmail access ({e}). Re-run auth_gmail.py."
            )

    if not creds.valid:
        raise MailConfigError(
            "Gmail credentials are invalid (revoked or scope changed). "
            "Delete token.json and re-run auth_gmail.py."
        )
    return creds


def is_configured() -> bool:
    """True if we have usable credentials (used by tool guards + smoke test)."""
    try:
        _creds()
        return True
    except MailConfigError:
        return False


def _service():
    return build("gmail", "v1", credentials=_creds(), cache_discovery=False)


# --------------------------------------------------------------------------- #
# Send
# --------------------------------------------------------------------------- #
_RE_PREFIX = re.compile(r"^\s*(?:re\s*(?:\[\d+\])?\s*:\s*)+", re.I)


def reply_subject(subject: str) -> str:
    """The subject for a reply: one "Re: " in front, however many the thread has
    piled up ("Re: Re: Routes" -> "Re: Routes")."""
    return "Re: " + (_RE_PREFIX.sub("", subject or "").strip() or "your email")


def send(to: str, subject: str, body: str,
         attachments: list[tuple[str, bytes]] | None = None,
         reply_to: dict[str, Any] | None = None) -> None:
    """Send a plaintext email from the authorized account, with optional
    (filename, bytes) attachments. Raises on failure.

    `reply_to` makes it a reply in an existing conversation: a dict with the
    original's `thread_id`, `message_id` and `references` (as `fetch_full`
    returns them) and its `subject`. Gmail files a message into a thread only
    when the threadId, the In-Reply-To / References headers and the subject all
    agree, so the subject becomes `reply_subject` of the original's."""
    to = (to or "").strip()
    if not to:
        raise ValueError("No recipient address.")

    msg = EmailMessage()
    msg["To"] = to
    if reply_to:
        msg["Subject"] = reply_subject(reply_to.get("subject") or subject)
        parent = (reply_to.get("message_id") or "").strip()
        if parent:
            msg["In-Reply-To"] = parent
            msg["References"] = " ".join(
                [*(reply_to.get("references") or "").split(), parent])
    else:
        msg["Subject"] = subject or "(no subject)"
    msg.set_content(body or "")
    for name, data in attachments or []:
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        main, sub = ctype.split("/", 1)
        msg.add_attachment(data, maintype=main, subtype=sub, filename=name)

    # Both paths carry the threadId: without it Gmail starts a new conversation
    # in Milo's own Sent view even when the headers are right.
    send_body: dict[str, Any] = {}
    thread_id = (reply_to or {}).get("thread_id")
    if thread_id:
        send_body["threadId"] = thread_id
    if attachments:
        # A media upload takes messages up to Gmail's 25 MB; a JSON raw body
        # tops out far lower.
        from googleapiclient.http import MediaIoBaseUpload
        media = MediaIoBaseUpload(io.BytesIO(msg.as_bytes()), mimetype="message/rfc822",
                                  resumable=True)
        _service().users().messages().send(userId="me", body=send_body,
                                           media_body=media).execute()
        return
    # Gmail's raw field wants base64*url* (not standard base64).
    send_body["raw"] = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    _service().users().messages().send(userId="me", body=send_body).execute()


# --------------------------------------------------------------------------- #
# Read / search
# --------------------------------------------------------------------------- #
def _header(headers: list[dict[str, str]], name: str) -> str:
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _summarize(msg: dict[str, Any]) -> dict[str, str]:
    headers = (msg.get("payload") or {}).get("headers") or []
    from_raw = _header(headers, "From")
    name, email_addr = parseaddr(from_raw)
    return {
        "from": name or email_addr,
        "from_email": email_addr,
        "subject": _header(headers, "Subject"),
        "date": _header(headers, "Date"),
        # Gmail hands back a clean preview snippet already.
        "snippet": (msg.get("snippet") or "").strip(),
    }


def _list_and_fetch(count: int, q: str | None, label_ids: list[str] | None) -> list[dict[str, str]]:
    count = max(1, min(_MAX_RESULTS, count))
    svc = _service()
    kwargs: dict[str, Any] = {"userId": "me", "maxResults": count}
    if q:
        kwargs["q"] = q
    if label_ids:
        kwargs["labelIds"] = label_ids

    listing = svc.users().messages().list(**kwargs).execute()
    ids = [m["id"] for m in (listing.get("messages") or [])]

    out: list[dict[str, str]] = []
    for mid in ids:
        msg = (
            svc.users()
            .messages()
            .get(
                userId="me",
                id=mid,
                format="metadata",
                metadataHeaders=["From", "Subject", "Date"],
            )
            .execute()
        )
        out.append(_summarize(msg))
    return out


def fetch_recent(count: int = 5, unread_only: bool = False) -> list[dict[str, str]]:
    """Most recent inbox messages (optionally only unread)."""
    return _list_and_fetch(
        count,
        q="is:unread" if unread_only else None,
        label_ids=["INBOX"],
    )


def search(query: str, count: int = 5) -> list[dict[str, str]]:
    """Search the whole mailbox using Gmail search syntax (e.g. 'from:mom newer_than:7d')."""
    query = (query or "").strip()
    if not query:
        return []
    return _list_and_fetch(count, q=query, label_ids=None)


# --------------------------------------------------------------------------- #
# Watch (polled by mailwatch.py)
# --------------------------------------------------------------------------- #
MAX_BODY_CHARS = 3000
_SKIP_LABELS = {"SENT", "DRAFT", "SPAM"}
# Where a reply's quoted history starts: "On Tue, ... wrote:" or a "> " line.
_QUOTE_RE = re.compile(r"^(?:On .{0,200}wrote:\s*$|>)", re.M)


class HistoryGone(RuntimeError):
    """The start history id is too old for Gmail to answer; take a new baseline."""


def history_id() -> str:
    """The mailbox's current history id: the baseline for new_inbox."""
    return str(_service().users().getProfile(userId="me").execute()["historyId"])


def new_inbox(start_id: str) -> tuple[list[str], str]:
    """Ids of messages added to the inbox since `start_id`, plus the id to use
    next time. Sent mail, drafts, and spam are dropped (self-sent mail is SENT)."""
    from googleapiclient.errors import HttpError

    svc = _service()
    ids: list[str] = []
    new_id = start_id
    page = None
    while True:
        kwargs: dict[str, Any] = {"userId": "me", "startHistoryId": start_id,
                                  "historyTypes": ["messageAdded"], "labelId": "INBOX"}
        if page:
            kwargs["pageToken"] = page
        try:
            resp = svc.users().history().list(**kwargs).execute()
        except HttpError as e:
            if getattr(e, "status_code", None) == 404 or getattr(e.resp, "status", None) == 404:
                raise HistoryGone(str(e)) from e
            raise
        new_id = str(resp.get("historyId") or new_id)
        for h in resp.get("history") or []:
            for added in h.get("messagesAdded") or []:
                m = added.get("message") or {}
                labels = set(m.get("labelIds") or [])
                if "INBOX" in labels and not labels & _SKIP_LABELS and m.get("id") not in ids:
                    ids.append(m["id"])
        page = resp.get("nextPageToken")
        if not page:
            return ids, new_id


def _plain_text(payload: dict[str, Any]) -> str:
    """The first text/plain part, decoded. Depth-first, like a mail client."""
    if payload.get("mimeType") == "text/plain":
        data = (payload.get("body") or {}).get("data")
        if data:
            return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", "replace")
    for part in payload.get("parts") or []:
        text = _plain_text(part)
        if text:
            return text
    return ""


def _strip_quoted(text: str) -> str:
    """Cut the quoted history off a reply, then cap the length."""
    m = _QUOTE_RE.search(text)
    if m:
        text = text[:m.start()]
    text = text.replace("\r\n", "\n").strip()
    if len(text) > MAX_BODY_CHARS:
        text = text[:MAX_BODY_CHARS].rstrip() + " …"
    return text


def _is_auto(headers: list[dict[str, str]]) -> bool:
    """Machine-sent mail (out-of-office, mailing lists, newsletters): never answer it."""
    auto = _header(headers, "Auto-Submitted").strip().lower()
    prec = _header(headers, "Precedence").strip().lower()
    return bool((auto and auto != "no") or prec in ("bulk", "list", "junk")
                or _header(headers, "List-Id"))


def fetch_full(msg_id: str) -> dict[str, Any]:
    """One message: the read_email fields plus `body` (plain text, quotes cut),
    `auto` (machine-sent), and what a reply needs to thread: `thread_id`
    (Gmail's conversation id), `message_id` and `references` (its headers)."""
    msg = _service().users().messages().get(userId="me", id=msg_id, format="full").execute()
    out: dict[str, Any] = dict(_summarize(msg))
    payload = msg.get("payload") or {}
    headers = payload.get("headers") or []
    out["id"] = msg_id
    out["body"] = _strip_quoted(_plain_text(payload)) or out["snippet"]
    out["auto"] = _is_auto(headers)
    out["thread_id"] = msg.get("threadId") or ""
    out["message_id"] = _header(headers, "Message-ID").strip()
    out["references"] = " ".join(_header(headers, "References").split())
    return out
