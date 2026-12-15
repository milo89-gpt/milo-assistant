"""Offline smoke for send_email attachments.

Redirects docs.DOCS_DIR to a temp dir and fakes the Gmail service, so nothing
is sent and the real desktop is never read.
"""
from __future__ import annotations

import email
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import docs
import mail
import tools


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


root = Path(tempfile.mkdtemp())
docs.DOCS_DIR = root
(root / "Projects").mkdir()
(root / "Projects" / "plan.md").write_text("# plan\n", "utf-8")
(root / "notes.txt").write_text("hello", "utf-8")
(root / "a").mkdir()
(root / "b").mkdir()
(root / "a" / "dup.md").write_text("1", "utf-8")
(root / "b" / "dup.md").write_text("2", "utf-8")
(root / "setup.exe").write_bytes(b"MZ")
(root / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

sent: list[bytes] = []


class _Req:
    def __init__(self, kw):
        self.kw = kw

    def execute(self):
        media = self.kw.get("media_body")
        if media is not None:
            sent.append(media.getbytes(0, media.size()))
        else:
            import base64
            sent.append(base64.urlsafe_b64decode(self.kw["body"]["raw"]))


class _Svc:
    def users(self): return self
    def messages(self): return self
    def send(self, **kw): return _Req(kw)


mail._service = lambda: _Svc()


def send(**kw) -> str:
    return tools._tool_send_email({"to": "friend@example.com", "subject": "hi",
                                   "body": "see attached", "confirmed": True, **kw})


print("== finding files ==")
check("exact path", docs.find_file("Projects/plan.md") == root / "Projects" / "plan.md")
check("bare name found anywhere", docs.find_file("plan.md") == root / "Projects" / "plan.md")
check("no extension", docs.find_file("Projects/plan") == root / "Projects" / "plan.md")
check("case-insensitive", docs.find_file("PLAN.MD") == root / "Projects" / "plan.md")
check("full path into the folder", docs.find_file(str(root / "notes.txt")) == root / "notes.txt")


def err(rel) -> str:
    try:
        docs.find_file(rel)
    except docs.DocsError as e:
        return str(e)
    return ""


check("outside refused", "outside my documents folder" in err("C:/Windows/win.ini"), err("C:/Windows/win.ini"))
check("dotdot refused", "outside" in err("../x.md"))
check("ambiguous lists both", "'a/dup.md'" in err("dup.md") and "'b/dup.md'" in err("dup.md"), err("dup.md"))
check("typo suggests", "Did you mean 'Projects/plan.md'" in err("plann.md"), err("plann.md"))
check("nothing close points at check_files", "check_files" in err("zzzzzz.doc"))
check("folder refused", "is a folder" in err("Projects"))

print("== send_email ==")
r = send(attachments=["plan.md", "notes.txt", "photo.png"])
check("sent", r == "Sent to friend@example.com with Projects/plan.md, notes.txt, photo.png attached.", r)
msg = email.message_from_bytes(sent[-1])
names = [p.get_filename() for p in msg.iter_attachments()] if hasattr(msg, "iter_attachments") else \
    [p.get_filename() for p in msg.walk() if p.get_filename()]
check("three parts attached", names == ["plan.md", "notes.txt", "photo.png"], names)
png = [p for p in msg.walk() if p.get_filename() == "photo.png"][0]
check("png type and bytes intact", png.get_content_type() == "image/png"
      and png.get_payload(decode=True) == (root / "photo.png").read_bytes())

n = len(sent)
r = send(attachments=["plan.md", "nope.md", "setup.exe", "dup.md"])
check("any problem sends nothing", len(sent) == n and r.startswith("Not sent - fix"), r)
check("every problem listed", r.count("\n- ") == 3 and "setup.exe" in r and "dup.md" in r, r)

r = tools._tool_send_email({"to": "x@example.com", "body": "b", "attachments": ["plan.md"]})
check("unconfirmed names attachments", r.startswith("Not sent with Projects/plan.md attached."), r)
r = send(attachments=["Projects/plan.md", "plan.md"])
check("duplicates attached once", r.endswith("with Projects/plan.md attached."), r)
r = send(attachments="notes.txt")
check("a single string works", r.endswith("with notes.txt attached."), r)
r = send()
check("no attachments still plain", r == "Sent to friend@example.com." and "Content-Disposition" not in sent[-1].decode())
r = send(attachments=[f"f{i}.md" for i in range(11)])
check("too many", "10 at most" in r, r)

old = tools.MAX_ATTACH_BYTES
tools.MAX_ATTACH_BYTES = 10
r = send(attachments=["photo.png"])
check("too big", "MB" in r and r.startswith("Not sent"), r)
tools.MAX_ATTACH_BYTES = old


class _Refused(Exception):
    reason = "Invalid To header"


def _boom(*a, **k):
    raise _Refused()


mail._service = lambda: type("S", (), {"users": lambda s: s, "messages": lambda s: s,
                                       "send": lambda s, **k: type("R", (), {"execute": _boom})()})()
r = send(attachments=["notes.txt"])
check("gmail refusal is a sentence", r == "Not sent - Gmail refused it: Invalid To header", r)

print("all OK")
