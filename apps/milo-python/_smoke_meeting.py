"""Offline smoke test for Milo's meeting mode (loop.py).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_meeting.py

No mic, no servers: exercises phrase detection and the summary/email/document
rendering by monkeypatching llm.chat_once_json with canned JSON. Does NOT send
email or touch memory, and docs.DOCS_DIR is redirected to a temp dir so the real
desktop is never written to.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import docs
import llm
import loop

# Redirect the documents folder *before* any test runs, so the meeting-doc write
# never lands on the real desktop. docs functions read the module global at call
# time, so overriding the symbol is enough.
_TMP = Path(tempfile.mkdtemp(prefix="milo-meeting-smoke-"))
docs.DOCS_DIR = _TMP
_REAL_DESKTOP = Path.home() / "Desktop"


def _test_phrase_detection() -> None:
    starts = [
        "Milo start meeting",
        "milo, start the meeting",
        "Malo start meeting",          # common whisper mishear of "Milo"
        "hey milo let's start a meeting now",
    ]
    for t in starts:
        assert loop.is_start_meeting(t), f"should detect start: {t!r}"

    not_starts = [
        "let's start the meeting",     # no wake word
        "milo what time is it",
        "milo stop meeting",
    ]
    for t in not_starts:
        assert not loop.is_start_meeting(t), f"should NOT detect start: {t!r}"

    stops = ["Milo stop meeting", "milo, end the meeting", "malo stop meeting"]
    for t in stops:
        assert loop.is_stop_meeting(t), f"should detect stop: {t!r}"

    not_stops = ["let's stop the meeting", "milo start meeting", "milo how are you"]
    for t in not_stops:
        assert not loop.is_stop_meeting(t), f"should NOT detect stop: {t!r}"
    print("[ok] phrase detection")


def _test_minute_and_final(monkey_json) -> None:
    # --- minute summary ---
    monkey_json({
        "key_ideas": ["Ship v2 next week", "Hire a designer"],
        "decisions": ["Use the Gmail API"],
        "qa": [{"q": "When is launch?", "a": "Friday"}],
    })
    minute = loop._summarize_minute("we talked about shipping v2 and hiring")
    assert "Key Ideas:" in minute and "Ship v2 next week" in minute, minute
    assert "Decisions Made:" in minute and "Use the Gmail API" in minute, minute
    assert "Q&A:" in minute and "When is launch?" in minute, minute
    print("[ok] _summarize_minute rendering")

    # --- final summary ---
    monkey_json({
        "topics": ["Product roadmap", "Hiring"],
        "action_items": ["Alice to draft the roadmap", "Post the designer job"],
    })
    final = loop._summarize_meeting([minute])
    assert final["topics"] == ["Product roadmap", "Hiring"], final
    assert "Alice to draft the roadmap" in final["action_items"], final
    print("[ok] _summarize_meeting rendering")

    # --- email body ---
    body = loop._render_email_body(final, [minute], "Monday, July 6 2026, 3:00 PM")
    assert "Meeting summary -" in body
    assert "Topics:" in body and "Product roadmap" in body
    assert "Action Items:" in body and "Post the designer job" in body
    assert "--- Minutes ---" in body and "Ship v2 next week" in body
    print("[ok] _render_email_body")

    # --- minute note -> markdown ---
    md = loop._minute_md(minute)
    assert md.startswith("### ") and "**Key Ideas:**" in md, md
    assert "Ship v2 next week" in md and "**Decisions Made:**" in md, md
    assert "**Q&A:**" in md and "When is launch?" in md, md
    # The "(summary unavailable)" fallback shape must survive verbatim.
    fb = loop._minute_md("[9:03 AM]\n(summary unavailable)\nraw segment text")
    assert "### 9:03 AM" in fb and "(summary unavailable)" in fb, fb
    assert "raw segment text" in fb, fb
    print("[ok] _minute_md")

    # --- document body ---
    when = "Monday, July 6 2026, 3:00 PM"
    doc = loop._render_doc_body(final, [minute], when, ["hello there", "and again"])
    for needle in ("# Meeting - " + when, "## Topics", "Product roadmap",
                   "## Action Items", "Post the designer job", "## Minutes",
                   "**Key Ideas:**", "## Full Transcript", "hello there", "and again"):
        assert needle in doc, f"{needle!r} missing from doc body:\n{doc}"
    # Empty meeting still renders, with the same placeholders the email uses.
    empty = loop._render_doc_body({}, [], when, [])
    assert "- (none)" in empty and "(no minutes recorded)" in empty, empty
    assert "(no transcript)" in empty, empty
    print("[ok] _render_doc_body")


def _test_doc_write() -> None:
    """Round-trip the real docs.write_doc call run_meeting_mode makes."""
    stamp, when = "20260706-150000", "Monday, July 6 2026, 3:00 PM"
    body = loop._render_doc_body(
        {"topics": ["Hiring"], "action_items": ["Post the job"]},
        ["[3:01 PM]\nKey Ideas: hire a designer\nDecisions Made: None\nQ&A: None"],
        when, ["we should hire a designer"],
    )
    path = docs.write_doc(f"meeting-{stamp}.md", body, title=f"Meeting - {when}")
    assert path == (_TMP / f"meeting-{stamp}.md").resolve(), path
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"# Meeting - {when}"), text[:80]
    assert "## Full Transcript" in text and "hire a designer" in text, text

    # write_doc never overwrites: a second meeting with the same stamp numbers off.
    second = docs.write_doc(f"meeting-{stamp}.md", body, title=f"Meeting - {when}")
    assert second.name == f"meeting-{stamp}-2.md", second

    assert not (_REAL_DESKTOP / f"meeting-{stamp}.md").exists(), "wrote to the real desktop!"
    print("[ok] meeting doc write")


def main() -> int:
    _test_phrase_detection()

    # Monkeypatch the JSON LLM call so no server is needed.
    canned = {}

    def fake_chat_once_json(messages, **kwargs):
        return canned["value"]

    def set_json(v):
        canned["value"] = v

    llm.chat_once_json = fake_chat_once_json      # loop imports the symbol directly
    loop.chat_once_json = fake_chat_once_json

    try:
        _test_minute_and_final(set_json)
        _test_doc_write()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)

    print("\n[ok] meeting smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
