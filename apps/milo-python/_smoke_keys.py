"""Smoke test for typed input (keys.py) and the listen stop/hold hooks.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_keys.py

Fully offline: drives keys._handle directly (no console, no keyboard thread)
with ui.OUT pointed at a StringIO. The keyboard thread itself -- and Ctrl-C
still reaching the main thread while it polls -- can only be checked by hand.
"""
from __future__ import annotations

import io
import sys

import keys
import ui
from _smoke_ui import _screen

FAILED: list[str] = []


def check(cond: bool, label: str) -> None:
    if cond:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}")
        FAILED.append(label)


def _reset() -> io.StringIO:
    buf = io.StringIO()
    ui.refresh(out=buf, color=False, ascii_only=False, verbose=False)
    ui.stream_end()
    buf.seek(0)
    buf.truncate(0)
    with keys._lock:
        keys._buf.clear()
    keys.speaking.clear()
    keys.interrupt.clear()
    keys.submit_evt.clear()
    keys.changed.clear()
    while not keys.submitted.empty():
        keys.submitted.get_nowait()
    return buf


def _type(s: str, speaking: bool = False) -> None:
    if speaking:
        keys.speaking.set()
    for ch in s:
        keys._handle(ch)


def test_typing() -> None:
    print("== typing and Enter ==")
    buf = _reset()
    _type("hi  there\bE")
    check(keys._text() == "hi  therE", f"chars, mid-line spaces, backspace ({keys._text()!r})")
    check(keys.has_text() and keys.busy(), "has_text / busy while typing")
    keys._handle("\r")
    check(keys.submitted.get_nowait() == ("hi  therE", True), "Enter sends the line, echoed")
    check(keys.submit_evt.is_set(), "Enter sets submit_evt so listen stops")
    check(not keys.has_text(), "buffer cleared after send")
    check(_screen(buf.getvalue()) == [f"{ui.FRIEND} hi  therE"],
          f"the committed prompt is the friend line ({_screen(buf.getvalue())})")

    _reset()
    keys._handle("\r")
    keys._handle("\b")
    check(keys.submitted.empty() and not keys.submit_evt.is_set(),
          "Enter / Backspace on an empty line do nothing")

    _reset()
    _type("draft")
    keys._handle("\x1b")
    check(not keys.has_text(), "Esc clears the line")

    _reset()
    _type("\x01\x7f")
    check(not keys.has_text(), "non-printable control keys are dropped")


def test_space() -> None:
    print("== space bar ==")
    _reset()
    keys._handle(" ")
    check(not keys.interrupt.is_set() and not keys.has_text(),
          "leading space while idle: ignored")

    buf = _reset()
    _type(" ", speaking=True)
    check(keys.interrupt.is_set(), "space while speaking with nothing typed interrupts")
    check("interrupted" in buf.getvalue(), "and says so immediately")
    keys._handle(" ")
    check(buf.getvalue().count("interrupted") == 1, "a second space doesn't repeat it")

    _reset()
    _type("a b", speaking=True)
    check(not keys.interrupt.is_set() and keys._text() == "a b",
          "space mid-line while speaking is just a character")


def test_deferred_and_paste() -> None:
    print("== deferred echo, paste ==")
    buf = _reset()
    _type("later", speaking=True)
    check(buf.getvalue() == "", "nothing drawn while Milo is speaking")
    keys._handle("\r")
    check(keys.submitted.get_nowait() == ("later", False),
          "Enter during speech sends, marked not echoed")
    check("later" not in buf.getvalue(), "and draws none of the line over his sentence")
    check(keys.interrupt.is_set() and buf.getvalue().count("interrupted") == 1,
          "busy-submit: Enter mid-reply interrupts him, said once")
    _type("again", speaking=True)
    keys._handle("\r")
    check(buf.getvalue().count("interrupted") == 1, "a second busy Enter doesn't repeat it")

    buf = _reset()
    _type("held", speaking=True)
    keys.speaking.clear()
    keys.redraw()
    check(f"{ui.FRIEND} held" in buf.getvalue(), "redraw shows the held line afterwards")

    _reset()
    for ch in "line one\nline two":
        keys._handle(ch, more_pending=True)
    keys._handle("\r", more_pending=False)
    check(keys.submitted.get_nowait()[0] == "line one line two",
          "a pasted newline is a space, the final Enter sends one turn")


def test_append() -> None:
    print("== typing stops listening ==")
    _reset()
    keys.changed.clear()
    _type("r")
    check(keys.changed.is_set(), "the first keystroke sets changed (stops the capture)")
    keys.changed.clear()
    keys._handle("\b")
    check(keys.changed.is_set() and not keys.has_text(),
          "emptying the line also signals, so listening resumes")
    for ch, why in (("\b", "Backspace"), ("\x1b", "Esc"), ("\x01", "a control key")):
        keys.changed.clear()
        keys._handle(ch)
        check(not keys.changed.is_set(), f"{why} on an empty line doesn't cut the mic")
    _type("hi")
    keys.changed.clear()
    keys._handle("\r")
    check(keys.changed.is_set(), "Enter signals too")
    check(not hasattr(keys, "append_text"), "speech no longer joins the typed line")


def test_history() -> None:
    print("== Up/Down history ==")
    _reset()
    keys._history.clear()
    keys._hist_i = None
    keys._handle(keys.UP)
    check(not keys.has_text(), "Up with no history does nothing")
    for line in ("first", "second", "second"):
        _type(line)
        keys._handle("\r")
    check(keys._history == ["first", "second"], f"sent lines kept, repeats collapsed ({keys._history})")
    _type("dra")
    keys._handle(keys.UP)
    check(keys._text() == "second", "Up shows the newest sent line")
    keys._handle(keys.UP)
    keys._handle(keys.UP)
    check(keys._text() == "first", "Up stops at the oldest")
    keys._handle(keys.DOWN)
    keys._handle(keys.DOWN)
    check(keys._text() == "dra", "Down past the newest restores the draft")
    keys._handle(keys.DOWN)
    check(keys._text() == "dra", "Down on the live line does nothing")
    keys._handle(keys.UP)
    _type("!")
    keys.changed.clear()
    keys._handle("\r")
    check(keys._history[-1] == "second!", "an edited recall sends as edited")
    keys._handle(keys.UP)
    check(keys.changed.is_set() and keys._text() == "second!",
          "recall signals changed (stops listening) and starts fresh after a send")
    keys._handle("\x1b")
    keys._history[:] = [str(i) for i in range(keys.HISTORY_MAX + 5)]
    _type("x")
    keys._handle("\r")
    check(len(keys._history) == keys.HISTORY_MAX, "history is capped")


def test_decode() -> None:
    print("== key decoding ==")

    def dec(first: str, rest: str) -> list[str]:
        q = list(rest)
        return keys._decode(first, lambda: q.pop(0) if q else None)

    U, D = keys.UP, keys.DOWN
    cases = [
        ("\xe0", "H", [U], "msvcrt Up"),
        ("\xe0", "P", [D], "msvcrt Down"),
        ("\x00", "H", [U], "msvcrt Up, \\x00 prefix"),
        ("\xe0", "K", [], "Left is dropped, not typed"),
        ("\x00", ";", [], "F1 is dropped"),
        ("\x1b", "[A", [U], "VT Up"),
        ("\x1b", "[B", [D], "VT Down"),
        ("\x1b", "OA", [U], "VT application-mode Up"),
        ("\x1b", "[1;5A", [U], "VT Ctrl+Up still Up"),
        ("\x1b", "[C", [], "VT Right is dropped"),
        ("\x1b", "", ["\x1b"], "a lone Esc is Esc"),
        ("\x1b", "x", ["\x1b", "x"], "Esc then a quick key keeps both"),
        ("\xe0", "", ["\xe0"], "a lone a-grave is typed"),
        ("\xe0", "x", ["\xe0", "x"], "a-grave then a letter, both typed"),
        ("a", "", ["a"], "a plain key"),
    ]
    for first, rest, want, why in cases:
        got = dec(first, rest)
        check(got == want, f"{why} ({got!r})")


def test_listen_hooks() -> None:
    print("== listen stop / hold ==")
    import inspect

    import listen
    params = inspect.signature(listen.listen_for_utterance).parameters
    check("stop" in params and "hold" in params, "listen_for_utterance takes stop and hold")
    check(issubclass(listen.Stopped, Exception)
          and not issubclass(listen.Stopped, TimeoutError),
          "Stopped is not a TimeoutError (capture_and_transcribe must not swallow it)")


def main() -> int:
    for t in (test_typing, test_space, test_deferred_and_paste, test_append,
              test_history, test_decode, test_listen_hooks):
        t()
    _reset()
    ui.refresh(out=sys.stdout)
    print()
    if FAILED:
        print(f"[smoke] {len(FAILED)} FAILED:")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("[smoke] all keys checks passed")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
