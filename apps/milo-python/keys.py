"""Typing to Milo, and the space bar that cuts him off.

One daemon thread reads the console with ``msvcrt`` and keeps a line buffer.
Enter sends the line as a turn (``submitted`` + ``submit_evt``, which also
breaks ``listen`` out of its wait); Space while Milo is replying, with nothing
typed, sets ``interrupt`` -- and so does Enter while he's replying (busy-submit):
the line cuts him off and becomes the next turn. Up/Down walk this session's
sent lines (``_history``, not saved to disk). **Typing stops listening**: every edit sets
``changed``, which cuts an in-flight capture short (its audio is dropped), and
``loop.next_input`` doesn't listen again until the line is sent or cleared.
Otherwise the mic hears the keyboard and whisper writes "(keyboard clicking)"
into the line.

**It polls ``kbhit()`` and never blocks inside ``getwch()``.** A blocked
``getwch`` puts the shared console into raw mode for as long as it waits --
which on a background thread is nearly always -- and Ctrl-C then arrives as a
``'\\x03'`` keystroke instead of a ``KeyboardInterrupt`` on the main thread.
Polling keeps the console in processed mode except for the instant a key is
already waiting. ``'\\x03'`` is still mapped to ``interrupt_main()`` as a backstop.

Stdlib plus ``ui`` only, and imports nothing else from the project -- the
``counters.py`` rule. Lock order is always ``keys._lock`` then ``ui._LOCK``;
``ui`` never calls back in here, so the two can't deadlock.
"""
from __future__ import annotations

import _thread
import queue
import sys
import threading
import time

import ui

POLL_S = 0.02        # kbhit cadence; well under a keystroke interval
IDLE_HOLD_S = 2.0    # a key this recent still holds the sleep timer

# (text, echoed). echoed=False means Enter was pressed while Milo was speaking,
# so the line was never drawn and the loop must print the friend line itself.
submitted: "queue.Queue[tuple[str, bool]]" = queue.Queue()
submit_evt = threading.Event()
changed = threading.Event()    # the line was edited or sent: stop listening
interrupt = threading.Event()
speaking = threading.Event()   # owned by loop.reply()

HISTORY_MAX = 100    # sent lines kept for Up/Down, this session only

# Arrow keys as _handle sees them (msvcrt sends a prefix plus one of these codes).
UP, DOWN = "up", "down"
_ARROWS = {"H": UP, "P": DOWN}          # msvcrt: "\xe0"/"\x00" + code
_VT_ARROWS = {"A": UP, "B": DOWN}       # VT input: ESC [ A / ESC O A
# Codes that follow "\xe0" for real special keys (arrows, Home/End, PgUp/Dn,
# Ins/Del and their Ctrl forms). Anything else after "\xe0" means it was a
# typed a-grave followed by an ordinary key.
_SPECIAL_CODES = set("HPKMGOIQRSstuw")
SEQ_WAIT_S = 0.05   # how long the rest of a key sequence may take to arrive

_lock = threading.Lock()
_buf: list[str] = []
_last_key = 0.0
_thread_started = False
# Sent lines, oldest first. _hist_i is the entry Up/Down is showing (None =
# the live line), and _draft holds what was typed before the first Up.
_history: list[str] = []
_hist_i: int | None = None
_draft = ""


def _text() -> str:
    return "".join(_buf)


def _draw() -> None:
    """Lock held. While Milo is replying, keys are buffered but not drawn: an
    echoed prompt would splice into his sentence. The loop redraws afterwards."""
    if not speaking.is_set():
        ui.prompt_update(_text())


def has_text() -> bool:
    with _lock:
        return bool(_buf)


def busy() -> bool:
    """Typing in progress: holds the awake sleep timer (listen's ``hold``)."""
    with _lock:
        return bool(_buf) or time.monotonic() - _last_key < IDLE_HOLD_S


def redraw() -> None:
    """Re-show a non-empty buffer, e.g. after a reply or a background line
    closed the prompt. A no-op if it's already on screen."""
    with _lock:
        if _buf:
            ui.prompt_update(_text())


def _recall(step: int) -> bool:
    """Lock held. Move through sent lines (-1 = older). False if nothing moved."""
    global _hist_i, _draft
    if not _history or (_hist_i is None and step > 0):
        return False
    if _hist_i is None:
        _draft, i = _text(), len(_history) - 1
    else:
        i = _hist_i + step
        if i < 0:
            return False
    if i >= len(_history):
        _hist_i, line = None, _draft    # Down past the newest: back to the draft
    else:
        _hist_i, line = i, _history[i]
    _buf[:] = list(line)
    return True


def _handle(ch: str, more_pending: bool = False) -> None:
    """One keystroke -> state. ``more_pending`` is "another key is already
    waiting", which is how a pasted newline is told apart from a typed Enter."""
    global _last_key, _hist_i
    with _lock:
        _last_key = time.monotonic()
        if ch in ("\r", "\n"):
            if more_pending:
                ch = " "   # mid-paste: a pasted paragraph is one turn, not five
            else:
                text = _text().strip()
                _buf.clear()
                _hist_i = None
                if text:
                    if not _history or _history[-1] != text:
                        _history.append(text)
                        del _history[:-HISTORY_MAX]
                    echoed = not speaking.is_set()
                    if echoed:
                        ui.prompt_commit(text)
                    else:
                        # Busy-submit: Enter mid-reply cuts him off like Space,
                        # and the line becomes the very next turn.
                        if not interrupt.is_set():
                            interrupt.set()
                            ui.status("interrupted")
                    submitted.put((text, echoed))
                    submit_evt.set()
                    changed.set()
                return
        if ch in (UP, DOWN):
            if not _recall(-1 if ch == UP else 1):
                return
            changed.set()
            _draw()
            return
        if ch == " ":
            if not _buf:
                if speaking.is_set() and not interrupt.is_set():
                    interrupt.set()
                    # Printed now, not when the loop notices: before the first
                    # chunk arrives the main thread is parked in the LLM stream.
                    ui.status("interrupted")
                return
            _buf.append(" ")
        elif ch == "\b":
            if not _buf:
                return
            _buf.pop()
        elif ch == "\x1b":
            if not _buf:
                return
            _buf.clear()
            _hist_i = None
        elif ch == "\x03":
            _thread.interrupt_main()
            return
        elif ch.isprintable():
            _buf.append(ch)
        else:
            return
        changed.set()
        _draw()


def _decode(ch: str, next_ch) -> list[str]:
    """One key read from the console -> the tokens ``_handle`` should see.

    ``next_ch()`` returns the next queued char, waiting up to SEQ_WAIT_S, or
    None. Special keys come as more than one char, and the rest isn't always
    queued yet when the first is read -- checking ``kbhit()`` once let an
    arrow through as "a-grave" + "H". Two encodings:

    - msvcrt: "\\xe0" or "\\x00" + a code. "\\xe0" is also a real a-grave, so
      it only counts as a prefix when a special-key code follows.
    - VT input (some terminals): ESC "[" or "O" + params + a final letter.
      A lone ESC is the Esc key.

    Up/Down become UP/DOWN; every other special key is dropped, never typed.
    """
    if ch in ("\x00", "\xe0"):
        code = next_ch()
        if code is not None and (ch == "\x00" or code in _SPECIAL_CODES):
            return [_ARROWS[code]] if code in _ARROWS else []
        out = [ch] if ch == "\xe0" else []
        return out + ([code] if code is not None else [])
    if ch == "\x1b":
        nxt = next_ch()
        if nxt in ("[", "O"):
            final = None
            while (c := next_ch()) is not None:
                if c.isalpha() or c == "~":
                    final = c
                    break
            return [_VT_ARROWS[final]] if final in _VT_ARROWS else []
        return ["\x1b"] + ([nxt] if nxt is not None else [])
    return [ch]


def _run() -> None:
    import msvcrt

    def next_ch() -> str | None:
        end = time.monotonic() + SEQ_WAIT_S
        while True:
            if msvcrt.kbhit():
                return msvcrt.getwch()
            if time.monotonic() >= end:
                return None
            time.sleep(0.002)

    while True:
        try:
            if not msvcrt.kbhit():
                time.sleep(POLL_S)
                continue
            for tok in _decode(msvcrt.getwch(), next_ch):
                _handle(tok, more_pending=msvcrt.kbhit())
        except Exception as e:  # never let one bad key end typing for good
            ui.warn(f"keyboard input error: {type(e).__name__}: {e}")
            time.sleep(0.5)


def start() -> bool:
    """Start the keyboard thread. False (and nothing started) when stdin isn't a
    real Windows console -- piped input, smoke tests, other platforms."""
    global _thread_started
    if _thread_started:
        return True
    try:
        if sys.platform != "win32" or not sys.stdin.isatty():
            return False
        import msvcrt  # noqa: F401
    except Exception:
        return False
    threading.Thread(target=_run, name="keys", daemon=True).start()
    _thread_started = True
    return True
