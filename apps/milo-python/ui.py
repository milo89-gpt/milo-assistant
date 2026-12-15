"""Everything Milo prints, and the one lock that keeps it legible.

Milo's output used to be ~75 bare ``print()`` calls with no color, no flush, and
seventeen different ``[tag]`` prefixes that mixed subsystem names, feature names,
error conditions, and *states* -- so ``[asleep]`` and ``[stt] server unavailable``
read as the same class of thing. This module is the one place that decides what
the terminal looks like.

It is **stdlib-only and imports nothing from the project**, the same rule
``counters.py`` follows and for the same reason: ``llm``, ``stt``, ``speak``,
``tools``, ``health``, ``memory_writer``, and ``loop`` all print, and ``health``
already imports ``llm``/``stt``/``speak``. Anything this module imported from the
project would close a cycle. Keep it at the bottom of the DAG.

**The line gate is the load-bearing part.** ``stream()`` writes Milo's reply
without a trailing newline, so the cursor sits mid-sentence for the whole reply --
and five call sites print from *other* threads during exactly that window: the
TTS player thread (``loop.speak_streaming``), the tool-dispatch thread
(``tools``/``memory_writer``/``llm``), and the ``health-net`` daemon. So
``_emit_spans`` is the only function here that touches ``OUT``, it holds
``_LOCK``, and it closes an open line *before* writing. A background message
therefore cannot land inside a word -- structurally, because there is no other
path to stdout. ``stream()`` then resumes the paragraph at the hanging indent
with no second bullet, which is the whole payoff::

    * I checked the inbox and there are three new
      ! tts playback failed: ...
      messages waiting for you.

**Output is append-only.** No carriage returns, no cursor movement, no spinners,
no live regions -- a voice agent's terminal is a log you scroll back through, and
four threads redrawing a region would shred it. ``_smoke_ui.py`` asserts the
absence of cursor-control sequences so a future spinner fails the test rather
than the scrollback.

**Text from tools is sanitized, not trusted.** ``web_search`` scrapes HTML and
``read_file`` reads arbitrary files off the desktop; both flow into ``result()``.
Styles arrive as a separate argument and are composed *after* sanitizing, so no
tool result can inject an escape sequence.

**Nothing here raises.** Same posture as ``health.report()``: this runs inside
the TTS player thread's own exception handler, and a ``UnicodeEncodeError`` out
of a log call must not be what ends a spoken turn.

``MILO_UI_VERBOSE=1`` brings back the internals (per-chunk TTS text, retry
notices, sweep arithmetic). Note it is read from the **real environment**, not
from ``.env``: this module cannot call ``llm._load_dotenv()`` without inverting
the DAG. ``loop.main()`` calls ``refresh()`` once after ``llm`` is imported, so a
``.env`` line does govern everything from ``main()`` onward -- just not the few
import-time guard lines that fire before it.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import sys
import threading
import warnings

# --------------------------------------------------------------------------- #
# Knobs. Read at call time (not captured), so _smoke_ui.py can redirect them
# the way _smoke_docs.py redirects docs.DOCS_DIR.
# --------------------------------------------------------------------------- #
OUT = sys.stdout
VERBOSE = False
COLOR = False
ASCII_ONLY = False

MAX_WIDTH = 100          # never wrap wider than this, even on a 240-column terminal
FALLBACK_WIDTH = 80      # when get_terminal_size has nothing to go on
STREAM_INDENT = 2        # hanging indent under the leading glyph
NEST_GLYPH_INDENT = 2    # column of the nested-result glyph
NEST_BODY_INDENT = 4     # column of nested content and its continuations

# Tool results are fed to the LLM *and* often spoken, so they can be enormous:
# check_health returns nine lines, read_file up to docs.MAX_READ_CHARS (20k).
# Verbose raises the caps; it never removes them.
RESULT_MAX_LINES = 4
RESULT_MAX_CHARS = 160
VERBOSE_RESULT_MAX_LINES = 40
VERBOSE_RESULT_MAX_CHARS = 2000

# 256-color teal. Distinguishes a Milo window from a Claude Code one at a glance.
ACCENT = "\x1b[38;5;80m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
YELLOW = "\x1b[33m"
RESET = "\x1b[0m"
BLUE = "\x1b[38;5;27m"
PURPLE = "\x1b[38;5;93m"

# Written as escapes rather than literal glyphs so this file -- the one whose
# whole job is encoding robustness -- is itself pure ASCII on disk.
# Every ASCII fallback is one column wide (except the ellipsis, which only ever
# lands at end of line), so indent arithmetic is identical in both modes.
_UNI = {"mark": "●", "nest": "⎿", "wait": "✻",
        "friend": "›", "sep": "·", "ell": "…"}
_ASCII = {"mark": "*", "nest": "L", "wait": "~",
          "friend": ">", "sep": "-", "ell": "..."}

MARK = _UNI["mark"]
NEST = _UNI["nest"]
WAIT = _UNI["wait"]
FRIEND = _UNI["friend"]
SEP = _UNI["sep"]
ELL = _UNI["ell"]

_TRUTHY = {"1", "true", "yes", "on"}

# --------------------------------------------------------------------------- #
# The line gate
# --------------------------------------------------------------------------- #
# Re-entrant so a multi-line renderer can hold it across its whole block and
# emit atomically: an error block must not get a background line wedged into it.
_LOCK = threading.RLock()

# None == no open line. An int == a line is open, cursor at that column.
_col: int | None = None
# A reply paragraph is in progress. Distinct from _col: a background writer can
# close the physical line while the paragraph is still logically open, and the
# next chunk must resume at the indent rather than start a new bullet.
_stream_open = False
_stream_width = FALLBACK_WIDTH
# The open physical line is the typed-input prompt (keys.py), and this is what's
# on screen after its "> " gutter. Whoever closes the line clears both, which is
# all "dirty" means: keys.py redraws on the next keypress or the next wait.
_prompt_open = False
_prompt_shown = ""

_warned: set[str] = set()


def _truthy(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in _TRUTHY


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(s: str) -> str:
    """Pure. Exported so the smoke test can assert styled == plain."""
    return _ANSI_RE.sub("", str(s))


def _sanitize(s: str) -> str:
    """Flatten anything that could move the cursor or desync the column count.

    Tabs, newlines, carriage returns and ESC all become spaces. Callers that
    want real line breaks split on newlines *before* getting here; the newline
    we append ourselves is composed outside the sanitized body.
    """
    return _CTRL_RE.sub(" ", str(s))


def _width() -> int:
    try:
        cols = shutil.get_terminal_size(fallback=(FALLBACK_WIDTH, 24)).columns
    except Exception:
        cols = FALLBACK_WIDTH
    if not cols or cols <= 0:
        cols = FALLBACK_WIDTH
    # The -1 is deliberate: writing into a Windows console's last column trips
    # its own auto-wrap and leaves a phantom blank line.
    return max(24, min(cols, MAX_WIDTH) - 1)


def wrap(text: str, width: int, *, indent: int = 0, first: str = "") -> list[str]:
    """Pure word-wrap. ``first`` prefixes line 0 (glyph + space); ``indent``
    prefixes every continuation. An over-long token is hard-split rather than
    allowed to run off the edge."""
    words = _sanitize(text).split()
    pad = " " * indent
    if not words:
        return [first.rstrip()] if first.strip() else []
    out: list[str] = []
    cur = first
    for w in words:
        # A prefix that already ends in a space (the glyph prefixes, the padded
        # step label, a bare indent) must not get a second one.
        sep = 1 if (cur.strip() and not cur.endswith(" ")) else 0
        # Break only when the word would actually fit on a fresh line; otherwise
        # fall through to the hard split below.
        if sep and len(cur) + sep + len(w) > width and len(pad) + len(w) <= width:
            out.append(cur.rstrip())
            cur = pad
            sep = 0
        if sep:
            cur += " "
        while len(cur) + len(w) > width and width - len(cur) > 1:
            take = width - len(cur)
            cur += w[:take]
            out.append(cur)
            w = w[take:]
            cur = pad
        cur += w
    if cur.strip():
        out.append(cur.rstrip())
    return out


def _emit_spans(spans) -> None:
    """The only function in this module that writes a finished line.

    ``spans`` is a list of ``(text, style)``; each text is sanitized and *then*
    composed with its style, so a tool result cannot smuggle an escape sequence
    in. Each physical line is styled independently and reset at its end, so no
    SGR code ever spans a newline and ``strip_ansi(colored) == plain`` holds.
    """
    global _col, _prompt_open, _prompt_shown
    with _LOCK:
        try:
            parts = []
            if _col is not None:
                parts.append("\n")
                _col = None
                _prompt_open, _prompt_shown = False, ""
            for text, style in spans:
                body = _sanitize(text)
                parts.append(style + body + RESET if (COLOR and style) else body)
            parts.append("\n")
            OUT.write("".join(parts))
            OUT.flush()
        except Exception:
            # A UI failure must never be what ends a spoken turn.
            pass


def _put(s: str, cols: int | None = None) -> None:
    """Write without a newline and advance the column. Lock must be held."""
    global _col
    OUT.write(s)
    _col = (0 if _col is None else _col) + (len(s) if cols is None else cols)


def _newline_indent() -> None:
    global _col
    OUT.write("\n")
    _col = 0
    _put(" " * STREAM_INDENT)


# --------------------------------------------------------------------------- #
# Capability detection
# --------------------------------------------------------------------------- #
def _enable_vt() -> bool:
    """Turn on ENABLE_VIRTUAL_TERMINAL_PROCESSING for this console.

    Done here rather than only in start-milo-loop.cmd because loop.py is
    routinely run straight from the venv python, the smoke tests import this
    module, and ``python health.py`` is a documented workflow. Console setup
    that lives only in the launcher is a rule enforced by a wrapper. Returning
    False feeds straight into COLOR=False, so a console that cannot do VT gets
    clean plain text instead of literal escape garbage.
    """
    try:
        import ctypes

        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


def _detect_color() -> bool:
    if os.environ.get("MILO_UI_COLOR") is not None:
        return _truthy("MILO_UI_COLOR")
    if os.environ.get("NO_COLOR") is not None:
        return False
    if (os.environ.get("TERM") or "").lower() == "dumb":
        return False
    try:
        if not OUT.isatty():
            return False
    except Exception:
        return False
    if sys.platform == "win32":
        return _enable_vt()
    return True


def _detect_ascii() -> bool:
    if _truthy("MILO_UI_ASCII"):
        return True
    enc = getattr(OUT, "encoding", None) or "ascii"
    try:
        "".join(_UNI.values()).encode(enc)
        return False
    except Exception:
        # The real failure mode: stdout redirected on a cp1252 locale, where
        # these glyphs are a UnicodeEncodeError rather than mojibake.
        return True


def refresh(*, out=None, verbose=None, color=None, ascii_only=None) -> None:
    """Re-read the environment and re-resolve the glyph table.

    Called at import, again from ``loop.main()`` (after ``llm`` has loaded
    ``.env``), and by the smoke test with explicit overrides.
    """
    global OUT, VERBOSE, COLOR, ASCII_ONLY
    global MARK, NEST, WAIT, FRIEND, SEP, ELL
    if out is not None:
        OUT = out
    VERBOSE = _truthy("MILO_UI_VERBOSE") if verbose is None else bool(verbose)
    ASCII_ONLY = _detect_ascii() if ascii_only is None else bool(ascii_only)
    COLOR = _detect_color() if color is None else bool(color)
    g = _ASCII if ASCII_ONLY else _UNI
    MARK, NEST, WAIT = g["mark"], g["nest"], g["wait"]
    FRIEND, SEP, ELL = g["friend"], g["sep"], g["ell"]


def reset_once() -> None:
    """Clear the warn_once memory. Tests only."""
    with _LOCK:
        _warned.clear()


def quiet_third_party() -> None:
    """Silence import-time chatter from chromadb / onnxruntime / KittenTTS.

    Deliberately narrow: telemetry env vars and ``warnings`` filters only. It
    must never capture stderr or set a global log level -- the point of this
    whole module is to make real degradation *more* visible, not less.
    Call before the heavy third-party imports.
    """
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for cat in (UserWarning, FutureWarning, DeprecationWarning):
        warnings.filterwarnings(
            "ignore", category=cat,
            module=r"(onnxruntime|torch|kittentts|chromadb|phonemizer).*")


class _Null(io.TextIOBase):
    """Discards. Not a StringIO: a muted process would otherwise accumulate one
    line per synth call for as long as Milo is up."""

    def write(self, s: str) -> int:
        return len(s)

    def writable(self) -> bool:
        return True

    def flush(self) -> None:
        pass


_NULL = _Null()
_mute_depth = 0
_mute_saved: list = []
_mute_lock = threading.Lock()


@contextlib.contextmanager
def muted():
    """Swallow third-party ``print`` output for a bounded block.

    ``KittenTTS.generate`` prints ``Generating audio for text: ...`` on *every*
    call, and huggingface_hub warns about anonymous requests on model load.
    These are bare ``print`` calls, so ``quiet_third_party``'s warnings filters
    cannot reach them -- only a redirect can. Unmuted, a synth running on a TTS
    worker thread writes straight to stdout while the main thread has a reply
    line open, which lands the noise mid-sentence and bypasses the line gate
    entirely.

    **ui's own output is unaffected**, and that is what makes this safe rather
    than a blunt instrument: ``OUT`` holds a reference to the original stream
    object, not to ``sys.stdout``, so warnings and reply text keep flowing while
    everything else is dropped.

    **Reference-counted under a lock** because ``_synth`` runs concurrently on
    every TTS worker. Two naive save/restore blocks would interleave as
    save(real) / save(sink) / restore(real) / restore(sink) and leave stdout
    pointed at the sink for the rest of the process.

    A no-op when VERBOSE, so the chatter is one env var away.
    """
    global _mute_depth
    if VERBOSE:
        yield
        return
    with _mute_lock:
        _mute_depth += 1
        if _mute_depth == 1:
            _mute_saved[:] = [sys.stdout, sys.stderr]
            sys.stdout = sys.stderr = _NULL
    try:
        yield
    finally:
        with _mute_lock:
            _mute_depth -= 1
            if _mute_depth == 0 and _mute_saved:
                sys.stdout, sys.stderr = _mute_saved
                _mute_saved.clear()


# --------------------------------------------------------------------------- #
# Public surface
# --------------------------------------------------------------------------- #
def blank() -> None:
    _emit_spans([("", "")])


def event(text: str, *, detail: str = "") -> None:
    """A bullet line with an optional dim separator-plus-detail tail. Startup
    banner, state edges, tool calls, goodbye."""
    lines = wrap(text, _width(), indent=STREAM_INDENT, first=MARK + " ")
    for i, ln in enumerate(lines):
        spans = []
        if i == 0 and ln.startswith(MARK):
            spans.append((MARK, ACCENT))
            spans.append((ln[len(MARK):], ""))
        else:
            spans.append((ln, ""))
        if detail and i == len(lines) - 1:
            spans.append((f"  {SEP} {detail}", DIM))
        _emit_spans(spans)


def status(text: str) -> None:
    """The static listening/asleep indicator -- printed once per state edge,
    never rewritten, no countdown."""
    _emit_spans([(" " * STREAM_INDENT + f"{WAIT} {text}", DIM)])


def friend(text: str) -> None:
    """What Milo heard, unquoted. One per accepted turn."""
    lines = wrap(text, _width(), indent=STREAM_INDENT, first=FRIEND + " ")
    for i, ln in enumerate(lines):
        if i == 0 and ln.startswith(FRIEND):
            _emit_spans([(FRIEND, DIM), (ln[len(FRIEND):], "")])
        else:
            _emit_spans([(ln, "")])


def step(label: str, value: str, *, ok: bool = True) -> None:
    """One line of the startup checklist.

    Emitted the moment its step finishes, which is the append-only substitute
    for a progress bar: progress is the arrival of the next line.
    """
    head = f"{' ' * NEST_GLYPH_INDENT}{NEST} {label:<9}"
    style = DIM if ok else YELLOW
    for ln in wrap(value, _width(), indent=len(head), first=head):
        _emit_spans([(ln, style)])


def result(text: str, *, failed: bool = False) -> None:
    """The nested tool result.

    Splits on newlines into logical lines *first* -- that is what stops
    check_health's nine-line report from arriving as one long line full of
    literal escapes, and it is why the call site must stop using ``!r``.
    """
    max_lines = VERBOSE_RESULT_MAX_LINES if VERBOSE else RESULT_MAX_LINES
    max_chars = VERBOSE_RESULT_MAX_CHARS if VERBOSE else RESULT_MAX_CHARS
    logical = [ln.rstrip() for ln in str(text).split("\n")]
    logical = [ln for ln in logical if ln.strip()] or ["(no output)"]
    shown = logical[:max_lines]
    dropped = len(logical) - len(shown)
    style = RED if failed else DIM
    w = _width()
    for i, ln in enumerate(shown):
        if len(ln) > max_chars:
            ln = ln[:max_chars].rstrip() + ELL
        first = (f"{' ' * NEST_GLYPH_INDENT}{NEST} " if i == 0
                 else " " * NEST_BODY_INDENT)
        for phys in wrap(ln, w, indent=NEST_BODY_INDENT, first=first):
            _emit_spans([(phys, style)])
    if dropped > 0:
        plural = "line" if dropped == 1 else "lines"
        _emit_spans([(f"{' ' * NEST_BODY_INDENT}{ELL} +{dropped} {plural}", DIM)])


def block(text: str) -> None:
    """Nested text with no line or length cap, for output asked for by name
    (/health, /memory) rather than a tool result scrolling past. Blank lines
    are kept, so a prompt's paragraphs stay readable."""
    w = _width()
    for i, ln in enumerate(str(text).split("\n")):
        first = (f"{' ' * NEST_GLYPH_INDENT}{NEST} " if i == 0
                 else " " * NEST_BODY_INDENT)
        if not ln.strip():
            _emit_spans([("", "")])
            continue
        for phys in wrap(ln.rstrip(), w, indent=NEST_BODY_INDENT, first=first):
            _emit_spans([(phys, DIM)])


def note(text: str) -> None:
    """Dim internals, verbose only.

    The VERBOSE check comes *before* the line gate on purpose: a suppressed note
    must not close an open streaming line and split Milo's sentence in two.
    """
    if not VERBOSE:
        return
    for ln in wrap(text, _width(), indent=STREAM_INDENT,
                   first=" " * STREAM_INDENT):
        _emit_spans([(ln, DIM)])


def warn(text: str) -> None:
    """Always shown. Degradation his friend should know about."""
    head = " " * STREAM_INDENT + "! "
    for ln in wrap(text, _width(), indent=len(head), first=head):
        _emit_spans([(ln, YELLOW)])


def warn_once(key: str, text: str) -> None:
    """First occurrence warns; repeats drop to ``note``.

    Keys are shared across modules: ``loop.py``'s and ``stt.py``'s
    whisper-cli-fallback messages are literally the same event, as are the three
    separate "memory disabled at import" guards in ``loop``/``tools``/``health``
    -- so a broken venv prints one line instead of three.
    """
    with _LOCK:
        first = key not in _warned
        _warned.add(key)
    if first:
        warn(text)
    else:
        note(text)


def error(title: str, *lines: str) -> None:
    """A red bullet plus dim indented continuations, emitted atomically.

    The lock is held across the whole block so a background message cannot land
    inside it. This is the shape the LLM failure wants: message, endpoint, hint.
    """
    with _LOCK:
        for ln in wrap(title, _width(), indent=STREAM_INDENT, first=MARK + " "):
            _emit_spans([(ln, RED)])
        for extra in lines:
            if not str(extra).strip():
                continue
            for ln in wrap(extra, _width(), indent=STREAM_INDENT * 2,
                           first=" " * STREAM_INDENT):
                _emit_spans([(ln, DIM)])


def stream(text: str) -> None:
    """Write the next piece of Milo's reply, paced to speech.

    Called once per TTS chunk, at the moment the chunk is handed to synth, so
    the terminal tracks roughly what he is saying. Opens the bullet paragraph
    lazily on the first chunk (a tool-only turn never prints an empty bullet),
    tracks the column itself, and word-wraps with a hanging indent. If a
    background thread closed the physical line, the paragraph resumes at the
    indent with no second bullet.
    """
    global _col, _stream_open, _stream_width, _prompt_open, _prompt_shown
    body = _sanitize(text).strip()
    if not body:
        return
    try:
        with _LOCK:
            if VERBOSE:
                # One chunk per line: the chunk boundaries stay visible (which
                # was the only real value of the old [tts] reprs) and the open
                # line invariant becomes trivial.
                first = not _stream_open
                _stream_open = True
                if first:
                    _emit_spans([(MARK, ACCENT), (" " + body, "")])
                else:
                    _emit_spans([(" " * STREAM_INDENT + body, "")])
                return

            if not _stream_open:
                _stream_open = True
                # Sample the width once per paragraph: a mid-reply resize would
                # otherwise produce a ragged block.
                _stream_width = _width()
                if _col is not None:
                    OUT.write("\n")
                    _col = None
                    _prompt_open, _prompt_shown = False, ""
                _put(ACCENT + MARK + RESET if COLOR else MARK, cols=len(MARK))
                _put(" ")
            elif _col is None:
                _put(" " * STREAM_INDENT)

            w = _stream_width
            for word in body.split():
                sep = 1 if (_col or 0) > STREAM_INDENT else 0
                if sep and (_col or 0) + sep + len(word) > w:
                    _newline_indent()
                    sep = 0
                if sep:
                    _put(" ")
                while (_col or 0) + len(word) > w and w - (_col or 0) > 1:
                    take = w - (_col or 0)
                    _put(word[:take])
                    word = word[take:]
                    _newline_indent()
                _put(word)
            OUT.flush()
    except Exception:
        pass


def stream_end() -> None:
    """Close the reply paragraph. No-op if nothing is open."""
    global _col, _stream_open, _prompt_open, _prompt_shown
    with _LOCK:
        if _col is not None:
            try:
                OUT.write("\n")
                OUT.flush()
            except Exception:
                pass
            _col = None
            _prompt_open, _prompt_shown = False, ""
        _stream_open = False


def _dur(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s"


def turn_time(seconds: float) -> None:
    """The one timing affordance: total wall clock for a spoken turn.

    Branches on the line state, which is what lets ``reply()`` cover all four of
    its exit paths with a single call in a ``finally``. If Milo's paragraph is
    still open the time appends to his last line; if an error block or a tool
    result closed it, the time gets its own dim line.
    """
    global _stream_open
    txt = f"{SEP} {_dur(seconds)}"
    with _LOCK:
        # An open prompt line is the friend's half-typed text, never Milo's
        # last sentence -- the time takes its own line instead.
        if _col is not None and not _prompt_open:
            try:
                _put("  ")
                _put(DIM + txt + RESET if COLOR else txt, cols=len(txt))
            except Exception:
                pass
            stream_end()
        else:
            _stream_open = False
            _emit_spans([(" " * STREAM_INDENT + txt, DIM)])


# --------------------------------------------------------------------------- #
# The typed-input prompt (driven by keys.py)
# --------------------------------------------------------------------------- #
# One more kind of open line, next to Milo's reply paragraph. It is capped at a
# single physical line -- past the width it shows an ellipsis plus the tail -- so
# the one cursor move it makes, "\b \b" to erase the last character, never has
# to cross a wrap. A background line closes it like any open line and it is
# *not* redrawn from _emit_spans (that runs once per physical line, so a
# multi-line block would leave a prompt copy between every line); keys.py
# redraws it on the next keypress or when the loop goes back to waiting.
def _prompt_visible(text: str) -> str:
    avail = _width() - len(FRIEND) - 1
    if len(text) <= avail:
        return text
    return ELL + text[-max(1, avail - len(ELL)):]


def prompt_update(text: str) -> None:
    """Make the prompt line show ``text``: erase back to the common prefix of
    what is on screen, then write the rest. Opens a fresh line if none is open.
    An empty ``text`` with no prompt open draws nothing."""
    global _col, _prompt_open, _prompt_shown
    text = _sanitize(text)
    try:
        with _LOCK:
            if not _prompt_open:
                if not text:
                    return
                if _col is not None:
                    OUT.write("\n")
                    _col = None
                _put(DIM + FRIEND + RESET if COLOR else FRIEND, cols=len(FRIEND))
                _put(" ")
                _prompt_open, _prompt_shown = True, ""
            target = _prompt_visible(text)
            p = 0
            while (p < len(_prompt_shown) and p < len(target)
                   and _prompt_shown[p] == target[p]):
                p += 1
            n = len(_prompt_shown) - p
            if n:
                OUT.write("\b \b" * n)
                _col = (_col or 0) - n
            if target[p:]:
                _put(target[p:])
            _prompt_shown = target
            OUT.flush()
    except Exception:
        pass


def prompt_commit(text: str) -> None:
    """Turn the prompt into the friend line for a sent turn. If the whole text
    is already on screen that's just a newline; otherwise (it overflowed, or was
    never drawn) the line is erased and the full text printed via ``friend``."""
    global _col, _prompt_open, _prompt_shown
    text = _sanitize(text)
    try:
        with _LOCK:
            if _prompt_open and _prompt_shown == text:
                OUT.write("\n")
                OUT.flush()
                _col = None
                _prompt_open, _prompt_shown = False, ""
                return
            if _prompt_open:
                # Back over the partial line so it doesn't sit in the scrollback
                # above the full one. Same one-line guarantee as prompt_update.
                OUT.write("\b \b" * (_col or 0))
                _col = None
                _prompt_open, _prompt_shown = False, ""
            friend(text)
    except Exception:
        pass


def ascii_art(lines: list[str], styles: list[str] | None = None) -> None:
    """
    Print a block of ASCII art. If styles is None, it defaults to
    BLUE for the whole block. Each line is emitted via the line‑gate so it interleaves
    correctly with other UI output.
    """
    if not lines:
        return
    default_styles = [BLUE]
    use_styles = styles if styles is not None else default_styles
    for i, line in enumerate(lines):
        style = use_styles[i % len(use_styles)]
        _emit_spans([(line, style)])

refresh()
