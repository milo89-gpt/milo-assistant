"""Smoke test for Milo's terminal UI (ui.py).

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_ui.py

Fully offline, and needs no terminal at all: ui.OUT is a module global read at
call time, so pointing it at an io.StringIO is the whole harness -- the same
trick _smoke_docs.py uses for DOCS_DIR and _smoke_contacts.py uses for DB_PATH.
Width is pinned by faking shutil.get_terminal_size so every wrapping assertion
is deterministic.

Two tests here are structural guards rather than behaviour checks, in the spirit
of docs.write_doc's exclusive "x" mode:

  * test_no_cursor_control asserts the output contains no carriage returns and
    no cursor-movement sequences. If someone later adds a spinner or a live
    region, this fails instead of the scrollback.
  * test_no_bare_prints scans the runtime modules for leftover print() calls, so
    the convention cannot silently rot the way the old 17 prefixes did.
"""
from __future__ import annotations

import io
import os
import re
import sys
import threading

import ui

FAILED: list[str] = []

WIDTH = 40          # usable width ui._width() should report
HERE = os.path.dirname(os.path.abspath(__file__))

# This file's own labels quote the glyphs, and it bypasses ui (which would have
# fallen back to ascii for a cp1252 console). Force utf-8 so a failure message
# is readable rather than a UnicodeEncodeError on top of the real failure.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def check(cond: bool, label: str) -> None:
    if cond:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}")
        FAILED.append(label)


def _fake_size(fallback=(80, 24)):
    # ui._width() returns min(cols, MAX_WIDTH) - 1, so report WIDTH + 1.
    return os.terminal_size((WIDTH + 1, 24))


ui.shutil.get_terminal_size = _fake_size


def _fresh(**kw) -> io.StringIO:
    """A clean sink with every capability pinned. Explicit overrides only --
    never let the real environment leak into an assertion."""
    buf = io.StringIO()
    opts = {"color": False, "ascii_only": False, "verbose": False}
    opts.update(kw)
    ui.refresh(out=buf, **opts)
    ui.stream_end()
    ui.reset_once()
    buf.seek(0)
    buf.truncate(0)
    return buf


# --------------------------------------------------------------------------- #
def test_sink() -> None:
    print("== sink isolation ==")
    real, sys.stdout = sys.stdout, io.StringIO()
    try:
        buf = _fresh()
        ui.event("hello")
        ui.stream("some reply")
        ui.stream_end()
        leaked = sys.stdout.getvalue()
    finally:
        sys.stdout = real
    check(leaked == "", "nothing leaks to the real stdout")
    check("hello" in buf.getvalue(), "output lands in the injected sink")


def test_wrap() -> None:
    print("== wrapping ==")
    words = [f"w{i:02d}" for i in range(60)]
    buf = _fresh()
    for i in range(0, len(words), 6):
        ui.stream(" ".join(words[i:i + 6]))
    ui.stream_end()
    lines = buf.getvalue().splitlines()
    check(len(lines) > 1, f"a 60-word reply wrapped onto {len(lines)} lines")
    check(all(len(ln) <= WIDTH for ln in lines),
          f"no line exceeds {WIDTH} columns (max {max(len(l) for l in lines)})")
    conts = lines[1:]
    check(all(ln.startswith("  ") and not ln.startswith("   ") for ln in conts),
          "every continuation line hangs at exactly 2 spaces")
    flat = " ".join(ln.strip() for ln in lines)
    check(flat == ui.MARK + " " + " ".join(words),
          "no word was dropped, split or reordered")

    # A token longer than the line must be hard-split, not run off the edge.
    buf = _fresh()
    ui.stream("x" * 120)
    ui.stream_end()
    check(all(len(ln) <= WIDTH for ln in buf.getvalue().splitlines()),
          "an over-long token is hard-split")

    # wrap() is pure, so assert it directly too.
    out = ui.wrap("alpha beta gamma delta", 16, indent=2, first="> ")
    check(out == ["> alpha beta", "  gamma delta"], f"wrap() is pure: {out}")


def test_chunk_join() -> None:
    print("== chunk joining ==")
    buf = _fresh()
    ui.stream("Hello there,")
    ui.stream("friend.")
    ui.stream_end()
    check(buf.getvalue().rstrip("\n") == f"{ui.MARK} Hello there, friend.",
          "chunks join with exactly one space")

    buf = _fresh()
    ui.stream("a\nb\tc\rd")
    ui.stream_end()
    got = buf.getvalue().rstrip("\n")
    check(got == f"{ui.MARK} a b c d",
          f"control characters inside a chunk collapse to spaces: {got!r}")

    buf = _fresh()
    ui.stream("   ")
    check(buf.getvalue() == "", "a whitespace-only chunk opens no bullet")


def test_line_gate() -> None:
    print("== the line gate ==")
    buf = _fresh()
    ui.stream("hello")
    ui.warn("boom")
    ui.stream("world")
    ui.stream_end()
    lines = buf.getvalue().splitlines()
    check(len(lines) == 3, f"three lines, warn got its own: {lines}")
    check(lines[0] == f"{ui.MARK} hello", "the open line was closed, not overwritten")
    check(lines[1].lstrip().startswith("! boom"),
          "the background message starts its own line")
    check(lines[2] == "  world",
          "the paragraph resumes at the hanging indent")
    check(buf.getvalue().count(ui.MARK) == 1,
          "resuming does NOT emit a second bullet")


def test_gate_under_threads() -> None:
    print("== the line gate under threads ==")
    n_threads, per_thread = 8, 100
    words = [f"w{i:04d}" for i in range(400)]
    buf = _fresh()

    def bg(idx: int) -> None:
        for j in range(per_thread):
            ui.warn(f"BG-{idx:02d}-{j:03d}")

    threads = [threading.Thread(target=bg, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for i in range(0, len(words), 4):
        ui.stream(" ".join(words[i:i + 4]))
    for t in threads:
        t.join()
    ui.stream_end()

    lines = buf.getvalue().splitlines()
    bg_lines = [ln for ln in lines if "BG-" in ln]
    text_lines = [ln for ln in lines if "BG-" not in ln]
    check(len(bg_lines) == n_threads * per_thread,
          f"all {n_threads * per_thread} background lines survived "
          f"({len(bg_lines)})")
    check(all(ln.lstrip().startswith("! BG-") for ln in bg_lines),
          "every background line begins at the start of its own line")
    check(all(len(set(re.findall(r"BG-\d\d-\d\d\d", ln))) == 1
              for ln in bg_lines),
          "no two background lines were spliced together")
    flat = " ".join(ln.strip() for ln in text_lines).replace(ui.MARK, "").split()
    check(flat == words,
          "the streamed reply is intact and in order under interleaving")


def test_result_truncation() -> None:
    print("== result truncation ==")
    report = "\n".join(f"line {i} of the health report" for i in range(10))
    buf = _fresh()
    ui.result(report)
    out = buf.getvalue()
    lines = out.splitlines()
    check(len(lines) == ui.RESULT_MAX_LINES + 1,
          f"{ui.RESULT_MAX_LINES} lines plus a tally ({len(lines)})")
    check(lines[0].lstrip().startswith(ui.NEST), "the first line carries the glyph")
    check(all(ln.startswith("    ") for ln in lines[1:]),
          "continuations align under the glyph at column 4")
    check(f"{ui.ELL} +6 lines" in lines[-1], f"the tally reads right: {lines[-1]!r}")
    check("\\n" not in out,
          "a multi-line result renders as real lines, never literal escapes")

    buf = _fresh()
    ui.result("z" * 5000)
    out = buf.getvalue()
    check(ui.ELL in out, "one enormous line is char-capped")
    check("+" not in out, "a char-capped single line gets no +N tally")
    check(len(out) < ui.RESULT_MAX_CHARS + 200, f"and stays bounded ({len(out)})")

    buf = _fresh(verbose=True)
    ui.result("z" * 20000)
    check(len(buf.getvalue()) < ui.VERBOSE_RESULT_MAX_CHARS + 400,
          "verbose raises the cap but never removes it")

    buf = _fresh()
    ui.result("")
    check("(no output)" in buf.getvalue(), "an empty result says so")


def test_sanitize() -> None:
    print("== sanitizing tool text ==")
    hostile = "\x1b[2J\x1b[31mred\r\x07\x00 text"
    buf = _fresh()
    ui.result(hostile)
    out = buf.getvalue()
    check("\x1b" not in out, "no escape sequence survives with color off")
    check("\r" not in out and "\x07" not in out and "\x00" not in out,
          "no control characters survive")
    check("red" in out and "text" in out, "the readable text is preserved")

    buf = _fresh(color=True)
    ui.result(hostile)
    seqs = set(re.findall(r"\x1b\[[0-9;]*m", buf.getvalue()))
    check(seqs <= {ui.DIM, ui.RESET},
          f"with color on, only our own styles appear: {seqs}")


def test_ascii_fallback() -> None:
    print("== ascii fallback ==")
    buf = _fresh(ascii_only=True)
    ui.event("starting")
    ui.step("chat", "gpt-oss-120b")
    ui.status("asleep")
    ui.friend("hello milo")
    ui.result("a\nb\nc\nd\ne\nf")
    ui.stream("some reply")
    ui.turn_time(4.05)
    out = buf.getvalue()
    check(all(g not in out for g in ui._UNI.values()),
          "no unicode glyph leaks through")
    check(out.isascii(), "the whole buffer is ascii")
    check(out.splitlines()[0].startswith("* "), "the bullet falls back to '*'")


def test_color_strip() -> None:
    print("== color stripping ==")

    def script() -> str:
        ui.event("Milo starting", detail="Ctrl-C to exit")
        ui.step("chat", "gpt-oss-120b", ok=True)
        ui.step("memory", "sweep failed", ok=False)
        ui.friend("what is the weather in indy")
        ui.event("web_search(indy weather)")
        ui.result("1. clear, 71F\n2. forecast\n3. radar\n4. alerts\n5. more")
        ui.stream("It is seventy one and clear right now, pretty nice out.")
        ui.turn_time(4.05)
        ui.warn("stt: whisper-server down")
        ui.error("llm error: 429", "endpoint: https://api.groq.com", "rate limited")
        ui.status("asleep")
        return ui.OUT.getvalue()

    buf = _fresh(color=False)
    plain = script()
    buf = _fresh(color=True)
    colored = script()
    check("\x1b" in colored, "color mode actually emits styles")
    check(ui.strip_ansi(colored) == plain,
          "styled output strips byte-for-byte back to the plain form")
    # The invariant is balance *within* a line, not "ends with RESET": stream()
    # emits accent+glyph+reset and then plain words, so a styled line
    # legitimately ends in unstyled text. Every opener must still be closed
    # before the newline, or the colour bleeds down the scrollback.
    def balanced(ln: str) -> bool:
        codes = re.findall(r"\x1b\[[0-9;]*m", ln)
        return codes.count(ui.RESET) * 2 == len(codes)

    check(all(balanced(ln) for ln in colored.splitlines()),
          "every style opened on a line is reset on that same line")


def test_no_cursor_control() -> None:
    print("== append-only ==")
    buf = _fresh(color=True)
    ui.event("x")
    ui.stream("a reply that is long enough to need wrapping somewhere here")
    ui.warn("interrupt")
    ui.stream("more")
    ui.turn_time(1.0)
    ui.result("a\nb")
    ui.status("asleep")
    out = buf.getvalue()
    check("\r" not in out, "no carriage returns")
    check(re.search(r"\x1b\[[0-9;]*[ABCDEFGHJKsu]", out) is None,
          "no cursor-movement or erase sequences")


def test_verbose_gate() -> None:
    print("== verbosity ==")
    buf = _fresh(verbose=False)
    ui.stream("hello")
    ui.note("internal detail")
    ui.stream("world")
    ui.stream_end()
    out = buf.getvalue()
    check("internal detail" not in out, "note() is silent when quiet")
    check(out.rstrip("\n") == f"{ui.MARK} hello world",
          "a suppressed note does NOT close the open line")

    buf = _fresh(verbose=True)
    ui.note("internal detail")
    check("internal detail" in buf.getvalue(), "note() speaks when verbose")

    buf = _fresh(verbose=True)
    ui.stream("Hello there,")
    ui.stream("friend.")
    ui.stream_end()
    lines = buf.getvalue().splitlines()
    check(lines == [f"{ui.MARK} Hello there,", "  friend."],
          f"verbose puts one chunk per line: {lines}")


def test_warn_once() -> None:
    print("== warn_once ==")
    buf = _fresh(verbose=False)
    ui.warn_once("stt-fallback", "whisper-server down")
    ui.warn_once("stt-fallback", "whisper-server down")
    ui.warn_once("psutil", "psutil missing")
    out = buf.getvalue()
    check(out.count("whisper-server down") == 1, "a repeat is suppressed when quiet")
    check("psutil missing" in out, "a different key still warns")

    buf = _fresh(verbose=True)
    ui.warn_once("k", "first")
    ui.warn_once("k", "second")
    check(buf.getvalue().count("second") == 1, "verbose still shows the repeat")


def test_turn_time() -> None:
    print("== turn time ==")
    buf = _fresh()
    ui.stream("done")
    # 4.14 rather than 4.05: f"{4.05:.1f}" is "4.0" in binary float, so the
    # assertion would be testing float repr instead of the format string.
    ui.turn_time(4.14)
    lines = buf.getvalue().splitlines()
    check(len(lines) == 1 and lines[0] == f"{ui.MARK} done  {ui.SEP} 4.1s",
          f"an open line gets the time appended: {lines}")

    buf = _fresh()
    ui.result("some tool output")
    ui.turn_time(6.3)
    lines = buf.getvalue().splitlines()
    check(len(lines) == 2 and lines[1] == f"  {ui.SEP} 6.3s",
          f"a closed line gets the time on its own line: {lines}")
    check(buf.getvalue().count(ui.SEP) == 1, "exactly one timing mark either way")
    check(ui._dur(72.5) == "1m12s" and ui._dur(0.04) == "0.0s",
          f"durations format: {ui._dur(72.5)}")


def test_width() -> None:
    print("== width handling ==")
    check(ui._width() == WIDTH, f"the faked width is honoured ({ui._width()})")

    def boom(fallback=(80, 24)):
        raise OSError("no tty")

    ui.shutil.get_terminal_size = boom
    try:
        check(ui._width() == ui.FALLBACK_WIDTH - 1,
              f"a failing probe falls back ({ui._width()})")
        ui.shutil.get_terminal_size = lambda fallback=(80, 24): os.terminal_size((500, 24))
        check(ui._width() == ui.MAX_WIDTH - 1,
              f"a very wide terminal is clamped ({ui._width()})")
    finally:
        ui.shutil.get_terminal_size = _fake_size


def test_never_raises() -> None:
    print("== totality ==")

    class Hostile(io.StringIO):
        def write(self, s):
            raise OSError("device gone")

        def flush(self):
            raise OSError("device gone")

    ui.refresh(out=Hostile(), color=True, ascii_only=False, verbose=True)
    try:
        for call in (lambda: ui.event("x", detail="y"),
                     lambda: ui.status("x"),
                     lambda: ui.friend("x"),
                     lambda: ui.step("a", "b"),
                     lambda: ui.result("a\nb"),
                     lambda: ui.note("x"),
                     lambda: ui.warn("x"),
                     lambda: ui.warn_once("k", "x"),
                     lambda: ui.error("x", "y"),
                     lambda: ui.stream("x y z"),
                     lambda: ui.turn_time(1.0),
                     ui.stream_end,
                     ui.blank):
            call()
        check(True, "no public function raises on a dead sink")
    except Exception as e:
        check(False, f"a public function raised: {type(e).__name__}: {e}")
    finally:
        _fresh()


def test_muted() -> None:
    print("== muting third-party prints ==")
    buf = _fresh()
    real = sys.stdout
    with ui.muted():
        print("kittentts noise")      # a third-party bare print
        ui.event("milo still speaks")  # ui holds the original stream
        inside = sys.stdout
    check(sys.stdout is real, "stdout is restored on exit")
    check(inside is not real, "stdout really was swapped inside")
    check("milo still speaks" in buf.getvalue(),
          "ui output is unaffected by the mute")

    # The nesting leak: two naive save/restore blocks interleave as
    # save(real)/save(sink)/restore(real)/restore(sink) and strand stdout on the
    # sink for the rest of the process. _synth runs on every TTS worker at once,
    # so this is the realistic case, not a contrived one.
    errors: list[str] = []
    barrier = threading.Barrier(4)

    def worker() -> None:
        try:
            with ui.muted():
                barrier.wait(5)
                print("noise")
                barrier.wait(5)
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")

    ts = [threading.Thread(target=worker) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    check(not errors, f"concurrent mutes don't raise ({errors})")
    check(sys.stdout is real,
          "stdout survives 4 concurrent mutes (reference counting holds)")

    # Verbose is a no-op, so the chatter is one env var away.
    _fresh(verbose=True)
    with ui.muted():
        passthrough = sys.stdout is real
    check(passthrough, "verbose makes muted() a no-op")
    _fresh()


def _screen(s: str) -> list[str]:
    """What a terminal shows for ``s``: applies the prompt's "\\b" erases."""
    rows: list[list[str]] = [[]]
    cur = 0
    for ch in s:
        if ch == "\n":
            rows.append([])
            cur = 0
        elif ch == "\b":
            cur = max(0, cur - 1)
        else:
            row = rows[-1]
            if cur >= len(row):
                row.extend(" " * (cur - len(row) + 1))
            row[cur] = ch
            cur += 1
    out = ["".join(r).rstrip() for r in rows]
    while out and not out[-1]:
        out.pop()
    return out


def test_prompt() -> None:
    print("== typed-input prompt ==")
    buf = _fresh()
    for t in ("h", "hi", "h", "hey"):
        ui.prompt_update(t)
    check(_screen(buf.getvalue()) == [f"{ui.FRIEND} hey"],
          f"typing and backspace render one line ({_screen(buf.getvalue())})")
    check(ui._col == len(f"{ui.FRIEND} hey"), "column tracks the erase")
    ui.prompt_commit("hey")
    check(buf.getvalue().endswith("\n") and ui._col is None and not ui._prompt_open,
          "commit of a fully shown line is just a newline")
    check(_screen(buf.getvalue()) == [f"{ui.FRIEND} hey"], "no duplicate friend line")

    buf = _fresh()
    ui.prompt_update("hello")
    ui.result("one\ntwo\nthree")
    check(not ui._prompt_open, "a background block closes the prompt")
    ui.prompt_update("hello!")
    scr = _screen(buf.getvalue())
    check(sum(ln.startswith(ui.FRIEND) for ln in scr) == 2,
          f"no prompt copy between the result's lines, one redraw after ({scr})")
    check(scr[-1] == f"{ui.FRIEND} hello!", "redraw is a fresh, complete line")

    buf = _fresh()
    ui.prompt_update("hi")
    ui.turn_time(1.5)
    scr = _screen(buf.getvalue())
    check(scr[0] == f"{ui.FRIEND} hi" and "1.5s" in scr[1],
          f"turn_time never appends to the prompt ({scr})")

    buf = _fresh()
    long = " ".join(f"word{i}" for i in range(20))
    for i in range(1, len(long) + 1):
        ui.prompt_update(long[:i])
    scr = _screen(buf.getvalue())
    check(len(scr) == 1 and len(scr[0]) <= WIDTH and ui.ELL in scr[0]
          and scr[0].endswith("word19"),
          f"an overflowing prompt stays on one line, showing the tail ({scr})")
    ui.prompt_commit(long)
    scr = _screen(buf.getvalue())
    check(ui.ELL not in "".join(scr)
          and " ".join(ln.strip() for ln in scr).replace(ui.FRIEND, "").split()
          == long.split(),
          f"commit replaces the clipped line with the full wrapped text ({scr})")

    buf = _fresh()
    ui.prompt_commit("typed blind")
    check(_screen(buf.getvalue()) == [f"{ui.FRIEND} typed blind"],
          "commit of a never-drawn line still prints the friend line")


def test_no_bare_prints() -> None:
    print("== no bare prints ==")
    # Developer-facing CLIs keep their own conventions and are exempt by name.
    exempt_funcs = {"speak.py": {"_repl"}}
    targets = ("loop.py", "stt.py", "llm.py", "speak.py", "tools.py",
               "health.py", "memory_writer.py", "docs.py", "mail.py",
               "listen.py", "memory.py", "keys.py")
    offenders: list[str] = []
    for name in targets:
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        skip_func = None
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if line.startswith("if __name__"):
                    break           # everything below is a self-test
                m = re.match(r"def (\w+)\(", line)
                if m:
                    skip_func = m.group(1) if m.group(1) in exempt_funcs.get(
                        name, ()) else None
                if skip_func:
                    continue
                if re.match(r"\s*print\(", line):
                    offenders.append(f"{name}:{n}")
    check(not offenders, f"every runtime print goes through ui ({offenders})")


def main() -> int:
    for test in (test_sink, test_wrap, test_chunk_join, test_line_gate,
                 test_gate_under_threads, test_result_truncation,
                 test_sanitize, test_ascii_fallback, test_color_strip,
                 test_no_cursor_control, test_verbose_gate, test_warn_once,
                 test_turn_time, test_width, test_muted, test_prompt,
                 test_never_raises, test_no_bare_prints):
        test()
    ui.refresh(out=sys.stdout)
    print()
    if FAILED:
        print(f"[smoke] {len(FAILED)} FAILED:")
        for f in FAILED:
            print(f"  - {f}")
        return 1
    print("[smoke] all ui checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
