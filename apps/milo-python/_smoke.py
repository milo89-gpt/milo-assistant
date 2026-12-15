"""Lightweight checks: imports, has_wake_word, chunk_stream, stt.transcribe, tools."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import loop, listen, stt, llm, speak, tools  # noqa: F401

print("== has_wake_word ==")
cases = [
    ("Milo, what time is it?", True),
    ("Hey Milo what's the weather", True),
    ("hello there", False),
    ("milo", True),
    ("MILO! tell me a joke", True),
    ("Milos are common in Italy", False),
    ("the milord arrived", False),
    ("Malo, what time is it?", True),
    ("My love, tell me a joke", True),
    ("my lovely garden", False),
    ("Carmalo is a town", False),
    # Whisper mishears, all treated as the wake word.
    ("Mylar, what time is it?", True),
    ("Myler, tell me a joke", True),
    ("Miller, what's the weather", True),
    ("My little, what time is it?", True),
    ("hey my little how are you", True),
    ("MYLAR!", True),
    # Near misses: the trailing \b has to keep these asleep.
    ("my littlest cousin", False),
    ("the Millers arrived", False),
    ("wrapped in mylars", False),
    ("a smylo is not a word", False),
]
for tx, want in cases:
    got = loop.has_wake_word(tx)
    ok = (got == want)
    print(f"  {'OK ' if ok else 'BAD'} {tx!r:40s} -> {got!r}  want={want!r}")

print("== strip_wake_word ==")
strip_cases = [
    ("Milo, what time is it?", "what time is it?"),
    ("Hey Milo what's the weather", "Hey what's the weather"),
    ("Malo, tell me a joke", "tell me a joke"),
    ("My love what's up", "what's up"),
    ("MILO!", ""),
    ("milo", ""),
    # Two-word mishears must strip BOTH words, not leave a dangling "my".
    ("My little, what time is it?", "what time is it?"),
    ("Mylar, tell me a joke", "tell me a joke"),
    ("Myler what's the weather", "what's the weather"),
    ("Miller, set a timer", "set a timer"),
    ("My little", ""),
    ("miller", ""),
]
for tx, want in strip_cases:
    got = loop.strip_wake_word(tx)
    ok = (got == want)
    print(f"  {'OK ' if ok else 'BAD'} {tx!r:40s} -> {got!r}  want={want!r}")

print("== chunk_stream ==")
def fake_stream(s, step=3):
    for i in range(0, len(s), step):
        yield s[i:i+step]
text = "Hi there! I'm Milo, your slightly snarky friend. Did you have a nice walk today, my dude?"
chunks = list(loop.chunk_stream(fake_stream(text)))
for c in chunks:
    print(f"  [{c}]")

print("== tool wiring ==")
# A tool missing from TOOL_LABEL_TEXTS is silently skipped at play time
# (loop.py's _play_announcements), so it would ship announcing nothing. Catch
# that here rather than noticing it by ear.
_names = [t["function"]["name"] for t in tools.TOOLS_SCHEMA]
_no_handler = [n for n in _names if n not in tools._HANDLERS]
_no_label = [n for n in _names if n not in loop.TOOL_LABEL_TEXTS]
# The prompt no longer lists every tool (the schemas describe them), so there's
# no prompt check. A tool the prompt does name must still exist, though.
import re as _re
_no_prompt = [w for w in set(_re.findall(r"\b[a-z]+_[a-z_]+\b", loop.SYSTEM_PROMPT))
              if w not in _names and w != "confirmed"]
_orphans = [n for n in tools._HANDLERS if n not in _names]
ok = (not (_no_handler or _no_label or _no_prompt or _orphans)
      and len(_names) == len(set(_names)))
print(f"  {'OK ' if ok else 'BAD'} {len(_names)} tools all have a handler + "
      f"announcement, and every tool the prompt names exists")
if not ok:
    print(f"      no handler: {_no_handler}  no label: {_no_label}  "
          f"prompt names unknown tools: {_no_prompt}  orphans: {_orphans}")

print("== tool-call leak filter ==")
# A tool call the server failed to parse arrives as plain content; it must
# never reach the speaker, even when the marker is split across tokens.
def _leak_run(pieces):
    f = loop._LeakFilter()
    out = "".join(f.feed(p) for p in pieces) + f.flush()
    return out, f.leaked
leak_cases = [
    (["Sure. ", "<tool", "_call> <function=move_items>", " x"], ("Sure. ", True)),
    (["On it <", "fun", "ction=read_file>"], ("On it ", True)),
    (["a <b> tag and 3 < 4"], ("a <b> tag and 3 < 4", False)),
    (["ends with <to"], ("ends with <to", False)),          # held, then flushed
    (["no markers at all"], ("no markers at all", False)),
]
for pieces, want in leak_cases:
    got = _leak_run(pieces)
    print(f"  {'OK ' if got == want else 'BAD'} {''.join(pieces)!r:45s} -> {got!r}")

print("== tools.dispatch ==")
ct = tools.dispatch("check_time", {})
ok = isinstance(ct, str) and any(c.isdigit() for c in ct)
print(f"  {'OK ' if ok else 'BAD'} check_time -> {ct!r}")

# Live health report against whatever servers happen to be up. The offline
# formatting/degraded-path coverage lives in _smoke_health.py; this only proves
# the tool routes and doesn't hit dispatch's catch-all.
ch = tools.dispatch("check_health", {})
ok = isinstance(ch, str) and "Overall:" in ch and not ch.startswith("Tool ")
print(f"  {'OK ' if ok else 'BAD'} check_health -> {ch.splitlines()[-1]!r}")

# Real search, but no bump: a smoke run must not promote real memories.
_bump = getattr(tools.memory, "bump_cold", None)
try:
    if _bump:
        tools.memory.bump_cold = lambda *a, **k: None
    rc = tools.dispatch("recall", {"query": "test"})
    ok = isinstance(rc, str) and len(rc) > 0
    print(f"  {'OK ' if ok else 'BAD'} recall      -> {rc!r}")
except Exception as e:
    print(f"  SKIP recall      ({type(e).__name__}: {e})")
finally:
    if _bump:
        tools.memory.bump_cold = _bump

# save_memory has no confirm gate (#16): it saves on the first call, so a real
# save here would write the real store. Check the schema only; the saving cases
# run against a temp dir in `_smoke_writer.py --offline`.
_sv = next(t["function"] for t in tools.TOOLS_SCHEMA if t["function"]["name"] == "save_memory")
ok = ("confirmed" not in _sv["parameters"]["properties"]
      and "confirmed" not in _sv["parameters"].get("required", []))
print(f"  {'OK ' if ok else 'BAD'} save_nogate -> schema has no confirmed flag")

# Empty save (confirmed but nothing to save) -> graceful.
sv_empty = tools.dispatch("save_memory", {"learnings": [], "confirmed": True})
ok = isinstance(sv_empty, str) and "Nothing" in sv_empty
print(f"  {'OK ' if ok else 'BAD'} save_empty  -> {sv_empty!r}")

# Web search smoke: empty query short-circuits; a real query hits Google.
ws_empty = tools.dispatch("web_search", {"query": ""})
ok = isinstance(ws_empty, str) and "No query" in ws_empty
print(f"  {'OK ' if ok else 'BAD'} web_empty   -> {ws_empty!r}")

ws = tools.dispatch("web_search", {"query": "python release notes", "num_results": 3})
ok = isinstance(ws, str) and len(ws) > 0
print(f"  {'OK ' if ok else 'BAD'} web_search  -> {ws[:200]!r}{'...' if len(ws) > 200 else ''}")

unk = tools.dispatch("nope", {})
ok = isinstance(unk, str) and "Unknown" in unk
print(f"  {'OK ' if ok else 'BAD'} unknown     -> {unk!r}")

print("== stt.transcribe ==")
wav = r"C:\Users\milo\milo\audio\input\test.wav"
if os.path.exists(wav):
    out = stt.transcribe(wav)
    print(f"  transcript: {out!r}")
else:
    print(f"  (skipped: {wav} not found)")
