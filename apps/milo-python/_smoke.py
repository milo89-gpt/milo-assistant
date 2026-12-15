"""Lightweight checks: imports, has_wake_word, chunk_stream, stt.transcribe, tools."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import loop, listen, stt, llm, speak, tools  # noqa: F401

# Never Milo's real stores: the task tools (#1) and the contact-name group pick (#9)
# open them. On Windows these paths are the live data.
import tempfile as _tempfile
from pathlib import Path as _Path
import contacts, history, memory, sessions, tasks  # noqa: E401
_SANDBOX = _Path(_tempfile.mkdtemp(prefix="milo-smoke-"))
tasks.DB_PATH, sessions.DB_PATH = _SANDBOX / "tasks.db", _SANDBOX / "sessions.db"
history.DB_PATH, contacts.DB_PATH = _SANDBOX / "history.db", _SANDBOX / "contacts.db"
memory.SQLITE_PATH, memory.CHROMA_DIR = _SANDBOX / "memory.db", _SANDBOX / "chroma"
loop.LAST_WAKE_FILE = _SANDBOX / "last_wake"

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

# Tool groups (#9): only core ships every request; the rest ship when the job
# needs them. A tool listed in no group is core, so it can't be hidden by a
# forgotten line - it shows up here as core instead.
import json as _json
_listed = [n for g in tools.TOOL_GROUPS.values() for n in g]
_twice = sorted({n for n in _listed if _listed.count(n) > 1})
_stale = sorted(set(_listed) - set(_names))
_unlisted = [n for n in _names if n not in _listed]
ok = (not _twice and not _stale
      and set(tools.GROUP_HELP) == set(tools.TOOL_GROUPS) - {tools.CORE})
print(f"  {'OK ' if ok else 'BAD'} every tool is in exactly one group"
      + (f" (in no group, so core: {_unlisted})" if _unlisted else ""))
if not ok:
    print(f"      in two groups: {_twice}  not a tool: {_stale}  "
          f"groups vs use_tools help: {sorted(tools.TOOL_GROUPS)} / {sorted(tools.GROUP_HELP)}")
ok = tools.schema_for(tools.TOOL_GROUPS) == tools.TOOLS_SCHEMA
print(f"  {'OK ' if ok else 'BAD'} every group on = the whole schema, in its own order")
# ~4 chars a token: core stays under ~1,300 tokens so small talk (core + a ~3k
# char prompt) stays near 2,000. A new tool belongs in a group, not core.
CORE_BUDGET_CHARS = 5200
_core = len(_json.dumps(tools.schema_for()))
print(f"  {'OK ' if _core <= CORE_BUDGET_CHARS else 'BAD'} core is {_core} chars "
      f"(~{_core // 4} tokens), budget {CORE_BUDGET_CHARS}; all tools "
      f"{len(_json.dumps(tools.TOOLS_SCHEMA))}")
_real_names = tools._contact_first_names
tools._contact_first_names = lambda: {"Sam"}
try:
    for said, want, unwanted in [
            ("check my inbox", {"mail"}, set()),
            ("how are you feeling", {"health"}, set()),
            ("hey, how's your day going?", set(), set(tools.GROUP_HELP)),
            ("what time is it", set(), set(tools.GROUP_HELP)),
            ("email Sam the route list", {"mail", "files", "contacts"}, {"health"}),
            ("tidy my desktop files into folders", {"files"}, {"mail", "health"}),
            ("is Sam around this week", {"contacts"}, set()),   # a contact's name
            ("then use pbi_mcp", {"business"}, set()),          # a tool's own name
            # the groups the merged PRs added (integration wiring)
            ("remind me at 3pm to call Sam", {"schedule"}, {"health"}),
            ("what did we talk about yesterday", {"past"}, {"mail"}),
            ("open that link and read the article", {"web"}, set()),
            ("wake_me in an hour", {"schedule"}, set())]:
        got = tools.pick_groups(said)
        ok = want <= got and not (got & unwanted)
        print(f"  {'OK ' if ok else 'BAD'} picks {said!r:35s} -> {sorted(got)}")
finally:
    tools._contact_first_names = _real_names

# Sticky for the job: on while a task is set, back to core once it's cleared.
_real_get_task, _task_now = tools.get_task, [""]
tools.get_task = lambda: _task_now[0]
try:
    tools.reset_groups()
    tools.open_groups("check my inbox", new_job=True)
    _task_now[0] = "answer Sam's email"
    a = tools.open_groups("what time is it", new_job=True)
    b = tools.open_groups("", new_job=False)                 # a resume / new round
    _task_now[0] = ""
    c = tools.open_groups("what time is it", new_job=True)
    ok = "mail" in a and "mail" in b and not c
    print(f"  {'OK ' if ok else 'BAD'} groups stick while a task is set: "
          f"{sorted(a)} / {sorted(b)} / then {sorted(c)}")
finally:
    tools.get_task = _real_get_task

# use_tools: free, turns a group on for the next step, says what it did.
tools.reset_groups()
r = tools.dispatch("use_tools", {"groups": ["files", "nope"]})
ok = ("files" in tools.active_groups() and "nope" in r
      and any(t["function"]["name"] == "move_items"
              for t in tools.schema_for(tools.active_groups()))
      and not loop._spends_budget(["use_tools"], 0))
print(f"  {'OK ' if ok else 'BAD'} use_tools turns files on, free -> {r!r}")
if not loop._history:   # sleep drops them (and never drains history here)
    loop._on_sleep_or_exit()
    ok = not tools.active_groups()
    print(f"  {'OK ' if ok else 'BAD'} sleep turns every group off")

# A tool whose group is off still runs: he sometimes calls one from memory.
tools.reset_groups()
_pbi_url = os.environ.pop("PBI_MCP_URL", None)
try:
    off = "pbi_mcp" not in [t["function"]["name"] for t in tools.schema_for(tools.active_groups())]
    r = tools.dispatch("pbi_mcp", {"tool": "client_stats"})   # no URL: no network
    ok = off and not r.startswith(("Unknown tool", "Tool "))
    print(f"  {'OK ' if ok else 'BAD'} an off-group tool still dispatches -> {r!r}")
finally:
    if _pbi_url is not None:
        os.environ["PBI_MCP_URL"] = _pbi_url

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
