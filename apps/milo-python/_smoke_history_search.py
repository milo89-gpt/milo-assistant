"""Offline smoke for search_history (history.py) and its wiring.

Run:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\_smoke_history.py

No network, no LLM, no embed server, nothing from the memory store. Everything
lives in a temp dir: history.DB_PATH and sessions.DB_PATH are redirected and the
meeting files are written there. Runs every check twice, once on SQLite FTS5 and
once on the LIKE fallback (history.HAS_FTS5 = False, a fresh file), because the
Python on the box may not have FTS5. Asserts the real data/history.db is untouched.
"""
from __future__ import annotations

import io
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import counters
import history
import sessions

REAL_DB = history.DB_PATH
_real_existed = REAL_DB.exists()
_real_mtime = REAL_DB.stat().st_mtime if _real_existed else None

TMP = Path(tempfile.mkdtemp(prefix="milo-history-"))
sessions.DB_PATH = TMP / "sessions.db"
MEET = TMP / "meetings"
MEET.mkdir()

FAILS = 0


def check(ok: bool, label: str) -> None:
    global FAILS
    print(f"  {'OK ' if ok else 'BAD'} {label}")
    if not ok:
        FAILS += 1


NOW = time.time()
TODAY = datetime.now().replace(hour=9, minute=5, second=0, microsecond=0)
if TODAY.timestamp() > NOW:
    TODAY = datetime.now() - timedelta(minutes=5)   # just after midnight
OLD = TODAY - timedelta(days=5)


def meeting_file(when: datetime, lines: list[str]) -> Path:
    """The same shape run_meeting_mode writes: header, lines, then the summary tail."""
    p = MEET / f"meeting-{when:%Y%m%d-%H%M%S}.txt"
    p.write_text(f"Meeting transcript - {when:%A, %B %d %Y}\n\n" + "\n".join(lines)
                 + "\n\n\nMeeting summary - whenever\n\nTopics:\n  - SUMMARYONLYWORD\n",
                 encoding="utf-8")
    return p


# Meeting one is older (5 days ago); meeting two is today and names Delacroix.
filler = [f"We went over item {i} of the weekly list and agreed it can wait." for i in range(12)]
m1 = meeting_file(OLD, ["Budget talk first.", "The Acme invoice is 4,500 dollars, due Friday."]
                  + filler)
m2 = meeting_file(TODAY, filler[:6] + ["Rosalind Delacroix will send the signed contract "
                                      "for the Q3 rollout by Thursday."] + filler[6:])

# One fake session, through the real session log, with words of its own and a
# tool trail that holds a recalled memory, which must not be indexed.
sessions.open("friend_typed", now=NOW - 3600)
counters.bump(counters.TURNS, 2)
sid = sessions.close("I talked about the greenhouse.", now=NOW - 3000)
HIST = [
    {"role": "user", "content": "Milo, what's the code name for the greenhouse sensor?"},
    {"role": "assistant", "content": "It's Bramblewood, the one on the north wall.",
     "trail": "recall(greenhouse) -> MEMORYONLYWORD from my memories"},
    {"role": "user", "content": "And who installs it?"},
    {"role": "assistant", "content": "Ostrander Electric, next Tuesday."},
]


def run(label: str, fts: bool) -> None:
    history.HAS_FTS5 = fts
    history.DB_PATH = TMP / f"history-{label}.db"
    print(f"== {label}: index ==")
    check(history.mode() == ("fts5" if fts else "like"), f"file is searched with {history.mode()}")
    first = history.backfill_meetings(MEET)
    check(first == 2, f"first-start backfill indexes both meetings ({first})")
    n = history.count()
    check(n >= 3, f"meetings chunked ({n} chunks)")
    again = history.backfill_meetings(MEET)
    check(again == 0 and history.count() == n, "re-running the backfill adds no duplicates")
    check(history.index_meeting(m2, ["Rosalind Delacroix again"]) == 0
          and history.count() == n, "a live index of an indexed meeting adds nothing")
    added = history.index_session(sid, HIST, started_at=NOW - 3600)
    check(added == 2, f"session kept as two friend-and-reply chunks ({added})")
    check(history.index_session(sid, HIST, started_at=NOW - 3600) == 0,
          "the same session twice adds nothing")
    check(history.index_session(None, [], started_at=NOW) == 0, "an empty session stores nothing")

    print(f"== {label}: search ==")
    hits = history.search("Delacroix", now=NOW)
    check(len(hits) == 1 and hits[0]["kind"] == "meeting"
          and "Rosalind Delacroix will send the signed contract" in hits[0]["excerpt"],
          "a name in the second meeting finds that excerpt")
    check(abs(hits[0]["at"] - TODAY.timestamp()) < 1 if hits else False,
          "with the second meeting's date")
    ex = hits[0]["excerpt"] if hits else ""
    check(len(ex) <= history.EXCERPT_CHARS + 2 and ex.startswith("…"),
          f"excerpt is about {history.EXCERPT_CHARS} chars, cut around the match ({len(ex)})")
    ans = history.tool_answer("Delacroix", now=NOW)
    check(f"{TODAY:%b} {TODAY.day}" in ans and ", a meeting: " in ans,
          "tool answer says the date and that it was a meeting")

    check(len(history.search("Acme invoice", now=NOW)) >= 1, "the older meeting is found by default")
    check(history.search("Acme invoice", 1, now=NOW) == [], "days=1 excludes the older meeting")
    check("Nothing found" in history.tool_answer("Acme invoice", 1, now=NOW),
          "and says nothing found today")
    check(len(history.search("4,500", now=NOW)) == 1, "a number is found as said")
    check(len(history.search("Q3", now=NOW)) == 1, "a product-ish token is found")

    s = history.search("Bramblewood", now=NOW)
    check(len(s) == 1 and s[0]["kind"] == "session" and s[0]["session_id"] == sid,
          "session words are found and tied to the session log row")
    check("a conversation:" in history.tool_answer("Ostrander", now=NOW),
          "a conversation is labelled as one")
    check(history.search("MEMORYONLYWORD", now=NOW) == [], "the tool trail (recalled memories) is not indexed")
    check(history.search("SUMMARYONLYWORD", now=NOW) == [], "the summary tail of a meeting file is not indexed")

    nothing = history.tool_answer("zyxwvut", now=NOW)
    check(nothing.startswith("Nothing found about zyxwvut"), f"unknown term: {nothing!r}")
    for odd in ['Sam\'s "deal"', "AND OR NOT", "x-ray*", "(", "NEAR(a b)", "%_\\"]:
        try:
            history.search(odd, now=NOW)
            ok = True
        except Exception as e:   # noqa: BLE001
            ok, odd = False, f"{odd}: {e}"
        check(ok, f"query {odd!r} can't raise")
    check(len(history.search('"Delacroix"?', now=NOW)) == 1
          and len(history.search("Delacroix's", now=NOW)) == 0,
          "quotes and punctuation in speech are words, not query syntax")
    import ui
    check("history-read" not in ui._warned, "no query hit a SQLite error")
    check(len(history.search("Delacroix zyxwvut", now=NOW)) == 1,
          "when not every word matches, any real word may")
    check(len(history.search("Acme invoice", now=NOW)) <= history.RESULTS, "at most three")
    many = history.search("weekly list", now=NOW)
    check(len(many) == 3 and many[0]["at"] >= many[-1]["at"], "three hits, newest first when equally good")

    same = "Plumtree said the Harbin crate is late again."
    history.index_session(None, [{"role": "user", "content": same}], started_at=NOW - 7200)
    history.index_session(None, [{"role": "user", "content": same}], started_at=NOW - 600)
    two = history.search("Harbin crate", now=NOW)
    check(len(two) == 2 and two[0]["at"] > two[1]["at"], "equally good: the newer one first")

    print(f"== {label}: keeping ==")
    check(history.prune(keep=3, now=NOW) > 0 and history.search("Acme", now=NOW) == [],
          "chunks past keeping are pruned")
    check(history.backfill_meetings(MEET) == 0, "a pruned meeting isn't backfilled again")


run("fts5", True) if history._probe_fts5() else print("== fts5: not in this SQLite, skipped ==")
run("like", False)
history.HAS_FTS5 = history._probe_fts5()

print("== old files past keeping ==")
history.DB_PATH = TMP / "history-old.db"
ancient = meeting_file(datetime.now() - timedelta(days=history.HISTORY_KEEP_DAYS + 10),
                       ["Ancient words nobody keeps."])
check(history.index_meeting(ancient) == 0 and history.count() == 0, "a meeting past keeping stores nothing")
ancient.unlink()

print("== wiring ==")
import loop  # noqa: E402  (after the redirects)
import tools  # noqa: E402

history.DB_PATH = TMP / "history-wiring.db"
import tasks  # noqa: E402
tasks.DB_PATH = TMP / "tasks.db"          # the loop's sleep hooks open the task store (#1)
loop.LAST_WAKE_FILE = TMP / "last_wake"   # and stamp the wake (#6)
names = [t["function"]["name"] for t in tools.TOOLS_SCHEMA]
check("search_history" in names and "search_history" in tools._HANDLERS
      and loop.TOOL_LABEL_TEXTS.get("search_history") == "Looking back through my notes.",
      "search_history is in the schema, the handlers and the labels")
history.backfill_meetings(MEET)
out = tools._HANDLERS["search_history"]({"about": "Delacroix", "days": 1})
check("Delacroix" in out and ", a meeting: " in out, "the tool finds today's meeting")
check(tools._HANDLERS["search_history"]({"about": ""}).startswith("Say what"),
      "no words asks what to look for")

# Sleep keeps the session's words, tied to its row.
loop._MEMORY_OK = False
loop._mark_wake("friend_typed")
counters.bump(counters.TURNS, 2)
loop._history = [{"role": "user", "content": "Remind me about the Kettleworth order."},
                 {"role": "assistant", "content": "The Kettleworth order ships Monday."}]
loop._on_sleep_or_exit()
hit = history.search("Kettleworth", now=time.time())
row = sessions.recent(1)[0]
check(len(hit) == 1 and hit[0]["session_id"] == row["id"] and loop._history == [],
      "sleep keeps the words with the session id, then drains _history")

buf = io.StringIO()
with redirect_stdout(buf):
    import ui
    ui.refresh(out=sys.stdout)
    loop._slash_command("/history Delacroix")
ui.refresh(out=sys.stdout)
check("Delacroix" in buf.getvalue(), "/history prints the excerpt")
check(any("/history" in h for h in loop.SLASH_HELP), "/history in /help")

print("== real file untouched ==")
check(REAL_DB.exists() == _real_existed
      and (not _real_existed or REAL_DB.stat().st_mtime == _real_mtime),
      f"{REAL_DB} untouched")

print()
print("all OK" if not FAILS else f"{FAILS} FAILED")
sys.exit(1 if FAILS else 0)
