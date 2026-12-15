"""Offline smoke for history by size (#21): loop._recent_history_messages and
the fold that keeps old exchanges as a short note.

Fakes the LLM stream, the summary request (chat_once_json), TTS and the
announcements, so there's no network and no audio. Drives loop.reply(), so the
fold runs where it does for real: in the background after he has answered,
landing at the next turn's start.
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import loop
import tools
# Never the real stores. (This said tools.TASKS_FILE, which #1 replaced with
# tasks.db, so the real task list was being written.)
import contacts
import history
import memory
import sessions
import tasks
_SANDBOX = Path(tempfile.mkdtemp(prefix="milo-history-fold-"))
tasks.DB_PATH, sessions.DB_PATH = _SANDBOX / "tasks.db", _SANDBOX / "sessions.db"
history.DB_PATH, contacts.DB_PATH = _SANDBOX / "history.db", _SANDBOX / "contacts.db"
memory.SQLITE_PATH, memory.CHROMA_DIR = _SANDBOX / "memory.db", _SANDBOX / "chroma"
loop.LAST_WAKE_FILE = _SANDBOX / "last_wake"


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


calls: list[list[dict]] = []      # messages of each stream_chat call
summaries: list[dict] = []        # each chat_once_json call
REPLY = "Got it. " + " ".join(["That sounds like a good plan to me, tell me more about it."] * 3)


def fake_stream_chat(messages, tools=None, max_tokens=512):
    calls.append([dict(m) for m in messages])
    yield {"type": "content", "text": REPLY}
    yield {"type": "finish", "reason": "stop"}


def fake_summary(messages, *, max_tokens=1024, temperature=0.3, timeout=60, background=False):
    """Keeps the old note's lines and adds one for each name or long number in
    the talk: a stand-in for the model that's told to keep them."""
    summaries.append({"messages": messages, "max_tokens": max_tokens, "background": background})
    prompt = messages[-1]["content"]
    note_part = prompt.split("My note so far:\n", 1)[1].split("\n\nThe older part", 1)[0]
    talk = prompt.split("fold into the note:\n", 1)[1].split("\n\nRewrite", 1)[0]
    lines = [] if note_part == "(nothing yet)" else note_part.split("\n")
    for w in re.findall(r"\b(Austin|\d{4})\b", talk):
        lines.append(f"My friend mentioned {w}.")
    return {"note": lines or ["Earlier we talked about plans."]}


def failing_summary(messages, **kw):
    summaries.append({"messages": messages})
    raise RuntimeError("429 Too Many Requests")   # rate limited, or any other failure


loop.stream_chat = fake_stream_chat


def fake_speak(gen, spoken=None):
    for t in gen:
        if spoken is not None:
            spoken.append(t)


loop.speak_streaming = fake_speak
loop._play_announcements = lambda *a: None
loop.llm.new_turn = lambda *a, **k: None  # takes #8's patient / should_stop
written: list[list[dict]] = []   # what the memory writer was handed at each sleep
loop.memory_writer.summarize_and_store = lambda h: written.append([dict(m) for m in h]) or ""
# Since #6 (PR #29) sleep calls summarize_store_and_line, which also gives the session line.
def fake_store_and_line(h):
    written.append([dict(m) for m in h])
    return None, ""


loop.memory_writer.summarize_store_and_line = fake_store_and_line
loop._MEMORY_OK = True


def no_network(*a, **kw):
    raise AssertionError("a real LLM request was made")


loop.llm._post_to = no_network


def reset(summary) -> None:
    calls.clear()
    summaries.clear()
    loop._on_sleep_or_exit()
    tools.set_task_text("")
    loop.chat_once_json = summary


def say(i: int) -> str:
    if i == 2:
        return "Exchange 2: my sister lives in Austin and her door code is 4412, remember that."
    return f"Exchange {i}: " + " ".join(["here is some more about my day and what I am thinking of doing next."] * 2)


def talk(n: int) -> None:
    for i in range(1, n + 1):
        loop.reply(say(i))
        t = getattr(loop, "_fold_thread", None)
        if t is not None:
            t.join(5)   # the test waits; the loop never does


def history_chars(msgs: list[dict]) -> int:
    return sum(len(m["content"]) for m in msgs if m["role"] != "system")


print("== a short chat is untouched ==")
reset(fake_summary)
talk(3)
sent = calls[-1]
check("no summary asked", summaries == [], summaries)
check("every message word for word",
      [m["content"] for m in sent[1:]] == [m["content"] for m in loop._history[:-1]],
      [m["content"][:30] for m in sent[1:]])
check("no note", loop._history_note == [] and loop._history_start == 0)

print("== a long chat keeps exchange 2 ==")
reset(fake_summary)
talk(30)
sent = calls[-1]
text = "\n".join(m["content"] for m in sent[1:])
check("30 turns", len(calls) == 30, len(calls))
check("folded at least once", summaries and loop._history_start > 0, loop._history_start)
check("'Austin' sent on exchange 30", "Austin" in text, text[:300])
check("'4412' sent on exchange 30", "4412" in text)
check("exchange 2 itself not word for word any more", say(2) not in text)
check("under budget", history_chars(sent) <= loop.HISTORY_MAX_CHARS, history_chars(sent))
check("every turn under budget", all(history_chars(c) <= loop.HISTORY_MAX_CHARS for c in calls),
      [history_chars(c) for c in calls])
check("note at the top, first person", sent[1]["role"] == "assistant"
      and sent[1]["content"].startswith("(Earlier in this talk:"), sent[1])
check("newest kept word for word", sent[-1]["content"] == say(30)
      and sent[-3]["content"] == say(29) and sent[-2]["content"] == REPLY, sent[-3:])
check("whole exchanges: a user line right after the note", sent[2]["role"] == "user", sent[2])
s0 = summaries[0]
check("summary is one small request, no system prompt",
      [m["role"] for m in s0["messages"]] == ["user"]
      and s0["max_tokens"] == loop.HISTORY_NOTE_MAX_TOKENS, s0)
check("summary goes to the background model (#20)", s0.get("background") is True, s0)
check("_history itself unbounded", len(loop._history) == 60, len(loop._history))

print("== a fold lands only at a turn's start ==")
loop._history.append({"role": "user", "content": "x " * 1500})
loop._history.append({"role": "assistant", "content": "y " * 1500})
start = loop._history_start
loop._start_history_fold()
loop._fold_thread.join(5)
check("ready but not landed", loop._fold_done is not None and loop._history_start == start)
loop._recent_history_messages()   # what every round of a turn calls
check("a round doesn't land it", loop._history_start == start)
loop._apply_history_fold()        # what _reply does first
check("the next turn lands it", loop._history_start > start, (start, loop._history_start))

print("== sleep is unchanged ==")
written.clear()
loop._on_sleep_or_exit()
seen = written
check("memory writer gets the full history", len(seen) == 1 and len(seen[0]) == 62
      and seen[0][2]["content"] == say(2), len(seen[0]) if seen else seen)
check("no note in it", not any("Earlier in this talk" in m["content"] for m in seen[0]))
check("note gone after sleep", loop._history_note == [] and loop._history_start == 0)

print("== a fold that finishes after sleep is dropped ==")
reset(fake_summary)
talk(1)
loop._fold_done = (loop._history_gen - 1, 0, ["stale"], 2)
loop._apply_history_fold()
check("stale fold ignored", loop._history_note == [] and loop._history_start == 0)

print("== a failing summary falls back to the count cut ==")
reset(failing_summary)
talk(30)
sent = calls[-1]
text = "\n".join(m["content"] for m in sent[1:])
check("summary was tried", len(summaries) > 0, len(summaries))
check("nothing folded", loop._history_note == [] and loop._history_start == 0)
check("every reply still made", len(calls) == 30, len(calls))
check("last HISTORY_TURN_PAIRS pairs + this message",
      len(sent) == 1 + 2 * loop.HISTORY_TURN_PAIRS + 1, len(sent))
check("starts at exchange 20", sent[1]["content"] == say(20), sent[1]["content"][:40])
check("ends with exchange 30", sent[-1]["content"] == say(30))
check("'Austin' cut, as today", "Austin" not in text)

loop._on_sleep_or_exit()
print("all OK")
