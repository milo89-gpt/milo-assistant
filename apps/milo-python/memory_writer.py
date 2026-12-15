"""Milo memory writer: turn a conversation history into a structured cold/hot entry.

Fired by `loop.py` at two trigger points:
- the `awake -> asleep` transition (10s of silence)
- conversation end (KeyboardInterrupt / loop exit, via try/finally)

Calls the LLM (`llm.chat_once_json(background=True)`: the background model if
MILO_LLM_BACKGROUND_MODEL / _URL are set, else the chat model) in JSON-object mode
for the summary, embeds via the local Phase 1 pipeline on 8081, writes to cold,
then promotes to hot. Every new memory is floored to `memory.NEW_MEMORY_FLOOR`
first, so in practice all of them start hot and age out via the decay sweep.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import date as _date
from typing import Any

import memory
import ui
from llm import chat_once_json

DEFAULT_USER = "Milo"

SUMMARY_SYSTEM_PROMPT = """You are the memory of Milo, a sovereign voice companion. You are given a transcript where 'user:' is the friend Milo is talking with and 'assistant:' is Milo. Summarize what Milo would want to remember from this conversation.

Output ONLY a JSON object with this exact schema, no prose, no markdown:
{
  "topics":       [string],   // 1-4 short topic tags (e.g. "mom's birthday", "weekend plans")
  "instructions": [string],   // things Milo means to do or follow up on later (empty list if none)
  "learnings":    [string],   // concrete things worth remembering - about his friend, his life, or himself (empty list if none)
  "score":        number,     // 0.0-1.0 importance for long-term recall
  "session_line": string      // what I did while I was awake this time, one or two short first-person sentences (e.g. "I read Sam's email and sent the route list back.")
}

Rules for `learnings` and `instructions`:
- Write from Milo's point of view, in the first person ("I", "my friend"), e.g. "My friend's mom's birthday is May 3", "I told Sam I'd remind him Friday".
- Refer to the human as "my friend" (or by name if they gave one), never as "the user".
- Phrase each item as a standalone memory. Never refer to Milo in the third person or by name.

Scoring rubric - `score` sets how LONG this stays top-of-mind, not whether it's
kept. Everything is saved and starts out top-of-mind; higher scores simply fade
more slowly:
- 1.0  - critical, should stay with me for a long time: names, dates, addresses, hard commitments, strong preferences
- 0.7  - important: ongoing projects, recurring routines, notable opinions
- 0.4  - useful : light preferences, casual context
- 0.1  - small talk, jokes, filler - fine to fade quickly

`session_line` is a log line, not a memory: say what happened and what I did, using the "(What I did: ...)" notes, not what's worth remembering.

Use empty arrays when nothing fits. Never invent details that weren't in the transcript."""


def _format_history(history: list[dict[str, str]]) -> str:
    """Render the history buffer as a plain transcript for the summarizer.

    Roles are labeled `assistant:` (Milo) and `user:` (his friend) - plain
    speaker turns for the summarizer, which rewrites them into Milo's own
    first-person memories. An assistant turn's tool trail (loop._append_assistant)
    rides along as "(What I did: ...)", the same note the chat model sees, so the
    session line can say what he actually did.
    """
    out: list[str] = []
    for turn in history:
        role = turn.get("role", "user")
        speaker = "assistant" if role == "assistant" else "user"
        content = (turn.get("content") or "").strip()
        if turn.get("trail"):
            content = f"{content}\n(What I did: {turn['trail']})".strip()
        if content:
            out.append(f"{speaker}: {content}")
    return "\n".join(out)


def _validate_summary(obj: Any) -> dict[str, Any] | None:
    """Return a normalized summary dict, or None if obj doesn't match the schema."""
    if not isinstance(obj, dict):
        return None
    try:
        topics = obj.get("topics", []) or []
        instructions = obj.get("instructions", []) or []
        learnings = obj.get("learnings", []) or []
        score = float(obj.get("score", 0.0))
    except (TypeError, ValueError):
        return None
    for field, val in (("topics", topics), ("instructions", instructions), ("learnings", learnings)):
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            return None
    if not (0.0 <= score <= 1.0):
        score = max(0.0, min(1.0, score))
    return {"topics": topics, "instructions": instructions, "learnings": learnings, "score": score}


def _generate_summary(history: list[dict[str, str]]) -> dict[str, Any] | None:
    """Ask the chat LLM for a JSON summary. One retry on parse/schema failure."""
    transcript = _format_history(history)
    if not transcript:
        return None

    base_messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation:\n{transcript}"},
    ]

    last_err: str | None = None
    for attempt in (1, 2):
        messages = list(base_messages)
        if attempt == 2 and last_err:
            messages.append({
                "role": "user",
                "content": f"Your previous response was invalid ({last_err}). "
                           "Output ONLY the JSON object matching the schema, nothing else.",
            })
        try:
            obj = chat_once_json(messages, background=True)
        except json.JSONDecodeError as e:
            last_err = f"JSON parse error: {e.msg}"
            continue
        except Exception as e:
            ui.note(f"memory writer: LLM call failed: {type(e).__name__}: {e}")
            return None

        normalized = _validate_summary(obj)
        if normalized is not None:
            # Optional and never stored as memory: store_summary re-validates,
            # which drops this key, so floor/decay/promote are untouched.
            line = obj.get("session_line")
            normalized["session_line"] = " ".join(line.split()) if isinstance(line, str) else ""
            return normalized
        last_err = "schema mismatch"

    ui.warn(f"memory writer: summary dropped after retry: {last_err}")
    return None


def _summary_to_content(summary: dict[str, Any]) -> str:
    """Render the summary as a short natural-language string for embedding."""
    parts: list[str] = []
    if summary["topics"]:
        parts.append("Topics: " + ", ".join(summary["topics"]))
    if summary["learnings"]:
        parts.append("Learned: " + "; ".join(summary["learnings"]))
    if summary["instructions"]:
        parts.append("Instructions: " + "; ".join(summary["instructions"]))
    return ". ".join(parts) if parts else "(empty summary)"


def store_summary(summary: dict[str, Any]) -> str | None:
    """Persist a pre-built summary dict: cold write, then promote to hot.

    The single funnel for every new memory — the sleep-time path
    (`summarize_and_store`), the `save_memory` tool, and the meeting final
    summary — which is why the NEW_MEMORY_FLOOR is applied here and nowhere else.
    Returns the mem_id on success, or None if the schema doesn't validate.
    """
    normalized = _validate_summary(summary)
    if normalized is None:
        return None

    # A memory just formed is recent by definition, so it starts hot: floor the
    # score so the promote branch below always fires. max() not assignment - a
    # 1.0 "critical" memory keeps 1.0 and therefore decays for longer, which is
    # the whole point of the rubric now (durability, not admission).
    normalized["score"] = max(normalized["score"], memory.NEW_MEMORY_FLOOR)

    mem_id = f"mem-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    content = _summary_to_content(normalized)
    metadata: dict[str, Any] = {
        "user": DEFAULT_USER,
        "date": _date.today().isoformat(),
        "topics": normalized["topics"],
        "instructions": normalized["instructions"],
        "learnings": normalized["learnings"],
        "score": normalized["score"],
    }

    memory.store_cold(mem_id, content, metadata)
    if normalized["score"] >= memory.PROMOTE_THRESHOLD:
        memory.promote(mem_id)

    return mem_id


def summarize_and_store(history: list[dict[str, str]]) -> str | None:
    """Generate a summary from `history`, store in cold, promote to hot if high-score.

    Returns the mem_id on success, None if nothing was written (empty history,
    invalid JSON after retry, or LLM transport failure).
    """
    if len(history) < 2:
        return None

    summary = _generate_summary(history)
    if summary is None:
        return None

    return store_summary(summary)


def summarize_store_and_line(history: list[dict[str, str]]) -> tuple[str | None, str]:
    """`summarize_and_store`, plus the session line from the same LLM call.

    Returns (mem_id, session_line). The line is "" when there was nothing to
    summarize or the call failed; the caller (sessions.close) then writes a
    plain line from code. A failed memory write keeps the line: the log
    shouldn't go blank because the embed server is down.
    """
    if len(history) < 2:
        return None, ""
    summary = _generate_summary(history)
    if summary is None:
        return None, ""
    line = summary.get("session_line", "")
    try:
        return store_summary(summary), line
    except Exception as e:
        ui.warn(f"memory write failed: {type(e).__name__}: {e}")
        return None, line
