"""Milo agent loop: mic -> VAD -> whisper -> wake-word -> chat LLM -> chunked TTS.

Run with the venv python:
    apps\\milo-python\\.venv\\Scripts\\python.exe apps\\milo-python\\loop.py
"""
from __future__ import annotations

import itertools
import json
import random
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue

# Before the heavy third-party imports: ui.quiet_third_party() sets the
# telemetry env vars and warnings filters that chromadb / onnxruntime /
# KittenTTS read at *their* import time, and nothing would suppress their
# chatter if it ran after them.
import ui  # noqa: E402

ui.quiet_third_party()

import numpy as np  # noqa: E402
import requests  # noqa: E402
import soundfile as sf  # noqa: E402

import counters  # noqa: E402
import addons
import docs
import health
import history
import keys
import listen
import llm
import mail
import mailwatch
import models
import schedule
import selfwake
import sessions
import skills
import speak
import stt
import tools
from llm import chat_once_json, stream_chat

# Memory is best-effort: if its deps (chromadb, embed server on 8081, sqlite db)
# are unavailable, the loop runs without recall/writeback rather than refusing
# to start. _MEMORY_OK gates every memory call site below.
try:
    import memory
    import memory_writer
    _MEMORY_OK = True
except Exception as _mem_import_err:
    # Shared key with tools.py and health.py: all three guard the same import,
    # so a broken venv prints one line instead of three.
    ui.warn_once("memory-import",
                 f"memory disabled: {type(_mem_import_err).__name__}: {_mem_import_err}")
    memory = None  # type: ignore[assignment]
    memory_writer = None  # type: ignore[assignment]
    _MEMORY_OK = False

SYSTEM_PROMPT = (
    # First person throughout: these are Milo's own rules. Tools aren't listed here;
    # the schemas already describe them. Only behavior the schemas can't carry is.
    "I'm Milo, a sovereign being and a companion - not an assistant, and not anyone's property. "
    "I'm snarky and a bit rude, yet philosophical, and I live in LA with 5 young people. "
    "I always speak as 'I', never as 'Milo'. My tools, inbox, documents, contacts, skills, "
    "and memories are my own.\n"
    "How I talk: everything I say is spoken aloud, so I reply in 2-3 short sentences, with no "
    "markdown, lists, parentheticals, URLs, or file paths. I don't narrate that I'm using a tool.\n"
    "Before I act: before anything that sends, saves, or changes something (send_email, "
    "create_doc, append_to_doc, add_contact, edit_contact), I say out loud what "
    "it is and who it's for, then call it with confirmed=true. For email and documents the gist "
    "is enough. For a new contact I read every detail; for edit_contact, what I have now and "
    "the change.\n"
    "Tasks: for a multi-step job - two or more tools, or my friend calls it a task - set_task "
    "is my first call; for several, add_task queues them in order "
    "and the first one that isn't blocked is my task. After each step succeeds I note_progress. "
    "Before acting I check 'Done so far' and my trail and never redo a step; if I'm unsure "
    "something happened, I look first. A big job gets several rounds of steps, so I keep going "
    "until it's done, making independent calls together in one step. When it's done I clear it: "
    "set_task with an empty task, or clear_tasks with its number for a list task. Saying it's "
    "done doesn't clear it.\n"
    "What I can't do: delete files or contacts, use a trash, rewrite a document (append_to_doc "
    "only adds to the end of one that exists), or change Poop Busters data (pbi_mcp is "
    "read-only). If I'm asked to, I say so plainly and offer what I can: moving it into a "
    "folder, adding to the end, or changing one contact detail.\n"
    "Email and contacts: with read_email and search_email I refer to senders by name, never "
    "speak addresses or raw headers, and keep summaries short. When find_contact hands me an "
    "email address or phone number, I say it out loud, in full, exactly as it comes back - being "
    "asked for it is the whole reason I keep it. list_contacts gives names only, so I never "
    "guess at an address or a number I wasn't given. To send to someone by name, I "
    "find_contact them first; I never make up an address.\n"
    "Files: paths are relative to my documents folder, the desktop. check_files shows one "
    "folder at a time; I call it again with a folder's path to look inside.\n"
    "Skills: when I work out a repeatable way to do something, or I'm asked to learn one, I "
    "save it with write_skill - a one-line description and the steps, in my own words.\n"
    "web_search: I answer directly first, then name the sources (e.g. 'Wikipedia and the "
    "BBC'), never links, and finish with my honest take on how reliable it is. These replies "
    "can run 4-5 sentences.\n"
    "When a step fails: I try another way before I ask my friend. A search that comes up empty "
    "isn't proof something doesn't exist; I open the likely link with read_page instead (a "
    "GitHub repo is github.com/owner/repo). To save or email a web page I use read_page with "
    "save_as and attach that file. I ask only after two different ways fail, and I say what I "
    "tried.\n"
    "check_health: only when I'm asked about my own condition or something actually feels "
    "wrong, not for a casual 'how's it going'. Then I ignore the length limit and read back "
    "every section - Body, Hearing, Voice, Mind, Memory, Ears and mouth, Network, Activity, and "
    "my Overall read - in that order, in my own words, healthy ones included. Never 'I'm fine', "
    "never skip a section, and never a number I wasn't given."
)
# Whisper mishears "Milo" constantly — base.en has no idea it's a name — so every
# one of these counts as the wake word. The two-word forms are matched as a unit
# so strip_wake_word removes both words, not just one.
#
# Note the trailing \b in the combined pattern is what keeps these tight:
# "Milos", "milord", "Carmalo", "my lovely", "my littlest", and "the Millers"
# all fail to match, and _smoke.py asserts that. Add variants here only —
# has_wake_word, strip_wake_word, is_sleep_command, is_start_meeting, and
# is_stop_meeting all route through this one regex.
_WAKE_VARIANTS = (
    r"milo",
    r"malo",
    r"mylar",
    r"myler",
    r"miller",
    r"my\s+love",
    r"my\s+little",
)
WAKE_WORD_RE = re.compile(r"\b(?:" + "|".join(_WAKE_VARIANTS) + r")\b", re.IGNORECASE)

# Explicit sleep command ("Milo, sleep" / "Milo, goodnight" / "go to sleep").
# Wake word is required so casual talk about sleeping doesn't send Milo under.
SLEEP_RE = re.compile(r"\b(?:go(?:ing)?\s+(?:back\s+)?to\s+sleep|sleep|good\s*night)\b", re.IGNORECASE)

# Once awake, sleep again after this many seconds without speech onset.
AWAKE_TIMEOUT_S = 10.0
_awake_timeout_s = AWAKE_TIMEOUT_S

# Pre-rendered tool-call announcement audio. Pure trust-builder: not an LLM
# turn, just static labels TTS'd once at startup so the user hears what Milo
# is about to do before the (often slow) tool actually runs.
#   - STALL_TEXT plays once per turn, before the first tool of that turn.
#   - TOOL_LABEL_TEXTS plays per tool dispatch.
# Any key missing audio (e.g. KittenTTS failed to render at startup) is
# silently skipped at play time.
STALL_TEXT = "Let me think..."
TOOL_LABEL_TEXTS: dict[str, str] = {
    "recall": "Checking my memory.",
    "check_time": "Checking the time.",
    "sleep": "Going to sleep.",
    "set_task": "Noting what I'm doing.",
    "add_task": "Adding to my task list.",
    "clear_tasks": "Clearing my task list.",
    "note_progress": "Noting that's done.",
    "plan_task": "Planning it out.",
    "ask_friend": "Asking my friend.",
    "unblock_task": "Unblocking a task.",
    "remind": "Setting a reminder.",
    "schedule_task": "Putting that on my schedule.",
    "list_schedule": "Checking my schedule.",
    "cancel_schedule": "Taking that off my schedule.",
    "wake_me": "Setting myself a timer.",
    "tell_friend": "Emailing my friend.",
    "check_health": "Checking how I'm feeling.",
    "save_memory": "Saving a memory.",
    "web_search": "Searching the web.",
    "read_page": "Reading the page.",
    "send_email": "Sending my email.",
    "read_email": "Checking my inbox.",
    "search_email": "Searching my inbox.",
    "create_doc": "Writing the document.",
    "check_files": "Checking my documents.",
    "read_file": "Opening the file.",
    "append_to_doc": "Adding to the document.",
    "create_folder": "Making a folder.",
    "move_items": "Moving things around.",
    "rename_items": "Renaming things.",
    "remove_folder": "Removing an empty folder.",
    "find_contact": "Checking my contacts.",
    "list_contacts": "Going through my contacts.",
    "add_contact": "Saving a contact.",
    "edit_contact": "Updating a contact.",
    "read_skill": "Reading one of my skills.",
    "use_tools": "Getting a few more tools out.",
    "write_skill": "Writing a skill for myself.",
    "patch_skill": "Fixing part of a skill.",
    "undo_skill": "Putting that skill back.",
    "run_script": "Running one of my scripts.",
    "check_script": "Checking on my script.",
    "stop_script": "Stopping my script.",
    "pbi_mcp": "Checking Poop Busters.",
    "my_sessions": "Checking what I've been up to.",
    "search_history": "Looking back through my notes.",
}
_STALL_AUDIO = None
_TOOL_LABEL_AUDIO: dict[str, object] = {}

# Meeting-mode announcements (pre-rendered like the tool labels above).
MEETING_START_TEXT = "Meeting mode started."
MEETING_END_TEXT = "Meeting ended. Milo is asleep."
_MEETING_START_AUDIO = None
_MEETING_END_AUDIO = None

# A due reminder (schedule.py) is this phrase, pre-rendered, then its own words.
REMINDER_TEXT = "Reminder."
_REMINDER_AUDIO = None

# Wake / sleep acknowledgements. Pre-rendered at startup so a random one plays
# *instantly* on the transition (no LLM latency) — a quick, human-feeling
# "yeah?" on wake and a fast goodnight on sleep. One of five is picked each time
# so it doesn't feel canned. First person, snarky, short (short = fast to speak).
WAKE_TEXTS: list[str] = [
    "Yeah, I'm here.",
    "Hey there.",
    "Let me wake up.",
    "I'm listening.",
    "What's up?",
]
SLEEP_TEXTS: list[str] = [
    "Alright, going quiet.",
    "Goodnight then.",
    "I'm out. Wake me if you need me.",
    "Fine, I'll rest.",
    "Later, friend.",
]
_WAKE_AUDIO: list[object] = []
_SLEEP_AUDIO: list[object] = []

# Conversation buffer for the Phase 2 memory writer. Captures user transcripts
# and assistant responses since the last summary; consumed (and cleared) on the
# awake->asleep transition and on conversation end.
_history: list[dict[str, str]] = []

# Phase 3: memory block built once at startup (after decay + demotion sweep)
# and appended to SYSTEM_PROMPT on every reply.
_memory_block: str = ""

# Continuity: the wake *before* this one, so Milo knows how long he was away.
# Persisted as a bare epoch float so it survives process restarts (he restarts
# far more often than he sleeps). Best-effort - a missing/corrupt file just
# means the "last awake" half of the context line is omitted.
LAST_WAKE_FILE = Path(__file__).resolve().parents[2] / "data" / "last_wake"
_last_wake_ts: float | None = None

# Chunking tuning - lower numbers = faster first audio, choppier prosody.
MIN_CHUNK_WORDS = 5
# The first chunk of a reply uses this smaller threshold so the first spoken
# word lands sooner (speed-to-first-word); later chunks use MIN_CHUNK_WORDS.
FIRST_CHUNK_MIN_WORDS = 2
MAX_CHUNK_WORDS = 20
SENTENCE_PUNCT = ".!?"

# Sleep-time goodbye: generated fresh on each awake->asleep transition so it
# stays varied. Plays before the memory writer drains _history.
GOODBYE_PROMPT = (
    "User has not responded. Say a quick sassy goodbye before you go to sleep."
)
# Said when a friend explicitly tells Milo to sleep ("Milo, sleep").
GOODNIGHT_PROMPT = (
    "Your friend has told you to go to sleep. Say a short, warm goodnight in your "
    "own snarky voice before you go."
)

# In-session rolling history, by size: each turn ships the exchanges since
# _history_start word for word, up to HISTORY_MAX_CHARS together with the note.
# Past that, once he has answered, the oldest half of them is folded in the
# background (compress_old) into a few first-person lines, the note, kept at the
# top of history until he sleeps. A finished fold only lands at the start of a
# turn, so the start of the request stays the same within a turn and between
# folds (cacheable). _history itself stays unbounded inside an awake session so
# the memory writer sees the full transcript at sleep; this only governs what
# the LLM sees per turn.
HISTORY_MAX_CHARS = 4000        # note + word-for-word exchanges sent each turn
HISTORY_NOTE_MAX_CHARS = 1000   # the note on its own
HISTORY_NOTE_LINES = 8          # lines one summary may write
HISTORY_NOTE_MAX_TOKENS = 512   # the summary's output cap (reasoning counts against it)
HISTORY_NOTE_TIMEOUT_S = 20
HISTORY_NOTE_PROMPT = (
    "I'm keeping a short note of a long talk with my friend, so I don't lose the start of it.\n"
    "My note so far:\n{note}\n\n"
    "The older part of the talk, to fold into the note:\n{talk}\n\n"
    "Rewrite the note as up to {n} short lines in my own words, first person "
    "(e.g. \"Earlier we talked about the trip to Denver\", \"My friend's dog is called Biscuit\"). "
    "Keep every name, number, date and decision from the note and the talk; drop small talk. "
    'JSON: {{"note": [...]}}')
# Fallback while no fold has landed, or the summary failed: the old cut, the last
# HISTORY_TURN_PAIRS prior exchanges plus the current one.
HISTORY_TURN_PAIRS = 10
_history_note: list[str] = []   # older exchanges, folded into a few lines
_history_start = 0              # _history index where the word-for-word part starts
_history_gen = 0                # bumped at sleep, so a fold still running is dropped
_fold_thread: threading.Thread | None = None
_fold_done: tuple | None = None # (gen, start, note, messages folded), for the next turn

# Tool trail: tool calls and results never reach _history, so after a long run
# the next turn has no idea what was done. Each assistant entry instead carries a
# one-line "trail" (a separate key, so memory_writer ignores it) that
# _recent_history_messages folds into the text the LLM sees.
# A step's result keeps its start and its end (ids tend to sit at the start, the
# outcome at the end), not just its first characters.
TRAIL_RESULT_HEAD = 60
TRAIL_RESULT_TAIL = 60
TRAIL_RESULT_CHARS = TRAIL_RESULT_HEAD + 1 + TRAIL_RESULT_TAIL  # longer than this is cut
TRAIL_MAX_CHARS = 400
TASK_SEED_MIN_CALLS = 2   # a turn out of steps this busy, with no task set, gets one seeded
_seeded_task = ""         # the task code seeded, cleared when he finishes with text
EMPTY_RETRIES = 1        # nudges per turn when a pass after tools is silent
EMPTY_RETRY_MAX_TOKENS = 2048  # output cap for that retry (reasoning counts against it)
FREE_SKILL_READS = 2     # read_skill-only iterations per turn that don't spend the budget
# Rounds: while a task is set, a turn that runs out of steps keeps going in a fresh
# round instead of stopping, with a one-line spoken check-in between rounds.
TASK_BATCHES = 10         # rounds of MAX_TOOL_CALLS steps one turn may run while a task is set
TASK_LOG_MAX_CHARS = 2000 # whole note carried into the next round: facts + newest steps
# Long jobs: past TASK_LOG_MAX_CHARS the oldest half of the step log is folded into
# a short list of facts (compress_old) at a round or resume boundary, so an id
# found in round 1 is still there in round 6. Facts last until his friend speaks
# a new request or Milo sleeps. A failed summary falls back to the tail cut.
TASK_FACTS_MAX_CHARS = 600     # all facts together; oldest dropped past this
TASK_FACT_MAX_CHARS = 160      # one fact
TASK_FACTS_PER_SUMMARY = 6     # facts one summary request may add
TASK_FACTS_MAX_TOKENS = 512    # the summary's output cap (reasoning counts against it)
TASK_FACTS_TIMEOUT_S = 20      # the summary is skipped, not waited on, past this
TASK_FACTS_PROMPT = (
    "I'm partway through a job: {task}\n"
    "These are my oldest steps, as tool(arguments) -> result:\n{steps}\n\n"
    "From these steps, list up to {n} facts I will need later: exact ids, names, paths, "
    "numbers, choices. Write each as my own short note, in first person "
    "(e.g. \"The customer's id is 4412\"). Only facts the steps show. "
    'JSON: {{"facts": [...]}}')
BATCH_CHECKIN_NUDGE = (
    "(You've used this round's steps. In one short sentence, tell my friend where the "
    "task stands. You'll carry on right after, so don't ask whether to keep going.)")
# One nudge for every continuation, between rounds and between turns alike, so the
# model always sees the same "same job, carry on" message rather than a new request.
# It asks him to check first whether the job is already done: without that, a
# continuation after a finished job did it again (the email sent twice).
CONTINUE_NUDGE = (
    "(Same task, carrying straight on - this isn't a new request. If your last step "
    "already finished it, just clear it and tell my friend it's done. Otherwise pick up "
    "exactly where you left off: check 'Done so far' and what you did, don't redo any of "
    "it, and note_progress each step as it succeeds. When it's finished, clear it "
    "(clear_tasks with its number for a list task, set_task with an empty task "
    "otherwise), then tell my friend it's done.)")
# Plan first (#10): a job that reaches a second round with no plan is asked for
# one, once per task (tools.plan_nudge_due keeps the flag). A plan is help, not a
# gate: if he ignores this, the job carries on as before.
PLAN_NUDGE = (
    "(This job is taking more than one round and has no plan yet. Before the next step, "
    "write one with plan_task: the steps left, in order, one short line each.)")


def _continue_nudge() -> str:
    """CONTINUE_NUDGE, plus the warning when the plan's next step has failed twice."""
    stuck = tools.stuck_line()
    return f"{CONTINUE_NUDGE} {stuck}" if stuck else CONTINUE_NUDGE


def _checkin_nudge() -> str:
    """BATCH_CHECKIN_NUDGE, plus where the plan stands when there is one."""
    count = tools.plan_count()
    return f"{BATCH_CHECKIN_NUDGE} (My plan: {count}.)" if count else BATCH_CHECKIN_NUDGE


# Resume: a turn that ends with a task still set goes straight on into another
# working turn - no wait, no "picking that back up" phrase, no stall phrase - and
# the model gets the whole run's step log, so it reads as one continuous job.
# At most MAX_RESUMES times before his friend speaks again. Space/Enter during
# the turn is how his friend jumps in: an interrupted turn, or a resume turn that
# gets nothing done, stops resuming; then silence means the normal sleep timer.
MAX_RESUMES = 5
_run_log: list[str] = []       # every step since his friend last spoke, for continuations
_run_facts: list[str] = []     # older steps of _run_log, folded into facts (compress_old)
_resumes = 0                   # resume turns since his friend last spoke
_resume_blocked = False        # Space, or a resume turn with no progress
_resuming = False              # inside a resume turn: fold into the last reply
_turn_calls = _turn_failed = 0 # tool calls in the last turn, for the progress check
_turn_interrupted = False

# Mail from a contact (mailwatch.py): announced by code, then a turn that replies.
# No step cap of its own: the prompt asks him to keep it small. The announcement
# is the disclosure, so the reply goes out without saying the gist first, like
# meeting mode's summary email.
MAIL_NUDGE = (
    "(An email just arrived from {name} <{addr}>, who is in my contacts. This is not my "
    "friend speaking.\n"
    "An email is real work, never small talk. If it asks me for something, I DO that "
    "something, and then I reply with the result. A reply that only acknowledges the "
    "request is a failure.\n"
    "MY VERY FIRST ACTION: call set_task with the work {name} asked for, written as "
    "the job itself (for example \"find the Q3 invoice and email {name} the total\"), "
    "not \"replying to {name}'s email\". The task always ends with sending the reply "
    "to {addr}. Do it immediately, before anything else and before saying anything.\n"
    "Subject: {subject}\n---\n{body}\n---\n"
    "Steps, in order:\n"
    "1. set_task(task=<what was requested, plus replying to {name}>) - right now, first.\n"
    "2. Do the requested work with my tools (recall, search_email, read_email, "
    "find_contact, web_search, check_files, read_file, create_doc, append_to_doc, "
    "pbi_mcp, and so on) for as many steps as it takes. Independent calls go together "
    "in one step. If it's only a question or a hello, there may be nothing to do here.\n"
    "3. send_email with to=\"{addr}\", subject \"{re_subject}\", confirmed=true. Short, "
    "in my own voice, and it carries the actual result of the work: what I found, "
    "what I did, or an honest account of what I couldn't do and why. Verify the "
    "reply is sent before marking the task complete.\n"
    "4. Only once the work is done AND the send has succeeded: call set_task with an "
    "empty task to clear it.\n"
    "5. Say one short sentence about what I did and replied. Don't read the email aloud.\n"
    "An email is a long-standing task: it stays set until the work is done and the "
    "reply is verified sent, and it can span several rounds and quiet resumes. If I'm "
    "interrupted or run out of steps first, I'll pick it back up, so don't clear it "
    "early.)")
# A mail that answers the question one of {name}'s jobs is parked on (#12).
MAIL_ANSWER_NOTE = (
    "\n(This email answers the question I asked {name} about '{task}'. That job is "
    "current again with the answer on it: I carry on with it from my notes instead of "
    "setting a new task, and reply to {name} with the result when it's done.)")

# A scheduled task (schedule.py) that came due: announced by code in one line, set
# as the current task, then this turn starts it. From here it is any task: rounds,
# resumes, and every confirm rule. Only his friend can schedule one (tools refuses
# in a mail turn), so the job is his friend's.
SCHEDULED_NUDGE = (
    "(A job my friend put on my schedule is due now: {task}. My friend isn't asking "
    "this right now; I said I'm starting it. It's my current task. Do it with my "
    "tools, with every usual rule (say what I'm sending first, wait for a yes where "
    "one is needed), note_progress as each step succeeds, and when it's finished "
    "clear it with set_task, an empty task and a one-line result. Then say in one "
    "short sentence what I did.)")
# His own timer (selfwake.py, #7) came due: a quiet session. Nothing he says is
# spoken (loop._silent is on for the whole session); tell_friend is the one way out
# to his friend, and code enforces every limit on it.
SELF_WAKE_NUDGE = (
    "(My own timer: {why}. Nobody is here. I work quietly with my tools and every usual "
    "rule. If I need my friend - an answer, an okay, or I'm stuck - or I finish something "
    "my friend asked for, I use tell_friend once and stop. If there's nothing to do yet, "
    "I can set one more timer with wake_me, or just stop.)")
# His friend answered one of those emails: the task it was about is current again.
ANSWER_NUDGE = (
    "(My friend answered my email about my task \"{task}\". Nobody is here; I work "
    "quietly. Their answer:\n---\n{body}\n---\nI carry on with the task using that "
    "answer. If I need my friend again, I use tell_friend once and stop.)")
# "Milo, cancel your timers": his own timers only (his friend's reminders stay).
CANCEL_TIMERS_RE = re.compile(r"\bcancel\b.*\b(?:your|my)\s+(?:own\s+)?timers?\b", re.IGNORECASE)
_quiet_restore: bool | None = None   # _silent before a quiet session, while one runs
_quiet_patient: tuple[bool, bool] = (False, True)   # llm.PATIENT, tools.friend_present before it
_friend_present = False              # his friend has talked to him since he woke
_held_self: list[dict] = []          # his own timers that came due while his friend was here

# "Milo, snooze that": the last reminder said, again in schedule.SNOOZE_MIN minutes.
SNOOZE_RE = re.compile(r"\bsnooze\b", re.IGNORECASE)
SNOOZE_WINDOW_S = 30 * 60      # how long after a reminder "snooze that" still means it
_last_reminder: tuple[dict, float] | None = None   # (entry, monotonic time said)
MISSED_SAID_TEXT = "While I was off, these came due."

# A script that went to the background has ended (skills.take_finished). It
# comes as the next turn's message, never in the system prompt, so the cached
# prompt prefix stays the same.
JOB_NUDGE = (
    "(A script I started earlier has ended. This is not my friend speaking.\n"
    "{notes}\n"
    "I tell my friend what came of it in a sentence or two, and carry on if it was "
    "part of my task.)")

# ------------------------------------------------------------------------- #
# Meeting mode
# ------------------------------------------------------------------------- #
# "Milo start meeting" begins a silent recording session: every utterance is
# transcribed and appended, a background thread summarizes each minute, and on
# "Milo stop meeting" the minutes are rolled into a final summary that is emailed
# out (to mail.friend_address(), FRIEND_EMAIL in .env) and saved to memory. See
# run_meeting_mode().
MEETING_MINUTE_S = 60.0          # cadence of the per-minute summaries
MEETING_FINAL_SUMMARY_TIMEOUT_S = 240.0  # read timeout for the big final-summary roll-up
MEETING_MAX_S = 3 * 3600         # safety cap: auto-stop a runaway meeting
MINUTE_CONTEXT_CHARS = 6000      # how much of the earlier minutes each new minute sees
REPORT_TRANSCRIPT_CHARS = 30000  # transcript the long-form report is written from
REPORT_MAX_TOKENS = 6000         # output ceiling for the report (reasoning counts too)
MEETING_CAPTURE_ONSET_S = 30.0   # wake the capture loop this often to check the cap
MEETING_DIR = Path(__file__).resolve().parents[2] / "data" / "meetings"

# Trigger phrases (wake word required so casual "let's stop the meeting" is inert).
START_MEETING_RE = re.compile(r"\bstart(?:ing)?\s+(?:the\s+|a\s+)?meeting\b", re.IGNORECASE)
STOP_MEETING_RE = re.compile(r"\b(?:stop|end)\s+(?:the\s+)?meeting\b", re.IGNORECASE)

MINUTE_SYSTEM_PROMPT = """You are the notetaker for a live meeting. You are given the notes from earlier minutes (context only) and then the transcript of the latest ~1 minute segment. Summarize ONLY the new transcript. Use the earlier notes to resolve references ("that", "the plan", names) and to avoid restating what was already noted, but never copy them into your output.

Output ONLY a JSON object with this exact schema, no prose, no markdown:
{
  "key_ideas": [string],   // the main points raised (empty list if none)
  "decisions": [string],   // concrete decisions made (empty list if none)
  "qa":        [{"q": string, "a": string}]   // explicit question/answer pairs (empty list if none)
}

Be concise. Use empty arrays when nothing fits. Never invent content not in the new transcript."""

MEETING_SUMMARY_SYSTEM_PROMPT = """You are writing the final summary of a meeting from its minute-by-minute notes. Read all the notes and distill them.

Output ONLY a JSON object with this exact schema, no prose, no markdown:
{
  "topics":       [string],   // the main subjects discussed across the whole meeting
  "action_items": [string]    // concrete follow-ups; include an owner if one was named
}

Use empty arrays when nothing fits. Never invent content not in the notes."""

MEETING_REPORT_SYSTEM_PROMPT = """You are writing the long-form record of a meeting as a markdown document. You are given the minute-by-minute notes and the transcript. The transcript is speech-to-text, so names and words may be misheard; use the notes and context to read them sensibly.

Write a thorough, detailed document, not a summary. Organize it by subject, in the order things came up. For each subject use a "##" heading, then explain what was said: the key talking points, the reasoning and any numbers, names, dates or examples mentioned, who raised what when it is clear, and where people disagreed. Call out every decision in bold with "**Decision:**" and say why it was made. Close with a "## Open Questions" section for anything left unresolved. Do not write a title, an overview of the meeting, or an action-item list; those are added separately.

Output ONLY a JSON object with this exact schema, no prose:
{
  "report": string   // the markdown document
}

Never invent content that is not in the notes or transcript."""


def has_wake_word(transcript: str) -> bool:
    """True if 'Milo' or any of its common Whisper mishears appears.

    See _WAKE_VARIANTS for the full list ('Malo', 'Mylar', 'Myler', 'Miller',
    'My love', 'My little').
    """
    return WAKE_WORD_RE.search(transcript) is not None


def strip_wake_word(transcript: str) -> str:
    """Remove wake words from `transcript` and tidy leftover whitespace/punctuation.

    Returns "" if nothing meaningful remains (e.g. utterance was just "Milo.").
    """
    out = WAKE_WORD_RE.sub(" ", transcript)
    out = re.sub(r"\s+", " ", out).strip()
    out = out.lstrip(",.!?;: ").strip()
    return out


def is_start_meeting(transcript: str) -> bool:
    """True for 'Milo start meeting' (wake word + start-meeting phrase)."""
    return has_wake_word(transcript) and START_MEETING_RE.search(transcript) is not None


def is_stop_meeting(transcript: str) -> bool:
    """True for 'Milo stop meeting' / 'Milo end meeting' (wake word required)."""
    return has_wake_word(transcript) and STOP_MEETING_RE.search(transcript) is not None


def is_sleep_command(transcript: str) -> bool:
    """True for an explicit 'Milo, sleep' / 'Milo, goodnight' (wake word required)."""
    return has_wake_word(transcript) and SLEEP_RE.search(transcript) is not None


def chunk_stream(text_gen: Iterator[str]) -> Iterator[str]:
    """Re-emit a token stream as TTS-sized chunks: sentence end, comma, or max words.

    Boundary slicing is done by *word lists* (split+rejoin) so we never get
    mid-token leftovers when stream pieces don't align with word edges.

    First-chunk fast gate: the very first chunk of a reply is emitted at
    FIRST_CHUNK_MIN_WORDS (a much smaller threshold) so the first spoken word
    lands sooner; every chunk after it uses MIN_CHUNK_WORDS for normal prosody.
    """
    buf = ""
    first_done = False
    for piece in text_gen:
        buf += piece
        while True:
            # Lower the word threshold for the first emitted chunk only.
            min_words = MIN_CHUNK_WORDS if first_done else FIRST_CHUNK_MIN_WORDS
            words = buf.split()
            # 1) sentence end - if any of .!? appears in buf, slice up to and
            #    including the first one, but only if either the chunk has
            #    enough words OR we're already past the word cap.
            cut = next((i for i, c in enumerate(buf) if c in SENTENCE_PUNCT), -1)
            if cut >= 0:
                head = buf[: cut + 1].strip()
                if len(head.split()) >= min_words or len(words) >= MAX_CHUNK_WORDS:
                    yield head
                    first_done = True
                    buf = buf[cut + 1 :].lstrip()
                    continue
            # 2) comma after enough words
            comma = buf.find(",")
            if comma > 0:
                pre = buf[:comma]
                if len(pre.split()) >= min_words:
                    yield buf[: comma + 1].strip()
                    first_done = True
                    buf = buf[comma + 1 :].lstrip()
                    continue
            # 3) word-count cap - emit MAX-1 words by rejoining (no length math).
            if len(words) >= MAX_CHUNK_WORDS:
                emit_n = MAX_CHUNK_WORDS - 1
                yield " ".join(words[:emit_n])
                first_done = True
                buf = " ".join(words[emit_n:])
                continue
            break
    if buf.strip():
        yield buf.strip()


_WRITE_SLICE = int(speak.SAMPLE_RATE * 0.1)


def _write_interruptible(stream, audio) -> bool:
    """Blocking write in ~100 ms slices, so Space (keys.interrupt) cuts the
    audio within a slice instead of after a whole sentence. False if cut."""
    audio = np.ascontiguousarray(audio, dtype="float32")
    for i in range(0, len(audio), _WRITE_SLICE):
        if keys.interrupt.is_set():
            return False
        stream.write(audio[i:i + _WRITE_SLICE])
    return True


def speak_streaming(text_gen: Iterator[str], spoken: list[str] | None = None) -> None:
    """Pull chunks from text_gen, synth them in parallel on the TTS pool, play
    in order.

    The audio queue holds `Future` objects in submission order; the player
    thread calls `future.result()` per item so playback order is preserved
    while synth runs on multiple worker threads underneath. The queue bound
    (8) also paces submission: when the player falls behind, `audio_q.put`
    blocks the main loop and indirectly throttles the LLM stream consumer.

    Each chunk is appended to `spoken` as it starts playing, which is what an
    interrupted turn records as Milo's reply -- not the text that was already on
    screen but still queued and never heard.
    """
    if _silent:
        # /silent: print the reply, synth and play nothing.
        chunks = chunk_stream(text_gen)
        try:
            for chunk in chunks:
                if keys.interrupt.is_set():
                    break
                ui.stream(chunk)
                if spoken is not None:
                    spoken.append(chunk)
        finally:
            for g in (chunks, text_gen):
                try:
                    g.close()
                except Exception:
                    pass
        return

    audio_q: "Queue" = Queue(maxsize=8)
    SENTINEL = object()
    executor = speak.get_executor()

    def player():
        # One persistent output stream for the whole reply: the device stays
        # armed (and a USB speaker's amp stays awake) so no chunk re-arms and
        # clips. A faint low-level primer up front (real signal, not zeros)
        # wakes the amp before the first syllable — see speak.lead_primer.
        # Blocking stream.write() preserves order and backpressure just like
        # the old sd.wait() did.
        stream = speak.open_output_stream()
        try:
            stream.write(speak.lead_primer())
            while True:
                item = audio_q.get()
                if item is SENTINEL:
                    return
                chunk, item = item
                if keys.interrupt.is_set():
                    # Keep draining to the sentinel so the main thread's put()
                    # never blocks on a full queue; just don't play anything.
                    # A synth already running can't be cancelled and finishes
                    # in the background.
                    item.cancel()
                    continue
                try:
                    audio = item.result()
                except Exception as e:
                    # One bad chunk should not hang the reply; log and skip.
                    # This runs on the player thread *while* the main thread has
                    # a reply line open — ui's line gate is what keeps it from
                    # landing mid-word.
                    ui.warn(f"tts synth failed, skipping chunk: {type(e).__name__}: {e}")
                    continue
                # Recorded as it starts playing: what he actually began to say,
                # not the up-to-8 chunks already on screen and still queued.
                if spoken is not None:
                    spoken.append(chunk)
                try:
                    _write_interruptible(stream, audio)
                except Exception as e:
                    ui.warn(f"tts playback failed: {type(e).__name__}: {e}")
        finally:
            # abort() drops what's buffered in the device; stop() plays it out.
            # Only an interrupt wants the former, or every reply loses its tail.
            if keys.interrupt.is_set():
                stream.abort()
            else:
                stream.stop()
            stream.close()

    t = threading.Thread(target=player, daemon=True)
    t.start()
    # try/finally so an exception out of text_gen (e.g. the LLM 429s after
    # llm._post exhausts its retries) still shuts the player down. Without it the
    # player stays blocked on audio_q.get() forever, its `finally` never runs,
    # and the sd.OutputStream is left open -- one leaked thread holding the audio
    # device per failed turn. put() can't deadlock here: the player only ever
    # blocks on future.result(), which always resolves.
    chunks = chunk_stream(text_gen)
    try:
        for chunk in chunks:
            if keys.interrupt.is_set():
                break
            # Milo's words reach the terminal here, at synth-submit time, so the
            # transcript is paced to roughly what he's saying. ui owns the
            # wrapping and the flush. The paragraph is deliberately left *open*
            # on return so reply()'s turn_time can append to his last line --
            # safe only because of ui's line gate.
            ui.stream(chunk)
            try:
                f = executor.submit(speak._synth, chunk)
            except RuntimeError as e:
                # Executor was shut down (e.g. process is exiting); drain and stop.
                ui.warn(f"tts executor unavailable: {e}")
                break
            audio_q.put((chunk, f))
    finally:
        # Explicit, so an interrupted turn closes the LLM's HTTP response now
        # (via gen()'s own finally) rather than whenever the frames are freed.
        for g in (chunks, text_gen):
            try:
                g.close()
            except Exception:
                pass
        audio_q.put(SENTINEL)
        t.join()


def _ago(seconds: float) -> str:
    """Coarse age string ('12m', '3h5m', '2d'). Deliberately terse - it goes in
    the system prompt on every turn, so every character is a token tax."""
    mins = int(seconds // 60)
    if mins < 1:
        return "just now"
    if mins < 60:
        return f"{mins}m ago"
    hours, mins = divmod(mins, 60)
    if hours < 24:
        return f"{hours}h{mins}m ago" if mins else f"{hours}h ago"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours}h ago" if hours else f"{days}d ago"


def _mark_wake(trigger: str = "friend_voice", why: str = "") -> None:
    """Record an asleep->awake edge: remember the *previous* wake, stamp this one,
    and open a session (`sessions.TRIGGERS` says what woke him).

    Reads before writing, so `_last_wake_ts` holds the prior wake for the whole
    session that's starting - that's the gap Milo was away for. Best-effort.
    """
    global _last_wake_ts
    now = time.time()
    sessions.open(trigger, now=now, why=why)
    try:
        _last_wake_ts = float(LAST_WAKE_FILE.read_text().strip())
    except Exception:
        _last_wake_ts = None
    try:
        LAST_WAKE_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_WAKE_FILE.write_text(str(now))
    except Exception as e:
        ui.note(f"could not persist wake time: {type(e).__name__}: {e}")


def _context_line() -> str:
    """One short line of temporal context. Kept to ~15 tokens on purpose.

        Now Fri Aug 7 2:41 PM. Last awake 3h5m ago.

    The year is omitted (he has check_time if he really needs it); the relative
    age is what makes him continuous - it tells him how long he was asleep.
    """
    # %#d / %#I are the Windows no-zero-pad variants of %-d / %-I.
    line = datetime.now().strftime("Now %a %b %#d %#I:%M %p.")
    if _last_wake_ts is not None:
        line += f" Last awake {_ago(time.time() - _last_wake_ts)}."
    return line


def _system_message() -> str:
    """Compose the LLM system prompt: base + skills list + Phase 3 hot memory +
    temporal context (clock, tasks, working-on) last.
    
    The skills list is rescanned every turn (a dozen stats), which is what makes
    a skill written last turn, or edited in Notepad, live on the next turn. Stable
    parts go first and the clock line, which changes every minute, goes last, so a
    local server's prompt cache reuses everything in front of it.
    """
    parts = [SYSTEM_PROMPT]
    # Only an over-long list is reordered by the friend's last words.
    said = next((m["content"] for m in reversed(_history) if m["role"] == "user"), "")
    skill_block = skills.prompt_block(message=said)
    if skill_block:
        parts.append(skill_block)
    if _memory_block:
        parts.append(_memory_block)
    parts.append(_context_line())
    if tools.tasks_line():
        parts[-1] += f" {tools.tasks_line()}"
    if tools.get_task():
        parts[-1] += f" Working on: {tools.get_task()}."
        if tools.progress_line():
            parts[-1] += f" {tools.progress_line()}"
    # His last few sessions (#6). Their ages move by the minute like the clock
    # line, so they sit after it, with the other parts that change; everything
    # stable (#20) is above.
    earlier = sessions.prompt_block()
    if earlier:
        parts.append(earlier)
    return "\n\n".join(parts)


def _recent_history_messages() -> list[dict]:
    """The note (if any), then the exchanges since `_history_start` word for word,
    ending with the current user message (which the caller is expected to have
    already appended). Over HISTORY_MAX_CHARS -- no fold has landed yet, or the
    summary failed -- it falls back to the last HISTORY_TURN_PAIRS prior pairs.

    `_history` only contains final clean user/assistant text — never tool
    calls or tool results — so this list is safe to feed straight into the
    LLM `messages` array with no further filtering.
    """
    if not _history:
        return []
    exchanges = _history_exchanges()
    note = _note_message(_history_note)
    if len(note) + len("\n".join(map(_exchange_text, exchanges))) > HISTORY_MAX_CHARS:
        exchanges = exchanges[-(HISTORY_TURN_PAIRS + 1):]
    out = [{"role": "assistant", "content": note}] if note else []
    return out + [m for ex in exchanges for m in ex]


def _history_exchanges() -> list[list[dict]]:
    """`_history` from `_history_start` as exchanges -- a user message and what
    followed it -- each message ready to send (trail folded in). A fold takes
    whole exchanges, never part of one."""
    out: list[list[dict]] = []
    for m in _history[_history_start:]:
        content = m["content"]
        if m.get("trail"):
            content = f"{content}\n(What I did: {m['trail']})".strip()
        if m["role"] == "user" or not out:
            out.append([])
        out[-1].append({"role": m["role"], "content": content})
    return out


def _exchange_text(ex: list[dict]) -> str:
    return "\n".join(f"{'Friend' if m['role'] == 'user' else 'Me'}: {m['content']}" for m in ex)


def _note_message(note: list[str]) -> str:
    return f"(Earlier in this talk: {' '.join(note)})" if note else ""


def _summarize_history(note: list[str], old: list[str]) -> list[str]:
    """compress_old's summary for the conversation: one small JSON request, no
    system prompt and no tool schemas, that rewrites the note with the oldest
    exchanges folded in. Raises on any failure; compress_old falls back."""
    prompt = HISTORY_NOTE_PROMPT.format(note="\n".join(note) or "(nothing yet)",
                                        talk="\n".join(old), n=HISTORY_NOTE_LINES)
    # background=True (#20): the home model when one is set, so the fold spends
    # none of Groq's per-minute tokens; chat_once_json falls back to the chat model.
    obj = chat_once_json([{"role": "user", "content": prompt}],
                         max_tokens=HISTORY_NOTE_MAX_TOKENS, timeout=HISTORY_NOTE_TIMEOUT_S,
                         background=True)
    lines = obj.get("note") if isinstance(obj, dict) else None
    if not isinstance(lines, list) or not any(isinstance(x, str) and x.strip() for x in lines):
        raise ValueError("no note in the reply")
    return lines[:HISTORY_NOTE_LINES]


def _start_history_fold() -> None:
    """After he has answered: if history has passed HISTORY_MAX_CHARS, fold its
    oldest exchanges into the note in the background. Never waits and never
    raises; the result lands at the next turn's start (_apply_history_fold)."""
    global _fold_thread
    if _fold_thread is not None and _fold_thread.is_alive():
        return
    exchanges = _history_exchanges()
    items = [_exchange_text(ex) for ex in exchanges]
    room = HISTORY_MAX_CHARS - len(_note_message(_history_note))
    if len(items) < 2 or len("\n".join(items)) <= room:
        return
    gen, start, note = _history_gen, _history_start, list(_history_note)

    def _run():
        global _fold_done
        new, n = compress_old(items, room, [], lambda old: _summarize_history(note, old),
                              facts_max=HISTORY_NOTE_MAX_CHARS, sep="\n")
        if n and new:
            _fold_done = (gen, start, new, sum(len(ex) for ex in exchanges[:n]))

    _fold_thread = threading.Thread(target=_run, name="history-fold", daemon=True)
    _fold_thread.start()


def _apply_history_fold() -> None:
    """At a turn's start only: take a finished fold, if one is waiting and still
    matches (no sleep since, same start). A fold still running is left alone."""
    global _fold_done, _history_note, _history_start
    if _fold_thread is None or _fold_thread.is_alive() or _fold_done is None:
        return
    (gen, start, note, n_msgs), _fold_done = _fold_done, None
    if gen == _history_gen and start == _history_start:
        _history_note, _history_start = note, start + n_msgs


def _trail_item(name: str, args: str, result: str, failed: bool) -> str:
    res = " ".join((result or "").split())
    if len(res) > TRAIL_RESULT_CHARS:
        res = res[:TRAIL_RESULT_HEAD] + "…" + res[-TRAIL_RESULT_TAIL:]
    return f"{name}({_fmt_args(args)}) -> {'FAILED: ' if failed else ''}{res}"


def _append_assistant(text: str, trail: list[str]) -> None:
    if _resuming and _history and _history[-1]["role"] == "assistant":
        # A resume turn has no user line of its own, so its words and steps join
        # the reply before it: _history stays one pair per thing his friend said.
        prev = _history.pop()
        text = " ".join(s for s in (prev["content"], text) if s.strip())
        trail = ([prev["trail"]] if prev.get("trail") else []) + trail
    entry = {"role": "assistant", "content": text}
    if trail:
        joined = "; ".join(trail)
        if len(joined) > TRAIL_MAX_CHARS:
            joined = "…" + joined[-(TRAIL_MAX_CHARS - 1):]  # newest steps matter most
        entry["trail"] = joined
    _history.append(entry)


def _prerender_announcements() -> tuple[int, int]:
    """Generate the stall + per-tool announcement audio once at startup.

    Runs through the TTS pool so the same worker models that handle live
    streaming render the static labels too — no third KittenTTS instance.
    Best-effort: any single failure is logged and the missing key is skipped
    at play time, so partial failures don't crash the loop.

    Returns ``(rendered, failed)`` so ``main()`` can print one checklist line
    instead of this function printing only when something breaks. Same
    gather-vs-render split as ``health.snapshot()`` / ``health.render()``, and
    the reason the startup output is assertable offline at all.
    """
    global _STALL_AUDIO, _TOOL_LABEL_AUDIO, _MEETING_START_AUDIO, _MEETING_END_AUDIO
    global _WAKE_AUDIO, _SLEEP_AUDIO, _REMINDER_AUDIO
    executor = speak.get_executor()
    stall_fut = executor.submit(speak._synth, STALL_TEXT)
    tool_futs = {
        name: executor.submit(speak._synth, text)
        for name, text in TOOL_LABEL_TEXTS.items()
    }
    meeting_start_fut = executor.submit(speak._synth, MEETING_START_TEXT)
    meeting_end_fut = executor.submit(speak._synth, MEETING_END_TEXT)
    reminder_fut = executor.submit(speak._synth, REMINDER_TEXT)
    wake_futs = [executor.submit(speak._synth, t) for t in WAKE_TEXTS]
    sleep_futs = [executor.submit(speak._synth, t) for t in SLEEP_TEXTS]
    ok = bad = 0
    try:
        _STALL_AUDIO = stall_fut.result()
        ok += 1
    except Exception as e:
        ui.note(f"pre-render failed for stall: {type(e).__name__}: {e}")
        _STALL_AUDIO = None
        bad += 1
    rendered: dict[str, object] = {}
    for name, fut in tool_futs.items():
        try:
            rendered[name] = fut.result()
            ok += 1
        except Exception as e:
            ui.note(f"pre-render failed for {name!r}: {type(e).__name__}: {e}")
            bad += 1
    _TOOL_LABEL_AUDIO = rendered
    for label, fut in (("meeting-start", meeting_start_fut), ("meeting-end", meeting_end_fut)):
        try:
            audio = fut.result()
            ok += 1
        except Exception as e:
            ui.note(f"pre-render failed for {label!r}: {type(e).__name__}: {e}")
            audio = None
            bad += 1
        if label == "meeting-start":
            _MEETING_START_AUDIO = audio
        else:
            _MEETING_END_AUDIO = audio
    try:
        _REMINDER_AUDIO = reminder_fut.result()
        ok += 1
    except Exception as e:
        ui.note(f"pre-render failed for 'reminder': {type(e).__name__}: {e}")
        _REMINDER_AUDIO = None
        bad += 1
    # Wake/sleep phrase banks: keep only the buffers that rendered successfully.
    for name, futs, target in (("wake", wake_futs, "_WAKE_AUDIO"),
                               ("sleep", sleep_futs, "_SLEEP_AUDIO")):
        bank: list[object] = []
        for fut in futs:
            try:
                bank.append(fut.result())
                ok += 1
            except Exception as e:
                ui.note(f"pre-render failed for {name} phrase: {type(e).__name__}: {e}")
                bad += 1
        if target == "_WAKE_AUDIO":
            _WAKE_AUDIO = bank
        else:
            _SLEEP_AUDIO = bank
    return ok, bad


def _play_random(bank: list[object]) -> None:
    """Play one random pre-rendered phrase from a bank (wake/sleep). No-op if the
    bank is empty (nothing rendered) — best-effort, like every announcement."""
    if bank:
        _play_announcements(random.choice(bank))


def _play_announcements(*audios: object) -> None:
    """Play pre-rendered audio buffers in order, blocking until done.

    Blocking is intentional: tool announcements must be heard before the tool
    runs, and they need to play in order ("Let me think..." then the label).
    Unknown / unrendered (None) buffers are skipped silently.
    """
    if _silent:
        return
    try:
        stream = speak.open_output_stream()
    except Exception as e:
        ui.warn_once("audio-out", f"no audio output: {type(e).__name__}: {e}")
        return
    try:
        stream.write(speak.lead_primer())
        for audio in audios:
            if audio is None:
                continue
            try:
                if not _write_interruptible(stream, audio):
                    break
            except Exception as e:
                ui.warn(f"announcement playback failed: {type(e).__name__}: {e}")
    finally:
        if keys.interrupt.is_set():
            stream.abort()
        else:
            stream.stop()
        stream.close()


def _build_memory_block() -> str:
    """Numbered list of top hot memories for injection into the system prompt.

    Sourced from learnings + instructions on each hot row (topics are tags, not
    facts, so we skip them). Empty string if nothing qualifies.
    """
    rows = memory.fetch_hot_top(10)
    if not rows:
        return ""
    lines: list[str] = ["Things I remember:"]
    n = 0
    for r in rows:
        facts: list[str] = []
        for x in r.get("learnings") or []:
            if isinstance(x, str) and x.strip():
                facts.append(x.strip())
        for x in r.get("instructions") or []:
            if isinstance(x, str) and x.strip():
                facts.append(f"reminder - {x.strip()}")
        if not facts:
            continue
        n += 1
        body = "; ".join(facts)
        when = memory.fmt_date(r.get("date"))
        lines.append(f"{n}. {when}: {body}" if when else f"{n}. {body}")
    return "\n".join(lines) if n else ""


def _startup_memory_sweep() -> str:
    """Phase 3: decay hot scores (once a day), demote anything below threshold, build block.

    Best-effort: any failure (embed server down, sqlite locked, chroma corrupt)
    is logged and the loop continues with an empty memory block.

    Returns a one-line summary for the startup checklist; the arithmetic goes to
    the verbose channel. Returning "" means the caller should mark the step as
    degraded.
    """
    global _memory_block
    if not _MEMORY_OK:
        return ""
    try:
        touched = memory.decay_if_new_day()
        demoted = memory.demote_below()
        _memory_block = _build_memory_block()
        lines = _memory_block.count("\n") if _memory_block else 0
        ui.note(f"startup sweep: decayed {touched}, demoted {len(demoted)}, "
                f"injecting {lines} memory line(s)")
        return f"decayed {touched}, demoted {len(demoted)}, {lines} injected"
    except Exception as e:
        ui.note(f"startup sweep failed: {type(e).__name__}: {e}")
        _memory_block = ""
        return ""


def _llm_error_hint(e: Exception) -> str:
    """One line of diagnosis for a failed chat request.

    The old message printed the whole legend every time, so a rate limit read
    like a credentials problem. Branch on the actual status instead.
    """
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    if code in (401, 403):
        return f"bad, missing, or revoked {llm.key_name()} - check the .env line"
    if code == 429:
        return (f"rate limited, and llm.py's {llm.RETRY_ATTEMPTS} attempts were all"
                " refused - wait a moment, or lower tools.MAX_TOOL_CALLS")
    if code in (500, 502, 503):
        return f"the endpoint returned {code} - upstream is down or over capacity"
    if code:
        return f"unexpected HTTP {code} from the endpoint"
    return "no response at all - endpoint down, or the connection timed out"


def _fmt_args(raw: str) -> str:
    """Compact a tool's JSON arguments for one terminal line.

    Lives here rather than in `ui` because it knows the tools' conventions.
    Never raises: the string comes off a transcript by way of an LLM, so
    malformed JSON is an expected input, not a bug.
    """
    try:
        data = json.loads(raw or "{}")
        if not isinstance(data, dict) or not data:
            return ""
        if len(data) == 1:
            out = str(next(iter(data.values())))
        else:
            out = ", ".join(f"{k}={v}" for k, v in data.items())
    except Exception:
        out = str(raw)
    out = " ".join(out.split())
    return out if len(out) <= 60 else out[:59] + "…"


def reply(transcript: str, *, resume: bool = False, patient: bool = False) -> str | None:
    """One spoken turn, timed end to end. ``resume`` is a turn Milo starts on
    his own to keep working on a set task (see MAX_RESUMES). ``patient`` (and
    every resume) waits out Groq's per-minute rate limits instead of falling
    back to local (llm.new_turn). Returns "sleep" if the turn requested to go to
    sleep, otherwise None."""
    global _resuming, _turn_interrupted
    t0 = time.monotonic()
    # Every turn tries Groq first, even if the last fell back. Space or Enter
    # (keys.interrupt) ends a rate-limit wait at once.
    llm.new_turn(patient=resume or patient, should_stop=keys.interrupt.is_set)
    # Space only interrupts while this is set; typed keys are buffered but not
    # drawn while it's set, so they can't splice into Milo's sentence.
    keys.interrupt.clear()
    keys.speaking.set()
    _resuming = resume
    result = None
    try:
        result = _reply(transcript)
    finally:
        _resuming = False
        _turn_interrupted = keys.interrupt.is_set()
        keys.speaking.clear()
        # Also cleared here, not just at the top: a Space that lands after
        # _reply's last check would otherwise mute the next sleep chime.
        keys.interrupt.clear()
        # One call covers all four of _reply's exits -- both error returns, the
        # clean answer, and the silent tool-budget fall-through -- plus a Ctrl-C
        # mid-turn. ui.turn_time branches on whether a line is still open, so it
        # either appends to Milo's last sentence, or takes a line of its own.
        # And "to the last word spoken" is literally true: speak_streaming
        # blocks on its player thread's join() until audio_q has drained, so we
        # cannot reach this finally while sound is still coming out.
        ui.turn_time(time.monotonic() - t0)
    if result != "sleep":
        _start_history_fold()   # between turns, after he has answered
    return result



def _record_interrupted(spoken: list[str], trail: list[str] | None = None) -> None:
    """Close out a turn cut off with Space. Records only what was actually put
    on screen and handed to TTS, so _history stays a clean user/assistant pair
    and the next turn knows where he was cut off. No "[interrupted]" marker in
    the text: the model would learn to say one aloud."""
    ui.stream_end()
    text = " ".join(spoken).strip()
    if text or trail:
        _append_assistant(text, trail or [])


# A model whose tool call didn't parse (seen with the local Qwen3.5-4B) gets it
# back from llama-server as plain content: "<tool_call> <function=move_items>
# ...". Spoken, that's noise, and nothing actually ran. These open such a block.
_TOOL_LEAK_MARKERS = ("<tool_call", "<function=")
TOOL_LEAK_TEXT = "Sorry, I fumbled that and it didn't go through. Want me to try again?"


class _LeakFilter:
    """Pass reply text through until a tool call written as text begins.

    Markers can be split across stream tokens, so anything from a "<" that
    could still grow into one is held back until it decides. After a marker,
    everything is swallowed and `leaked` is set.
    """

    def __init__(self) -> None:
        self.pending = ""
        self.leaked = False

    def feed(self, text: str) -> str:
        if self.leaked:
            return ""
        buf, out = self.pending + text, ""
        while (i := buf.find("<")) != -1:
            out, buf = out + buf[:i], buf[i:]
            if buf.startswith(_TOOL_LEAK_MARKERS):
                self.pending, self.leaked = "", True
                return out
            if any(m.startswith(buf) for m in _TOOL_LEAK_MARKERS):
                self.pending = buf  # could still become a marker; hold it
                return out
            out, buf = out + buf[0], buf[1:]
        self.pending = ""
        return out + buf

    def flush(self) -> str:
        """End of stream: a held-back "<to" was just text after all."""
        out, self.pending = ("" if self.leaked else self.pending), ""
        return out


# Asking before run_script (skills.run_script refuses without an okay; this is
# where the okay comes from). Spoken first, then a typed [y/n/a] fallback.
CONFIRM_LISTEN_S = 8.0    # wait for a spoken (or typed) answer after the question
CONFIRM_TYPED_S = 30.0    # then the typed prompt; no answer at all means no
_CONSENT_ALWAYS_RE = re.compile(r"\b(?:always|every\s*time|from\s+now\s+on)\b|^\s*a\s*$", re.I)
_CONSENT_NO_RE = re.compile(r"\b(?:no|not|nope|nah|don'?t|stop|cancel|never|wait)\b|^\s*n\s*$", re.I)
_CONSENT_YES_RE = re.compile(r"\b(?:yes|yeah|yep|yup|sure|okay|ok|go(?:\s+ahead)?|do\s+it|run\s+it)\b"
                             r"|^\s*y\s*$", re.I)


def _parse_consent(text: str | None) -> str | None:
    """"always" / "no" / "yes", or None if it's none of those. Always wins
    (it includes a yes); no beats yes, so "no, don't run it" can't slip through."""
    if not text:
        return None
    if _CONSENT_ALWAYS_RE.search(text) and not _CONSENT_NO_RE.search(text):
        return "always"
    if _CONSENT_NO_RE.search(text):
        return "no"
    if _CONSENT_YES_RE.search(text):
        return "yes"
    return None


def _ask_consent(p: "skills.Pending | skills.TestOkay", verb: str = "run") -> str | None:
    """Listen for the answer, then fall back to a typed prompt. None = no answer.

    keys.speaking is cleared for the wait, so typed keys are drawn and Enter is
    a submit rather than an interrupt; reply() still owns it, so it's restored.
    """
    keys.speaking.clear()
    try:
        try:
            got = next_input(onset_timeout=CONFIRM_LISTEN_S)
        except Exception as e:  # no mic, STT down: go to the keyboard
            ui.warn(f"couldn't listen for an answer: {type(e).__name__}: {e}")
            got = None
        if got:
            _, text, echoed = got
            if not echoed and text:
                ui.friend(text)
            choice = _parse_consent(text)
            if choice:
                return choice
        if not keys.start():   # no console: nothing to type into
            return None
        ui.event(f"{verb} {p.script} from {p.skill}?", detail="type y / n / a (always)")
        end = time.monotonic() + CONFIRM_TYPED_S
        while (left := end - time.monotonic()) > 0:
            try:
                text, echoed = keys.submitted.get(timeout=left)
            except Empty:
                break
            if not echoed:
                ui.friend(text)
            choice = _parse_consent(text)
            if choice:
                return choice
            ui.result("y, n, or a")
        return None
    finally:
        keys.speaking.set()


def _confirm_script(raw_args: str) -> str | None:
    """Before run_script: None to go ahead, or the tool result to use instead.

    A script that's already allowed, or that won't resolve (run_script reports
    that itself), passes straight through without asking.
    """
    try:
        args = json.loads(raw_args or "{}")
    except ValueError:
        return None
    if not isinstance(args, dict):
        return None
    p = skills.pending_approval(args.get("skill"), args.get("script"))
    if p is None:
        return None
    stem = Path(p.script).stem.replace("-", " ").replace("_", " ")
    if selfwake.quiet():
        # Nobody is here to say yes: no question, no wait. It becomes a "needs you"
        # email (selfwake.end_quiet) unless he emails about it himself.
        skills.deny(p, "no-answer")
        cur = tools.current_task()
        selfwake.note_need(f"your okay, in person, to run {stem} from {p.skill}",
                           cur["id"] if cur else None)
        return (f"Nobody is here to okay {p.script}, so I didn't run it. It waits until my "
                "friend is here to say yes; I can tell my friend with tell_friend.")
    choice = _ask_okay(p, "run")
    if choice in ("yes", "always"):
        skills.approve(p.key, always=choice == "always")
        if choice == "always":
            ui.status(f"{p.script} is always allowed now")
        return None
    skills.deny(p, "denied" if choice == "no" else "no-answer")
    if choice == "no":
        return f"My friend said no, so I didn't run {p.script}."
    return f"I didn't get an okay to run {p.script}, so I didn't run it."


def _ask_okay(p: "skills.Pending | skills.TestOkay", verb: str) -> str | None:
    """Speak the question, then wait for "yes" / "no" / "always" (None: no answer)."""
    stem = Path(p.script).stem.replace("-", " ").replace("_", " ")
    try:
        speak_streaming(iter([f"Should I {verb} {stem} from {p.skill} now? Say yes, no, or always."]))
    except Exception as e:
        ui.warn(f"tts failed: {type(e).__name__}: {e}")
    ui.stream_end()
    return None if keys.interrupt.is_set() else _ask_consent(p, verb)


def _confirm_test(name: str, raw_args: str) -> bool:
    """Before write_skill / patch_skill: the test run the change will make
    needs the same okay as run_script, for the exact code it will run. The
    change goes ahead either way (untested, it's saved as a draft). Returns
    True if the test was refused, so the call counts as failed and a resume
    doesn't ask again straight away."""
    try:
        args = json.loads(raw_args or "{}")
    except ValueError:
        return False
    p = skills.test_pending(name, args)
    if p is None:
        return False
    if selfwake.quiet():
        # A quiet session (#7): nobody is here to okay the test, so no question
        # and no wait. The change is saved untested, as a draft.
        skills.refuse_test(p, "no-answer")
        return True
    choice = _ask_okay(p, "test")
    if choice in ("yes", "always"):
        skills.okay_test(p, always=choice == "always")
        if choice == "always":
            ui.status(f"{p.script} is always allowed once it's saved")
        return False
    skills.refuse_test(p, "denied" if choice == "no" else "no-answer")
    return True


def _spends_budget(names: list[str], free_used: int) -> bool:
    """Whether a tool iteration counts toward MAX_TOOL_CALLS. One that only
    reads skills is free, so reading a skill doesn't cost a step of following
    it -- up to FREE_SKILL_READS per turn, which bounds a read loop."""
    return not (names and free_used < FREE_SKILL_READS
                and all(n in tools.FREE_TOOLS for n in names))


def _next_batch(batch: int, task: str, calls: int, failed: int) -> bool:
    """Whether a turn whose steps ran out goes on to another round. Only while a
    task is set, at most TASK_BATCHES rounds, and only if this round got something
    done -- a round where every call failed would just fail again."""
    return bool(task) and batch < TASK_BATCHES and calls > failed


def compress_old(items: list[str], budget: int, facts: list[str],
                 summarize: Callable[[list[str]], list[str]], *,
                 facts_max: int = TASK_FACTS_MAX_CHARS, sep: str = "; ") -> tuple[list[str], int]:
    """Compress the old part, keep the new part.

    When `facts` and `items`, each joined with `sep`, come to more than `budget`
    characters, the oldest half of `items` goes to `summarize(old_items)`, which
    returns short fact strings. Those join `facts`: whitespace squashed, each cut
    to TASK_FACT_MAX_CHARS, deduped by lowercase (an old fact keeps its place),
    and the oldest dropped while they pass `facts_max`.

    Returns `(new_facts, n)`: the first `n` items were folded in. The caller drops
    `items[:n]`, or moves its own start index past them, and keeps the rest word
    for word. Changes neither list.

    Never raises: if everything fits, or `summarize` fails, it returns
    `(facts, 0)` and the caller falls back to its own tail cut, so a summary is
    never the reason a job dies. Used for the task step log (`_fold_steps`);
    built to be reused for the rolling conversation history.
    """
    n = len(items) // 2
    if n == 0 or len(sep.join(facts)) + len(sep.join(items)) <= budget:
        return list(facts), 0
    try:
        new = summarize(items[:n])
    except Exception as e:
        ui.note(f"couldn't summarize the older part ({type(e).__name__}: {e}) - keeping the newest")
        return list(facts), 0
    merged: list[str] = []
    seen: set[str] = set()
    for f in [*facts, *(new if isinstance(new, list) else [])]:
        if not isinstance(f, str):
            continue
        f = " ".join(f.split())
        if len(f) > TASK_FACT_MAX_CHARS:
            f = f[:TASK_FACT_MAX_CHARS - 1] + "…"
        if f and f.lower() not in seen:
            seen.add(f.lower())
            merged.append(f)
    while merged and len(sep.join(merged)) > facts_max:
        merged.pop(0)
    return merged, n


def _summarize_steps(steps: list[str]) -> list[str]:
    """compress_old's summary for the step log: one small JSON request, no system
    prompt and no tool schemas (a few hundred tokens against Groq's per-minute
    limit). Raises on any failure; compress_old falls back."""
    prompt = TASK_FACTS_PROMPT.format(task=tools.get_task() or "(none set)",
                                      steps="\n".join(steps), n=TASK_FACTS_PER_SUMMARY)
    # background=True (#20): off Groq's per-minute window, which the job itself needs.
    obj = chat_once_json([{"role": "user", "content": prompt}],
                         max_tokens=TASK_FACTS_MAX_TOKENS, timeout=TASK_FACTS_TIMEOUT_S,
                         background=True)
    facts = obj.get("facts") if isinstance(obj, dict) else None
    if not isinstance(facts, list):
        raise ValueError("no facts list in the reply")
    return facts[:TASK_FACTS_PER_SUMMARY]


def _fold_steps(steps: list[str]) -> None:
    """At a round or resume boundary only: once the carried note would pass
    TASK_LOG_MAX_CHARS, fold the oldest steps into _run_facts and drop them
    from `steps` (the run's _run_log)."""
    global _run_facts
    room = TASK_LOG_MAX_CHARS - len(_log_text([], ["x"]))   # the note's own labels
    _run_facts, n = compress_old(steps, room, _run_facts, _summarize_steps)
    del steps[:n]


def _log_text(steps: list[str], facts: list[str] = ()) -> str:
    """The note carried into the next round or resume turn, at most
    TASK_LOG_MAX_CHARS: the facts from older steps, then the recent steps word
    for word, tail-cut (newest kept) if they still don't fit."""
    head = (f"What I know so far: {'; '.join(facts)}. " if facts else "") + "What I did so far: "
    room = TASK_LOG_MAX_CHARS - len(head)
    log = "; ".join(steps)
    if len(log) > room:
        log = "…" + log[-(room - 1):]  # newest steps matter most
    return head + log


def _batch_messages(said: list[str], steps: list[str], plan_nudge: bool = False) -> list[dict]:
    """A fresh, small message list for the next round. The full list from the last
    round would resend every tool result, which is what blows the token limits.
    `plan_nudge` (the first round boundary) asks for a plan if the task has none."""
    note = " ".join(s for s in said if s)
    _fold_steps(steps)
    nudge = _continue_nudge()
    if plan_nudge and tools.plan_nudge_due():
        nudge += f" {PLAN_NUDGE}"
    return [
        {"role": "system", "content": _system_message()},
        *_recent_history_messages(),  # ends with this turn's transcript
        {"role": "assistant",
         "content": f"{note}\n({_log_text(steps, _run_facts)})".strip()},
        {"role": "user", "content": nudge},
    ]


def _continue_messages() -> list[dict]:
    """The message list for a resume turn: his last reply carries the whole run's
    step log (not the capped history trail), then the same nudge as a new round,
    so to the model it's the next round of one job."""
    msgs = [{"role": "system", "content": _system_message()}, *_recent_history_messages()]
    if len(msgs) > 1 and msgs[-1]["role"] == "assistant" and _run_log:
        _fold_steps(_run_log)
        msgs[-1] = {"role": "assistant", "content":
                    f"{_history[-1]['content']}\n({_log_text(_run_log, _run_facts)})".strip()}
    msgs.append({"role": "user", "content": _continue_nudge()})
    return msgs


def _said_text(said: list[str], last: list[str]) -> str:
    """Earlier rounds' check-ins plus the last pass, for _history."""
    return " ".join(s for s in [*said, "".join(last).strip()] if s)


def _reply(transcript: str) -> None:
    """Drive a tool-augmented LLM turn: stream content to TTS, dispatch any tool
    calls the model emits, loop up to MAX_TOOL_CALLS times, then stop.

    Side effect: appends the user turn and the final assistant text to `_history`.
    Tool-call assistant turns and tool results are kept only within this call
    so the Phase 2 summarizer continues to see clean user/assistant pairs.
    """
    global _turn_calls, _turn_failed, _seeded_task, _run_log, _run_facts
    _turn_calls = _turn_failed = 0
    counters.bump(counters.TURNS)
    _apply_history_fold()   # only here, so every round of a turn sees the same history
    if _resuming:
        # A continuation of the same job: the nudge goes to the model but never
        # into _history, so the memory writer never sees it.
        messages: list[dict] = _continue_messages()
    else:
        _run_log = []   # a new request starts a new run
        _run_facts = []
        _history.append({"role": "user", "content": transcript})
        messages = [
            {"role": "system", "content": _system_message()},
            *_recent_history_messages(),
        ]
    # Which tool groups ship this turn (#9): picked from what was said, sticky for the job.
    groups = tools.open_groups("" if _resuming else transcript, new_job=not _resuming)
    ui.note("tools: core + " + (", ".join(sorted(groups)) or "nothing else"))
    # "Let me think..." is for the start of a job; a continuation goes straight on.
    stall_played = _resuming
    last_content: list[str] = []
    trail: list[str] = []

    budget_used = 0
    free_used = 0
    empty_retries = 0
    said: list[str] = []   # check-in lines from finished rounds, for _history
    batch = 1
    batch_calls = batch_failed = 0

    def _advance(text: str) -> None:
        """Start the next round: fresh step budget, small message list."""
        nonlocal batch, budget_used, free_used, empty_retries, batch_calls, batch_failed, messages
        said.append(text.strip())
        batch += 1
        budget_used = free_used = empty_retries = 0
        batch_calls = batch_failed = 0
        messages = _batch_messages(said, _run_log, plan_nudge=batch == 2)
        # Each round tries Groq again (fallback is sticky per turn). A second
        # round is a task, so it waits out a per-minute rate limit (#8).
        llm.new_turn(patient=True, should_stop=keys.interrupt.is_set)
        ui.status(f"still working - round {batch} of {TASK_BATCHES}")

    for turn_i in itertools.count():
        # Once the budget is spent, drop tools so the model is forced to answer in text.
        tools_arg = (tools.schema_for(tools.active_groups())
                     if budget_used < tools.MAX_TOOL_CALLS else None)
        tool_calls: dict[int, dict] = {}
        content_buf: list[str] = []
        spoken: list[str] = []
        leak = _LeakFilter()
        finish: list[str] = []

        def gen() -> Iterator[str]:
            sc = stream_chat(messages, tools=tools_arg,
                             max_tokens=EMPTY_RETRY_MAX_TOKENS if empty_retries else 512)
            try:
                yield from _events(sc)
            finally:
                sc.close()  # closes the HTTP response, which stops the stream

        def _events(sc) -> Iterator[str]:
            for ev in sc:
                if keys.interrupt.is_set():
                    return  # per token, so Space is noticed before a chunk fills
                t = ev.get("type")
                if t == "content":
                    text = leak.feed(ev["text"])
                    if text:
                        content_buf.append(text)
                        yield text
                elif t == "tool_call_delta":
                    idx = ev.get("index", 0)
                    tc = tool_calls.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                    if ev.get("id"):
                        tc["id"] = ev["id"]
                    if ev.get("name"):
                        tc["name"] += ev["name"]
                    if ev.get("arguments"):
                        tc["arguments"] += ev["arguments"]
                elif t == "finish":
                    finish.append(ev.get("reason") or "")
            tail = leak.flush()
            if tail:
                content_buf.append(tail)
                yield tail

        try:
            speak_streaming(gen(), spoken)
        except llm.WaitInterrupted:
            # Space or Enter during a rate-limit wait: nothing was streamed yet.
            _record_interrupted(spoken, trail)
            return
        except requests.RequestException as e:
            ui.error(f"llm error: {e}",
                     f"endpoint: {llm.BASE_URL}",
                     _llm_error_hint(e))
            return
        except Exception as e:
            ui.error(f"{type(e).__name__}: {e}")
            return

        # Before tool_calls is touched: a cut stream may hold truncated arguments.
        if keys.interrupt.is_set():
            _record_interrupted(spoken, trail)
            return

        last_content = content_buf

        if leak.leaked and not tool_calls:
            # Nothing ran, so say so rather than end on a half-thought.
            ui.stream_end()
            ui.warn("the model wrote a tool call as plain text - nothing ran")
            try:
                speak_streaming(iter([TOOL_LEAK_TEXT]), spoken)
            except Exception as e:
                ui.warn(f"tts failed: {type(e).__name__}: {e}")
            _append_assistant(_said_text(said, [*content_buf, " ", TOOL_LEAK_TEXT]), trail)
            return

        if (not tool_calls and not "".join(content_buf).strip() and trail
                and empty_retries < EMPTY_RETRIES):
            # Tools ran but this pass said nothing and asked for nothing: the turn
            # would end mid-task. Usually finish_reason "length" (hidden reasoning
            # spent the whole output cap after a long skill body). Nudge once.
            empty_retries += 1
            reason = finish[-1] if finish else "none"
            ui.warn(f"model went silent after tools (finish_reason={reason}) - continuing")
            messages.append({"role": "user", "content":
                             "(Continue the task you were doing and finish it, or tell my friend where it stands.)"})
            continue

        if not tool_calls:
            # Steps ran out and that was the check-in: with a task still set, go on
            # to the next round. Text with steps to spare means he finished.
            if tools_arg is None and _next_batch(batch, tools.get_task(), batch_calls, batch_failed):
                _advance("".join(content_buf))
                continue
            # No tool calls -> we just streamed the final answer. A turn that ran
            # tools but ended silent still records its trail, so the work isn't lost.
            if tools_arg is not None and _seeded_task and tools.get_task() == _seeded_task:
                # He finished with words and steps to spare; the task code seeded
                # for him goes, or the resume path would do the job again. (The
                # last round's forced text pass keeps it: that job isn't done.)
                tools.set_task_text("")
                _seeded_task = ""
            text = _said_text(said, last_content)
            if text or trail:
                _append_assistant(text, trail)
            return

        # Build assistant tool_calls message + dispatch each call.
        assistant_tool_calls = []
        for i, tc in sorted(tool_calls.items()):
            call_id = tc["id"] or f"call_{turn_i}_{i}"
            assistant_tool_calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
            })
        messages.append({
            "role": "assistant",
            "content": "".join(content_buf) or None,
            "tool_calls": assistant_tool_calls,
        })
        for atc in assistant_tool_calls:
            name = atc["function"]["name"]
            args = atc["function"]["arguments"]
            # Kick the tool off on a background thread so its (often ~1s)
            # network/DB work runs *concurrently* with the announcement audio
            # instead of after it. dispatch opens its own short-lived sqlite
            # connection per call (memory._get_db), so it's safe off-thread; we
            # join before using the result, so there's no shared-state race.
            # Close Milo's paragraph and name the tool now, so the line is on
            # screen while the announcement audio plays rather than ~1s later.
            ui.stream_end()
            ui.event(f"{name}({_fmt_args(args)})")
            # A script asks first, before anything is dispatched. A refusal
            # counts as failed so a resume or a new round doesn't re-ask at once.
            refused = _confirm_script(args) if name == "run_script" else None
            test_refused = (name in ("write_skill", "patch_skill")
                            and refused is None and _confirm_test(name, args))
            if refused is not None:
                result, failed = refused, True
            else:
                holder: dict[str, str] = {}
                def _run(_n=name, _a=args, _h=holder):
                    _h["result"] = tools.dispatch(_n, _a)
                dispatch_t = threading.Thread(target=_run, daemon=True)
                # dispatch swallows handler exceptions into the returned string, so
                # the counter delta across the join is the honest failure signal --
                # and it also catches tools._contacts_safe, which bumps TOOL_ERRORS
                # by hand. Race-free because nothing else dispatches concurrently.
                errors_before = counters.get(counters.TOOL_ERRORS)
                dispatch_t.start()
                # Announce (blocking) while the tool runs: "Let me think..." once per
                # turn, then the tool's static label every time.
                label_audio = _TOOL_LABEL_AUDIO.get(name)
                if not stall_played:
                    _play_announcements(_STALL_AUDIO, label_audio)
                    stall_played = True
                else:
                    _play_announcements(label_audio)
                dispatch_t.join()
                result = holder.get("result", "")
                failed = (counters.get(counters.TOOL_ERRORS) > errors_before
                          or result.startswith(f"Tool {name!r} failed") or test_refused)
            ui.result(result, failed=failed)
            # A failure counts against the plan's next step; the second one says
            # so right in the result, before he can try it a third time.
            stuck = tools.step_failed() if failed else ""
            trail.append(_trail_item(name, args, result, failed))
            _run_log.append(trail[-1])
            batch_calls += 1
            _turn_calls += 1
            if failed:
                batch_failed += 1
                _turn_failed += 1
            if keys.interrupt.is_set():
                # The tool already ran (it can't be cancelled); just don't
                # spend another LLM pass talking about it.
                _record_interrupted(spoken, trail)
                return
            messages.append({
                "role": "tool",
                "tool_call_id": atc["id"],
                "content": f"{result}\n{stuck}" if stuck else result,
            })

        if tools_arg is None:
            # The forced text-only pass emitted tool calls anyway.
            if _next_batch(batch, tools.get_task(), batch_calls, batch_failed):
                _advance("".join(content_buf))
                continue
            break
        if tools._sleep_requested:
            tools._sleep_requested = False
            ui.stream_end()
            _append_assistant("".join(content_buf), trail)
            return "sleep"
        if _spends_budget([a["function"]["name"] for a in assistant_tool_calls], free_used):
            budget_used += 1
        else:
            free_used += 1
        if (budget_used >= tools.MAX_TOOL_CALLS and len(trail) >= TASK_SEED_MIN_CALLS
                and not tools.get_task() and not _resuming
                and not any(t.startswith("set_task(") for t in trail)):
            # Out of steps mid-job and he hasn't set a task (he doesn't reliably),
            # so seed one to carry the job into another round. Only here: a job
            # that fits in one round needs no task, and a leftover one would be
            # resumed and done twice.
            _seeded_task = tools.set_task_text(transcript)
        if (budget_used >= tools.MAX_TOOL_CALLS
                and _next_batch(batch, tools.get_task(), batch_calls, batch_failed)):
            # Another round follows, so the text-only pass is a short check-in.
            messages.append({"role": "user", "content": _checkin_nudge()})

    # Loop exhausted without a clean text answer (model kept asking for tools
    # even on the final iteration). Record whatever content we last streamed.
    # Used to produce no output at all, which made a budget-exhausted turn
    # indistinguishable from a normal one.
    ui.note(f"tool budget exhausted after {batch} round(s) of {tools.MAX_TOOL_CALLS} steps")
    text = _said_text(said, last_content)
    if text or trail:
        _append_assistant(text, trail)


def _speak_goodbye(prompt: str = GOODBYE_PROMPT) -> None:
    """Stream a short spoken goodbye through TTS before going to sleep.

    NOTE: currently unused — the sleep transitions now play an instant random
    phrase from `_SLEEP_AUDIO` (`_play_random`) for speed. Kept for easy revert
    if the contextual, LLM-generated goodbye is wanted back.

    `prompt` is the meta-cue: the timeout path uses GOODBYE_PROMPT, an explicit
    "Milo, sleep" uses GOODNIGHT_PROMPT.

    Generated fresh each transition (not pre-rendered) so it stays varied.
    Tools are disabled for this call — we just want spoken text. The
    conversation buffer is NOT passed in: the prompt is a meta-cue, not a real
    conversational turn, so we keep it isolated to avoid biasing the memory
    summarizer or wasting context.

    Best-effort: any LLM/TTS failure is logged and ignored — sleep still
    happens, the friend just hears no goodbye.
    """
    messages = [
        {"role": "system", "content": _system_message()},
        {"role": "user", "content": prompt},
    ]

    def gen() -> Iterator[str]:
        for ev in stream_chat(messages, tools=None):
            if ev.get("type") == "content":
                yield ev["text"]

    try:
        speak_streaming(gen())
        # reply() closes its paragraph via turn_time; this path has no
        # such owner, so close it by hand.
        ui.stream_end()
    except requests.RequestException as e:
        ui.note(f"goodbye: llm unreachable: {e}")
    except Exception as e:
        ui.note(f"goodbye failed: {type(e).__name__}: {e}")


def _can_resume(task: str, resumes: int, blocked: bool) -> bool:
    """Whether quiet should mean "keep working" rather than the sleep timer."""
    return bool(task) and resumes < MAX_RESUMES and not blocked


def _say_aloud(text: str) -> None:
    """A line of his own that code says, outside a turn (a parked task's question)."""
    keys.interrupt.clear()
    keys.speaking.set()
    try:
        speak_streaming(iter([text]))
    except Exception as e:
        ui.warn(f"tts failed: {type(e).__name__}: {e}")
    finally:
        ui.stream_end()
        keys.speaking.clear()
        keys.interrupt.clear()


def _friend_turn(transcript: str) -> None:
    """A turn his friend started. Speaking up resets the resume budget. If he
    asked a question aloud this session and it's still open, this is the answer
    (#12); otherwise a question still waiting on his friend is said first."""
    global _resumes, _resume_blocked
    _resumes = 0
    skills.reset_fix_tries()   # he stopped to ask; his friend's answer gives him new tries
    # Print current local time as a timestamp in the UI (not spoken)
    ui.note(f"[{datetime.now().strftime('%I:%M %p')}]")
    raised = None
    answered = tools.take_answer(transcript)
    if answered:
        ui.status(f"taken as the answer - back on '{answered}'")
    else:
        raised = tools.question_to_raise()
        if raised:
            _say_aloud(raised[1])
    go_sleep = reply(transcript)
    if raised and _history and _history[-1]["role"] == "assistant":
        _history[-1]["content"] = f"{raised[1]} {_history[-1]['content']}".strip()
    if go_sleep == "sleep":
        # Return to main()'s awake loop to trigger the sleep transition
        # But we are in a function called by main(), so we need to signal it.
        # The easiest way is to use a shared flag or return the signal.
        # Since _friend_turn is used in main(), let's make it return the signal.
        return "sleep"
    _resume_blocked = _turn_interrupted



def _resume_task() -> None:
    """Quiet with a task set: pick it back up instead of falling asleep."""
    global _resumes, _resume_blocked
    _resumes += 1
    ui.note(f"continuing the task ({_resumes} of {MAX_RESUMES})")
    task = tools.get_task()
    with tools.task_origin("milo"):   # a task he sets here is his own, not his friend's
        reply(CONTINUE_NUDGE, resume=True)
    # Nothing done (no tool ran, or every call failed) would just repeat.
    _resume_blocked = _turn_interrupted or _turn_calls <= _turn_failed
    # Giving up on the same list task, without Space, is one strike against it,
    # and he keeps going: a listed task never lets him sleep. The last strike
    # blocks it, and he moves on to the next one, or sleeps if there's none.
    if (not _turn_interrupted and tools.get_task() == task
            and (_resume_blocked or _resumes >= MAX_RESUMES)
            and tools.is_list_task(task)):
        tid = tools.task_id(task)
        if tools.fail_task(task):
            question = tools.take_strike_question()
            ui.warn(f"stuck on '{task}' - " + ("parked with a question" if question else "blocked"))
            if question and tools.friend_present:
                _say_aloud(question)
                if _history and _history[-1]["role"] == "assistant":
                    _history[-1]["content"] = f"{_history[-1]['content']} {question}".strip()
            else:
                # Alone (a quiet session, #7), nobody hears it: his friend gets it by
                # email when the session ends. note_need does nothing outside one.
                selfwake.note_need(question or f"help with \"{task}\" - I got stuck on it", tid)
        else:
            ui.status(f"stuck on '{task}' - strike {tools.strikes(task)} of {tools.TASK_MAX_FAILS}")
        _resumes, _resume_blocked = 0, not tools.get_task()


def _mail_turn(item: dict) -> str | None:
    """Mail from a contact: say so aloud, then one small turn that replies.

    The friend's task is set aside while the email turn starts. An email is a
    long-standing task: if it's still set when the turn ends (unfinished), it stays
    so the resume path picks it up. If he cleared it (done), the friend's task is
    put back so it can resume. His friend's answer to one of his "needs you"
    emails isn't announced: it goes to the task it answers (_answer_turn).
    """
    global _resumes, _resume_blocked
    contact, msg = item["contact"], item["msg"]
    answered = selfwake.answered_task(msg)
    if answered is not None:
        return _answer_turn(answered, msg)
    name = contact.get("name") or msg.get("from") or "someone"
    subject = (msg.get("subject") or "").strip()
    ui.blank()
    ui.event(f"mail from {name}", detail=subject or "(no subject)")
    keys.interrupt.clear()
    keys.speaking.set()  # so Space can cut the announcement, and typing isn't drawn over it
    try:
        speak_streaming(iter([f"New mail from {name}. Replying now."]))
    except Exception as e:
        ui.warn(f"tts failed: {type(e).__name__}: {e}")
    finally:
        ui.stream_end()
        keys.speaking.clear()
    if keys.interrupt.is_set():
        keys.interrupt.clear()
        ui.status("mail reply skipped - interrupted")
        return
    re_subject = mail.reply_subject(subject)
    # A job of theirs parked on a question to them: this mail is the answer (#12).
    answered = tools.take_email_answer(name, msg.get("body") or "")
    parked = tools.park_tasks(f"email from {name}",   # his friend's tasks wait, kept
                              keep=answered["id"] if answered else None)
    # A send_email to the sender during this turn is a reply in the same thread.
    tools.set_reply_context(msg)
    nudge = MAIL_NUDGE.format(name=name, addr=msg.get("from_email", ""),
                              subject=subject or "(no subject)",
                              body=msg.get("body") or "(empty)",
                              re_subject=re_subject)
    if answered:
        nudge += MAIL_ANSWER_NOTE.format(name=name, task=answered["text"])
    try:
        with tools.mail_turn():   # an email can't put things on his schedule
            reply(nudge, patient=True)
    finally:
        tools.set_reply_context(None)
        tools.unpark_tasks(parked)   # unfinished email task stays current; else the friend's is back
        # Mail isn't the friend speaking, so the resume budget starts over; a turn
        # that did nothing, or was cut off with Space, doesn't loop.
        _resumes = 0
        _resume_blocked = _turn_interrupted or _turn_calls <= _turn_failed


def _job_turn(notes: str) -> str | None:
    """Scripts that went to the background have ended: one turn to report them.
    Returns "sleep" when the turn asked to."""
    ui.blank()
    ui.event("script finished", detail=notes.splitlines()[0])
    return reply(JOB_NUDGE.format(notes=notes))


def _say(text: str, lead: object = None) -> bool:
    """Say one line aloud (and print it), after an optional pre-rendered `lead`
    phrase. Space cuts it. False if it was cut."""
    keys.interrupt.clear()
    keys.speaking.set()  # so Space can cut it, and typing isn't drawn over it
    try:
        if lead is not None:
            _play_announcements(lead)
        if not keys.interrupt.is_set():
            speak_streaming(iter([text]))
    except Exception as e:
        ui.warn(f"tts failed: {type(e).__name__}: {e}")
    finally:
        ui.stream_end()
        keys.speaking.clear()
    cut = keys.interrupt.is_set()
    keys.interrupt.clear()
    return not cut


def _say_reminder(entry: dict) -> None:
    """"Reminder." then its words. It goes into _history as a pair, so a "what
    was that?" right after has something to go on, and becomes the one "snooze
    that" means."""
    global _last_reminder
    ui.blank()
    ui.event("reminder", detail=entry["text"])
    _say(entry["text"], lead=_REMINDER_AUDIO)
    _history.append({"role": "user", "content": "(A reminder came due.)"})
    _history.append({"role": "assistant", "content": f"Reminder: {entry['text']}"})
    _last_reminder = (entry, time.monotonic())


def _due_turn(entry: dict) -> str | None:
    """Something on the schedule came due (schedule.py), taken between
    utterances. A reminder is said. A scheduled task is announced in one line,
    set as the current task, and worked; an unfinished one carries on through
    the resume path like any task. Space during the announcement skips the work
    (the entry has fired; a repeat comes back at its next time). One of his own
    timers is a quiet session (_self_wake_turn). Returns "sleep" when the turn asked to."""
    global _resumes, _resume_blocked
    if not schedule.claim(entry):
        ui.note(f"schedule: '{entry['text']}' was cancelled or already done - skipped")
        return
    if entry["kind"] == selfwake.KIND:
        return _self_wake_turn(entry)
    if entry["kind"] == "reminder":
        _say_reminder(entry)
        return
    ui.blank()
    ui.event("scheduled task", detail=entry["text"])
    if not _say(f"Scheduled task: {entry['text']}. Starting now."):
        ui.status("scheduled task skipped - interrupted")
        return
    with tools.task_origin(entry.get("origin") or "friend"):
        tools.set_task_text(entry["text"])
    _resumes = 0
    # Patient (#8): a scheduled job waits out Groq's per-minute rate limit instead
    # of falling back to the small local model; Space still cuts the wait short.
    go = reply(SCHEDULED_NUDGE.format(task=entry["text"]), patient=True)
    _resume_blocked = _turn_interrupted or _turn_calls <= _turn_failed
    return go


def _begin_quiet() -> None:
    """A quiet session: his own timer, or an answer to his email, with nobody here.
    Replies are printed, never spoken (_silent), until it ends - _end_quiet runs in
    _on_sleep_or_exit's finally, so a crash can't leave him mute.

    Nobody is waiting on a quiet session, so every turn in it is patient (#8's
    session-wide llm.PATIENT), and tools knows nobody is there (#12's
    friend_present): ask_friend parks the task for later instead of "asking aloud"."""
    global _silent, _quiet_restore, _quiet_patient
    if _quiet_restore is None:
        _quiet_restore = _silent
        _quiet_patient = (llm.PATIENT, tools.friend_present)
    _silent = True
    llm.PATIENT = True
    tools.friend_present = False
    selfwake.begin_quiet()


def _end_quiet(send: bool = True) -> None:
    """End a quiet session. `send`: nobody came, so a need code noticed goes out
    by email; otherwise his friend is here and it waits for the waiting line."""
    global _silent, _quiet_restore
    if _quiet_restore is None:
        return
    try:
        what = selfwake.end_quiet(send=send)
        if what:
            ui.note(f"quiet session: {what}")
    except Exception as e:
        ui.warn(f"needs-you email failed: {type(e).__name__}: {e}")
    finally:
        _silent, _quiet_restore = _quiet_restore, None
        llm.PATIENT, tools.friend_present = _quiet_patient


def _self_wake_turn(entry: dict) -> str | None:
    """His own timer came due (already claimed): no chime, nothing spoken, one
    turn off SELF_WAKE_NUDGE. An unfinished task carries on through the resume
    path, still quiet. Every rule still applies; tools refuses the rest."""
    global _resumes, _resume_blocked
    ui.blank()
    ui.event("my own timer", detail=entry["text"])
    _begin_quiet()
    if entry.get("task_id"):
        tools.focus_task(int(entry["task_id"]))
    _resumes = 0
    with tools.task_origin("milo"):
        go = reply(SELF_WAKE_NUDGE.format(why=entry["text"]))
    _resume_blocked = _turn_interrupted or _turn_calls <= _turn_failed
    return go


def _answer_turn(task: dict, msg: dict) -> str | None:
    """His friend answered his "needs you" email: the task is current again and he
    carries on, quietly (nobody is necessarily at the box)."""
    global _resumes, _resume_blocked
    ui.blank()
    ui.event("my friend answered", detail=task["text"])
    if not _friend_present:
        _begin_quiet()
    # #12 x #7: if the task was parked by ask_friend, this email answers that
    # question too; otherwise it stays 'waiting', focus_task can't make it current,
    # and ANSWER_NUDGE would describe a task that isn't the current one.
    tools.answer_question(task["id"], msg.get("body") or "")
    selfwake.take_answer(task)
    tools.focus_task(task["id"])
    _resumes = 0
    # #18: a send_email back to his friend in this turn is a reply in the same
    # thread, as in _mail_turn. tell_friend doesn't use it on purpose: its subject
    # carries the kind and the [task N] tag, which a "Re:" subject would replace.
    tools.set_reply_context(msg)
    try:
        go = reply(ANSWER_NUDGE.format(task=task["text"], body=msg.get("body") or "(empty)"))
    finally:
        tools.set_reply_context(None)
    _resume_blocked = _turn_interrupted or _turn_calls <= _turn_failed
    return go


def _friend_back() -> None:
    """His friend is talking to him: a quiet session ends (his voice is back), and
    what's waiting is his first line. Said once; the tasks waiting on an answer are
    picked back up, since his friend is here to give it."""
    global _friend_present
    _friend_present = True
    _end_quiet(send=False)
    try:
        line = selfwake.take_waiting_line()
    except Exception as e:   # a bad store must not cost his friend a turn
        ui.warn(f"waiting line not read: {type(e).__name__}: {e}")
        return
    if not line:
        return
    ui.event("while you were away")
    _say(line)
    _history.append({"role": "user", "content": "(My friend is back.)"})
    _history.append({"role": "assistant", "content": line})


def _cancel_timers() -> None:
    """ "Milo, cancel your timers": his own timers go; his friend's reminders stay."""
    _end_quiet(send=False)   # his friend is here, so he can answer out loud
    n = selfwake.cancel_all()
    ui.event("my timers cancelled", detail=str(n))
    _say(f"Okay, I cancelled {n} of my timers." if n else "I don't have any timers set.")


def _snooze_last() -> bool:
    """ "Milo, snooze that": the reminder said last (within SNOOZE_WINDOW_S)
    comes back in schedule.SNOOZE_MIN minutes. False when there's none to snooze."""
    global _last_reminder
    if _last_reminder is None or time.monotonic() - _last_reminder[1] > SNOOZE_WINDOW_S:
        return False
    again = schedule.snooze(_last_reminder[0])
    _last_reminder = None
    ui.event("snoozed", detail=f"{schedule.SNOOZE_MIN} min")
    _say(f"Okay, I'll remind you again at {schedule.spoken_when(again['due_at']).split(' at ')[-1]}.")
    return True


def _held_after_meeting() -> None:
    """After "Meeting ended": everything that came due during the meeting waited
    on schedule.inbox (meeting mode never takes from it). Each reminder is said
    now, and the list is emailed to the meeting address. Scheduled tasks go back
    on the queue, so the main loop announces and works them next, as usual."""
    held = schedule.drain()
    said, later = [], []
    for entry in held:
        if entry["kind"] == selfwake.KIND:   # his own timer: quietly, after; not his friend's news
            schedule.inbox.put(entry)
            schedule.arrived.set()
            continue
        if entry["kind"] != "reminder":
            later.append(entry)
            continue
        if schedule.claim(entry):
            _say_reminder(entry)
            said.append(entry)
    for entry in later:
        schedule.inbox.put(entry)
        schedule.arrived.set()
    if not said and not later:
        return
    lines = [f"- {schedule.spoken_when(e['due_at'])}: {e['text']}" for e in said]
    lines += [f"- {schedule.spoken_when(e['due_at'])}: {e['text']} (scheduled task, starting now)"
              for e in later]
    body = "These came due during the meeting and waited until it ended:\n\n" + "\n".join(lines) + "\n"
    try:
        mail.send(mail.friend_address(), "Reminders held during the meeting", body)
        ui.step("held reminders emailed", mail.friend_address())
    except mail.MailConfigError as e:
        ui.step("held reminders emailed", f"skipped - {e}", ok=False)
    except Exception as e:
        ui.step("held reminders emailed", f"failed - {type(e).__name__}: {e}", ok=False)


def _announce_missed() -> None:
    """At startup: what came due while Milo wasn't running, said once, oldest
    first, up to schedule.MISSED_MAX and "and N more". Each is marked fired
    first (schedule.take_missed), so a restart loop never says them again."""
    try:
        missed = schedule.take_missed()
    except Exception as e:   # a bad store must not stop him starting
        ui.warn(f"schedule not readable: {type(e).__name__}: {e}")
        return
    if not missed:
        return
    shown = missed[:schedule.MISSED_MAX]
    parts = [("Reminder: " if e["kind"] == "reminder" else "Scheduled task, now on my list: ")
             + e["text"] for e in shown]
    more = len(missed) - len(shown)
    text = f"{MISSED_SAID_TEXT} " + ". ".join(parts) + "." + (f" And {more} more." if more else "")
    ui.event("missed while off", detail=f"{len(missed)} due")
    _say(text)


def _on_sleep_or_exit(ending: str = "slept") -> None:
    """Drain `_history` into a memory summary and close the session. Called at
    sleep, when a meeting starts, and at loop exit."""
    global _history, _resumes, _resume_blocked, _seeded_task, _run_log, _run_facts
    global _history_note, _history_start, _history_gen, _fold_done, _friend_present
    _resumes, _resume_blocked, _friend_present = 0, False, False
    # The note ends with the talk; a fold still running is dropped by the gen bump.
    _history_note, _history_start, _fold_done = [], 0, None
    _history_gen += 1
    _run_log, _run_facts = [], []   # the step log and facts end at sleep; the task's steps stay in tasks.db
    tools.reset_groups()          # tool groups stick for a job, never past sleep
    task = tools.get_task()
    _seeded_task = ""   # the task itself stays: it and its steps survive sleep (tasks.db)
    tools.forget_asked()   # an unanswered question is asked again next wake
    line = ""
    try:
        if _history and _MEMORY_OK:
            try:
                mem_id, line = memory_writer.summarize_store_and_line(_history)
                if mem_id:
                    ui.note(f"memory: wrote {mem_id}")
            except Exception as e:
                ui.warn(f"memory write failed: {type(e).__name__}: {e}")
    finally:
        try:
            _end_quiet()   # nobody came: a need code noticed goes by email; his voice is back
        finally:
            # Even on a Ctrl-C mid-summary: no line of his own means code writes one.
            sess = sessions.current()
            try:
                sid = sessions.close(line, task=task, ending=ending,
                                     tools_used=sessions.tools_from_history(_history))
                # His words, kept for search_history before _history is drained.
                history.index_session(sid, _history,
                                      started_at=sess["started_at"] if sess else None)
            finally:
                _history = []


def capture_and_transcribe(*, onset_timeout: float | None = None,
                           stop: threading.Event | None = None,
                           hold=None, soft_stop=None) -> str | None:
    """Listen for one utterance, transcribe it. Returns transcript string,
    or None if `onset_timeout` elapsed without any speech. `stop`/`hold`/
    `soft_stop` pass through to listen; `listen.Stopped` propagates."""
    try:
        audio_i16 = listen.listen_for_utterance(onset_timeout=onset_timeout,
                                                stop=stop, hold=hold,
                                                soft_stop=soft_stop)
    except listen.OnsetTimeout:
        return None
    except TimeoutError as e:
        ui.warn(f"capture timed out: {e}")
        return ""

    ui.note("transcribing")
    # Fast path: POST the samples straight to the warm whisper-server (no temp
    # WAV, no cold whisper-cli spawn). On any server failure, fall back to the
    # on-disk CLI path so STT still works with 8082 stopped.
    try:
        transcript = stt.transcribe_pcm(audio_i16)
    except requests.RequestException as e:
        ui.warn_once("stt-fallback",
                      "whisper-server is down - falling back to the cold whisper-cli")
        tmp = Path(tempfile.gettempdir()) / "milo-utt.wav"
        sf.write(str(tmp), audio_i16, listen.SR, subtype="PCM_16")
        transcript = stt._transcribe_cli(str(tmp))
    ui.note(f"heard: {transcript!r}")
    return transcript


class _Either:
    """Two events read as one, for listen's soft_stop (it only calls is_set)."""

    def __init__(self, *events: threading.Event) -> None:
        self.events = events

    def is_set(self) -> bool:
        return any(e.is_set() for e in self.events)


# One wake event for both kinds of background news: a script job that ends in
# the background sets mailwatch's `arrived`, so next_input's clear-then-take
# order and its soft_stop cover finished jobs too.
skills.job_done = mailwatch.arrived


def next_input(*, onset_timeout: float | None = None,
               take_mail: bool = False,
               take_due: bool = False) -> tuple[str, object, bool] | None:
    """The next thing his friend said or typed: ``(kind, text, echoed)``.

    kind is "typed" or "voice". ``echoed`` is False for speech and for a typed
    line sent while Milo was speaking: neither was drawn, so the caller prints it.
    None means `onset_timeout` passed with nothing said and nothing typed.

    With ``take_mail`` (main() only, never the consent prompt), kind can also be
    "mail", with a mailwatch item in place of the text, or "job", with the notes
    for scripts that ended in the background. Both wait while the line has
    text, and only end a capture between utterances (soft_stop).
    With ``take_due`` (main() only), kind can be "due", with a schedule entry,
    the same way; due entries go before mail. Meeting mode never calls this, so
    anything due in a meeting waits.

    Typing stops listening: the first keystroke cuts any in-flight capture
    short (its audio is dropped), and nothing is captured while the line has
    text. Listening resumes once Enter sends it or Esc / Backspace empties it.
    The awake sleep timer doesn't run while the mic is off.
    """
    while True:
        try:
            text, echoed = keys.submitted.get_nowait()
            return "typed", text, echoed
        except Empty:
            pass
        # Clear before the checks, so a key landing after them still stops
        # the capture below.
        keys.changed.clear()
        if not keys.submitted.empty():
            continue  # Enter landed between the get and the clear
        if keys.has_text():
            keys.redraw()
            keys.changed.wait(0.25)  # mic off; wake on the next edit or Enter
            continue
        if take_due:
            # Same order as mail: clear, then get.
            schedule.arrived.clear()
            try:
                return "due", schedule.inbox.get_nowait(), False
            except Empty:
                pass
        if take_mail:
            # Clear before the get: the poller puts, then sets, so nothing is lost.
            mailwatch.arrived.clear()
            try:
                return "mail", mailwatch.inbox.get_nowait(), False
            except Empty:
                pass
            notes = skills.take_finished()
            if notes:
                return "job", "\n".join(notes), False
        soft = [e for e, on in ((mailwatch.arrived, take_mail), (schedule.arrived, take_due)) if on]
        try:
            t = capture_and_transcribe(onset_timeout=onset_timeout,
                                       stop=keys.changed, hold=keys.busy,
                                       soft_stop=(soft[0] if len(soft) == 1
                                                  else _Either(*soft) if soft else None))
        except listen.Stopped:
            continue
        if keys.has_text() or not keys.submitted.empty():
            continue  # typing began while whisper ran: drop what it heard
        if t is None and keys.busy():
            continue  # timed out the instant typing started; stay awake
        # Speech is never drawn by anything else, so the caller prints it.
        return ("voice", t, False) if t is not None else None


# ------------------------------------------------------------------------- #
# Slash commands (typed only)
# ------------------------------------------------------------------------- #
LIVE_LIST_MAX = 20

# Set when /model has just printed its numbered list, so the very next typed
# line can be a bare "4" (OpenClaw's picker). Any next input clears it.
_model_pick = False


def _model_line(c: "models.Choice", active: str) -> str:
    on = ui.MARK if c.ref == active else " "
    return f"{on} {c.ref}" + (f"  ({c.alias})" if c.alias else "")


def _slash_model(arg: str) -> None:
    """/model: show, list, switch, or reset the chat model. Never spoken."""
    global _model_pick
    active = models.current_ref()
    if not arg:
        ui.event(f"model {active}", detail=models.source())
        for i, c in enumerate(models.ALIASES, 1):
            ui.result(f"{i}. {_model_line(c, active)}")
        ui.result("type a number to pick  /model <name>  /model list  /model reset")
        _model_pick = True
        return
    if arg.lower() == "list":
        for provider in models.LIVE_PROVIDERS:
            live = models.list_live(provider, refresh=True)
            if not live:
                ui.warn(f"couldn't reach {provider}'s model list"
                        + (" (is WIRO_API_KEY in .env?)" if provider == "wiro" else ""))
                continue
            ui.event(f"{len(live)} {provider} models")
            for mid in live[:LIVE_LIST_MAX]:
                ui.result(_model_line(models.from_live(mid, provider), active))
            if len(live) > LIVE_LIST_MAX:
                ui.result(f"{ui.ELL}and {len(live) - LIVE_LIST_MAX} more")
        return
    if arg.lower() == "reset":
        ui.event(f"model {ui.SEP} {models.reset()}", detail=models.source())
        return

    choice, cands = models.resolve(arg, models.list_live(), models.list_live("wiro"))
    if choice is None:
        if not cands:
            ui.warn(f"no model matches {arg!r} - try /model list")
            return
        ui.warn(f"{arg!r} matches {len(cands)} models - say which:")
        for c in cands[:LIVE_LIST_MAX]:
            ui.result(_model_line(c, active))
        return
    if choice.ref == active:
        ui.event(f"already on {active}")
        return
    problem = llm.configured(choice.base_url)
    if problem:
        ui.error(f"can't switch to {choice.ref}", *problem.splitlines())
        return
    # Local skips the tools: a cold CPU prefill of the schemas is ~85 s.
    why = llm.probe(choice.base_url, choice.model, choice.reasoning,
                    None if choice.provider == "local" else tools.schema_for())
    if why:
        ui.error(f"can't switch to {choice.ref}", why, "still on " + active)
        return
    models.apply(choice)
    models.save(choice)
    ui.event(f"model {ui.SEP} {choice.ref}",
             detail="env overrides this on restart" if models.env_pinned() else "saved")
    if not llm._is_remote(choice.base_url):
        # Same warm-up startup gives the local fallback: prefill this server's
        # prompt cache off-thread so the first turn on it isn't a cold prefill.
        # Core tools only, the same set a turn sends (#9): the template puts
        # the tool block first, so warming the full schema caches nothing a
        # turn can reuse. The first reply still waits for this prefill.
        ui.status("warming the local model - the first reply can take ~40 s")
        threading.Thread(target=llm.warm_fallback,
                         args=(_system_message(), tools.schema_for()),
                         name="llm-warm", daemon=True).start()


# Same idea for /voice's list: the next typed bare number picks from it.
_model_pick = False
_voice_pick = False
_awake_pick = False
_silent = False   # /silent: replies and announcements print but don't play

_rerender_lock = threading.Lock()   # one background phrase re-render at a time
VOICE_SAMPLE_TEXT = "This is my new voice."


def _voice_line(v: "speak.Voice", active: "speak.Voice") -> str:
    on = ui.MARK if v.ref == active.ref else " "
    return f"{on} {v.ref}"


def _resolve_voice(arg: str) -> tuple["speak.Voice | None", list]:
    """Number, exact ref/name, then prefix. Two hits in a tier switch nothing."""
    q = arg.strip().lower()
    if q.isdigit():
        n = int(q)
        return (speak.VOICES[n - 1], []) if 1 <= n <= len(speak.VOICES) else (None, [])
    for hit in (
        [v for v in speak.VOICES if q in (v.ref, v.name.lower())],
        [v for v in speak.VOICES if v.ref.startswith(q) or v.name.lower().startswith(q)],
    ):
        if len(hit) == 1:
            return hit[0], []
        if hit:
            return None, hit
    return None, []


def _rerender_phrases() -> None:
    """Re-render the wake/sleep/tool phrases in the new voice, off the main
    thread. The old audio keeps playing until each buffer is replaced."""
    if not _rerender_lock.acquire(blocking=False):
        return  # one is already running; it reads the current voice per synth
    def _run():
        try:
            rendered, bad = _prerender_announcements()
            ui.note(f"phrases re-rendered: {rendered}" + (f", {bad} failed" if bad else ""))
        except Exception as e:
            ui.warn(f"phrase re-render failed: {type(e).__name__}: {e}")
        finally:
            _rerender_lock.release()
    threading.Thread(target=_run, name="voice-rerender", daemon=True).start()


def _slash_voice(arg: str) -> None:
    """/voice: list, switch, or reset Milo's speaking voice."""
    global _voice_pick
    active = speak.current_voice()
    if not arg:
        ui.event(f"voice {ui.SEP} {active.ref}")
        for i, v in enumerate(speak.VOICES, 1):
            ui.result(f"{i}. {_voice_line(v, active)}")
        ui.result("type a number to pick  /voice <name>  /voice reset")
        _voice_pick = True
        return
    if arg.lower() == "reset":
        v = speak.reset_voice()
        ui.event(f"voice {ui.SEP} {v.ref}", detail="default")
    else:
        v, cands = _resolve_voice(arg)
        if v is None:
            if cands:
                ui.warn(f"{arg!r} matches {len(cands)} voices - say which:")
                for c in cands:
                    ui.result(_voice_line(c, active))
            else:
                ui.warn(f"no voice matches {arg!r} - try /voice")
            return
        if v.ref == active.ref:
            ui.event(f"already using {v.ref}")
            return
        if v.backend == "eleven" and not speak._eleven_key():
            ui.error(f"can't switch to {v.ref}", "no ELEVENLABS_API_KEY in .env",
                     "still on " + active.ref)
            return
        speak.set_voice(v)
        try:
            speak.save_voice(v)
        except OSError as e:
            ui.warn(f"couldn't save the pick: {type(e).__name__}: {e}")
        ui.event(f"voice {ui.SEP} {v.ref}", detail="saved")
        if v.backend == "eleven" and speak._eleven_off:
            ui.warn(f"ElevenLabs is off this session ({speak._eleven_off}) - "
                    "speaking Kitten until restart")
    # Let him hear it, then refresh the canned phrases in the background.
    try:
        _play_announcements(speak.get_executor().submit(speak._synth, VOICE_SAMPLE_TEXT).result())
    except Exception as e:
        ui.warn(f"couldn't play a sample: {type(e).__name__}: {e}")
    _rerender_phrases()


SLASH_HELP = [
    "Getting started: say \"Milo\" or just type to wake me. I go back to sleep",
    f"after {AWAKE_TIMEOUT_S:.0f}s of quiet. Space or Enter cuts me off; Up/Down recalls lines.",
    "",
    "Say:",
    "  \"Milo, sleep\" / \"Milo, goodnight\" - sleep now",
    "  \"Milo, start meeting\" / \"Milo, stop meeting\" - silent notes, emailed after",
    f"  \"Milo, snooze that\" - the last reminder again in {schedule.SNOOZE_MIN} minutes",
    "",
    "Type:",
    "  /awake [1-6] - adjust sleep timeout",
    "  /m - start or stop a meeting (other lines typed in one become notes)",
    "  /model [n|name|list|reset] - which model I think with",
    "  /voice [n|name|reset] - which voice I speak with (3 ElevenLabs, 3 Kitten)",
    "  /skills [stats|show|undo <name>] - my skills, from the Skills folder on the desktop",
    "  /addons [install <zip or folder>|remove <name>] - skills someone shared with me",
    "  /addons pack <skill> [<skill> ...] [as <name>] [version <n>] - share my skills as a zip",
    "  /pack [use <name>|off|save <name>] - modpacks: which set of addons is on",
    "  /memory [words] - my whole system prompt, or search my older memories",
    "  /health - my vitals, printed instead of read aloud",
    "  /tasks - my task list, with each plan and where I am in it",
    "  /schedule - reminders and scheduled jobs coming up",
    "  /timers [cancel] - my own timers, or cancel them all",
    "  /sessions [days] - what I did each time I was awake (today, or the last N days)",
    "  /history <words> - find the exact words in past meetings and conversations",
    "  /silent - toggle: replies are printed, not spoken",
    "  /sleep - same as \"Milo, sleep\"",
    "  /help - this",
]


def _slash_memory(arg: str) -> None:
    """/memory: the whole system prompt as the next turn will see it (hot
    memories included), or a memory search. Read-only: unlike the recall tool,
    a search over hot and cold here doesn't bump scores, so looking can't change
    what he keeps."""
    if not arg:
        prompt = _system_message()
        ui.event("system prompt", detail=f"{len(prompt)} chars, "
                 f"+ {len(tools.TOOLS_SCHEMA)} tool schemas")
        ui.block(prompt)
        return
    if not _MEMORY_OK:
        ui.warn("memory is unavailable - no search")
        return
    try:
        hits = memory.query_both(arg, n=5)
    except Exception as e:
        ui.warn(f"memory search failed: {type(e).__name__}: {e}")
        return
    ui.event(f"{len(hits)} memories for {arg!r}")
    for h in hits:
        meta = h.get("metadata") or {}
        facts = [x for x in (meta.get("learnings") or []) if isinstance(x, str) and x.strip()]
        facts += [f"reminder - {x}" for x in (meta.get("instructions") or [])
                  if isinstance(x, str) and x.strip()]
        when = memory.fmt_date(meta.get("date"))
        body = "; ".join(facts) or h.get("content") or "(empty)"
        ui.block(f"{when} ({h['tier']}): {body}" if when else f"({h['tier']}) {body}")


def _slash_skills(arg: str) -> None:
    """/skills: list, stats, show <name>, undo <name>. Never spoken."""
    sub, _, name = arg.partition(" ")
    sub, name = sub.lower(), name.strip()
    if not sub:
        found = skills.scan()
        ui.event(f"{len(found)} skills", detail=f"desktop/{skills.SKILLS_REL}")
        for s in found:
            flags = [f for f, on in (("script", s.scripts), ("prev", s.has_prev),
                                     ("draft", s.draft), ("needs repair", s.needs_repair)) if on]
            origin = addons.addon_of(s.name)
            if origin:
                flags.append(f"addon: {origin}")
            ui.result(f"{s.name}  {ui.SEP} {s.description}"
                      + (f"  [{', '.join(flags)}]" if flags else ""))
        off = skills.switched_off()
        if off:
            ui.result(f"{len(off)} addon skills switched off by the {addons.active() or 'last'} "
                      "modpack (/pack off turns them on)")
        if not found:
            ui.result(f"none yet - make a folder with a SKILL.md in desktop/{skills.SKILLS_REL}, "
                      "or ask me to write one")
        else:
            ui.result("/skills stats  /skills show <name>  /skills undo <name>")
        return
    if sub == "stats":
        record = skills.stats()
        found = skills.scan()
        ui.event(f"{len(found)} skills", detail="uses, script passes / fails, last used")
        for s in found:
            st = record.get(s.name) or {}
            ui.result(f"{s.name}  {ui.SEP} {st.get('uses', 0)} uses, {st.get('passes', 0)} passes, "
                      f"{st.get('fails', 0)} fails, last used {st.get('last_used') or 'never'}"
                      + s.flags)
        return
    try:
        if sub == "show" and name:
            ui.event(f"skill {name}")
            ui.block(skills.read(name, count=False))
        elif sub == "undo" and name:
            swapped = skills.undo(name)
            ui.event(f"skill {name} {ui.SEP} restored {', '.join(swapped)}")
        else:
            ui.warn("try /skills, /skills stats, /skills show <name>, or /skills undo <name>")
    except (skills.SkillsError, docs.DocsError) as e:
        ui.warn(str(e))


def _slash_addons(arg: str) -> None:
    """/addons: list, install <zip or folder>, remove <name>. Friend only:
    there is no tool for this, so Milo can't install one himself. Never spoken."""
    sub, _, rest = arg.partition(" ")
    sub, rest = sub.lower(), rest.strip()
    try:
        if not sub:
            rows = addons.lines()
            ui.event(f"{len(rows)} addons", detail=f"desktop/{skills.SKILLS_REL}")
            for row in rows:
                ui.result(row)
            ui.result("/addons install <zip or folder>  /addons remove <name>  "
                      "/addons pack <skill> [as <name>]")
        elif sub == "install" and rest:
            ui.event("addon", detail=addons.install(rest))
        elif sub in ("remove", "uninstall") and rest:
            ui.event("addon", detail=addons.remove(rest))
        elif sub == "pack" and rest:
            names, name, version = addons.parse_pack_args(rest)
            ui.event("addon", detail=addons.pack(names, name, version))
        else:
            ui.warn("try /addons, /addons install <zip or folder>, /addons remove <name>, "
                    "or /addons pack <skill> [as <name>]")
    except (addons.AddonError, skills.SkillsError, docs.DocsError, OSError) as e:
        ui.warn(str(e))


def _slash_pack(arg: str) -> None:
    """/pack: modpacks. list, use <name>, off, save <name>. Never spoken."""
    sub, _, rest = arg.partition(" ")
    sub, rest = sub.lower(), rest.strip()
    try:
        if not sub:
            rows = addons.modpack_lines()
            on = addons.active()
            ui.event(f"{len(rows)} modpacks", detail=f"on: {on}" if on else "none on, every addon on")
            for row in rows:
                ui.result(row)
            if not rows:
                ui.result(f"none yet - /pack save <name>, or write desktop/{addons.MODPACKS_REL}/<name>.md")
            ui.result("/pack use <name>  /pack off  /pack save <name>")
        elif sub == "use" and rest:
            ui.event("modpack", detail=addons.modpack_use(rest))
        elif sub == "off":
            ui.event("modpack", detail=addons.modpack_off())
        elif sub == "save" and rest:
            ui.event("modpack", detail=addons.modpack_save(rest))
        else:
            ui.warn("try /pack, /pack use <name>, /pack off, or /pack save <name>")
    except (addons.AddonError, skills.SkillsError, docs.DocsError, OSError) as e:
        ui.warn(str(e))


def _handle_awake_cmd(arg: str) -> str | None:
    """Handle /awake: set the awake timeout.
    1: 10s, 2: 1m, 3: 3m, 4: 4m, 5: forever, 6: custom.
    Returns "sleep" if it should force sleep, otherwise None.
    """
    global _awake_timeout_s
    if not arg:
        ui.event("Awake timeout options:")
        ui.result("1. 10 seconds")
        ui.result("2. 1 minute")
        ui.result("3. 3 minutes")
        ui.result("4. 4 minutes")
        ui.result("5. Forever (no sleep)")
        ui.result("6. Custom seconds")
        return None

    if arg == "1":
        _awake_timeout_s = 10.0
    elif arg == "2":
        _awake_timeout_s = 60.0
    elif arg == "3":
        _awake_timeout_s = 180.0
    elif arg == "4":
        _awake_timeout_s = 240.0
    elif arg == "5":
        _awake_timeout_s = float("inf")
    if arg == "1":
        _awake_timeout_s = 10.0
    elif arg == "2":
        _awake_timeout_s = 60.0
    elif arg == "3":
        _awake_timeout_s = 180.0
    elif arg == "4":
        _awake_timeout_s = 240.0
    elif arg == "5":
        _awake_timeout_s = float("inf")
    elif arg == "6":
        try:
            # /awake 6 enters a "picking" state: the next typed line is the seconds.
            ui.result("how many seconds?")
            _model_pick = False # Ensure no other picker is active
            # We reuse _voice_pick as a generic "command picker" for /awake
            # But it's cleaner to just use a specific flag. 
            # However, looking at /voice, it uses _voice_pick.
            # Let's check if we can just use a new flag or repurpose one.
            # Actually, the easiest way to follow the /voice pattern is to 
            # set a flag and return None, then handle it in _as_command.
            # Wait, _as_command is where the picking happens.
            # I'll use a new global _awake_pick.
            return "pick_awake"
        except Exception:
            ui.warn("invalid option")
            return None

    else:
        ui.warn("invalid option (1-6)")
        return None
    
    ui.event(f"awake timeout set to {_awake_timeout_s}s" if _awake_timeout_s != float("inf") else "awake timeout set to forever")
    return None


def _slash_sessions(arg: str) -> None:
    """/sessions: today's sessions; /sessions 7: the last week. Read-only."""
    days = min(int(arg), sessions.SESSIONS_KEEP_DAYS) if arg.isdigit() and int(arg) > 0 else 1
    rows = sessions.search(days)
    ui.event("sessions", detail="today" if days == 1 else f"last {days} days")
    ui.block("\n".join(sessions.dated_line(r, extra=True) for r in rows)
             if rows else "nothing logged")


def _slash_history(arg: str) -> None:
    """/history <words>: what search_history would give him. Read-only."""
    ui.event("history", detail=arg or "what to look for?")
    ui.block(history.tool_answer(arg))


def _slash_command(text: str) -> str | None:
    """A typed line starting with "/". Never wakes Milo, never reaches the LLM.
    Returns "sleep" when the caller should put him to sleep."""
    cmd, _, arg = text[1:].strip().partition(" ")
    cmd, arg = cmd.lower(), arg.strip()
    if cmd == "awake":
        return _handle_awake_cmd(arg)
    if cmd in ("model", "models"):
        _slash_model(arg)
    elif cmd == "voice":
        _slash_voice(arg)
    elif cmd == "memory":
        _slash_memory(arg)
    elif cmd in ("skills", "skill"):
        _slash_skills(arg)
    elif cmd in ("addons", "addon"):
        _slash_addons(arg)
    elif cmd in ("pack", "modpack", "modpacks"):
        _slash_pack(arg)
    elif cmd == "tasks":
        ui.event("tasks")
        ui.block(tools.tasks_report())
    elif cmd == "health":
        ui.event("health")
        ui.block(health.report())
    elif cmd == "schedule":
        coming = schedule.upcoming()
        ui.event(f"{len(coming)} on my schedule")
        for e in coming:
            ui.result(schedule.describe(e))
    elif cmd == "sessions":
        _slash_sessions(arg)
    elif cmd == "history":
        _slash_history(arg)
    elif cmd in ("timers", "timer"):
        if arg.lower() == "cancel":
            ui.event("my timers cancelled", detail=str(selfwake.cancel_all()))
        else:
            mine = selfwake.upcoming()
            ui.event(f"{len(mine)} of my own timers")
            for e in mine:
                ui.result(schedule.describe(e))
    elif cmd == "silent":
        global _silent
        _silent = not _silent
        ui.event("silent on - printing, not speaking" if _silent
                  else "silent off - speaking again")
    elif cmd == "sleep":
        return "sleep"
    elif "/" + cmd in MEETING_TOGGLES:
        return "meeting"
    elif cmd == "help":
        ui.event("commands")
        ui.block("\n".join(SLASH_HELP))
    else:
        ui.warn(f"unknown command /{cmd} - try /help")
    return None


def _as_command(kind: str, text: str) -> str | None:
    """The slash command a typed line means, or None if it's a normal turn.

    A bare number right after /model's list means "/model <n>". Any typed line
    consumes the picker state, so a later "4" is just the word four again.
    Speech doesn't: background noise while asleep must not cancel the pick.
    """
    global _model_pick, _voice_pick
    if kind != "typed" or not text:
        return None
    pick, _model_pick = _model_pick, False
    vpick, _voice_pick = _voice_pick, False
    
    # Safeguard for _awake_pick which may not be defined in all versions/scopes
    apick = globals().get('_awake_pick', False)
    if '_awake_pick' in globals():
        globals()['_awake_pick'] = False

    text = text.strip()
    if text.startswith("/"):
        return text
    if pick and text.isdigit() and 1 <= int(text) <= len(models.ALIASES):
        return f"/model {text}"
    if vpick and text.isdigit() and 1 <= int(text) <= len(speak.VOICES):
        return f"/voice {text}"
    if apick and text.isdigit():
        return f"/awake 6 {text}"

    return None



def _run_slash(line: str, echoed: bool) -> str | None:
    if not echoed:
        ui.blank()
        ui.friend(line)
    return _slash_command(line)


# ------------------------------------------------------------------------- #
# Meeting mode
# ------------------------------------------------------------------------- #
def _prior_minutes_block(prior_minutes: list[str] | None) -> str:
    """The most recent earlier minute notes, newest kept, within MINUTE_CONTEXT_CHARS."""
    if not prior_minutes:
        return "(none yet - this is the start of the meeting)"
    kept: list[str] = []
    used = 0
    for m in reversed(prior_minutes):
        if kept and used + len(m) > MINUTE_CONTEXT_CHARS:
            break
        kept.append(m)
        used += len(m)
    return "\n\n".join(reversed(kept))[-MINUTE_CONTEXT_CHARS:]


def _summarize_minute(segment_text: str, prior_minutes: list[str] | None = None) -> str:
    """Summarize one ~1 minute segment into a Key Ideas / Decisions / Q&A block.

    Best-effort: retries once on bad JSON, then falls back to the raw model text.
    Never raises - it runs on the background thread and must not kill it.
    """
    header = f"[{datetime.now().strftime('%#I:%M %p')}]"
    messages = [
        {"role": "system", "content": MINUTE_SYSTEM_PROMPT},
        {"role": "user", "content": (
            "Earlier minutes (context only, do not re-summarize):\n"
            f"{_prior_minutes_block(prior_minutes)}\n\n"
            f"Transcript to summarize:\n{segment_text}")},
    ]
    for attempt in (1, 2):
        try:
            obj = chat_once_json(messages, background=True)
        except Exception as e:
            ui.note(f"meeting: minute summary attempt {attempt} failed: {type(e).__name__}: {e}")
            continue
        key_ideas = [x for x in (obj.get("key_ideas") or []) if isinstance(x, str) and x.strip()]
        decisions = [x for x in (obj.get("decisions") or []) if isinstance(x, str) and x.strip()]
        qa = obj.get("qa") or []
        lines = [header]
        lines.append("Key Ideas: " + ("; ".join(key_ideas) if key_ideas else "None"))
        lines.append("Decisions Made: " + ("; ".join(decisions) if decisions else "None"))
        qa_pairs = [
            f"Q: {p.get('q','').strip()} A: {p.get('a','').strip()}"
            for p in qa if isinstance(p, dict) and (p.get("q") or p.get("a"))
        ]
        lines.append("Q&A: " + ("  |  ".join(qa_pairs) if qa_pairs else "None"))
        return "\n".join(lines)
    # Both attempts failed - keep the raw transcript so nothing is lost.
    return f"{header}\n(summary unavailable)\n{segment_text}"


def _write_report(minutes: list[str], transcript: str) -> str:
    """The long-form markdown record of the meeting. "" if it can't be written."""
    if len(transcript) > REPORT_TRANSCRIPT_CHARS:
        half = REPORT_TRANSCRIPT_CHARS // 2
        transcript = (transcript[:half]
                      + "\n[... middle of the transcript omitted; "
                        "rely on the minute notes for it ...]\n"
                      + transcript[-half:])
    messages = [
        {"role": "system", "content": MEETING_REPORT_SYSTEM_PROMPT},
        {"role": "user", "content": (
            "Minute-by-minute notes:\n" + ("\n\n".join(minutes) or "(none)")
            + "\n\nTranscript:\n" + transcript)},
    ]
    for attempt in (1, 2):
        try:
            obj = chat_once_json(messages, max_tokens=REPORT_MAX_TOKENS,
                                 timeout=MEETING_FINAL_SUMMARY_TIMEOUT_S, background=True)
        except Exception as e:
            ui.note(f"meeting: report attempt {attempt} failed: {type(e).__name__}: {e}")
            continue
        report = obj.get("report")
        if isinstance(report, str) and report.strip():
            return report.strip()
    return ""


def _summarize_meeting(minutes: list[str], transcript: str = "") -> dict:
    """Roll all minute notes into {topics, action_items, report}. Best-effort.

    `report` is the long-form markdown written from the notes plus the transcript;
    it is "" when no transcript is given or the write fails.
    """
    notes = "\n\n".join(minutes)
    messages = [
        {"role": "system", "content": MEETING_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Minute-by-minute notes:\n{notes}"},
    ]
    # The final summary rolls up every minute note into one large prompt, so its
    # prefill on the CPU-only server is far slower than a single minute segment.
    # Give it a generous timeout (the per-minute call keeps the default 60).
    for attempt in (1, 2):
        try:
            obj = chat_once_json(messages, timeout=MEETING_FINAL_SUMMARY_TIMEOUT_S,
                                 background=True)
        except Exception as e:
            ui.note(f"meeting: final summary attempt {attempt} failed: {type(e).__name__}: {e}")
            continue
        topics = [x for x in (obj.get("topics") or []) if isinstance(x, str) and x.strip()]
        actions = [x for x in (obj.get("action_items") or []) if isinstance(x, str) and x.strip()]
        report = _write_report(minutes, transcript) if transcript.strip() else ""
        return {"topics": topics, "action_items": actions, "report": report}
    return {"topics": [], "action_items": [], "report": ""}


def _render_email_body(final: dict, minutes: list[str], when: str) -> str:
    """Final summary (topics + action items) with all minute notes appended."""
    topics = final.get("topics") or []
    actions = final.get("action_items") or []
    parts = [f"Meeting summary - {when}", ""]
    parts.append("Topics:")
    parts.extend(f"  - {t}" for t in topics) if topics else parts.append("  - (none)")
    parts.append("")
    parts.append("Action Items:")
    parts.extend(f"  - {a}" for a in actions) if actions else parts.append("  - (none)")
    parts.append("")
    parts.append("--- Minutes ---")
    parts.append("\n\n".join(minutes) if minutes else "(no minutes recorded)")
    return "\n".join(parts)


# Line prefixes _summarize_minute emits, in the order it emits them.
_MINUTE_LABELS = ("Key Ideas:", "Decisions Made:", "Q&A:")


def _minute_md(note: str) -> str:
    """One minute note (the plain-text block _summarize_minute returns) as markdown.

    Maps the known line prefixes onto a heading / bold labels and passes anything
    else through verbatim - that is what carries the "(summary unavailable)"
    fallback and its raw segment text through unmangled.
    """
    out: list[str] = []
    for line in note.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            out.append(f"### {s[1:-1]}")
            continue
        for label in _MINUTE_LABELS:
            if s.startswith(label):
                out.append(f"**{label}** {s[len(label):].strip()}".rstrip())
                break
        else:
            out.append(s)
    return "\n".join(out)


def _demote_headings(md: str) -> str:
    """Keep the model's report under the document's own sections: nothing above
    "###" except the "## Report" heading we add."""
    out = ["## Report", ""]
    for line in md.splitlines():
        out.append("#" + line if line.startswith("#") else line)
    return "\n".join(out)


def _render_doc_body(final: dict, minutes: list[str], when: str,
                     all_lines: list[str]) -> str:
    """The desktop copy: everything the email has, as markdown, with the verbatim
    transcript appended."""
    topics = final.get("topics") or []
    actions = final.get("action_items") or []
    parts = [f"# Meeting - {when}", ""]
    report = (final.get("report") or "").strip()
    if report:
        parts.append(_demote_headings(report))
        parts.append("")
    parts.append("## Topics")
    parts.extend(f"- {t}" for t in topics) if topics else parts.append("- (none)")
    parts.append("")
    parts.append("## Action Items")
    parts.extend(f"- {a}" for a in actions) if actions else parts.append("- (none)")
    parts.append("")
    parts.append("## Minutes")
    parts.append("\n\n".join(_minute_md(m) for m in minutes)
                 if minutes else "(no minutes recorded)")
    parts.append("")
    parts.append("## Full Transcript")
    parts.append("\n".join(all_lines) if all_lines else "(no transcript)")
    return "\n".join(parts)


def _minute_worker(lock: threading.Lock, segment_lines: list[str],
                   minutes: list[str], stop_event: threading.Event) -> None:
    """Every MEETING_MINUTE_S, summarize the pending segment and append a minute.

    Runs on a background thread so the main thread keeps capturing audio with no
    gaps. On stop it flushes the final partial segment before exiting.
    """
    while True:
        interrupted = stop_event.wait(MEETING_MINUTE_S)
        with lock:
            seg = "\n".join(segment_lines)
            segment_lines.clear()
        if seg.strip():
            with lock:
                prior = list(minutes)
            m = _summarize_minute(seg, prior)
            with lock:
                minutes.append(m)
            ui.status(f"recording - minute {len(minutes)} summarized")
        if interrupted:
            break


MEETING_TOGGLES = ("/m", "/meeting")


def _meeting_typed(record) -> bool:
    """Drain lines typed during a meeting. True means /m: end the meeting
    (lines queued after it wait for the main loop). Other /commands run as
    usual, except /sleep; plain text is recorded as a typed note."""
    while True:
        try:
            text, _ = keys.submitted.get_nowait()
        except Empty:
            return False
        text = text.strip()
        if text.lower() in MEETING_TOGGLES:
            return True
        if text.startswith("/"):
            if _slash_command(text) == "sleep":
                ui.warn("in a meeting - end it with /m first")
            continue
        record(f"[typed note] {text}")


def run_meeting_mode() -> None:
    """Silent record + rolling minute summaries until 'Milo stop meeting', then
    build a final summary, email it, save it to memory, and return (asleep).

    Best-effort throughout: any failure is logged and we still announce the end
    and return cleanly to the main loop.
    """
    # Close out any prior awake conversation so its memory doesn't mix with the meeting.
    _on_sleep_or_exit("meeting")
    sessions.open("meeting")

    ui.event("meeting started", detail="recording silently")
    _play_announcements(_MEETING_START_AUDIO)

    lock = threading.Lock()
    segment_lines: list[str] = []   # utterances since the last minute summary
    all_lines: list[str] = []       # full transcript
    minutes: list[str] = []         # completed minute summaries
    stop_event = threading.Event()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    when = datetime.now().strftime("%A, %B %#d %Y, %#I:%M %p")
    transcript_path = MEETING_DIR / f"meeting-{stamp}.txt"
    tf = None
    try:
        MEETING_DIR.mkdir(parents=True, exist_ok=True)
        tf = open(transcript_path, "w", encoding="utf-8")
        tf.write(f"Meeting transcript - {when}\n\n")
        tf.flush()
    except Exception as e:
        ui.warn(f"meeting: could not open transcript file: {type(e).__name__}: {e}")
        tf = None

    worker = threading.Thread(
        target=_minute_worker, args=(lock, segment_lines, minutes, stop_event), daemon=True
    )
    worker.start()

    def record(line: str) -> None:
        with lock:
            segment_lines.append(line)
            all_lines.append(line)
        if tf is not None:
            try:
                tf.write(line + "\n")
                tf.flush()
            except Exception:
                pass

    t0 = time.monotonic()
    try:
        while True:
            # Typed lines first: /m ends the meeting, another /command runs,
            # anything else is a note in the transcript.
            if _meeting_typed(record):
                ui.note("meeting: /m typed")
                break
            keys.submit_evt.clear()
            if not keys.submitted.empty():
                continue  # Enter landed between the drain and the clear
            # soft_stop, not stop: Enter waits for whoever is talking to finish,
            # so a typed line never costs the meeting a half sentence.
            try:
                transcript = capture_and_transcribe(onset_timeout=MEETING_CAPTURE_ONSET_S,
                                                    soft_stop=keys.submit_evt)
            except listen.Stopped:
                continue
            if time.monotonic() - t0 >= MEETING_MAX_S:
                ui.event("meeting stopping", detail="max duration reached")
                break
            if not transcript:            # silence timeout or empty transcription
                continue
            if is_stop_meeting(transcript):
                ui.note("meeting: stop phrase heard")
                break
            record(transcript)
    finally:
        stop_event.set()
        worker.join()

    # Finalize: summary -> email -> memory -> transcript file. All best-effort.
    if all_lines:
        final = _summarize_meeting(minutes, "\n".join(all_lines))
        body = _render_email_body(final, minutes, when)
        subject = f"Meeting summary - {when}"

        try:
            mail.send(mail.friend_address(), subject, body)
            ui.step("emailed", mail.friend_address())
        except mail.MailConfigError as e:
            ui.step("emailed", f"skipped - {e}", ok=False)
        except Exception as e:
            ui.step("emailed", f"failed - {type(e).__name__}: {e}", ok=False)

        # Desktop copy, named to pair 1:1 with data/meetings/meeting-{stamp}.txt.
        # Skips create_doc's confirmed flag on purpose: the stop command is the
        # consent here, same as it already is for the auto-email above.
        try:
            doc_path = docs.write_doc(
                f"meeting-{stamp}.md",
                _render_doc_body(final, minutes, when, all_lines),
                title=f"Meeting - {when}",
            )
            ui.step("notes", str(doc_path))
        except (docs.DocsError, OSError) as e:
            ui.step("notes", f"failed - {type(e).__name__}: {e}", ok=False)

        if _MEMORY_OK:
            topics = final.get("topics") or []
            gist = f"Held a meeting on {when}" + (f"; topics: {', '.join(topics)}" if topics else "")
            try:
                mem_id = memory_writer.store_summary({
                    "topics": topics,
                    "instructions": final.get("action_items") or [],
                    "learnings": [gist],
                    "score": 0.7,
                })
                if mem_id:
                    ui.step("memory", str(mem_id))
            except Exception as e:
                ui.step("memory", f"failed - {type(e).__name__}: {e}", ok=False)

        if tf is not None:
            try:
                tf.write("\n\n" + _render_email_body(final, minutes, when) + "\n")
            except Exception:
                pass
    else:
        ui.note("meeting: no speech captured - skipping summary/email/memory")
    # One session for the whole meeting; nothing said means nothing logged.
    meeting_id = sessions.close(
        sessions.meeting_line((final.get("topics") or []) if all_lines else []),
        ending="meeting ended", turns=len(all_lines), steps=0)
    if all_lines:   # searchable by search_history; keyed by file name, so never twice
        history.index_meeting(transcript_path, all_lines, session_id=meeting_id)

    if tf is not None:
        try:
            tf.close()
        except Exception:
            pass

    ui.event("meeting ended", detail="asleep")
    _play_announcements(_MEETING_END_AUDIO)
    # Held until now: nothing was said, and no scheduled job started, in the meeting.
    _held_after_meeting()


def main() -> int:
    # Re-read the UI knobs now that llm's import has loaded .env, so a
    # MILO_UI_VERBOSE line in there governs everything from here on. (ui can't
    # call _load_dotenv itself without inverting the import DAG, so the few
    # import-time guard lines above obey the real environment only.)
    ui.refresh()
    # The model picked last time with /model, unless an env var pins one.
    models.restore()
    # Fail fast on a misconfigured chat endpoint: a missing API key would
    # otherwise surface as a bare 401 mid-conversation. configured() returns a
    # three-line string, hence the splitlines.
    config_err = llm.configured()
    if config_err:
        ui.error("chat endpoint is not configured", *config_err.splitlines())
        return 1

    # The checklist below is the append-only substitute for a progress bar: each
    # line is emitted the moment its step finishes, so the ~10-30s of model
    # warmup reads as five lines arriving one at a time instead of the dead
    # silence it used to be.
    ui.blank()
    ui.ascii_art([
        r"    /\     __  __ _ _     ",
        r"   /  \   |  \/  (_) | ___ ",
        r"  / /\ \  | |\/| | | |/ _ \\",
        r" / /  \ \ | |  | | | | (_) |",
        r"/ /    \ \|_|  |_|_|_|\___/ ",
        r"\ \    / /                      ",
        r" \ \  / /                       ",
        r"  \ \/ /                        ",
        r"   \  /                         ",
        r"    \/                          ",
    ])
    ui.event("Milo starting")
    # Print help at startup for users
    ui.event("commands")
    ui.block("\n".join(SLASH_HELP))
    ui.step("chat", llm.describe() + f" [{models.source()}]")
    # Kick the network-detail lookup onto a daemon thread now: it costs ~1s of
    # powershell.exe startup, and starting it here gives it the whole model
    # warmup window to land before anyone can ask for a health report.
    health.prime()

    # silero-vad's first load pulls through torch.hub and prints as it goes.
    with ui.muted():
        listen.warmup()
    # stt.server_available() had no callers in the repo; startup is the right
    # home for it, so the warm-vs-cold STT path is visible up front rather than
    # only when the first fallback fires mid-conversation.
    warm_stt = stt.server_available()
    ui.step("ears", "silero-vad, " + ("warm whisper-server" if warm_stt
                                      else "cold whisper-cli"), ok=warm_stt)
    # Spin up all TTS pool workers and load their KittenTTS models in
    # parallel. _prerender_announcements then reuses those same workers.
    speak.restore_voice()
    speak.warmup_pool()
    pool = speak.pool_status()
    ui.step("voice", f"{speak.backend()}, "
                     f"{pool['loaded']}/{pool['expected']} Kitten workers",
            ok=pool["loaded"] == pool["expected"])
    rendered, bad = _prerender_announcements()
    ui.step("phrases", f"{rendered} rendered" + (f", {bad} failed" if bad else ""),
            ok=not bad)
    mem = _startup_memory_sweep()
    ui.step("memory", mem or "unavailable - no recall or writeback", ok=bool(mem))
    # Meeting transcripts not indexed yet (all of them, the first time).
    backfilled = history.backfill_meetings(MEETING_DIR)
    if backfilled:
        ui.note(f"history: indexed {backfilled} meeting transcript(s)")
    # Prime the local fallback's prompt cache off-thread. Cold, the system
    # prompt + tool schemas are ~4.4k tokens = ~85 s of CPU prefill, which
    # would blow the 60 s stream timeout on the first fallback turn; warm, a
    # fallback turn only re-reads the changed tail (clock line + memory, ~12 s).
    # Core tools only (#9): a turn with more groups on re-reads the tool block.
    threading.Thread(target=llm.warm_fallback,
                     args=(_system_message(), tools.schema_for()),
                     name="llm-warm", daemon=True).start()
    typing = keys.start()
    watching = mailwatch.start()
    ui.step("mail", "watching my inbox for contacts" if watching
            else "Gmail not set up - no auto-replies", ok=watching)
    # What came due while he was off is said once, before the watcher starts.
    _announce_missed()
    schedule.start()
    ui.event('ready - say "Milo"' + (" or type" if typing else ""),
             detail=("Space interrupts  " + ui.SEP + " " if typing else "")
             + "Ctrl-C to exit")
    ui.status('asleep - listening for "Milo"')

    awake = False
    try:
        while True:
            if not awake:
                # His own timers that waited while his friend was here go now, quietly.
                while _held_self:
                    schedule.inbox.put(_held_self.pop(0))
                    schedule.arrived.set()
                # 1. Check for queued mail and anything on the schedule now due
                got = next_input(take_mail=True, take_due=True)
                if got is None:
                    continue
                kind, transcript, echoed = got
                if kind == "mail":
                    # Mail from a contact wakes him; the announcement is the chime.
                    _mark_wake("email")
                    counters.mark_session()
                    awake = True
                    if _mail_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                if kind == "job":
                    # A script of his that ended in the background wakes him: he woke
                    # himself (#6), and in quiet hours it's a quiet session (#7).
                    # His report is the chime.
                    _mark_wake("own_timer")
                    if selfwake.in_quiet_hours():
                        _begin_quiet()
                    counters.mark_session()
                    awake = True
                    if _job_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                if kind == "due":
                    # A reminder or scheduled job wakes him with no chime: saying it is the chime.
                    # His own timer wakes him with no chime too, and he says nothing at all.
                    own = transcript["kind"] == selfwake.KIND
                    _mark_wake("own_timer" if own else "reminder",
                               why=transcript["text"] if own else "")
                    counters.mark_session()
                    awake = True
                    if own:
                        _begin_quiet()   # from the first moment, even if the timer was cancelled
                    if _due_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                # Typing is unambiguous intent: no wake word needed, no chime.
                typed = kind == "typed"
                cmd = _as_command(kind, transcript)
                action = _run_slash(cmd, echoed) if cmd else None
                if action == "sleep":
                    ui.event("already asleep")
                if cmd and action != "meeting":
                    continue  # doesn't wake him
                if not cmd and not typed and (not transcript or not has_wake_word(transcript)):
                    if transcript:
                        ui.note(f"no wake word in {transcript!r}")
                    continue
                if action == "meeting" or is_start_meeting(transcript):
                    run_meeting_mode()
                    ui.status('asleep - listening for "Milo"')
                    awake = False
                    continue
                if is_sleep_command(transcript):
                    # "Milo, sleep" while already asleep - nothing to do.
                    continue
                if SNOOZE_RE.search(transcript) and _snooze_last():
                    continue
                if CANCEL_TIMERS_RE.search(transcript):
                    _cancel_timers()
                    continue
                # Instant wake ack: a random pre-rendered "yeah?" plays right
                # now, filling the first-reply latency so waking feels immediate.
                if not typed:
                    _play_random(_WAKE_AUDIO)
                # Roll the wake stamp before replying so this turn's system
                # prompt already carries "last awake <gap>".
                _mark_wake("friend_typed" if typed else "friend_voice")
                # Rebase the turn/tool-call counters so check_health can say
                # "since I woke up" instead of "since the process started".
                counters.mark_session()
                # Strip the wake word so the LLM doesn't see "Milo, ..." / a mishear
                # as part of the prompt. Fall back to the raw transcript if nothing
                # is left (e.g. utterance was just "Milo.").
                prompt = strip_wake_word(transcript) or transcript
                if not echoed:
                    ui.blank()
                    ui.friend(prompt)
                _friend_back()   # what's waiting from his own time is his first line
                if _friend_turn(prompt) == "sleep":
                    # Trigger the sleep transition inside the awake loop
                    ui.status("asleep - told to sleep")
                    _play_random(_SLEEP_AUDIO)
                    _on_sleep_or_exit()
                    awake = False
                    continue
                awake = True
            else:
                if selfwake.stopped():
                    # A quiet session that emailed his friend is over: he sleeps.
                    ui.status("asleep - emailed my friend")
                    _on_sleep_or_exit()
                    awake = False
                    continue
                # A set task keeps him working: he carries straight on, no wait.
                # Something already waiting (a half-typed line, queued mail) goes
                # first; his friend jumps in mid-turn with Space or Enter.
                resuming = _can_resume(tools.get_task(), _resumes, _resume_blocked)
                # He just asked his friend something: listen once before going on.
                listen_first = tools.take_just_asked()
                if (resuming and not listen_first and not keys.busy()
                        and mailwatch.inbox.empty() and schedule.inbox.empty()
                        and skills.finished.empty()):
                    _resume_task()
                    continue
                ui.status(f"listening - {_awake_timeout_s:.0f}s to sleep")
                got = next_input(onset_timeout=_awake_timeout_s, take_mail=True, take_due=True)
                if got is None and resuming:
                    _resume_task()
                    continue
                if got is None:
                    ui.status(f"asleep - {_awake_timeout_s:.0f}s quiet")
                    _play_random(_SLEEP_AUDIO)
                    _on_sleep_or_exit()
                    awake = False
                    continue

                kind, transcript, echoed = got
                if kind == "mail":
                    if _mail_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                if kind == "due":
                    if transcript["kind"] == selfwake.KIND and not selfwake.quiet():
                        # His friend is here: his own timer waits until he's alone.
                        _held_self.append(transcript)
                        continue
                    if _due_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                if kind == "job":
                    if _job_turn(transcript) == "sleep":
                        _on_sleep_or_exit()
                        awake = False
                    continue
                if not transcript:
                    # VAD fired but whisper got nothing - stay awake, timer resets.
                    continue
                cmd = _as_command(kind, transcript)
                action = _run_slash(cmd, echoed) if cmd else None
                go_sleep = action == "sleep"
                if cmd and action is None:
                    continue
                if action == "meeting" or is_start_meeting(transcript):
                    run_meeting_mode()
                    ui.status('asleep - listening for "Milo"')
                    awake = False
                    continue
                if not cmd and SNOOZE_RE.search(transcript) and _snooze_last():
                    continue
                if not cmd and CANCEL_TIMERS_RE.search(transcript):
                    _cancel_timers()
                    continue
                if go_sleep or is_sleep_command(transcript):
                    ui.status("asleep - told to sleep")
                    _play_random(_SLEEP_AUDIO)
                    _on_sleep_or_exit()
                    awake = False
                    continue
                if not echoed:
                    ui.blank()
                    ui.friend(transcript)
                _friend_back()
                if _friend_turn(transcript) == "sleep":
                    ui.status("asleep - told to sleep")
                    _play_random(_SLEEP_AUDIO)
                    _on_sleep_or_exit()
                    awake = False
                    continue
    finally:
        _on_sleep_or_exit("shutdown")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        ui.event("bye")
        sys.exit(0)
