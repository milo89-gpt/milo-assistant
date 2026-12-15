# Milo — agent loop

The full conversational pipeline. Wake-word triggered, listen-until-silence,
tool-calling LLM (**Groq `openai/gpt-oss-120b`** by default), hot/cold memory,
and streaming chunked TTS. Everything except chat inference and the ElevenLabs voice
(KittenTTS is the local fallback) is on-device.

> `CLAUDE.md` at the repo root is the authoritative architecture doc. This file
> is the operator's guide to the loop itself — how to run it and which knobs to
> turn.

```
mic (sounddevice) ─► silero-vad ─► WAV ─► whisper-cli ─► transcript
                                                            │
                            asleep: wait for "Milo" │ awake: any speech
                                                            │
                                   strip wake word          │
                                                            │
             system prompt + hot-memory block ─► chat LLM (stream + tools)
                                                            │
                        tool_call? ─► announce ─► tools.dispatch ─► result
                                                            │  (loops ≤ 3 times)
                                                            ▼
                        sentence/comma/word-cap chunker → ElevenLabs (Kitten fallback) → speaker
                                       (synth N+1 overlaps with playback of N)
```

## Files (all in `apps\milo-python\`)

| File | Role |
|--------------|------|
| `loop.py` | main entry: orchestrator, wake-word, tool loop, chunker, streaming TTS player |
| `listen.py` | mic stream + silero-vad → one utterance int16 PCM at 16 kHz |
| `stt.py` | `transcribe(wav)` — subprocess wrapper around `whisper-cli.exe` |
| `llm.py` | `stream_chat` (SSE, OpenAI-style tool deltas) + `chat_once_json` (forced JSON, memory writer) |
| `speak.py` | ElevenLabs TTS (`ELEVENLABS_API_KEY` in `.env`) with KittenTTS (**Jasper**) fallback + the shared TTS thread pool |
| `tools.py` | tool schemas + `dispatch()` for the 12 tools |
| `health.py` / `counters.py` | `check_health`: vitals, network, service status; plus the shared error tally |
| `mail.py` / `auth_gmail.py` | Gmail API wrapper + one-time OAuth bootstrap |
| `docs.py` | documents folder: write markdown, list one folder level, read a file, append to an existing one |
| `memory.py` / `memory_writer.py` | SQLite hot tier + Chroma cold tier; conversation→summary writer |
| `_smoke*.py` | per-module smoke tests (run after editing the matching module) |

Plus at the project root:

| File | Role |
|----------------------------|------|
| `start-milo-loop.cmd` | double-clickable launcher with pre-flight checks |
| `start-llama-embed.cmd` | embeddings server (8081) — the one llama-server still needed |
| `start-llama-server.cmd` | local chat server (8080) — **fallback only**, not part of the normal flow |
| `.env` (repo root, git-ignored) | holds `GROQ_API_KEY` and optional `MILO_LLM_*` overrides |

## How to run

1. **Put your Groq key in `.env`** at the repo root (one line,
   `GROQ_API_KEY=gsk_...`). Only needed once. The file is git-ignored.
2. **Start the embeddings server** (`start-llama-embed.cmd`) — optional; memory
   gracefully disables itself if it's down.
3. **Start the loop**: double-click `start-milo-loop.cmd`. It will:
   - Verify venv, `loop.py`, `whisper-cli`, the STT model.
   - Warn-ping Groq (a failure here doesn't block startup — it's just a heads-up
     that you're offline).
   - Validate the key/endpoint via `llm.configured()` and print
     `[llm] chat: openai/gpt-oss-120b @ ... (remote)`. Missing key → exit 1.
   - Warm up silero-vad, the KittenTTS pool, and pre-render tool announcements.
   - Print `[milo] ready.`

   There is **no local chat server to start** — `start-llama-server.cmd` is not
   needed unless you're deliberately reverting to local inference (below).
4. **Talk to Milo.** Say `"Milo, ..."` and pause; after ~800 ms of silence it
   transcribes, hits the LLM, and starts speaking.

## Switching the chat model

Three env vars, read from the environment first and then from `.env`:

| Var | Default |
|---|---|
| `MILO_LLM_BASE_URL` | `https://api.groq.com/openai/v1` (must include `/v1`) |
| `MILO_LLM_MODEL` | `openai/gpt-oss-120b` |
| `GROQ_API_KEY` | *(none — required for any remote endpoint)* |

**Back to fully local**: start `start-llama-server.cmd`, then add
`MILO_LLM_BASE_URL=http://127.0.0.1:8080/v1` to `.env`. Nothing else changes —
the llama.cpp build and the gguf models are all still in place. `llm.py` also
skips the Groq-only reasoning params for loopback URLs, so the local path is
byte-for-byte what it was before the switch.

Verify either way with:

```
apps\milo-python\.venv\Scripts\python.exe apps\milo-python\_smoke_llm.py
```

## System prompt

`SYSTEM_PROMPT` at the top of `loop.py` sets Milo's personality (snarky,
philosophical, first-person, 2-3 spoken sentences) and lists its tools and their
usage rules (the confirm-first rules for `save_memory`/`send_email`/`create_doc`/`append_to_doc`,
the "don't read URLs/email addresses/markdown aloud" rules, and how to drill
through folders with `check_files`). The prompt sent to the LLM is
composed **fresh each turn** by `_system_message()` = base prompt + the
hot-memory block (see [Memory](#memory)).

## Wake word and sleep/wake states

- **Asleep** (default). The loop listens forever. Each utterance is transcribed;
  if it matches the wake-word regex
  `\b(?:milo|malo|mylar|myler|miller|my\s+love|my\s+little)\b` (case-insensitive
  — everything after "milo" is a common Whisper mishear of it), the wake word is
  **stripped** and the rest goes to the LLM, then the state flips to awake.
  (If stripping leaves nothing, the raw transcript is used.) Utterances without
  the wake word are silently ignored.
- **Awake**. Any non-empty transcript is sent as-is — no wake word needed. Milo
  goes back to sleep after `AWAKE_TIMEOUT_S` (10 s) of silence **or** when you
  say **"Milo, sleep"** (or "Milo, goodnight"). A VAD capture that whisper
  transcribes as empty (background noise) doesn't reply but resets the timer.

**On the awake → asleep transition** (timeout or "Milo, sleep"; not Ctrl-C):
1. **Goodbye** — `_speak_goodbye(prompt)` streams a one-shot goodbye through TTS
   (tools disabled, history-free so it doesn't bias the writer). The silence
   timeout uses a snarky goodbye; an explicit "Milo, sleep" uses a warm
   goodnight. Best-effort.
2. **Memory writer** — `_on_sleep_or_exit()` drains `_history` into
   `memory_writer.summarize_and_store(...)`. Also runs in the `try/finally` at
   loop exit (so Ctrl-C still writes memory, just no goodbye).

## Meeting mode

Say **"Milo start meeting"** (from asleep or awake). Milo announces "Meeting mode
started." and becomes a **silent recorder**: every utterance is transcribed and
saved, but he says nothing and won't reply. A background thread summarizes each
minute (Key Ideas / Decisions / Q&A). Say **"Milo stop meeting"** and he builds a
final **Topics + Action Items** summary, appends all the minute notes, **emails it
to his friend** (`FRIEND_EMAIL` in `.env`), **saves it as a markdown file on the desktop**, saves the
final summary to memory, says "Meeting ended. Milo is asleep.", and returns to
sleep.

- Raw transcripts are saved live to `data/meetings/meeting-<timestamp>.txt`.
- The desktop file is `meeting-<timestamp>.md` — the same timestamp as its raw
  transcript — and holds the summary, the minute notes, **and** the full
  transcript. It lands in Milo's documents folder (`MILO_DOCS_DIR`, desktop by
  default), so he can find it later with `check_files` / `read_file`.
- The email and the file both auto-save (no confirmation) — the stop command is
  the consent.
- Full detail (best-effort behavior, Ctrl-C handling) is in `CLAUDE.md`.

| Constant (`loop.py`) | Default | Effect |
|---|---|---|
| `FRIEND_EMAIL` (`.env`) | the seeded contact's address | Recipient of the summary email (and of his "needs you" email). |
| `MEETING_MINUTE_S` | 60.0 | How often minute summaries fire. |
| `MEETING_MAX_S` | 10800 | Safety cap (3 h) that auto-stops the meeting. |

Smoke: `_smoke_meeting.py` (offline — no mic/servers/email).

## Tools

The LLM has **16** tools, dispatched by `tools.py`: `recall`, `check_time`,
`check_health`, `save_memory`, `web_search`, `send_email`, `read_email`,
`search_email`, `create_doc`, `check_files`, `read_file`, `append_to_doc`,
`find_contact`, `list_contacts`, `add_contact`, `edit_contact`. The
tool loop runs up to
`tools.MAX_TOOL_CALLS` (3) iterations, then drops the `tools` argument on the
final pass to force a text answer.

Before each dispatch the loop plays **pre-rendered announcement audio** (blocking)
so his friend hears what Milo is about to do: `STALL_TEXT` ("Let me think...") once
per turn, then the tool's label from `TOOL_LABEL_TEXTS` ("Searching the web.",
"Checking my inbox.", "Writing the document.", etc.). All announcement audio is
rendered once at startup.

`check_health` is Milo's read on himself: CPU/RAM/disk, how much each model server
is holding, network and chat round-trip, and whether STT, TTS, memory, and the
embedding server are actually up — plus the retries and fallbacks that have piled
up this session. All probes run in parallel behind a hard ~1.2 s deadline
(measured ~0.15 s), so it can't stall a reply. `python health.py` prints the same
report from the command line. There's no GPU section because there's no discrete
GPU and inference is CPU-only, and no Wi-Fi signal % because Windows gates that
behind elevation — see CLAUDE.md for the full rationale.

`save_memory`, `send_email`, `create_doc`, `append_to_doc`, `add_contact`, and
`edit_contact` are **two-turn confirm flows**: the
model calls once and gets a "say it out loud first" reminder, then calls again
with `confirmed=true` after confirming aloud. `create_doc`, `append_to_doc`,
`add_contact`, and `edit_contact` enforce this **in code** (the first call never
writes, whatever `confirmed` says) because the model will otherwise set the flag
on its first try; `save_memory` and `send_email` rely on the prompt.

The document tools (`create_doc` / `check_files` / `read_file` / `append_to_doc`)
work inside one folder — the desktop by default, `MILO_DOCS_DIR` to change it.
`check_files` lists one level at a time so Milo can drill into subfolders; every
path is relative and resolved inside that folder, so he can't reach the rest of
the disk. `append_to_doc` adds to the end of an existing `.md`/`.txt` file and is
the only way he can change a document he's already written — it can't create a
file, rewrite one, reorder anything, or remove a line, and it keeps the file's
existing encoding and line endings. There is no delete, and a duplicate name is
numbered rather than overwritten.

The contact tools (`find_contact` / `list_contacts` / `add_contact` /
`edit_contact`) are Milo's own address book: one SQLite file at
`data/contacts.db` with a name, email, phone, and notes, shipping with one
contact already in it. `find_contact` takes a partial name and reads the whole
contact back — it's the one tool whose output is *meant* to be spoken in full,
which is why the prompt's don't-speak-addresses rule is scoped to the inbox
tools. A name matching two people returns just the names so Milo asks which is
meant. `edit_contact` looks the person up itself, reads back what it has and what
would change, and binds that confirmation to the specific row, so a second
"Austin" appearing mid-conversation can't inherit it. Leaving a field out never
changes it; blanking one needs an explicit `clear`. There is no delete. See
`CLAUDE.md` for the full tool table, Milo's identity framing, and the
Gmail/OAuth setup.

## Memory

Four mechanisms (full detail in `CLAUDE.md`):

- **System prompt** — recomposed each turn (base + hot block).
- **Hot-memory block** — top-5 hot rows from SQLite, built **once at startup**
  (after a decay + demotion sweep) and injected into the system prompt. This is
  the cross-session long-term memory. It behaves like recent memory: **every new
  memory starts hot**, so the conversation you just had is in the next startup's
  prompt. Each restart decays it ~0.05, and after ~7 restarts it drains to cold —
  still there, still findable by `recall`, just no longer top-of-mind. Ordering is
  score first, newest-first within a score.
- **Rolling history** — the last `HISTORY_TURN_PAIRS` (10) user/assistant pairs
  plus the current message go to the LLM. `_history` is unbounded within an awake
  session (the writer sees the full transcript at sleep) but drained on each sleep.
- **`recall` tool** — on-demand top-3 RAG query against the Chroma cold tier.

Memory is best-effort: if chromadb or the embed server is unavailable, the loop
runs without recall/writeback rather than refusing to start.

## Chunking knobs

In `loop.py`:

| Constant | Default | Effect |
|---------------------|---------|--------|
| `MIN_CHUNK_WORDS` | 5 | Don't emit chunks shorter than this |
| `MAX_CHUNK_WORDS` | 20 | Force-emit at this many words even with no punctuation |
| `SENTENCE_PUNCT` | `.!?` | Characters that count as sentence-end |

Lower `MAX_CHUNK_WORDS` for faster first-audio at the cost of choppier prosody.

## Parallel TTS

`speak_streaming` submits chunks to a process-wide `ThreadPoolExecutor`
(`speak.get_executor()`); the player thread drains `audio_q` (bound 8) in
submission order via `future.result()`, so playback stays ordered while synth runs
on multiple workers. Each worker holds its own `KittenTTS` (ONNX isn't
thread-safe). `MILO_TTS_PARALLELISM` (env, default 2) sets the worker count — the
real win is queue depth absorbing per-chunk variance, not raw throughput.

## VAD knobs

In `listen.py`:

| Constant | Default | Effect |
|---------------|---------|--------|
| `SILENCE_MS` | 800 | Silence (ms) that closes an utterance |
| `PAD_MS` | 200 | Padding before/after speech in the captured WAV |

If Milo cuts you off mid-sentence, raise `SILENCE_MS`. If it lingers too long
after you stop, lower it.

## Sleep/wake knob

In `loop.py`:

| Constant | Default | Effect |
|---------------------|---------|--------|
| `AWAKE_TIMEOUT_S` | 10.0 | Seconds without speech onset before Milo sleeps |

Raise it if Milo keeps drifting back to sleep during natural pauses; lower it if
he stays awake too long after you've stopped talking to him.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `chat endpoint is not configured` (exit 1) | no key in `.env` or the environment | Add `GROQ_API_KEY=gsk_...` to the repo-root `.env`. |
| `llm error: 401 ...` | key is wrong, revoked, or has a stray quote/space | Re-check the `.env` line. |
| `llm: 429 ... - retrying in Ns` (needs `MILO_UI_VERBOSE=1`) | Groq rate limit; `llm._post` is handling it | Nothing — the turn continues after the wait. |
| `llm error: 429 ...` | rate limited *and* all `RETRY_ATTEMPTS` were refused | Wait it out, lower `tools.MAX_TOOL_CALLS`, or revert to local inference (below). |
| Milo speaks its own reasoning aloud | `reasoning_format` isn't reaching the API | Run `_smoke_llm.py`; check `llm._reasoning_params()`. |
| Garbled chars in speech, e.g. `Iâ\x80\x99m` | SSE decoded as ISO-8859-1 instead of UTF-8 | `stream_chat` must set `r.encoding = "utf-8"` before `iter_lines`. Not a prompt problem. |
| no `›` line ever appears | Whisper isn't transcribing "Milo"; run with `MILO_UI_VERBOSE=1` to see what it heard | Speak more clearly; the regex also accepts "malo"/"my love". |
| Startup stalls before the `voice` or `phrases` line | silero-vad / KittenTTS first-load | First run only; subsequent runs are fast. |
| `PortAudioError` | No default audio input device | Plug in a mic / set Windows default input. |
| Replies cut off | `max_tokens` reached | Bump in `llm.py` `stream_chat(max_tokens=...)`. |
| Milo sleeps mid-pause | `AWAKE_TIMEOUT_S` too low | Raise it in `loop.py`. |
| "My email isn't set up yet" | no valid `token.json` | Run `auth_gmail.py` once (see `CLAUDE.md`). |
| Memory not recalled | embed server (8081) down | Start `start-llama-embed.cmd`. |
| Mojibake glyphs instead of `● ⎿ ✻` | console isn't UTF-8 | Launch via `start-milo-loop.cmd` (it sets `chcp 65001`), or set `MILO_UI_ASCII=1` for the `* L ~` fallback. |
```
