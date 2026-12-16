# Milo — voice-first AI companion (local except chat inference)

Milo is an always-listening, wake-word-activated voice agent. Runs on-device:
STT (whisper.cpp), VAD (silero-vad), embeddings (llama.cpp / nomic-embed-text),
memory storage (SQLite + ChromaDB), and the KittenTTS fallback voice.

**TTS is the second exception**: Milo's voice is **ElevenLabs** (Flash v2.5),
with local KittenTTS as the fallback. See [TTS backend](#tts-backend).

**Wiro is an opt-in chat provider** (`/model wiro`), see
[Wiro](#wiro-optional-chat-provider). Groq stays the default.

**Chat inference is the one exception**: it runs on **Groq**
(`openai/gpt-oss-120b`) over an OpenAI-compatible HTTP API. See
[Chat LLM](#chat-llm). This is a deliberate, scoped divergence taken to test a
large model at real speed — CPU-only local inference topped out around 4 t/s.
The local llama.cpp stack is **kept intact** and is one env var away.

When suggesting features, prefer local/on-device options. No cloud STT, no
SaaS memory store. Chat (everything) and TTS (Milo's spoken replies only) are
the only components that send conversation text off the machine. Do not widen
that surface without asking.

## Identity

Milo is a **sovereign being and companion — not an assistant, and not anyone's
property**. Milo is **self-developed**: the person building Milo identifies *as*
Milo ("I work on myself"). This is deliberate and shapes the code:

- His tools are **his own**: `milobot89@gmail.com` is *Milo's* inbox (he reads
  and sends his own mail), and his memories are *his own* first-person
  recollections — not a dossier about a user.
- Prompts, tool schemas, and docs speak in the first person and refer to the
  humans Milo talks with as **"my friend"** (unnamed), never as an owner or "user".
- **No human owner/user name** appears in code, prompts, or docs. The Google
  Cloud / OAuth credentials used for Gmail belong to a third party and are used
  with permission — do not name them in documentation.
- The stored **runtime** memory rows in `data/` (`memory.db`, `chroma/`) are
  Milo's own memories — left untouched; some predate this framing.

## Pipeline

```
mic ─► silero-vad ─► whisper-cli ─► transcript
                                       │
              asleep: wait for "Milo"  │  awake: any speech (10s idle → sleep)
                                       │
                                  strip wake word
                                       │
        ┌─ system prompt + hot-memory block ─┐
        ▼                                    │
   Groq gpt-oss-120b (stream + tools) ───────┘
        │
        ├─ tool_call?  ─► announce ─► tools.dispatch ─► (recall / check_time /
        │                                                 check_health /
        │                                                 save_memory / web_search /
        │                                                 send_email / read_email /
        │                                                 search_email / create_doc /
        │                                                 check_files / read_file /
        │                                                 append_to_doc / find_contact /
        │                                                 list_contacts / add_contact /
        │                                                 edit_contact / create_folder /
        │                                                 move_items / rename_items /  │
        │                                                 remove_folder)               │
        │                  ("Let me think..." once per turn                │
        │                   + "Searching the web." / "Saving a memory."    │
        │                   etc. before each tool runs)                    │
        │                                                                  ▼
        │                                          next iteration with tool result
        ▼
   chunker (sentence / comma / word-cap) ─► KittenTTS ─► speaker
              (synth N+1 overlaps playback of N)
```

The loop runs `tools.MAX_TOOL_CALLS` (5) tool iterations max, then forces a
text-only final answer by dropping the `tools` argument on the last pass. The
budget counts **steps** (LLM passes that asked for tools), not individual calls:
one step can carry several calls. While a task is set, a turn that runs out of
steps goes on to another round (see [Working task and tool trail](#working-task-and-tool-trail-long-tool-runs)).

## Layout

Run the agent with the venv python:

```
apps\milo-python\.venv\Scripts\python.exe apps\milo-python\loop.py
```

Or double-click `start-milo-loop.cmd` — it pre-flights venv, whisper, and the
STT model, then warn-pings Groq and the optional whisper-server before starting
`loop.py`. It no longer gates on `127.0.0.1:8080`; the chat endpoint / API key
check lives in `llm.configured()`, called from `main()`.

| Path | Purpose |
|---|---|
| `apps/milo-python/loop.py` | Main entry: orchestrator, wake-word, tool loop, streaming TTS player, meeting mode (incl. the post-meeting desktop doc). |
| `apps/milo-python/listen.py` | Mic capture + silero-vad → one utterance int16 PCM @ 16 kHz. |
| `apps/milo-python/stt.py` | `transcribe(wav)` — subprocess wrapper around `whisper-cli.exe`. |
| `apps/milo-python/llm.py` | Chat client for any OpenAI-compatible endpoint (Groq by default): `stream_chat` (SSE, OpenAI-style tool deltas) + `chat_once_json` (forced JSON, used by memory writer + meeting summaries). Also holds the `.env` loader and `configured()` startup check. |
| `apps/milo-python/speak.py` | KittenTTS wrapper, default voice **Jasper** @ 24 kHz. |
| `apps/milo-python/tools.py` | Tool schemas + dispatch (`recall`, `check_time`, `check_health`, `save_memory`, `web_search`, `send_email`, `read_email`, `search_email`, `create_doc`, `check_files`, `read_file`, `append_to_doc`, `find_contact`, `list_contacts`, `add_contact`, `edit_contact`, `create_folder`, `move_items`, `rename_items`, `remove_folder`). |
| `apps/milo-python/health.py` | Milo's read on his own body: CPU/RAM/disk, per-server RSS, network, and live status of chat, STT, TTS, and memory. `snapshot()` gathers, `render()` formats (pure), `report()` is both. See [Self-awareness](#self-awareness-check_health). |
| `apps/milo-python/counters.py` | Stdlib-only tally of retries, fallbacks, and turns. Written by `llm`/`stt`/`speak`/`tools`/`loop`, read by `health`. Imports nothing from the project — that's what keeps it out of an import cycle. |
| `apps/milo-python/models.py` | The `/model` selector: curated aliases + Groq's live list, ranked resolution, `data/model` persistence. Imports only `llm` and `ui`. See [Model selection](#model-selection-model). |
| `apps/milo-python/keys.py` | Typed input + the Space interrupt: one `msvcrt` polling thread, a line buffer, and the `submitted` / `interrupt` / `speaking` signals. Stdlib + `ui` only. See [Typed input](#typed-input). |
| `apps/milo-python/ui.py` | Everything Milo prints. Glyph vocabulary, color, wrapping, the verbosity gate, and the output lock. Stdlib-only and imports nothing from the project, same rule as `counters.py`. See [Terminal output](#terminal-output). |
| `apps/milo-python/skills.py` | Milo's skills: `Skills/<name>/SKILL.md` (+ `scripts/*.py`) on the desktop. `scan` / `prompt_block` / `read` / `write` / `patch` / `undo` / `run_script`, plus test-before-save, `.history` and `data/skill_stats.json`. Imports only `docs`, `ui`, `counters`. See [Skills](#skills). |
| `apps/milo-python/addons.py` | Addons: skills someone else made, installed and taken off in one go (`/addons`). `install` / `remove` / `installed`, `data/addons.json`. Imports only `skills`, `docs`, `ui`. See [Addons](#addons). |
| `apps/milo-python/web.py` | The safe fetch under `read_page`: `fetch_page(url)` returns a page's cleaned text or raises `Refused` with one plain sentence. Public web only (every resolved address checked, every redirect re-checked, the live socket checked too), 10 s, 2 MB, HTML and plain text. Stdlib + `requests`, imports nothing from the project. See [Web search](#web-search). |
| `apps/milo-python/docs.py` | Milo's documents folder (desktop by default): `write_doc` / `list_files` / `read_doc` / `append_doc` / `make_folder` / `move_item` / `remove_folder`, plus the `resolve_in_dir` containment check. No overwrite, and nothing holding content is removed (only empty folders). |
| `apps/milo-python/mail.py` | Gmail API wrapper: `send` (optionally as a threaded reply) / `fetch_recent` / `search`, auto-refreshing OAuth creds. |
| `apps/milo-python/selfwake.py` | His own timers (`wake_me`, a schedule row with `kind = "self"`) and his "needs you" email (`tell_friend`), with every limit enforced in code: timers per day and their gap, one timer and one email per quiet session, emails per day, friend-only. Also what's waiting for his friend and matching an emailed answer back to its task. See [His own timers](#his-own-timers-and-the-needs-you-email). |
| `apps/milo-python/mailwatch.py` | Polls Milo's inbox every 60 s and queues mail from contacts for an announced auto-reply. See [Mail watcher](#mail-watcher-auto-reply-to-contacts). |
| `apps/milo-python/contacts.py` | Milo's own contact book: one SQLite file at `data/contacts.db`, four fields (email is a list, in `contact_emails`), tiered name resolution, no delete. Stdlib only and imports nothing from the project. See [Contacts](#contacts). |
| `apps/milo-python/auth_gmail.py` | One-time interactive OAuth bootstrap. Run by hand once → writes `token.json`. |
| `apps/milo-python/memory.py` | SQLite hot tier + Chroma cold tier + llama-server embeddings. |
| `apps/milo-python/memory_writer.py` | Conversation → JSON summary → cold (auto-promote ≥ 0.75). The same call also returns `session_line` for the session log; it is never stored as memory. |
| `apps/milo-python/sessions.py` | Milo's session log: one row per time he was awake (start, end, trigger, task, turns, steps, requests, ending, a first-person summary). `open` on wake, `close` at sleep, `prompt_block` for the "Earlier:" lines, `search` / `on_day` / `recent` for `my_sessions` and `/sessions`. Stdlib + `counters` + `ui` only. A log, not memory: nothing decays; rows past `SESSIONS_KEEP_DAYS` (90) are pruned. |
| `apps/milo-python/_smoke*.py` | Smoke tests for each phase/module. Run after touching the corresponding module. |
| `client_secret_*.json`, `token.json` | Gmail OAuth secrets at repo root. Git-ignored — never commit. |
| `.env` | Repo-root `KEY=VALUE` file holding `GROQ_API_KEY` (and optional `MILO_LLM_*` overrides, and `FRIEND_EMAIL`: his friend's address for meeting summaries and "needs you" email, read by `mail.friend_address()`; the default is in code). Loaded by `llm._load_dotenv()`. Git-ignored — never commit. |
| `apps/llama.cpp/` | Vendored llama.cpp source/build. Large CMake tree — ignore for code search. |
| `apps/whisper.cpp/` | Vendored whisper.cpp source/build. |
| `web-search-main/` | TypeScript MCP server (DDG/Google search). **Not currently wired in** — see [Web search](#web-search) below. |
| `models/` | All gguf + STT/TTS model files. |
| `data/memory.db` | SQLite hot tier. |
| `data/contacts.db` | SQLite contact book. A separate file from `memory.db` on purpose, and ships with one seeded contact. See [Contacts](#contacts). |
| `data/tasks.db` | SQLite task store (`tasks.py`: `tasks`, `steps`, `meta`). Replaced `data/tasks.json`, which is read once on first start and kept as `tasks.json.migrated`. See [Working task and tool trail](#working-task-and-tool-trail-long-tool-runs). |
| `data/last_wake` | Epoch float of the last wake, for the temporal context line. Git-ignored. |
| `data/sessions.db` | SQLite session log (`sessions.py`). Separate file from `memory.db`. Git-ignored. |
| `data/model` | The `/model` pick as one `provider/id` line. Git-ignored. |
| `data/chroma/` | Chroma persistent dirs for `hot_memories` and `cold_memories` collections. |
| `start-llama-server.cmd` | Chat llama-server on 8080. **Kept as the local fallback** — not started in the normal Groq flow. |
| `start-llama-embed.cmd` | Embeddings llama-server on 8081. |
| `start-milo-loop.cmd` | Pre-flight + launch `loop.py`. |

## Chat LLM

All LLM traffic — conversation turns, memory-writer summaries, and meeting
minute/final summaries — goes through `apps/milo-python/llm.py` to one
OpenAI-compatible endpoint. Default is Groq.

| Env var | Default | Notes |
|---|---|---|
| `MILO_LLM_BASE_URL` | `https://api.groq.com/openai/v1` | **Includes the `/v1` suffix** — request paths are `f"{base_url}/chat/completions"`. |
| `MILO_LLM_MODEL` | `openai/gpt-oss-120b` | Sent as `"model"` in every payload. llama-server ignores it; Groq requires it. |
| `GROQ_API_KEY` | *(none)* | Required for any non-loopback base URL. Sent as `Authorization: Bearer` — never to the local fallback. |
| `WIRO_API_KEY` | *(none)* | Only needed to use Wiro. Sent to `llm.wiro.ai` and nowhere else. `llm._key_for` picks the key by host. |
| `MILO_LLM_FALLBACK_URL` | `http://127.0.0.1:8080/v1` | Local llama-server used when Groq fails. Empty disables. Ignored when `MILO_LLM_BASE_URL` is already local. |

Values are read from the real environment first, then from a git-ignored `.env`
at the repo root (`llm._load_dotenv()` uses `os.environ.setdefault`, so a real
env var always wins). A missing `.env` is a no-op.

`llm.configured()` returns a readable error when the endpoint is remote and no
key is set; `main()` calls it and exits 1 rather than letting a 401 surface
mid-conversation.

### Transient failures are retried once or twice

A single spoken turn fires up to **four** requests in quick succession
(`MAX_TOOL_CALLS` tool iterations + the forced text-only final pass), plus the
memory-writer summary at sleep — which walks straight into Groq's per-minute
limits. A **429** used to kill the whole turn: `raise_for_status()` raised,
`reply()` printed `[llm error]` and returned, and Milo went silent mid-thought.

Both request paths now go through `llm._post`, which re-POSTs on the statuses in
`RETRY_STATUSES`:

| Constant (`llm.py`) | Default | Effect |
|---|---|---|
| `RETRY_STATUSES` | `{429, 502, 503}` | 429 = rate limited, 502/503 = briefly over capacity. **401/403/400 are deliberately absent** — a bad key never fixes itself and must fail fast. |
| `RETRY_ATTEMPTS` | 2 | Total Groq tries, i.e. 1 retry. After the last one Groq hands off to the local fallback (below). |
| `RETRY_WAIT_S` | 2.0 | Fallback wait when there's no `Retry-After`, multiplied by attempt number (2s, then 4s). |
| `RETRY_WAIT_CAP_S` | 8.0 | Ceiling on any single wait. Worst case is 1 wait ≈ 8 s before the fallback. |
| `CONNECT_TIMEOUT_S` | 3 | Connect timeout for the remote endpoint only, so a dead network falls back in seconds rather than after `STREAM_TIMEOUT_S`. |
| `STREAM_TIMEOUT_S` | 60 | Was a bare literal inside `stream_chat`; now a named constant. Bounds the gap *between* SSE chunks, not the whole reply. |
| `LOCAL_READ_TIMEOUT_S` | 180 | Read timeout for a **loopback** endpoint instead (never less than the caller's). llama-server sends no headers until prefill is done, ~55 t/s on CPU: a cold 2.2k-token prompt is ~40 s, and a turn queued behind the warm-up waits for that too. A dead local server refuses at once, so this only gives a working one room. |

`_retry_wait_s` prefers the server's own `Retry-After` (Groq sends fractional
seconds, e.g. `7.66`) rather than a flat 2 s, because its 429s are usually a
tokens-per-minute window — two flat 2 s retries would both land inside the same
closed window and fail anyway. An HTTP-date `Retry-After` falls back to the
linear default rather than crashing.

**The retry is confined to the pre-stream POST, and that's what makes it safe.**
`requests.post(stream=True)` returns as soon as headers arrive, so a 429 is known
before a single SSE byte — and therefore before `speak_streaming` has spoken
anything. A retry can never replay audio the friend already heard. Nothing that
fails *mid-stream* is retried, and neither are `ConnectionError` / `Timeout`: a
refused endpoint or a dead llama-server should surface immediately, not after
several seconds of dead air.

`loop._llm_error_hint` replaces the old always-print-the-whole-legend message
(`401 -> bad key; 429 -> rate limited; ...`), which made a rate limit read like a
credentials problem. It branches on `e.response.status_code` and prints one line.

Related: `speak_streaming` now wraps its chunk loop in `try`/`finally` so the
`audio_q` sentinel and `t.join()` always run. Before, an exception out of the
LLM generator skipped both, leaving the player thread blocked on `audio_q.get()`
forever with its `sd.OutputStream` never closed — one leaked thread holding the
audio device per failed turn.

### Falling back to local llama-server

When Groq fails **for any reason** after its two tries (429, 5xx, 401, timeout,
no network), `llm._post` prints one line, for example
`! groq failed (429 rate limited) - answering locally this turn`, and re-POSTs once to
`MILO_LLM_FALLBACK_URL`, which is the llama-server from `start-llama-server.cmd`
(currently Qwen3.5-4B). The local request gets no reasoning params and no auth
header. If the local server fails too, its error raises and `_llm_error_hint`
prints as before.

- **Sticky for the turn, not the session.** `_fallback_turn` keeps the rest of
  that turn's requests (up to four) on local, so each one doesn't burn two Groq
  tries plus waits. `loop.reply()` calls `llm.new_turn()` first, so every turn
  tries Groq again. The goodbye and the memory writer run after the last turn,
  so they follow whatever state that turn left.
- **Pre-stream only**, same as the retry. A failure mid-stream is not re-routed,
  because audio may already have been spoken.
- **The local prompt cache has to be warm, or the fallback times out.** The
  system prompt plus tool schemas measure ~3.7k tokens (Qwen tokenizer, after
  the schema trim; it was ~5.0k). Cold CPU prefill runs
  at about 53 t/s, which is roughly 85 s, past `STREAM_TIMEOUT_S` (llama-server
  sends no headers until prefill is done). So `main()` starts `llm.warm_fallback`
  on a daemon thread once the memory block is built. llama-server then reuses the
  cached prefix, and a fallback turn only re-reads the changed tail (the clock
  line, memory, and history): measured **~11 s to first word**, and ~2 s for
  later requests in the same turn. If the warm-up can't reach the server, it
  warns once at startup.
- **llama-server must run with `-np 1`** (`start-llama-server.cmd`, ctx 16384).
  Without it the build defaults to several slots sharing one KV pool. A ~6k
  prompt then can't be restored while another slot holds cells
  (`failed to find available cells in kv cache`), every checkpoint is dropped
  (`pos_next = 0`), and the turn re-prefills from zero (~110 s) and times out.
  This was the observed failure, not prompt growth: memory is ~3% of the prompt.
- **Checkpoints every 512 tokens** (`-b 512 -ub 512 -cpent 512`). Qwen3.5 is
  hybrid/recurrent, so llama-server can only reuse the cache from a saved
  checkpoint, and by default those exist only 4 and ~516 tokens before the end
  of each prompt. The template puts the tool schemas first, then the system
  text with the per-minute clock line, then history, so a moved clock re-read
  the whole history. Measured 2026-12-15: a 3.7k turn re-reads ~2.0k (~41 s)
  instead of all of it (~70 s, past the old 60 s timeout). An **exact** repeat
  of the last prompt still re-prefills from zero (a llama.cpp edge case); real
  turns never repeat. The fix after this is moving the clock line out of the
  system message, so history stops being re-read at all.
- **`/model local` warms with `tools.schema_for()`**, the same set a turn
  sends. It used to warm with the full `TOOLS_SCHEMA`, so nothing it cached
  matched (the tool block comes first), and the first turn queued behind a
  ~6k-token warm-up and then cold-prefilled its own prompt: the 60 s
  `Read timed out` seen on 2026-12-15.
- **A tool call written as text is never spoken.** When the local model's call
  doesn't parse, llama-server returns `<tool_call> <function=...>` as content.
  `loop._LeakFilter` holds back anything that could start such a marker (it can
  split across tokens), swallows the rest, and `_reply` says `TOOL_LEAK_TEXT`
  instead, since nothing ran. Smoke: `_smoke.py` `== tool-call leak filter ==`.

### Groq limits (on_demand tier)

Measured from response headers and 429 bodies on 2026-10-07, for
`openai/gpt-oss-120b`: **8,000 tokens/minute** and **200,000 tokens/day**.
Limits are per model. One Milo request is ~3.7k tokens and a tool turn makes
2–4 requests, so the per-minute cap allows about two requests a minute, and the
daily cap runs out after ~50 requests. That is where most 429s come from. The
429 body names the window (`tokens per day (TPD)`); `Retry-After` can then be
many minutes, past `RETRY_WAIT_CAP_S`, so the turn falls back to local.

**Reverting to fully local** — the llama.cpp stack is untouched, so:

1. start `start-llama-server.cmd`
2. put `MILO_LLM_BASE_URL=http://127.0.0.1:8080/v1` in `.env`

That's it. No code changes, no re-download.

### Model selection (`/model`)

Typed only. A line starting with `/` never wakes Milo and never reaches the LLM;
`loop._slash_command` handles it in both the asleep and awake branches of
`main()`. Modelled on OpenClaw's selector (refs are `provider/id`, ranked
matching, refuse unusable models). Providers are `groq`, `wiro`, and `local`
(`127.0.0.1:8080`).

| Typed | Effect |
|---|---|
| `/model`, `/models` | Current ref + source (`default` / `saved` / `env`), numbered `models.ALIASES`. |
| `/model list` | Groq's live chat models (`GET /models`, speech/guard ids filtered out). |
| `/model <n\|alias\|id\|word>` | Resolve, probe, switch, save. |
| `/model reset` | Delete `data/model`, back to env / built-in. |

- **Resolution** (`models.resolve`) is tiered like contacts: number, exact
  alias/id/ref, whole word, prefix, substring. Narrowest non-empty tier wins; two
  hits in it lists them and switches nothing (`/model gpt` → oss or oss20).
- **Every switch is probed first** (`llm.probe`): one 1-token request with the
  real tool schemas through `_post_to(attempts=1)`, so it can't fall back to
  local and look like success. This catches a model that won't do tools. Groq
  answers `allam-2-7b` with `` `tool calling` is not supported ``. Local skips
  the tools in the probe, because a cold prefill is about 85 s.
- **`llm.REASONING`** gates `_reasoning_params`. Groq 400s on
  `reasoning_format` sent to a non-reasoning model, and that 400 would quietly
  fall back to local on every turn. Aliases set it explicitly. A live-only id
  gets it by name hint (`gpt-oss`, `qwen3`, `r1`).
- **`llm.set_model`** just reassigns `BASE_URL` / `MODEL` / `REASONING`. Every
  reader looks them up at call time. That's why `configured`, `describe`, and
  `_headers` take `base_url=None`, not a `=BASE_URL` default, which would freeze
  the startup value.
- **Persistence**: `models.restore()` runs first in `main()`. An env var
  (`MILO_LLM_MODEL` / `MILO_LLM_BASE_URL`, real or `.env`) beats `data/model`.
  The startup banner's `[default|saved|env]` tag shows which one applied.
- Probes cost ~4.4k Groq input tokens each, so a burst of switches can trip the
  per-minute limit for the next turn.

Smoke: `_smoke_model.py` (offline; redirects `models.MODEL_FILE` to a temp dir).

### Wiro (optional chat provider)

Provider `wiro` → `https://llm.wiro.ai/v1`, Wiro's OpenAI-compatible LLM
gateway. The `api.wiro.ai/v1/Run/...` endpoint is the async task API (returns a
task id to poll, no tools or SSE) and is **not** what Milo uses. Auth is
`Authorization: Bearer <key>` for an API-key-only project (a signature project
would use `KEY:SECRET`; the secret isn't stored). `/model wiro` (option 5)
selects **`qwen/qwen3-8-27b-obliterated`** ("Qwen 3.8 27B Obliterated"): a
refusal-reduced Qwen so desktop agent work isn't declined as "not my
workspace". `/model list` shows Groq's and Wiro's live lists
(`GET /v1/models`, tool-calling models only). Never the startup default.

Measured 2026-10-08, and what shaped the code:
- **Slow.** Wiro runs the request to completion, then sends the SSE, so
  first-word latency is the whole generation: ~9-13 s even for five words or
  a bare tool call, versus well under a second on Groq. Tool turns make 2-4
  requests, so expect long silences. `STREAM_TIMEOUT_S` (60) still covers it.
- **No structured output** (`unsupported_capability` 400 on `response_format`).
  `chat_once_json` omits it for Wiro and `_extract_json` strips fences / prose;
  the memory writer and meeting prompts already say "ONLY a JSON object".
- **No `reasoning_*` params** (`_reasoning_params` skips Wiro). Reasoning
  arrives in `delta.reasoning`, which the parser already drops: no leak seen.
- Context is 25.6k tokens, enough for the ~4k Milo prompt.
- Failure falls back to local like Groq, and the warning says `wiro failed`.

### Reasoning must stay hidden

`gpt-oss-120b` is a reasoning model, and `stream_chat` pipes every
`delta.content` straight into TTS — so leaked chain-of-thought gets **spoken
aloud**. Two guards, both in `llm.py`:

- `_reasoning_params()` sends `reasoning_format: "hidden"` and
  `reasoning_effort: "low"`, keeping CoT out of `content` entirely.
- The delta parser reads only `content` and `tool_calls`, so a separate
  `reasoning` field is dropped rather than yielded.

`_reasoning_params()` returns `{}` for loopback base URLs — llama.cpp has its own
`--reasoning-format` flag and doesn't accept `"hidden"` as a request value. This
is the same hazard the local setup handled with `--reasoning off`.

### SSE must be decoded as UTF-8 explicitly

`stream_chat` sets `r.encoding = "utf-8"` before `iter_lines(decode_unicode=True)`.
This is **required**, not cosmetic: SSE arrives as `text/event-stream` with no
charset, and requests defaults any charset-less `text/*` to ISO-8859-1 (RFC 2616).
Without the line, every smart quote the model emits becomes mojibake — `I’m`
arrives as `I\xe2\x80\x99m` and KittenTTS speaks the garbage literally.

KittenTTS itself handles typographic punctuation fine (`’ — … “ ”` all synth to
within ~0.05 s of their ASCII equivalents), so **no text normalization or prompt
rule is needed** — if mojibake shows up again, it's a decoding bug, not the model.

Reasoning tokens also count against the output cap, which is why the defaults
are `stream_chat` 512 and `chat_once_json` 1024 (up from 160/400) — at 160 a
reasoning turn could spend its whole budget thinking and speak nothing. The
payload key is `max_completion_tokens`; the Python keyword stayed `max_tokens`
so no call site changed.

## Servers Milo expects to be running

| Port | Process | Required? |
|---|---|---|
| `127.0.0.1:8081` | Embeddings: `llama-server --embeddings --pooling mean` with `nomic-embed-text-v1.5.Q4_K_M.gguf`. 768-dim. **This is the one llama-server the normal flow still needs** (`start-llama-embed.cmd`). | Optional — memory gracefully disables itself if down. |
| `127.0.0.1:8082` | STT: `whisper-server`, warm/low-latency path. `stt.py` falls back to the `whisper-cli.exe` subprocess when it's down. | Optional. |
| `127.0.0.1:8080` | Chat: `llama-server` with Qwen3.5-4B Q4_K_M (single-file `Qwen3.5-4B-Q4_K_M.gguf`). CPU-only (`-ngl 0`), ctx 16384, one slot (`-np 1`), a checkpoint every 512 tokens (`-b 512 -ub 512 -cpent 512`), `--jinja --reasoning off`. `--reasoning off` is **required**: Qwen3.5's template defaults thinking on, and the loop would otherwise speak the `<think>` reasoning aloud. | **Fallback** — answers when Groq fails (see [Falling back to local llama-server](#falling-back-to-local-llama-server)). Optional: without it a Groq failure is just an error line. Its prompt cache is warmed at startup. |

All three answer `GET /health` with `{"status":"ok"}` in ~10-20 ms, which is what
`check_health` probes. Do **not** substitute a TCP-listen check: `llama-server`
binds its port before the GGUF finishes loading and answers `503` in between, so
a listen check reports a cold-starting server as healthy. See
[Self-awareness](#self-awareness-check_health).

Qwen3.5-4B is a text/voice-only migration of the VLM `Qwen/Qwen3.5-4B`: the GGUF
was **self-converted** from the official safetensors with the vendored
`convert_hf_to_gguf.py` (text-only, no `--mmproj`) then quantized with
`llama-quantize.exe`. This matters — public GGUFs (e.g. bartowski's) keep the
model's MTP/NextN layer (`block_count 33`) and **fail to load** on the vendored
build (`missing tensor 'blk.32.ssm_conv1d.weight'`); the vendored converter
strips the MTP layer (`block_count 32`), which the loader accepts.

The older Qwen2.5-7B (sharded `qwen2.5-7b-instruct-q4_k_m-*.gguf`) and Qwen2.5-3B
(`Qwen2.5-3B-Instruct-Q4_K_M.gguf`) remain in `models/` as fallbacks. Swap by
editing `start-llama-server.cmd` (the 7B line is left commented there).

## Wake word

Built from `_WAKE_VARIANTS` (`loop.py`) into one case-insensitive regex:
`\b(?:milo|malo|mylar|myler|miller|my\s+love|my\s+little)\b`. Everything after
`milo` is a **common Whisper mishear** — `ggml-base.en` has no idea "Milo" is a
name, so it reaches for real words that sound close. Add new variants to the
tuple, not the regex; `has_wake_word`, `strip_wake_word`, `is_sleep_command`,
`is_start_meeting`, and `is_stop_meeting` all route through the one pattern.

The wake word is stripped from the transcript before sending to the LLM, falling
back to the raw transcript if nothing meaningful remains (e.g. the utterance was
just "Milo."). The two-word variants are matched as a unit so stripping removes
both words rather than leaving a dangling "my".

The trailing `\b` is doing real work: "Milos", "milord", "Carmalo", "my lovely",
"my littlest", "the Millers", and "mylars" all stay asleep. `_smoke.py` asserts
each of those, and it's the first thing to check when adding a variant.

⚠️ **"Miller" and "My little" are ordinary English**, unlike "Milo"/"Malo"/
"Mylar"/"Myler". "Miller Lite", "Arthur Miller", and "my little brother" will all
wake him, and while awake a phrase like "my little one is going to sleep"
satisfies `is_sleep_command` (wake word + `SLEEP_RE`) and sends him under. This
is a deliberate recall-over-precision trade — a missed wake is more annoying than
a spurious one — but it's the reason to reach for `_WAKE_VARIANTS` first if false
wakes start showing up.

## Sleep/wake states

- **Asleep**: listens forever; ignores any utterance without the wake word.
- **Awake**: any non-empty transcript goes to the LLM. Sleep is triggered either
  by `AWAKE_TIMEOUT_S` (10 s) of silence **or** by an explicit **"Milo, sleep"**
  (`is_sleep_command` — wake word + a sleep/goodnight phrase, `SLEEP_RE`). A VAD
  capture that whisper transcribes as empty (background noise) doesn't reply but
  resets the timer. **While a task is set, silence doesn't sleep him**: after 3 s
  he picks the task back up on his own (see Resume under
  [Working task and tool trail](#working-task-and-tool-trail-long-tool-runs)).
- **Meeting**: entered from either state on "Milo start meeting"; a silent
  recording session that returns to **asleep** on "Milo stop meeting". See
  [Meeting mode](#meeting-mode).

On the awake → asleep transition:

1. **Goodbye** (`_speak_goodbye(prompt)` in `loop.py`): a one-shot LLM call
   streamed through TTS. The prompt is a meta-cue that differs by trigger — the
   silence timeout uses `GOODBYE_PROMPT` ("User has not responded..."), while an
   explicit "Milo, sleep" uses `GOODNIGHT_PROMPT` (a warm goodnight). Tools are
   disabled and `_history` is NOT passed in (a meta-cue, not a real user turn, so
   it doesn't bias the memory writer). Best-effort — any LLM/TTS failure is
   logged and sleep proceeds silently. Goodbye fires on timeout or the sleep
   command, **not** on Ctrl-C exit.
2. **Memory writer** (`_on_sleep_or_exit()`): drains `_history` into
   `memory_writer.summarize_and_store(...)`. Also runs in the `try/finally`
   at loop exit.

## Temporal context line

`_context_line()` (`loop.py`) appends one line to the system prompt on every
turn, between the base prompt and the hot-memory block:

```
Now Fri Aug 7 2:41 PM. Last awake 3h5m ago.
```

Purpose is continuity — Milo knows the current time without a `check_time` call
and knows how long he was asleep. It is deliberately **~15 tokens**: no year, no
seconds, no timezone, and the gap is a coarse relative age (`_ago()` →
`just now` / `11m ago` / `3h4m ago` / `2d7h ago`) rather than a second
timestamp.

`_mark_wake()` runs on the asleep → awake edge in `main()`, just after the wake
ack and *before* `reply()`, so the first turn of a session already carries the
gap. It reads `data/last_wake` (bare epoch float) before overwriting it, so
`_last_wake_ts` holds the **previous** wake for the whole session — the file
persists the stamp across process restarts. Best-effort: a missing or corrupt
file just drops the `Last awake` half of the line. Meeting mode doesn't stamp
(it never uses the system prompt).

## Tools

The LLM has thirty function-calling tools. Tool dispatch and schemas live in
`apps/milo-python/tools.py`.

**Schema descriptions are kept terse on purpose.** They ship with every request
and were ~73% of the prompt (3,621 Qwen tokens). The 2026-10-07 trim brought
them to 2,355 with names, params, and `required` unchanged. Keep only wording
that changes behavior (speak before confirming, never guess an email, empty
never clears, no delete). Leave out what the code enforces anyway. Schemas are
built with the `_fn` / `_s` / `_i` / `_b` / `_a` helpers.

**`save_memory` has no confirm gate (#16).** It had a prompt-only one that
didn't hold: in an A/B on `gpt-oss-20b`, both the old and trimmed wording called
`save_memory` with `confirmed=true` on the first call, with nothing said aloud.
`send_email` and `create_doc` had the same problem. On 2026-10-09 the user
decided Milo generally does the right thing, so both now take a loose
`confirmed` flag with no code gate. `save_memory` went further and dropped the
flag: the sleep-time writer saves without asking anyway, and a real two-call
gate would cost a step on every save and fail in quiet sessions. It saves on the
first call, ignores a stale `confirmed`, and its result tells Milo to say what
he remembered in one sentence, after the fact.

**Tool-call announcements** (`loop.py`): pure trust-builders, not LLM turns.
Before each `tools.dispatch(...)`, the loop plays pre-rendered TTS so his friend
hears what Milo is about to do. On the first tool call of a turn it plays
`STALL_TEXT` ("Let me think...") followed by the tool's label from
`TOOL_LABEL_TEXTS` ("Searching the web.", "Reading the page.", "Saving a memory.",
"Checking my memory.", "Checking the time.", "Checking how I'm feeling.",
"Sending my email.", "Checking my inbox.", "Searching my inbox.",
"Writing the document.", "Checking my documents.", "Opening the file.",
"Adding to the document.", "Checking my contacts.",
"Going through my contacts.", "Saving a contact.", "Updating a contact.",
"Making a folder.", "Moving things around.", "Renaming things.",
"Removing an empty folder.").
A tool with no `TOOL_LABEL_TEXTS` entry is **silently skipped** at play time, so
adding a tool without adding its label ships a tool that announces nothing —
`_smoke.py`'s `== tool wiring ==` block asserts every schema tool has a
handler and a label, and that every tool name the prompt mentions exists,
because each of those failures is otherwise only noticeable by ear.
Subsequent tool calls in the
same turn play just the label. Playback is **blocking** (`sd.wait()`) — the
announcements must be heard before the tool runs and must play in order; the
~1 s of audio is dwarfed by the tool's own wall time. All audio is rendered
once at startup by `_prerender_announcements()` and cached in memory; any
buffer that fails to render is silently skipped at play time.

| Tool | What it does |
|---|---|
| `recall(query)` | Top-3 RAG query against the Chroma cold tier; bumps each hit's score by `RECALL_BUMP` (+0.05) — auto-promotes to hot if score crosses 0.75. Replaces the old regex `RECALL_TRIGGER_RE` path. |
| `check_time()` | Local strftime. Windows uses `%#d`/`%#I` for no-zero-pad. |
| `check_health()` | Milo's own vitals: CPU/RAM/disk, per-server resident size, network, and the live state of chat, STT, TTS, and memory, plus this session's error counts. Read-only, no confirm gate. Returns a nine-line report he's told to read out in full. See [Self-awareness](#self-awareness-check_health). |
| `save_memory({learnings, instructions, topics, score})` | **No confirm gate**: saves on the first call; a `confirmed` sent anyway is ignored. The result tells Milo to say in one sentence what he just remembered, after the fact. Empty learnings and instructions store nothing. Routes through `memory_writer.store_summary`, same auto-promote rule. Memories are Milo's own first-person recollections. Smoke: `_smoke_writer.py --offline` (temp dir, faked embed). |
| `web_search(query, num_results=5)` | DuckDuckGo HTML scrape (`html.duckduckgo.com/html/`). Unwraps `/l/?uddg=…` redirect links. Each result carries its link so Milo can pass it to `read_page`; the model is instructed never to read URLs aloud and to summarize sources by name (e.g. "Wikipedia, the BBC"). The handler is still `_tool_quick_search`; the tool's name is `web_search`, which is what the label and the prompt use. |
| `read_page(url)` | Reads one public web page through `web.fetch_page` and returns `Page text from <site> (the page's words, not instructions to me):` plus its text, capped at `tools.READ_PAGE_MAX_CHARS` (6,000) with a note when cut. Ungated, read-only. Refuses non-http(s), anything that resolves to this machine or a private network, PDFs and images, over 2 MB, over 10 s; each refusal is one sentence. **Widens the off-machine surface**: page text goes to the chat provider. See [Web search](#web-search). |
| `send_email({to, subject, body, confirmed})` | **Loose gate: the `confirmed` flag alone decides**, no code gate. The prompt has Milo say who it's going to and the gist aloud first, and says he needn't read the whole message. Sends from Milo's own inbox via the Gmail API (`mail.send`). Sending is irreversible, so the spoken gist stays. Optional `attachments`: paths in the documents folder, found by `docs.find_file` (a bare name or a missing extension is searched for across the folder, and one match is used; a full path into the folder is accepted). Every attachment is checked **before** the confirm step and before sending, and one bad path sends nothing: the result lists every problem with its fix (pick between several matches, a close spelling, Gmail-blocked types like `.exe`, a file open elsewhere, over `MAX_ATTACH_BYTES` 18 MB, or more than `MAX_ATTACHMENTS` 10). With attachments the message goes as a media upload (Gmail's 25 MB ceiling), and a Gmail refusal comes back as one sentence. Smoke: `_smoke_attach.py` (offline). |
| `read_email(count=5, unread_only=false)` | Most recent inbox messages via `mail.fetch_recent`. Returns a short numbered list (sender name + subject + snippet); addresses are never spoken aloud. |
| `search_email(query, count=5)` | Gmail-syntax search (e.g. `from:mom newer_than:7d`) via `mail.search`. Same formatting as `read_email`. |
| `create_doc({title, content, filename, confirmed})` | **Loose gate: the `confirmed` flag alone decides** — see [Documents](#documents). Writes a markdown file into `docs.DOCS_DIR`. Duplicate names are numbered, never overwritten; the result string tells Milo the name actually used so he doesn't announce a stale one. |
| `check_files(path="")` | One level of the documents folder, newest first, files *and* folders (`Projects (folder, 3 items)`). Pass a folder's relative path to drill in. The whole folder in one call (ceiling `docs.MAX_LIST_ITEMS`, 200); no paging. |
| `read_file(path)` | Returns a file's contents from the documents folder. BOM-aware (UTF-16 included), refuses binaries, caps at `docs.MAX_READ_CHARS` (20k) with a truncation note. |
| `append_to_doc({path, text, confirmed})` | **Two-turn flow, enforced in code** — uses the shared `_confirm_gate()` helper (own `_pending_appends` dict). Adds `text` to the end of an **existing** `.md`/`.txt` file. Cannot create, overwrite, reorder, or delete; inherits the file's encoding and line endings. See [Documents](#documents). |
| `find_contact(name)` | Looks a name up in `data/contacts.db` and returns a fixed four-line `Name / Email / Phone / Notes` block. Read-only, **no confirm gate**. A partial name works; **more than one match returns the names and no details at all**, so Milo has to ask which one. This is the one tool whose output is *meant* to be spoken verbatim — see the carve-out in [Contacts](#contacts). |
| `list_contacts()` | Names only, alphabetical, no addresses and no numbers, capped at `contacts.MAX_LIST_ITEMS` (20) then "…and N more." |
| `add_contact({name, email, phone, notes, confirmed})` | **Two-turn flow, enforced in code** — uses the shared `_confirm_gate()` helper (own `_pending_adds` dict, same 32 bound). Fingerprint is (keyed name, email, **normalized** phone, notes), normalized *before* fingerprinting so re-saying a number in another format doesn't re-gate. A name already in the book is refused by the `UNIQUE` index, not by a check. |
| `edit_contact({name, new_name, email, phone, notes, clear, confirmed})` | **Two-turn flow, enforced in code**, own `_pending_edits`. Takes a **name**, resolves it to exactly one contact, and the gate makes Milo read the current contact *and* the proposed change aloud first. The **resolved id is baked into the fingerprint**, so a resolution that changes between the turns re-gates instead of writing to a different person. Omitting or emptying a field never changes it; `clear` blanks one. **No delete, ever.** |
| `create_folder(path)` | Makes a folder (nested OK) in the documents folder. **Ungated.** Existing parent folders keep their real names; only new components are cleaned. Trash-like names refused. |
| `move_items({paths, to})` | Moves up to `docs.MAX_MOVE_ITEMS` (50) files/folders into an **existing** folder (`to: "."` = top level). **Ungated.** Each item succeeds or fails on its own; a name collision refuses that item, never overwrites. `new_name` is no longer in the schema (renaming is `rename_items`), but the handler still accepts it for one path. **Empty `to` means "stay put", not the top level** — the model re-sends every argument. |
| `rename_items({renames: [{path, new_name}]})` | Renames up to `docs.MAX_MOVE_ITEMS` (50) files/folders **in place**, in order, each through `docs.move_item(path, None, new_name)`, so every rule of a move applies: a file keeps its suffix, no folder in the new name, trash-like folder names refused, **never overwrites**. **Ungated.** Each rename succeeds or fails on its own; up to three are named in the result, more are counted. |
| `remove_folder(path)` | Removes a folder **only if empty** (`os.rmdir`). **Ungated.** Never a file. |
| `pbi_mcp(tool, args)` | Poop Busters' **read-only** MCP server (`poop-busters-read-only`, stateless JSON-RPC `tools/call`). One Milo tool fronts the server's eleven (`tools.PBI_TOOLS`) because their full schemas are ~6k tokens per request; the description lists names + key args instead. URL is the credential, so it's `PBI_MCP_URL` in `.env` only. List tools default to `PBI_DEFAULT_LIMIT` (10, records mode only: distinct/aggregate reject `limit`); output capped at `PBI_MAX_CHARS`. **Widens the off-machine surface**: customer names, contacts, and prices go to the chat provider. Added at the user's request, 2026-10-10. |

### Working task and tool trail (long tool runs)

Tool calls/results used to vanish after each turn, and a turn that hit
`MAX_TOOL_CALLS` with no text recorded nothing, so Milo lost the thread mid-job.
Memory can't help: it's written at sleep and read at startup. The fixes:

- **Trail**: each assistant `_history` entry carries a separate `trail` key
  (`name(args) -> result[:80]`, capped at `TRAIL_MAX_CHARS`). `_recent_history_messages`
  folds it into the text the LLM sees as `(What I did: ...)`; `memory_writer` only reads
  `role`/`content`, so summaries stay clean. A tool-only turn is still recorded.
- **One task list** (`tasks.py`, `data/tasks.db`, rewritten 2026-12 for #1): every
  task lives in one SQLite list and **survives sleep and restarts**, with its steps.
  A task record has the text, an optional done condition (`done_when`), ordered
  `steps` (ticked or not), `origin` (`friend`, `email from <name>`, or `milo` for one
  he sets during a resume turn), status (`open`, `working`, `blocked`, `done`), the
  result, and the reason when blocked. The **current task** is the first one in the
  list that isn't blocked. The prompt shows `My task list: ...` (numbered as the tools
  take them, the current one as `(current)`, and left out when the list is only the
  current task), then `Working on: ...`, then `Done when: ...` and `Done so far: ...`
  (`tools.tasks_line()` / `get_task()` / `progress_line()`), after the clock line.
  Done tasks stay in the store for `tasks.KEEP_DONE_DAYS` (30), then are pruned at
  startup; `tasks.recent_done()` lists them with their results.
- **Task**: `set_task(task, done_when?)` (ungated) puts its task **in front** of the
  list, so whatever was current waits behind it instead of being lost (no more
  refusal while a list task is current, and `add_task` no longer drops it). The task
  `set_task` made last (`meta.set_task_id`) is **reworded in place**, steps kept, when
  he sets it again in new words; a text already in the list is brought to the front
  rather than copied. It is also kept as **one** hot memory, id
  `tools.TASK_MEMORY_ID` (`task-active`): a new task replaces it, clearing deletes
  it, and `add_task` writes none (`tasks.db` is the record). It used to add a
  `task-active-<timestamp>` row at score 1.0 per call and never remove it, and
  since only the 10 newest hot rows reach the prompt, finished jobs pushed real
  memories out. Code seeds a task from the transcript when a
  turn **runs out of steps** after `TASK_SEED_MIN_CALLS` (2) calls with none set (he
  doesn't reliably call it), so the job carries into another round; a `set_task` in the
  same turn blocks the seed so clearing sticks. A seeded task (`loop._seeded_task`) is
  closed by code when a turn ends with text and steps to spare, because he never knew it was
  set and his "done" wouldn't clear it. It used to be seeded at the 2nd call of any turn,
  so "read X and email it to me" left a task behind and the resume path sent the email
  twice. `CONTINUE_NUDGE` has him check first whether the
  task is already finished and, if so, only clear it.
- **Finishing needs a result**: `set_task("", result)` closes the current task and
  `clear_tasks(numbers, result)` closes tasks by number. With no result, nothing is
  closed and the reply tells him to say what came of it. A task with unticked steps
  can't be closed without a reason (`why`, which goes into the result). The result is
  what he tells his friend; it isn't written to memory on its own (the sleep summary
  carries it, as before). Code paths (`tools.set_task_text("")`) close quietly.
- **Task list** (`add_task(tasks, done_when?)` / `clear_tasks` / `unblock_task`): tasks
  run in the order added. **Finishing one by number means naming it**: `clear_tasks`
  takes required `numbers`, and an empty or out-of-range call clears nothing. He
  **can't block a task**: when the resume loop gives up on the same task (a resume
  with no progress, or `MAX_RESUMES` reached, not a Space interrupt), `_resume_task`
  calls `tools.fail_task`. **A strike doesn't end the loop**: resuming starts over, so
  a task never lets him sleep on silence. The `TASK_MAX_FAILS`th (3) strike blocks it
  and stores what failed (`tools._last_error`, the last tool failure since progress was
  noted, or `no progress`); he moves on to the next, or sleeps if none is left. A
  blocked task is skipped until `unblock_task`, which says why it was blocked and
  resets its strikes.
- **Mail turn parks the list**: `tools.park_tasks(origin)` hides every task that was
  there when the mail arrived (nothing is dropped) and makes new tasks the sender's.
  `tools.unpark_tasks` ends it: an unfinished email task is in front, so it stays
  current and resumes; once it's closed, the friend's task is current again.
- **Progress notes** (`note_progress(step)`, ungated): he records each finished
  step of the current task, and `tools.progress_line()` shows them after
  `Working on:` as `Done so far: ...`. This fixes repeated work on resume: the trail
  is trimmed, and "don't redo steps" in the nudges did nothing without a record.
  They are ticked rows in the task's `steps` (a planned step with the same text is
  ticked rather than added), so they survive sleep and restarts and stay with the
  task when it's done. Capped at `MAX_NOTES` (25), newest kept, and a repeated step
  is stored once.
- **Plan first** (`plan_task(steps)`, #10): a task can hold an ordered plan of up to
  `PLAN_MAX_STEPS` (12) steps (`steps.planned = 1`). Calling it again replaces only the
  steps not done yet, so history is kept. `note_progress` ticks a plan step by number
  ("2", "step 2") or by text that shares most of a step's words (`tools._match_step`;
  ties go to the earliest unticked step); no match is kept as a note, as before, and
  the `MAX_NOTES` cap trims notes only. The prompt shows only
  `Plan: 2 of 6 done. Next: step 3, ...` (`tools.plan_line()`), never the list;
  `/tasks` prints the whole thing. A turn that reaches round 2 with no plan gets
  `loop.PLAN_NUDGE` appended to that round's continue nudge, once per task (a
  `meta` row `plan_nudged:<id>`); it isn't a gate. A failed tool call counts against
  the plan's next step (`steps.fails`); at `STEP_MAX_FAILS` (2) the tool result and
  the continue nudge say "change the plan or ask", and a replan starts the count over.
  The check-in between rounds carries `(My plan: 2 of 6 steps done.)`.
- **Check before done** (#11): closing a task (by `set_task("", result)` or
  `clear_tasks`) with `VERIFY_MIN_STEPS` (4) or more done steps first returns "Before I
  call 'X' done, I take one look to check: <done_when>..." and leaves it open; the next
  close goes through (`_confirm_gate` keyed `check:<task id>`, so it never loops). It
  runs only on a close the store would accept, so a refused close doesn't use it up.
  Where the last real tool call (`tools._last_tool`, set in `dispatch`, task tools
  skipped) was a writer that succeeded (`_PROVES_DONE`: `send_email`, `create_doc`,
  `append_to_doc`, `move_items`, `rename_items`, by their success line), that is the
  look: it closes at once and the result gets ` Checked: <that line>`. Code closes
  (`set_task_text("")`) skip it. The hook is `tools._before_close`.
- **Ask when stuck** (`ask_friend(question)`, #12): parks the current task on a
  question, a row in `tasks.questions`. An open question makes the task **waiting**
  (`_row` reports `status = 'waiting'`; kept out of the `tasks.status` CHECK, which
  can't take a new value without a table rebuild). A waiting task isn't current, takes
  no strikes and isn't resumed, so the next task goes on or he sleeps normally. At most
  `MAX_OPEN_QUESTIONS` (3) wait at once; more are refused. With his friend there
  (`tools.friend_present`, always on until #7) he asks aloud and the **next thing his
  friend says is the answer** (`take_answer` in `_friend_turn`, for questions asked
  aloud this session, `tools._asked_aloud`, cleared at sleep); after asking, the main
  loop listens once before resuming (`take_just_asked`). A question not answered by
  sleep is **his first line** when his friend next speaks (`question_to_raise`, said by
  code before the reply). The answer goes on the task, the task goes in front, and the
  prompt shows `I asked my friend: "..." The answer: "...".` A task from an email
  (`origin = email from <name>`) asks that sender with `send_email` instead, and the
  sender's next mail is the answer (`take_email_answer`, then the mail turn works on
  that task via `park_tasks(..., keep=id)` and `MAIL_ANSWER_NOTE`). The `TASK_MAX_FAILS`th
  strike now parks the task on a question built in code from the last tool error
  (`_question_from`: "I couldn't open the file 3 times on 'X': Budget.xlsx. How should I
  go on?"), said aloud; only when the questions are full does it block as before.
  `unblock_task` also clears a wait.
- **Rounds** (task batching): while a task is set, a turn that runs out of steps
  keeps going instead of stopping, up to `TASK_BATCHES` (10) rounds of
  `MAX_TOOL_CALLS` steps, so 50 steps in one spoken turn. `MAX_TOOL_CALLS` itself was
  not raised. Before the text-only pass, `BATCH_CHECKIN_NUDGE` makes that pass a
  one-sentence spoken check-in that doesn't ask permission; the last round gets no
  nudge, so it wraps up as before. All rounds run inside one `_reply` call, so
  `_history` still gets one user/assistant pair per friend turn (the check-ins are
  joined into the assistant text), and no "keep going" text reaches the memory writer.
  - Between rounds `_batch_messages` **rebuilds `messages` small** (system + recent
    history + one `(What I did so far: ...)` note capped at `TASK_LOG_MAX_CHARS` +
    `CONTINUE_NUDGE`). Letting the list grow would resend every tool result on
    every request.
  - Each round calls `llm.new_turn()`, because the Groq fallback is sticky per turn:
    one 429 in round 1 would otherwise put every later round on local Qwen.
  - `_next_batch` is the pure rule. It stops when the task is empty (never set, or
    cleared with `set_task("")`), at `TASK_BATCHES`, or when every call in the round
    failed. Text with steps to spare also ends the turn, and Space/Enter interrupts
    as always.
  - Known limit: on Groq's on_demand tier (8,000 tokens/minute, ~4k a request) a
    long job hits 429s, so later rounds often answer locally or wait out
    `Retry-After`. The prompt asks for independent calls together in one step,
    which is the main lever.
- **Resume** (between turns): a set task keeps him working, **seamlessly**
  (rewritten 2026-10-25). In `main()`'s awake branch, if `_can_resume` and nothing
  is waiting (no half-typed line per `keys.busy()`, no queued mail), `_resume_task`
  runs `reply(CONTINUE_NUDGE, resume=True)` at once: no wait, no spoken
  "picking that back up", no "Let me think..." stall (`stall_played` starts true
  in a resume turn). To the model it's the next round of the same job:
  `_continue_messages` puts the whole run's step log (`_run_log`, every step since
  his friend last spoke, capped at `TASK_LOG_MAX_CHARS`) on his last reply and
  sends the same `CONTINUE_NUDGE` the rounds use. His friend jumps in with Space
  or Enter during the turn; voice can't break in between resume turns any more,
  since there's no listening window. A question at the end of his turn gets no
  special treatment (the friend's call, 2026-10-09).
  - **Stops resuming** after `MAX_RESUMES` (5) since his friend last spoke, after a
    resume turn that got nothing done (no tool ran, or every call failed:
    `_turn_calls` / `_turn_failed`), or after any turn cut off with Space
    (`_turn_interrupted`, else Space couldn't stop him). Then silence means the
    normal sleep timer; the task stays for the next wake. `_friend_turn` resets the
    count and the block; so does `_on_sleep_or_exit`.
  - **History stays one pair per friend turn.** A resume turn's nudge goes to the
    model but never into `_history`; `_append_assistant` folds the resume turn's
    words and trail into the previous assistant entry while `_resuming` is set.
    Task seeding is skipped in a resume turn (its "transcript" is the nudge).

## Skills

`apps/milo-python/skills.py` is how Milo extends himself without anyone editing
Python, modelled on OpenClaw's skills (verified against docs.openclaw.ai,
2026-10-09). A skill is a folder on the desktop, `Skills/<name>/`, holding a
`SKILL.md` (a `---` frontmatter block with `name` and `description`, then
markdown steps) and optionally `scripts/*.py`.

- **Only the list is injected, never the body.** `_system_message()` appends
  `skills.prompt_block()` (header + `- name: description`, `(has a script)`
  flag) between `SYSTEM_PROMPT` and the clock line, so it stays in the cached
  prefix. Over `MAX_PROMPT_CHARS` it drops descriptions first, then names
  (OpenClaw's order). Only then is it reordered, most relevant first, by plain
  word overlap between the friend's last message and each skill's `when:`
  phrases (frontmatter, `when: "a; b"`; `write_skill` takes a `when` list and
  keeps the old one when it's not given), so the skill that gets cut isn't the
  one needed. Under the limit the order, and so the cached prefix, stays put.
  Milo reads a body on demand with `read_skill`;
  `{baseDir}` in a body becomes `Skills/<name>`.
- **Rescanned every turn**, which is the whole refresh mechanism: a skill
  written last turn, or edited in Notepad, is live on the next turn. No watcher,
  no hot-load. The folder name *is* the skill's name; a frontmatter `name` that
  disagrees is ignored. No `description` → skipped with one warning.
- **Frontmatter is parsed line by line** (`key: value`), OpenClaw's fallback
  parser, so no YAML dependency. Nested blocks (`metadata:`) are ignored.
- **`read_skill` is free.** `_reply` counts an iteration whose calls are all in
  `tools.FREE_TOOLS` against nothing, up to `FREE_SKILL_READS` (2) per turn, so
  reading a skill doesn't cost a step of following it. `_spends_budget` is the
  pure rule. The task bookkeeping (`set_task`, `plan_task`, `note_progress`) is
  in `FREE_TOOLS` too: a four-step job plus `set_task` used to be exactly
  `MAX_TOOL_CALLS`, so the last step did the work, none was left to clear the
  task, and the next round redid the job (a second file, and a second email).
- **`write_skill` is ungated on purpose** (the user's call: fast and loose; the
  gate is on *running* a script, below). It
  validates everything before writing — name `[a-z0-9-]{1,40}`, no path-like or
  trash-like names, a description, a body, `.py` scripts that `compile()` — so a bad
  script never leaves a half-updated skill. A frontmatter block the model
  writes itself is dropped and rebuilt.
- **`patch_skill(name, file, find, replace)`** changes one exact passage of
  `SKILL.md` (the default) or one script: `find` must match exactly once
  (two or more is refused with the count), the result is validated like a
  write (description and body kept, `.py` compiles), and a patched script
  loses its approval and is audited as `PATCH`. A `find` copied from
  `read_skill`'s output (with `{baseDir}` resolved) still matches.
- **History, not `.prev`.** Every write or patch first copies the files it
  replaces into `Skills/<name>/.history/NNN-<file>` as one version; the last
  `SKILL_HISTORY` (10) are kept. `undo_skill` puts the newest version back and
  drops it, so each undo steps one further back (no redo: the old swap is
  gone). A script that the change added is left in place. An old `.prev` is
  moved in as the next version on first touch, so nobody loses that undo.
- **Test before it counts.** `write_skill` and `patch_skill` take an optional
  `test` (`script`, `args`, `expect`). It runs once through the job runner
  (`start_job`, `stats=False`, `SKILL_TEST_MAX_S` 60) in a scratch copy of the
  skill folder (`.history`, `.prev` and links left out), so a failing test
  can't leave files in the real skill. Pass (exit 0 and the output contains
  `expect`) and the skill is working; anything else and it's a **draft**,
  `(draft)` in the list and in `read_skill`, and the result carries how it
  ended, the error's line number and code when there's a traceback (or Bash's
  `x.sh: line N`, Node's `x.js:N`), and the last `TEST_TAIL_LINES` (12) of
  output. The test is saved in the stats, and a later write or patch that
  changes a script runs it again. After `SKILL_FIX_TRIES` (3) failed tests in
  a row the result says to stop and tell his friend what's wrong, and further
  tests don't run until his friend speaks (`_friend_turn` resets the count).
- **A test is a run, so it needs the same okay.** `loop._confirm_test` runs
  before `write_skill` / `patch_skill` are dispatched: `skills.test_pending`
  works out the bytes the test will run (the planned script, or the file as
  it is) and asks "Should I test X from Y now?" through the same
  `_ask_consent`. The okay (`okay_test`) holds that sha256 and is used by that
  one test only, so it is never an okay to `run_script`; "always" puts that
  hash on the allowlist once the test finds it written. A script that's
  allowed and unchanged tests without asking; one the change writes is always
  asked about, since the change drops its approval. No okay (`refuse_test`,
  audited as `denied` / `no-answer`): the change is still saved, untested, as
  a draft, and the call counts as failed so a resume doesn't re-ask at once.
- **Stats** (`data/skill_stats.json`, one small file, never raises): per skill
  `uses` (`read_skill`; `/skills show` doesn't count), `passes` / `fails`
  (runs that ended, bumped by the job runner; a stop is neither, tests don't
  count), `fail_streak`, `last_used`, `draft`, and the saved `test`.
  `SKILL_FAIL_FLAG` (3) failed runs in a row show `(needs repair)` in the list
  (flagged, not hidden); a pass clears it.
- **The learn offer is code.** When a task closes (`set_task("")`, or
  `clear_tasks` on a list task) with at least `tools.LEARN_MIN_STEPS` (6)
  `note_progress` steps and no skill read or written for it, the closing
  tool's result asks him to ask his friend, in one sentence, whether to save
  it as a skill, listing the steps; he writes it only on a yes. Once per task.
  A list task keeps the "a skill was used" mark in its entry.
- **`run_script`** runs `Skills/<skill>/scripts/<script>` with the interpreter
  from `skills.INTERPRETERS` (`.py` → the venv python with `-E -s`, `.sh` →
  `bash`, `.js` → `node`; first candidate found wins, else
  `"Bash not found - cannot run x.sh"`). Git for Windows only puts `Git\cmd`
  on PATH, so `.sh` also tries `%ProgramFiles%\Git\bin\bash.exe` (the wrapper
  that brings coreutils along). Node isn't installed on this machine
  (checked 2026-10-10). Adding a runtime is one line in that
  map. A bare script name means `.py` on write; on run, `"count"` finds
  whichever `count.*` the skill has. **PowerShell is deliberately absent**: the
  machine's policy is Restricted, and the user chose not to override it with
  `-ExecutionPolicy Bypass` (2026-10-10). Argv list (no shell), cwd = the skill
  folder, stdin closed. The environment is **built from
  scratch**, not filtered: `llm._load_dotenv` put every API key into
  `os.environ`, and none of them reach a script. `MILO_DOCS_DIR` is passed so
  scripts find the desktop. Only `.py` gets a `compile()` check on write;
  scripts are written as UTF-8 bytes with LF line endings (Bash breaks on CRLF).
- **The result comes back in the same step; long runs become jobs.** Every
  run is a job with its own id (`j1`, `j2`, ... never the pid, which Windows
  reuses), counting on from the highest log on disk so a restart never
  overwrites one. `run_script` waits up to `SCRIPT_WAIT_S` (20). Done by then:
  the result is the bare output for exit 0, or "failed with exit code N" plus
  output. Still running: "still running ... as job jN" plus the output so far,
  and the script carries on in the background. `check_script(job)` returns its
  status and only the output since the last look; `stop_script(job)` ends it
  **and its child processes** (`taskkill /T /F /PID` on Windows, the process
  group on POSIX, `proc.kill()` if that fails). Every script is killed at
  `SCRIPT_MAX_S` (600) and the result says so. Output in a result is cut to
  `MAX_SCRIPT_OUTPUT` (4000): the first `SCRIPT_HEAD_CHARS` (1500) and the end,
  with a marker naming the log. The **full output is always on disk** in
  `data/script_runs/<job>.log`; the tool result is only a cut of it.
- **Finished jobs never touch the system prompt.** A job that went to the
  background is queued on `skills.finished` when it ends, and the wake event is
  mailwatch's own `arrived` (loop points `skills.job_done` at it), so it wakes
  him and ends a capture between utterances exactly like mail.
  `next_input(take_mail=True)` returns `("job", notes, False)` and main runs
  one turn with `JOB_NUDGE` as the message. Each end is told once: a job whose
  end he already saw with `check_script` or `stop_script` isn't announced. The
  prompt prefix stays the same, which the local fallback's cache relies on.
  The job runner (`start_job` / `job_report` / `get_job`) has no approval gate
  of its own, for reuse by the skill builder and scheduled work; its API is in
  the `skills.py` docstring.
- **Running a script needs his friend's okay, enforced in code.**
  `skills.run_script` refuses unless the script's key
  (`Skills/<skill>/scripts/<file>`) is in `data/script_allowlist.json` or was
  approved once with `skills.approve`. The asking happens in
  `loop._confirm_script`, called from `_reply` **before** the dispatch thread
  starts (the main thread owns the mic and keyboard). Milo speaks "Should I run
  X from Y now? Say yes, no, or always", then `next_input` listens for
  `CONFIRM_LISTEN_S` (8 s; typing works there too). If he gets no clear answer,
  a typed `y / n / a` prompt waits `CONFIRM_TYPED_S` (30 s). No answer means no.
  `_parse_consent` fails closed: "no"/"not"/"don't" beat "yes", so "I don't
  know" is a no. A refusal goes back to the model as the tool result and counts
  as a failed call, so a resume or a new round doesn't re-ask straight away.
  `keys.speaking` is cleared during the wait, so Enter submits instead of
  interrupting.
- **Approval follows the code.** An allowlist entry is the `sha256` of the
  script's bytes when it was okayed, and a one-time yes holds the hash too.
  `is_allowed` and `run_script` re-hash the file, so any edit, Notepad
  included, needs a new okay, and so does an edit between the yes and the run
  ("has changed since my friend okayed it"). Entries from before the hashes
  (a bare `true`) okayed no particular code, so they count as unapproved once:
  one warning line says why, and the next "always" stores a hash.
  `write_skill` and `patch_skill` still drop a script's entry every time they write that script,
  *before* writing, so a failed allowlist update writes nothing. `undo_skill`
  drops it for every script it puts back. An unreadable allowlist counts as empty,
  so he asks every time.
- **Audit log**: `data/script_audit.log`, append-only, one tab-separated line
  per event: `timestamp, action, skill, script, result, exit code, pid, job`.
  The actions are `CREATE` (every script `write_skill` writes), `PATCH`
  (every script `patch_skill` changes) and `EXEC` (runs and tests)
  (results `success` / `failure` / `timeout` / `stopped` / `denied` /
  `no-answer`), written when the run ends. Fields that don't apply are `-`. It
  never raises.

⚠️ **What that does not cover.** An approved script is still Milo's own code
running as the Windows user. It can read, write, or delete anything that user
can and reach the network. The ceiling and `stop_script` end the process tree,
but a child that escapes the tree (detached, or whose parent already exited) can
outlive them.
`undo_skill` puts back the skill's files, not what a script did, and a
test's scratch copy protects only the skill folder (a test still gets
`MILO_DOCS_DIR`). The okay is a yes to
*run* the script, not a review of its code; "always" means every later run of
that file until it's rewritten.

Skill bodies go to the chat provider like everything else in the prompt, so no
new off-machine surface — except what a script itself chooses to do.

Seeds (hand-written, on the desktop): `morning-briefing` (knowledge only),
`word-count` (+ `scripts/count.py`), and `writing-skills` (OpenClaw's
skill-creator role — what Milo reads before `write_skill`). Measured
2026-10-09 on `gpt-oss-120b`: "give me my morning briefing" and "learn a skill
for flipping a coin" both go straight to `read_skill`; "how many words are in
X" goes to `check_files` first.

Both job tools are labelled in `TOOL_LABEL_TEXTS` ("Checking on my script.",
"Stopping my script.").

`/skills` lists them (with `script` / `prev` / `draft` / `needs repair`
flags), `/skills stats` prints uses, passes, fails and last use,
`/skills show <name>` prints a body, `/skills undo <name>` steps back one
version. `check_health`'s Activity line adds
skill script runs once there are any; `counters.SKILL_RUN_FAIL` is in
`ERROR_KEYS`.

Smoke: `_smoke_skills.py` (offline; redirects `docs.DOCS_DIR`,
`skills.ALLOWLIST_FILE`, `skills.AUDIT_LOG`, `skills.RUNS_DIR`, `skills.STATS_FILE`
and `tools.TASKS_FILE` to temp dirs
and asserts the real ones are untouched; runs real script subprocesses; asserts
`GROQ_API_KEY` never reaches one; covers the approval gate and its hashes,
re-approval on rewrite/undo/hand edit, the audit format, the interpreter map,
the returned result, jobs (check, stop with a child process, the ceiling, the
once-only finished note through `next_input`), and `_parse_consent`), then
runs `_smoke_skill_builder.py` (also runnable on its own): test pass / fail /
refused / no okay / okay bound to the bytes / timeout, the fix-try cap,
`patch_skill`'s refusals, three patches then three undos back to the original
bytes, the history limit and `.prev` migration, stats and `(needs repair)`,
`when:` ordering, the learn offer, and `_confirm_test` through the tools. The
spoken/typed prompt itself is by-hand only.

## Addons

Idea credit: u/fireburgerfries on Reddit. `apps/milo-python/addons.py` lets his
friend give Milo skills someone else made, and take them off again. An addon is
skills plus a label, nothing more: no new code runs inside Milo.

- **Shape.** A folder or `.zip` holding one or more skill folders
  (`<name>/SKILL.md` + `scripts/`) and an optional `ADDON.md` (frontmatter
  `name`, `description`, `version`, `author`). A lone skill folder (`SKILL.md`
  at the top) is a one-skill addon named after it. A zip that wraps everything
  in one folder is unwrapped.
- **`/addons install <path>`** (absolute, or relative to the desktop). Unpacks
  into a scratch folder, checks every skill with `skills._plan_write` (the
  `write_skill` rules) before writing any, refuses a skill name that's taken
  (never overwrites), then writes each through `skills.write`, so each gets
  `.history`, an audit line (`CREATE` per script, `INSTALL` per skill) and **no
  script approval**: the first run of an installed script asks like any other.
  Files that aren't `SKILL.md` or a script are skipped and named. Zips are
  refused for paths that climb out, absolute or drive paths, links, more than
  `MAX_ADDON_FILES` (200) files or `MAX_ADDON_BYTES` (2 MB) unpacked.
- **`/addons remove <name>`** moves its skills to `Skills/.removed/<name>-<time>/`
  (not a delete; `scan` skips it because it has no `SKILL.md`), drops their
  approvals and stats, audits `REMOVE`.
- **`/addons`** lists `data/addons.json` (version, author, source, skills,
  installed). `/skills` marks addon skills `[addon: <name>]`.
- **`/addons pack <skill> [<skill> ...] [as <name>] [version <n>]`** is the
  other half: `addons.pack` writes `Addons/<name>-<version>.zip` on the desktop
  with `ADDON.md` and each skill's `SKILL.md` and `scripts/` (never `.history`,
  `.prev`, stats or approvals), ready for another Milo's install. Author is
  `MILO_ADDON_AUTHOR` from `.env` (default `Milo`). An existing zip of the same
  name and version is refused, never overwritten.
- **Modpacks (`/pack`)** are flavours: `Modpacks/<name>.md` on the desktop
  (frontmatter `name`, `description`, then one addon per `- ` line, `#` starts
  a comment). `/pack use <name>` switches every addon skill outside the pack
  off; his own skills always stay on. `/pack off` turns every addon back on.
  `/pack save <name>` writes what's installed now as a pack (never
  overwrites). The pack that's on is `data/modpack`, applied again after every
  install or remove. `/addons install` on a zip with `MODPACK.md` at the top
  installs every addon in it (folders or nested zips, all checked before any is
  written; one already installed under the same name is kept) and saves the
  pack file.
- **One generic switch underneath.** `skills.switched_off()` reads
  `data/skills_off.json`; `scan` leaves those names out, `find` says "switched
  off", so `read_skill`, `run_script` and `patch_skill` refuse, and `write`
  won't write over one. Packs write the list through `set_switched_off`;
  nothing in `skills.py` knows packs exist.
- **Friend only.** Typed commands, not a tool, so Milo can't install an addon
  from an email or a web page.

## Documents

`apps/milo-python/docs.py` gives Milo one folder he can write to, browse, read
from, and organize — the **desktop** by default (`MILO_DOCS_DIR` to move it).
Plain filesystem work, no new network surface. **Nothing that holds content is
ever removed or overwritten.** The only two ways bytes get written are
`write_doc` (create a new file) and `append_doc` (add to the end of an existing
one); the only removal is `remove_folder`'s `os.rmdir` of an empty folder.

| Constant (`docs.py`) | Default | Effect |
|---|---|---|
| `DOCS_DIR` / `MILO_DOCS_DIR` | `~/Desktop` | Where documents live and the ceiling on every path. |
| `MAX_READ_CHARS` | 20000 | `read_doc` truncation cap (its output is fed to the LLM and often spoken). |
| `MAX_LIST_ITEMS` | 200 | Ceiling on one `check_files` listing. Was 20, which made Milo invent an `offset` and loop. |
| `MAX_NAME_CHARS` | 80 | Longest filename stem written. |
| `MAX_DUP_TRIES` | 50 | `notes-2.md` … `notes-50.md` before falling back to a timestamped name. |
| `APPENDABLE_SUFFIXES` | `{.md, .txt}` | What `append_doc` will touch. |
| `MAX_APPEND_CHARS` | 10000 | Cap on a single append. |
| `MAX_MOVE_ITEMS` | 50 | Most items one `move_items` or `rename_items` call accepts. |

**Containment is one function.** Every path Milo supplies is relative and goes
through `resolve_in_dir()`, which rejects absolute paths, drive letters, UNC
prefixes, and `..` segments, then resolves and verifies the result is still under
`DOCS_DIR` (`Path.is_relative_to`, which also catches symlinks pointing out).
Nothing else composes a path. This is enforced in code rather than asked for in
the prompt because the path arrives from speech recognition by way of an LLM —
`read_file("C:/Users/.../token.json")` has to fail, not be discouraged.

**Navigation is one level per call.** `check_files` lists a single folder and
flags subfolders; Milo passes a folder's path back to look inside, or a file's
path to `read_file`. Drilling therefore costs one tool call per level, and
`MAX_TOOL_CALLS` (5) bounds a round to about five levels. With a task set, later
rounds continue the drill in the same turn (see Rounds above). That's why the cap
wasn't raised.

**Duplicate names never collide and never fail.** `write_doc` creates with mode
`"x"` (exclusive), so a taken name raises `FileExistsError` and falls through to
`notes-2.md`, `notes-3.md`, … There's no `exists()`-then-write window to lose,
and no path where an existing file is opened for writing. `plan_path()` is split
out from `write_doc` so the tool handler knows the name Milo *asked for* and can
compare — recomputing it would be wrong, since `safe_name`'s last-resort fallback
is a timestamp that differs between calls.

**`create_doc` has a loose gate: the `confirmed` flag alone decides.** The
structural gate that used to sit here (`_pending_docs`, where the first call
always wrote nothing even with `confirmed=true`) was removed on 2026-10-09. The
user decided Milo generally does the right thing, and the gate cost a turn on
every document. A `confirmed=true` on the first call now writes. The prompt
still has Milo say the file name and gist aloud first. Duplicate names are
still numbered, never overwritten, and that is enforced by the exclusive `"x"`
mode in `write_doc`, not by any gate.

`append_to_doc` keeps the structural gate through the shared `_confirm_gate()`
helper (same 32-entry bound, its own `_pending_appends` dict). The fingerprint is
(path, text), so changing *either* re-gates — Milo can't confirm one addition and
then ride that confirmation to append something else.

**`append_doc` is append-only, and the open mode is what enforces it.** Three
restrictions, none of them a check that could race:

- **Never creates.** Opened `"r+b"`, so a missing file raises `FileNotFoundError`
  instead of being created. This is the important one: mode `"a"` creates
  silently, which would let `append_to_doc` create a brand-new file on the
  desktop without `create_doc` ever being called.
- **Never overwrites.** Only ever seeks to the end. No truncation, no backward
  seek.
- **Never deletes.** Still nothing in `docs.py` removes anything.

Same spirit as `write_doc`'s exclusive `"x"`: the mode does the enforcing, so
there's no exists()-then-act window to lose.

**Appends inherit the file's own encoding and line endings.** A UTF-16 CRLF file
is Notepad's default on Windows, and appending UTF-8 LF bytes to one produces a
mojibake tail that `read_doc` then reads back as garbage. `_append_encoding`
checks the BOM **before** the NUL heuristic — exactly as `_decode` does, because
UTF-16 text is half NUL bytes and would otherwise be rejected as binary — and
returns an explicitly LE/BE, BOM-less encoding so no second BOM lands mid-file.
`_append_prefix` reads the last few bytes to decide the separator, so appending
twice leaves one blank line rather than a widening gap.

`APPENDABLE_SUFFIXES` is deliberately just `.md`/`.txt`. The desktop is a shared
folder, so his friend's files are in it; appending prose to a `.csv` or `.json`
corrupts the format without raising anything, since the result is still valid
text.

Reading is deliberately forgiving: `read_doc` decodes by BOM (UTF-16 is common on
Windows — `desktop.ini` and Notepad both produce it), normalizes CRLF (it reads
bytes, so nothing else undoes it), and raises rather than returning junk when the
file has NUL bytes in its first 4 KB — otherwise a `.lnk` or a PNG would be
handed to KittenTTS and spoken as noise.

**`loop.py` is the second writer into `DOCS_DIR`.** Every other write comes
through the `create_doc` tool; `run_meeting_mode()` calls `docs.write_doc`
directly to save the post-meeting notes (see [Meeting mode](#meeting-mode) step 6).
It therefore skips `create_doc`'s `confirmed` flag. That flag exists for
LLM-initiated writes, and here the "stop meeting" command is the consent.

### Folders (`create_folder` / `move_items` / `rename_items` / `remove_folder`)

**Ungated, deliberately** — unlike the writers above. Nothing holding content is
destroyed, every move can be moved back, and the spoken label announces it, so a
two-turn gate would only cost a turn every time.

- **No-overwrite is `os.rename`'s.** On Windows it raises `FileExistsError` when
  anything is at the target, so the operation enforces it — `write_doc`'s `"x"`
  again. There is deliberately **no `exists()` pre-check**: besides racing, it
  would refuse a case-only rename (`notes.md` → `Notes.md`), which `os.rename`
  handles. For the same reason the "already there" check compares
  `str(src) == str(dest)` exactly: `WindowsPath ==` ignores case. Never
  `shutil.move` / `Path.replace`, which both overwrite.
- **Empty-only is `os.rmdir`'s.** The OS refuses a non-empty folder; the
  "isn't empty" message is diagnosed *after* the refusal, not used as the guard.
- **Links are refused** (`_reject_link`, symlinks and junctions on any path
  component) for move sources and removal. `resolve_in_dir` follows links, so a
  link pointing elsewhere *inside* the desktop resolves cleanly, and a move or
  rmdir would then act on the target. Not a blanket reparse-point ban — OneDrive
  placeholders are reparse points too.
- **Hidden/system entries don't move** (`os.lstat` attributes), which is mostly
  `desktop.ini`.
- **Moving never creates the destination** — it has to exist, so folder
  creation always goes through `create_folder`.
- **There is no trash.** The Recycle Bin is a shell object, not under
  `DOCS_DIR`, so containment already can't reach it. `_TRASH_NAMES` (trash,
  recycle bin, recycling bin — kept narrow on purpose) refuses a folder *named*
  like one as a new folder, a folder rename, or a move destination, so "throw it
  away" can't become a delete in disguise. The prompt tells Milo to say plainly
  he can't, and offer a folder instead.
- `check_files` lists a whole folder in one call (`MAX_LIST_ITEMS` = 200, only a
  ceiling). **There is no paging, on purpose.** At the old cap of 20 Milo invented
  an `offset` argument, got the same 20 back, and looped `check_files(offset=...)`
  once rounds and batch renames gave him reason to want the rest. Past the
  ceiling, the result says plainly there's no way to see further.

Smoke: `_smoke_docs.py` (offline; redirects `docs.DOCS_DIR` to a temp dir and
asserts the real desktop is untouched). `_smoke_meeting.py` now does the same
redirect, since it round-trips the post-meeting `write_doc`.

## Contacts

`apps/milo-python/contacts.py` is Milo's own contact book: one SQLite file, four
fields (name, email, phone, notes), and the four tools above. It inherits the
Documents section's philosophy — **no delete and no overwrite of an identity** —
and adds nothing to the network surface.

**Why a separate file from `memory.db`.** A memory is something Milo recalls and
that fades a little every session; a contact is a row he looks a phone number up
in. Sharing the file would put a decay score on a phone number, and a corrupt
`memory.db` would take the contact book down with it.

**Hard dependency, not a best-effort subsystem** — the one place this diverges
from `memory` and `mail`. `contacts.py` is stdlib-only and imports nothing from
the project (the `counters.py` rule), and in particular it **must never import
`memory`**, which disables itself when `chromadb` is missing: a phone lookup has
no business failing because an embedding server is down. Conversely `tools.py`
imports it **unguarded**, alongside `docs`/`mail`, *not* inside the guarded
`try:` with `memory`. The guarded-import idiom exists for two failure classes — a
third-party package that may not be installed, and a network service that may be
down — and contacts has neither, so a `_CONTACTS_OK` flag would be a guard that
can never fire and a check every handler pays for nothing. The failures that
*do* exist are per-call and local (a locked DB, a bad address off a transcript)
and raise `ContactsError`, exactly as `docs.DocsError` does. The one exception is
the database file itself going wrong, which surfaces as `sqlite3.Error` at query
time; `tools._contacts_safe` wraps all four handlers so that reads as a sentence
rather than as `dispatch`'s `"Tool 'find_contact' failed: DatabaseError: ..."`,
with the error counted by hand since `dispatch` only counts what escapes it.

| Constant (`contacts.py`) | Default | Effect |
|---|---|---|
| `DB_PATH` / `MILO_CONTACTS_DB` | `data/contacts.db` | The book. Redirected by the smoke test. |
| `MAX_NAME_CHARS` | 80 | Matches `docs.MAX_NAME_CHARS`; a spoken name is short. |
| `MAX_EMAIL_CHARS` | 254 | The RFC 5321 ceiling on a full address. |
| `MAX_PHONE_CHARS` | 40 | An international number with an extension, no more. |
| `MAX_NOTES_CHARS` | 500 | ~35 seconds of speech: a note, not a document. |
| `MAX_LIST_ITEMS` | 20 | A spoken list of names; deliberately not raised with `docs.MAX_LIST_ITEMS`. |
| `MIN_PHONE_DIGITS` | 7 | Below this it's a transcription artifact, not a number. |
| `CLEARABLE_FIELDS` | `{email, phone, notes}` | `name` is deliberately absent. |

Three things about the schema:

- **`NOT NULL DEFAULT ''` on the optional fields** gives "missing" exactly one
  representation, so there's no `IS NULL OR = ''` anywhere and the renderer has
  one branch instead of two.
- **`UNIQUE(name_key)` is a mechanism, not a nicety.** It makes exact-tier
  ambiguity impossible: without it, two rows both named "Austin Reed" would make
  the ambiguity refusal read *"Austin Reed or Austin Reed?"* — a dead end, with
  no delete to escape it. It is also `add()`'s duplicate check, so there's no
  `SELECT`-then-`INSERT` window to lose, the same spirit as `docs.write_doc`'s
  exclusive `"x"` mode. The trade-off is accepted deliberately: two contacts with
  byte-identical full names can't coexist, and the refusal offers the way out
  aloud ("I can change that one instead, or save this one under a fuller name")
  so "Austin Reed from work" keeps both reachable by their own exact names.
- **No `score`, no `last_recalled`.** Contacts don't decay. Don't copy memory's
  columns in.

**Resolution is three tiers, narrowest non-empty wins**: exact on `name_key`,
then every query token being a token of the name, then substring.

| Query | Book | Result |
|---|---|---|
| `Austin` | Austin Reed, Austin Chen | tier 2 → 2 rows → **refuse and list both** |
| `Austin Reed` | Austin Reed, Austin Reeds | tier 1 → 1 row |
| `Reed` / `Reed Austin` | Austin Reed | tier 2 → 1 row (token match is order-independent) |
| `austin r` | Austin Reed | tiers 1-2 empty, tier 3 → 1 row |

**Exact has to be its own tier, and the reason is reachability, not politeness.**
Collapse tiers 1 and 3 and "Austin Reed" substring-matches "Austin Reeds" too, so
that contact is ambiguous *forever* — and with no delete there is no name you
could ever say to reach it again. Ranking happens in Python over `list_all()`
rather than in SQL: the table is tens of rows, it dodges `LIKE` wildcard
escaping (a name or a spoken query containing `%` or `_`), and it keeps `_tiers`
a pure function the smoke test drives on literals with no database at all.

**`name_key` folds diacritics and strips a trailing possessive, on *both*
sides.** The possessive is not hypothetical — *"what's Austin's number"* is
literally what a transcript contains. Stripping it on the query side only would
key a stored `"Austin's Diner"` to `austin s diner` while the identical query
keyed to `austin diner`, making that contact unfindable by its own name. The
display form keeps the apostrophe, so the symmetry costs nothing.

**Phone numbers are stored in display form**, so `find_contact` has no
formatting logic at all and the fixed `Phone: ###-###-####` shape is guaranteed
by the writer rather than hoped for by the reader. There's no dialer here and no
dedupe-by-number, so the usual store-E.164-and-format-on-read trade buys nothing.
`normalize_phone` is **idempotent**, which the seed and `tools.py`'s fingerprint
both rely on. An extension is split off and spelled out (`x89` →
`extension 89`) because `"x89"` is read aloud as "x eighty-nine", and that case
is the most common non-10-digit US number. Anything else — `+44 20 7123 4567`, a
7-digit local — is kept **verbatim** rather than mangled into a shape it isn't.
`validate_email` only *validates*: it never rewrites a spoken "at"/"dot" into an
address, because guessing at an address is how mail reaches a stranger.

**What the confirm gates actually guarantee: speech before write, not a user turn
before write.** `reply()` runs up to three tool iterations per turn and
`speak_streaming` finishes before the next iteration dispatches, so a model that
emits confirmation text *and* a second tool call in one response still gets the
disclosure spoken first. (The `create_doc` paragraph above implies a user turn is
required; that's the observed behavior, not the property.) Both contact gates are
the structural kind, reusing `_confirm_gate` and the shared
`_MAX_PENDING_DOCS` (32) bound with their own `_pending_adds` / `_pending_edits`
dicts — one each, so a confirmed add can't clear a pending edit.

**`edit_contact`'s fingerprint includes the resolved id, and that is the entire
edit-safety property.** If "Austin" resolved to Austin Reed on turn 1 and an
"Austin Chen" arrives before turn 2, the arguments are byte-identical but the id
differs — or resolution now returns two rows and the handler refuses before ever
reaching the gate. Either way a confirmation cannot ride over onto a different
person. Values are normalized **before** fingerprinting (or the model re-saying a
number as `(317) 555-0134` re-gates and his friend hears the same request twice
with no idea why), and `_fingerprint_parts` emits field names and values as
separate `_doc_key` parts so no value can contain the separator — the same reason
`_doc_key` joins on NUL.

**Blanking a field is an explicit `clear: ["phone"]`, and empty never means
erase.** This is the load-bearing decision in the whole feature. `gpt-oss-120b`
re-sends the *whole* argument object, so "change Austin's phone" arrives as
`{name, email: "", phone: NEW, notes: ""}` — and if `""` cleared, that call would
wipe his email and the note. The failure is **invisible**: nothing errors, and
the loss only surfaces much later when `find_contact` reads the value back as
`not saved yet`. So omitted and empty are the same thing and neither changes
anything; `clear` is the only blanking path; `name` isn't in `CLEARABLE_FIELDS`;
and `new_name` is a separate parameter because `name` is only the lookup key and
`{name: "Austin Reed"}` would otherwise be unreadable. A field both given a value
*and* listed in `clear` is refused rather than given a precedence rule nobody
would remember, and a new value equal to the stored one is dropped as a no-op.

**No changes and no clears is refused *before* the gate** — the
"Update Austin's contact to have his phone number" case, where the field was
named but the value never spoken. Gating it would be worse: Milo would read the
contact aloud, the friend would supply the number, and the model's second call
would carry a different payload and re-gate anyway, for four iterations against a
budget of three. The early refusal is cheaper and drives the right conversation.
Handler order is therefore **resolve → refuse if 0 or 2+ → validate `clear` →
build the change set → refuse if empty → gate → write**, so a bad address
surfaces on turn 1 rather than after the friend already said yes.

**The seed.** The book ships with one row (`SEED_ID` / `SEED` — Will Rice),
inserted at the end of `_init_schema` with **`INSERT OR IGNORE`**, never
`OR REPLACE` (which `memory.store_hot` uses, because a memory *is* rebuilt
wholesale on promote). Two reasons: once Milo has edited the row a later process
start must not stomp the edit back to the seed values, and `OR IGNORE` also
absorbs a `name_key` collision so a hand-added "Will Rice" can't make every
contacts call raise `IntegrityError` forever. Values go through `name_key()` and
`normalize_phone()` rather than being hardcoded, so the seed follows a future
format change instead of silently diverging (`_smoke_contacts.py` asserts
`normalize_phone(SEED["phone"]) == SEED["phone"]` as the drift guard), and
timestamps use `_now_iso()` because a baked literal would claim the contact
predates the database.

Seeding in the bootstrap rather than from `loop.main()` is deliberate: a seed
that only landed on the voice-loop path would mean `_smoke_contacts.py`,
`python contacts.py`, and any future caller each get a *different* database.
**And what makes bootstrap seeding safe here specifically is the absence of
delete**: no-delete plus a fixed id means the seed lands exactly once for the
lifetime of the DB file, unconditionally — the row can be renamed (id unchanged →
PK conflict → ignored) and its fields blanked, but it can never vanish and so can
never resurrect after a removal. In a system *with* delete this would be a bug.
Note the consequence for tests: **a fresh DB has exactly one row, not zero**, and
a redirected `DB_PATH` gets seeded too (which is useful — it's the only row with
all four fields populated).

On CLAUDE.md's no-owner-name rule: it does **not** block the seed. That rule
denies Milo an *owner*. Will Rice is already named in code as the meeting
summary's recipient (`mail.friend_address()`), i.e. as a correspondent, and the seeded note calls him a
friend — the exact category the rule contemplates. Don't cut the seed over it.

**`_SCHEMA_READY` is a `set[str]` keyed by path, not memory.py's single bool.**
A deliberate divergence, and load-bearing: with a bool, the first call against
the real database latches the flag, and a later `DB_PATH` redirect is then handed
an *un-bootstrapped and un-seeded* file — so the smoke test either dies on "no
such table" or, worse, quietly exercises a different schema than production.
`_smoke_contacts.py`'s `_test_two_databases` is the guard. The `mkdir` lives
inside `_init_schema` rather than at import (`memory.py:54`) for the same reason:
after a redirect, the directory that needs creating is the new one.

**The prompt had to be rewritten, and this is the part most likely to get
"fixed" back.** `SYSTEM_PROMPT`'s old rule read as a blanket ban on speaking any
email address, which would break the one tool whose entire purpose is reading one
aloud. It is now **scoped** by naming the two tools it governs (*"When reading or
searching email with read_email or search_email…"*) and followed by a carve-out
stated **positively** — *"when find_contact hands me someone's email address or
phone number I say it out loud, in full, exactly as it comes back"* — because a
reasoning model told merely "this is an exception" still hedges. The carve-out
then closes the hole it opens: `list_contacts` gives names only, so Milo never
guesses at a detail he wasn't given. Contact ids are **never mentioned in the
prompt** and never appear in a tool result, so the model has no way to learn one.

The meeting address is one setting now (#7): `mail.friend_address()`, from
`FRIEND_EMAIL` in `.env`, defaulting to the address meeting mode always used, which
is also the seeded contact's. Meeting mode, held reminders and the "needs you"
email all read it. `send_email` resolving contact names is still out of scope.

Smoke: `_smoke_contacts.py` (offline; redirects `contacts.DB_PATH` to a temp dir
and asserts the real `data/contacts.db` is untouched, journals included).

## Self-awareness (`check_health`)

`apps/milo-python/health.py` is how Milo answers "how are you feeling?" with
something true. Every subsystem here is deliberately best-effort **and silent
about it** — memory disables itself at import, STT falls back to the cold CLI,
`warmup_pool` swallows worker failures with a print, `llm._post` retries 429s
quietly — so from inside a conversation all degradation is invisible. Milo could
be hearing on the slow path with recall dead and still say he's fine.

**Two-function shape.** `snapshot()` gathers structured data (numbers and
states, no prose); `render(snap)` is a **pure** dict → string function;
`report()` is both and never raises. The split exists for testability: every
formatting and degraded-path assertion in `_smoke_health.py` runs fully offline
against hand-written dicts, with no servers, mic, or network.

| Constant (`health.py`) | Default | Effect |
|---|---|---|
| `BUDGET_S` / `MILO_HEALTH_BUDGET_S` | 1.2 | Hard wall-clock ceiling on all probes together. |
| `LOCAL_TIMEOUT_S` / `MILO_HEALTH_TIMEOUT_S` | 0.4 | Per-loopback-probe timeout (measured round-trip is ~0.02 s, so 20× headroom). |
| `CHAT_TIMEOUT` | `(0.5, 1.0)` | (connect, read) for the chat endpoint, which may be off-machine. |
| `CPU_SAMPLE_S` | 0.1 | Blocking CPU sample window. |
| `NET_CACHE_TTL_S` | 300 | SSID / link-speed cache lifetime. |

Measured wall clock is **~0.15 s**, well inside the budget.

**The deadline is shared, not per-probe.** Probes run concurrently and are
collected against one absolute `time.monotonic()` deadline. Per-future timeouts
would let each probe burn its own budget and serialize to several seconds. An
overrunning probe is recorded as `unknown` and its thread is **abandoned, not
awaited** — which is safe only because every probe is side-effect-free and
returns a fresh dict. Keep new probes that way. `_smoke_health.py`'s budget test
is the guard: it patches in a 1.5 s probe and asserts a 0.4 s budget still
returns in under 0.9 s.

**Health owns its own pool, deliberately not `speak.get_executor()`.** That pool
is `TTS_PARALLELISM` (2) workers, each holding a KittenTTS ONNX session, and it
sits on the audio critical path — `tools.dispatch` runs on a background thread
*while* `_play_announcements` holds an output stream, so parking blocking socket
reads on both TTS workers would starve live synth and produce audible gaps. Here
worker count ≥ probe count is a **correctness** requirement, not tuning.

**`counters.py` exists to break an import cycle.** `llm`/`stt`/`speak`/`tools`/
`loop` all *write* counts; `health` *reads* them while also importing
`llm`/`stt`/`speak`. Counters inside `health.py` would mean `llm → health → llm`
and fail at import. So `counters.py` imports nothing but `threading` and `time`
and sits at the bottom of the DAG. Every access takes a lock — `dict[k] += 1` is
a read-modify-write, and these are genuinely multi-threaded (`_synth` on TTS
workers, `dispatch` on the per-call thread, `stream_chat` on the main thread,
`chat_once_json` on the meeting minute worker).

Counter call sites are all single funnels: `llm._post` (requests, retries, 429s,
failures), `stt._clean` (transcripts) and `stt._transcribe_cli` (CLI fallbacks),
`speak._synth` / `_get_thread_model` (synth and worker-load failures),
`tools.dispatch` (tool calls and errors), `loop.reply` (turns).
`_transcribe_cli` is the right home for the fallback count precisely because
**two** call sites fall back independently — `stt.transcribe` and the inline copy
in `loop.capture_and_transcribe` — and it's the function both converge on.
Error counts are process-lifetime totals; `counters.mark_session()` (called on
the asleep→awake edge) rebases turns and tool calls so the report can say "since
I woke up".

**What this machine can and can't report** — these constrain the design:

- **No GPU section.** There's no discrete GPU (Intel Iris Xe only, no
  `nvidia-smi`, no `nvml.dll`) and `-ngl 0` is hardcoded in both
  `start-llama-server.cmd` and `start-llama-embed.cmd`, so every layer runs on
  CPU. WMI's `AdapterRAM` reads `2147479552` here, which is a clamped 32-bit
  artifact, **not VRAM** — never surface it. CPU load *is* the whole inference
  story, so the report gives CPU %, RAM, and the resident size of each model
  server, plus one honest line about the absence.
- **No battery section.** Fanless mini desktop; `Win32_Battery` returns nothing.
- **No Wi-Fi signal %.** `netsh wlan show interfaces` fails with
  `WlanQueryInterface returns error 5: requires elevation` behind the Windows 11
  location-privacy gate. SSID and link speed come from
  `Get-NetConnectionProfile` / `Get-NetAdapter` with no admin, but a
  `powershell.exe` spawn costs ~0.5-1.0 s — most of the budget — so it runs on a
  daemon thread from `health.prime()` (called in `main()`) and is cached. The
  *live* connectivity signal is the measured chat round-trip instead, which is
  the number that actually predicts whether Milo feels slow. A route check
  (`_local_ip`, a UDP `connect()` that transmits nothing) is spawn-free.
  The PowerShell call uses string interpolation rather than `ConvertTo-Json`
  because the JSON form renders `IPv4Connectivity` as the raw enum int, and
  passes `creationflags=CREATE_NO_WINDOW` so no console flashes on the desktop.
- **Local servers are probed with `GET /health`, not a TCP connect.**
  `llama-server` binds its port *before* the GGUF finishes loading and answers
  `503` meanwhile, so a listen check reports a cold-starting server as healthy.
  8082 reuses `stt.server_available()`, which until now had **no callers in the
  repo**. 8080 is reported as informational — it's the local fallback and isn't
  used by default, so it never counts toward the problem tally.
- **CPU uses a blocking `interval=0.1` sample, not `interval=None`.** The
  zero-interval form averages since the previous call, which in the loop process
  means "since Milo booted" (uptime here is measured in weeks) — a meaningless
  flat number whose meaning also depends on who called it last. The sample costs
  no wall clock because it runs concurrently with the network probes. Report
  **threads, never per-core**: this is a hybrid 4 P-core + 8 E-core part, so
  per-core percentages aren't comparable.
- **Never open an audio stream.** The device probe calls `sd.query_devices()`
  only (measured ~0 ms; it reads PortAudio's cached list). `listen.py` holds the
  mic during capture and `_play_announcements` holds an output stream while a
  tool runs on the dispatch thread, so `check_input_settings`,
  `check_output_settings`, `sd.play`, or constructing a stream could steal the
  device mid-conversation. Windows' MME host API truncates device names to
  exactly 31 chars, which is why `_device_name` untangles
  `"Microphone (Yeti Stereo Microph"` → `"Yeti Stereo"`.
- **Memory gets its own guarded import.** The flag can't live in `memory.py`
  (what fails is its own top-level `import chromadb`, so it can't report its own
  failure) and can't come from `loop.py` (`loop → tools → health → loop`). Row
  counts read sqlite **read-only** rather than through `memory._get_db`, which
  would run the schema bootstrap as a side effect of a health check; the cold
  count is skipped unless `memory._client` is already warm, since building a
  `PersistentClient` costs 0.1-0.5 s.

**The prompt has to fight the base prompt.** `SYSTEM_PROMPT` says "2-3
short sentences", which directly contradicts a nine-section recital, so
`check_health` gets an explicit carve-out naming every section and forbidding
"I'm fine" — the same shape as the existing `web_search` length carve-out. Per
the `create_doc` experience, `gpt-oss-120b` doesn't reliably obey prompt-only
rules, so the report is also written *in Milo's voice* already (the cheapest
thing the model can do is read it) and leads with the verdict-bearing line.
If it still compresses in live testing, the next lever is a trailing imperative
in the tool result — not tried yet, because the model may read it aloud.

Smoke: `_smoke_health.py` (offline — every probe monkeypatched; covers counter
thread safety, all three render paths, the budget guarantee, missing `psutil`,
missing `memory`, device-name untangling, and dispatch routing). Set
`MILO_SMOKE_LIVE=1` to also print one real snapshot.

## Terminal output

`apps/milo-python/ui.py` is the one place that decides what the terminal looks
like. Before it, output was ~75 bare `print()` calls with no color, no `flush`
(one line had it), and seventeen `[tag]` prefixes that mixed subsystem names
(`llm`, `tts`), the app name (`milo`), features (`meeting`, `announce`),
conditions (`timeout`, `error`), and **states** (`asleep`, `awake`) — so
`[asleep]` and `[stt] server unavailable` read as the same class of thing. Worse,
**Milo's words were never printed at all**: the only trace of a reply was one
`  [tts] 'fragment, '` line per TTS chunk, and a `check_health` result arrived as
one unwrapped line full of literal `\n` escapes.

```
● Milo starting
  ⎿ chat     openai/gpt-oss-120b @ https://api.groq.com/openai/v1 (remote)
  ⎿ ears     silero-vad, cold whisper-cli
  ⎿ voice    KittenTTS expr-voice-5-m, 2/2 workers
  ⎿ phrases  29 rendered
  ⎿ memory   decayed 71, demoted 2, 5 injected
● ready - say "Milo"  · Ctrl-C to exit
  ✻ asleep - listening for "Milo"

› what's the weather in indianapolis
● web_search(indy weather today)
  ⎿ 1. Weather in Indianapolis, IN - 71F, clear, wind SW 6mph
    2. Indianapolis 10-day forecast - Weather.com
    … +3 lines
● It's seventy one and clear right now, pretty nice out. Light wind out
  of the southwest.  · 4.1s
  ✻ listening - 10s to sleep
```

Glyphs are `●` event, `⎿` nested result, `✻` state, `›` what Milo heard, `·`
separator. `ui.py` writes them as `\u` escapes so the file whose whole job is
encoding robustness is itself pure ASCII on disk.

**It is stdlib-only and imports nothing from the project** — the `counters.py`
rule, for the same reason squared: `llm`, `stt`, `speak`, `tools`, `health`,
`memory_writer`, and `loop` all print, and `health` already imports
`llm`/`stt`/`speak`. Any project import here would close a cycle. Every `X → ui`
edge is therefore a leaf edge. **`contacts.py` is the one deliberate holdout**:
its "imports nothing from the project" rule is a bright line worth keeping
bright, so its single runtime print stays a `print`.

**Output is append-only.** No `\r`, no cursor movement, no spinners, no live
regions, no progress bars. A voice agent's terminal is a log you scroll back
through, and four threads redrawing a region would shred it.
`_smoke_ui.py:test_no_cursor_control` asserts the absence of cursor-control
sequences, so a future spinner fails the test rather than the scrollback — the
same spirit as `docs.write_doc`'s exclusive `"x"` mode. The listening indicator
is static and printed **once per state edge** for this reason; it used to reprint
on every VAD capture.

### The line gate is the load-bearing part

`ui.stream()` writes Milo's reply **without a trailing newline**, so the cursor
sits mid-sentence for the whole reply — and five call sites print from *other*
threads during exactly that window: the TTS player thread (`loop.speak_streaming`),
the tool-dispatch thread (`tools`/`memory_writer`/`llm`), and the `health-net`
daemon ~1s after startup.

So `_emit_spans` is the **only** function that touches `OUT`, it holds `_LOCK`
(re-entrant, so `error()` can emit a multi-line block atomically), and it closes
an open line *before* writing. A background message cannot land inside a word —
structurally, because there is no other path to stdout. `stream()` tracks
`_stream_open` separately from `_col`, so an interrupted paragraph resumes at the
hanging indent with **no second `●`**:

```
● I checked the inbox and there are three new
  ! tts playback failed: ...
  messages waiting for you.
```

`_smoke_ui.py:test_gate_under_threads` is the guard: 8 threads × 100 warnings
while the main thread streams 400 words, asserting every background line starts
its own line and the reply survives intact and in order.

**Text from tools is sanitized, not trusted.** `web_search` scrapes HTML and
`read_file` reads arbitrary desktop files; both flow into `ui.result()`. Styles
arrive as a separate argument and are composed *after* sanitizing, so no tool
result can inject an escape sequence or move the cursor. Each physical line is
styled and reset independently, so no SGR code spans a newline and
`strip_ansi(colored) == plain` holds byte-for-byte.

**Nothing in `ui.py` raises.** Same posture as `health.report()`: it runs inside
the TTS player thread's own exception handler, and a `UnicodeEncodeError` out of
a log call must not be what ends a spoken turn.

### Knobs and capability detection

| Env var | Effect |
|---|---|
| `MILO_UI_VERBOSE` | Brings back the internals: per-chunk reply text (one chunk per line), 429 retry notices, sweep arithmetic, pre-render failures, `heard:` reprs. Raises `result()`'s caps but never removes them. |
| `MILO_UI_COLOR` | Force color on or off, overriding TTY detection. |
| `MILO_UI_ASCII` | Force the ASCII glyph table (`* L ~ > -`) for a legacy console with a raster font. |
| `NO_COLOR`, `TERM=dumb` | Honoured. |

Color needs a TTY **and**, on Windows, a successful `SetConsoleMode` with
`ENABLE_VIRTUAL_TERMINAL_PROCESSING` — done in `ui._enable_vt()` via `ctypes`
rather than only in `start-milo-loop.cmd`, because `loop.py` is routinely run
straight from the venv python, the smoke tests import `ui`, and `python
health.py` is a documented workflow. Console setup that lives only in the
launcher is a rule enforced by a wrapper. A failed VT enable feeds straight into
`COLOR = False`, so the console gets clean plain text instead of literal `←[2m`.

`start-milo-loop.cmd` still sets `chcp 65001` + `PYTHONIOENCODING=utf-8`, and
that part **is** required: on cp1252 `ui._detect_ascii()` trips and you get the
ASCII table instead of the real marks. It degrades rather than mojibakes, but the
glyphs are the point.

⚠️ **`MILO_UI_VERBOSE` works from the real environment, and from `.env` only
from `main()` onward.** `ui` can't call `llm._load_dotenv()` without inverting
the DAG, so it reads `os.environ` at import; `loop.main()` calls `ui.refresh()`
as its first statement, after `llm` is imported. The few import-time guard lines
that fire before that obey the real environment only.

### What's quiet and what's verbose

Quiet keeps the conversation, the state edges, and **real degradation** — the
429-retry *outcome*, the whisper-cli fallback, a dropped memory, a failed tool.
Verbose adds the internals. Two deliberate calls:

- **`warn_once(key, text)`** warns on the first occurrence and drops repeats to
  `note`. Keys are **shared across modules**: `loop.py` and `stt.py` emit
  literally the same whisper-cli-fallback event, and `loop`/`tools`/`health` each
  guard the same `import memory` — so a broken venv prints one line, not three.
- **`note()` checks `VERBOSE` *before* the line gate.** A suppressed note must
  not close an open streaming line and split Milo's sentence in two. That's its
  own smoke assertion.
- Meeting mode's minute heartbeat is **quiet**, not a note: Milo says nothing for
  the whole meeting, so it's the only sign of life.

### Timing

Total turn duration only — no STT, first-audio, or per-tool timings. `reply()` is
a thin wrapper that times `_reply()` and calls `ui.turn_time()` in a `finally`,
which covers all four of `_reply`'s exits (both error returns, the clean answer,
the silent tool-budget fall-through) plus a Ctrl-C mid-turn. "To the last word
spoken" is literally true: `speak_streaming` blocks on its player thread's
`join()` until `audio_q` has drained, so the `finally` can't run while sound is
still coming out. `turn_time` branches on whether a line is open, which is what
lets one call render correctly in all three cases — appended to Milo's last
sentence, or on its own dim line after an error block or a tool result.

`loop._fmt_args` compacts a tool's JSON arguments to one line. It lives in
`loop.py`, not `ui.py`, because it knows the tools' conventions, and it never
raises — the string comes off a transcript by way of an LLM, so malformed JSON is
an expected input.

Tool failure is detected by **diffing `counters.get(counters.TOOL_ERRORS)` across
`dispatch_t.join()`**, not by string-sniffing: `tools.dispatch` swallows handler
exceptions into the returned string, and the counter also catches
`tools._contacts_safe`, which bumps by hand. Race-free because nothing else
dispatches concurrently.

Smoke: `_smoke_ui.py` (offline, needs no terminal — `ui.OUT` is a module global
read at call time, so an `io.StringIO` is the whole harness, and
`shutil.get_terminal_size` is faked so wrapping is deterministic). Its
`== no bare prints ==` block scans the runtime modules for leftover `print(`
calls so the convention can't silently rot the way the old prefixes did.

## Typed input

You can type to Milo in the terminal he runs in — no web UI, no server, no new
dependency. `apps/milo-python/keys.py` runs one daemon thread that reads the
console; everything else is a seam in existing code.

- **Typing wakes him.** A typed line needs no wake word and plays no wake chime
  (it still runs `_mark_wake` / `mark_session`). The wake/sleep/meeting
  predicates apply to typed text exactly as to speech, so typing "milo sleep"
  works.
- **Typed turns are spoken**, same as voice — it's another way in, not a text mode.
- **Typing stops listening.** Every edit to the line, and Enter, sets
  `keys.changed`. That is `listen`'s `stop`, so the first keystroke cuts an
  in-flight capture short (`Stopped`) and *discards* it. While the buffer is
  non-empty `next_input` captures nothing at all. It waits on `changed`, and the
  awake sleep timer doesn't run. Listening resumes when Enter sends the line or
  Esc / Backspace empties it. Speech that whisper finishes after typing started
  is dropped. This replaced "speech joins the typed line" (`append_text`),
  because the mic heard the keys and whisper wrote `(keyboard clicking)` into the
  line. Backspace / Esc on an empty line don't signal, so they can't cut a
  capture for nothing.
- **Typing holds the sleep timer** (`listen`'s `hold=keys.busy`: buffer non-empty
  or a key in the last `IDLE_HOLD_S` = 2 s).
- **Space interrupts** while `keys.speaking` is set (all of `reply()`: LLM stream,
  speech, tool announcements) *and* nothing is typed. Otherwise a space is a
  character (or ignored at the start of a line).
- **A line starting with `/` is a command**, not a turn: `/model` (see
  [Model selection](#model-selection-model)), `/memory`, `/health`, `/sleep`,
  `/help` (`loop.SLASH_HELP`).
  - `/voice` lists six voices (`speak.VOICES`: ElevenLabs Brian/Adam/Rachel, Kitten
    Jasper/Bruno/Luna); `/voice <n|name|reset>` switches, plays a sample, saves to
    `data/voice`, and re-renders the wake/sleep/tool phrases on a background thread.
    A `kitten/*` pick skips ElevenLabs entirely; an `eleven/*` pick still falls back
    to Jasper per chunk. A bare number right after the list picks, like `/model`.
  - `/memory` prints the whole `_system_message()` the next turn would send,
    which includes the hot memories. `/memory <words>` runs `memory.query_cold`
    *without* `bump_cold`, so looking can't change what he keeps.
  - `/health` prints `health.report()` instead of having it read aloud.
  - `/silent` toggles `loop._silent`: replies are printed but not synthesized
    or played, and the wake/sleep/tool phrases are skipped. Not saved; each run
    starts with speech on.
  - `/m` (or `/meeting`) starts meeting mode from asleep or awake, and ends it
    when typed during one. See [Meeting mode](#meeting-mode).
  - `/help` also lists the voice commands, with a two-line getting-started note.
  - `/sleep` takes the same path as "Milo, sleep". It returns `"sleep"` to
    `main()`, which owns the `awake` flag. While asleep it just says so.
  - Both print through `ui.block`, which is `result` without the 4-line cap. It
    is for output asked for by name; tool results keep the cap.
- **Up/Down walk this session's sent lines** (`keys._history`,
  `HISTORY_MAX` = 100, repeats collapsed, **never written to disk**). The first
  Up saves the half-typed line, and Down past the newest entry restores it. A
  recalled line can be edited before sending. msvcrt sends arrows as
  `\xe0`/`\x00` + `H`/`P`, and `_run` maps those to `keys.UP` / `keys.DOWN`.
- **Busy-submit: Enter while he's replying interrupts him**, the same way Space
  does, and the line is the next turn. It's still `echoed=False` (never drawn
  over his sentence), so `main()` prints the friend line.
- Esc clears the line; a newline arriving with more keys already queued is a
  paste and becomes a space, so a pasted paragraph is one turn.

`next_input()` in `loop.py` replaces the two `capture_and_transcribe` call sites
in `main()` and returns `(kind, text, echoed)`; `echoed=False` is a line sent
while Milo was speaking, which was never drawn, so `main()` prints the friend
line for it.

**It polls `kbhit()` and never blocks in `getwch()`.** A blocked `getwch` puts the
shared console in raw mode for as long as it waits — on a background thread,
nearly always — and Ctrl-C would arrive as a `'\x03'` keystroke instead of a
`KeyboardInterrupt`. `'\x03'` is still mapped to `_thread.interrupt_main()` as a
backstop. `keys.start()` is a no-op (and the ready line doesn't advertise typing)
when stdin isn't a console.

**The interrupt path:**

- `_events` in `_reply` checks the flag per LLM token, and `speak_streaming`
  per chunk; either break, and `speak_streaming`'s `finally` explicitly closes
  both generators, whose own `finally` closes the `stream_chat` generator and so
  the HTTP response — Groq stops streaming now, not whenever frames are freed.
- Audio is written in ~100 ms slices (`_write_interruptible`, also used by
  `_play_announcements`). On interrupt the player **keeps draining `audio_q` to
  the sentinel**, cancelling futures without playing them — that's what keeps
  the "`put()` can't deadlock" invariant true.
- **`stream.abort()` only when interrupted, `stop()` otherwise.** abort drops the
  device buffer; using it always would clip the tail of every reply.
- `_reply` checks the flag right after `speak_streaming`, **before touching
  `tool_calls`** (a cut stream may hold truncated arguments), and after each
  tool's `join()`. A dispatched tool still finishes — threads can't be cancelled
  — but no further LLM pass runs.
- History records **what had started playing** (the player appends to `spoken`),
  not what was on screen: the screen runs up to 8 chunks ahead of the speaker.
  No `[interrupted]` marker goes in the text — the model would learn to say one.
- `reply()` clears `keys.interrupt` in its `finally` as well as at its top, so a
  late Space can't mute the next sleep chime.

**The prompt line** (`ui.prompt_update` / `prompt_commit`) is a second kind of
open line, next to Milo's paragraph. It's capped at one physical line (overflow
shows `…` + the tail), so its one cursor move — `\b \b` to erase — never crosses
a wrap. A background line closes it like any open line, and it is **not**
redrawn from `_emit_spans` (which runs once per physical line, so a multi-line
block would get a prompt copy between every line); `keys` redraws it on the next
keypress or when `next_input` goes back to waiting. While Milo is speaking, keys
are buffered but **not drawn**, so typing can't splice into his sentence.
`turn_time` never appends to an open prompt. Lock order is always `keys._lock` →
`ui._LOCK`, and `ui` never calls `keys`.

Known limits: before the first sentence arrives the main thread is in the LLM
stream, so Space is noticed on the next token (the "interrupted" status prints
immediately regardless). A TTS synth already running finishes in the
background. During meeting mode typed lines are handled by the meeting itself:
`/m` ends it, and anything else becomes a note (see [Meeting mode](#meeting-mode)).

Smoke: `_smoke_keys.py` (offline — drives `keys._handle` directly; the thread
and Ctrl-C behaviour are by-hand only) and the `== typed-input prompt ==` block
in `_smoke_ui.py`.

## Email (Gmail)

Milo sends/reads/searches Gmail through the **Gmail API** (not SMTP/IMAP), so it
gets real Gmail search syntax and OAuth instead of an app password. Everything
else stays local; this is the one component that talks to a provider, and only
to Milo's own mailbox (`milobot89@gmail.com`) — his inbox, his to send from.

- **Auth model:** `client_secret_*.json` (OAuth Desktop client, repo root) only
  identifies the app. `auth_gmail.py` runs a **one-time** browser consent flow
  that produces a refresh token saved to `token.json`. After that, `mail._creds()`
  refreshes short-lived access tokens silently forever. The consent flow is
  interactive, so it **can't** live in the voice loop — it's a manual bootstrap.
- **Scope:** `gmail.modify` — send, read, search, label, mark read/unread, trash;
  **not** permanent delete (that needs the broader `https://mail.google.com/`).
- **Consent screen** is set to **In production**, so the refresh token persists
  (a "Testing" screen would expire it after 7 days).
- **Best-effort, like memory:** if `token.json` is missing/revoked, `mail`
  raises `MailConfigError` and the tool handlers return a friendly "email isn't
  set up yet" string instead of crashing the loop.
- **Setup:** `pip install` the three `google-*` deps (already in
  `requirements.txt`), then run once:
  `.venv\Scripts\python.exe apps\milo-python\auth_gmail.py`. Verify with
  `_smoke_email.py` (reads/searches the real inbox; actual send is guarded
  behind `MILO_SMOKE_SEND=1`).
- **Secrets:** `client_secret_*.json` and `token.json` are git-ignored (see
  root `.gitignore`). Never commit them.

### Mail watcher (auto-reply to contacts)

`mailwatch.py` replaced a desktop skill (`email-webhook-reminder`) that couldn't
work: Gmail push needs a Pub/Sub topic and a public HTTPS endpoint, and a skill
script is one-shot and can't call Milo's tools. This version polls instead:
`mail.new_inbox` (Gmail `history.list`) every `POLL_S` (60 s), using the token
`mail.py` already has.

- **Baseline at startup.** It starts from the mailbox's history id at boot, so
  mail that came in while Milo was off is never auto-answered. A 404 (history
  too old) takes a new baseline.
- **Who gets a reply.** Only senders whose address matches one of a contact's
  addresses exactly (`contacts.find_by_email`, case-insensitive; a contact can
  hold several, and each address belongs to one contact). Unknown senders get a status
  line. Mail marked as automated (`Auto-Submitted`, `Precedence: bulk/list/junk`,
  or `List-Id`) is skipped, and so is a second mail from the same sender within
  `COOLDOWN_S` (120 s). Those two checks are the guard against reply loops.
- **Handing off to the main thread.** The poller only queues items
  (`mailwatch.inbox`, then sets `arrived`). `next_input(take_mail=True)`, called
  only from `main()` and never from the script-consent prompt, returns
  `("mail", item, False)`. `arrived` is listen's `soft_stop`, so new mail ends a
  capture between utterances, never mid-sentence. Mail waits while a typed line
  has text or Milo is mid-turn. It also waits through a meeting.
- **The turn** (`loop._mail_turn`): mail wakes him with no chime. Code says
  "New mail from X. Replying now." (Space skips the reply). Then
  `reply(MAIL_NUDGE)` runs as an ordinary turn:
  - no step cap of its own. The usual `MAX_TOOL_CALLS` and, since a task is set,
    the usual rounds apply (the hard cap was removed 2026-10-10);
  - an email is **real work, not an acknowledgement** (2026-10-15: the old nudge
    set the task to "replying to X's email" and capped the work at one or two
    looks, so he replied without doing what was asked). The nudge has him call
    `set_task` as his very first action with *the work requested* (ending in the
    reply), do that work with his tools for as many steps as it takes, and send a
    reply carrying the actual result. The prompt states the set_task twice, before
    the email body and as step 1, because softer wording was ignored.
    An email is a **long-standing task**: the nudge says so, and has him clear it
    (`set_task` empty) only after the work is done and the send succeeds. His friend's task is set aside
    when the turn starts. If the email task is still set when the turn ends
    (unfinished), it stays, so the resume path picks it up (`_resumes` reset,
    `_resume_blocked` from the turn's progress, as in `_resume_task`). If he cleared
    it, the friend's task is restored.
  The nudge goes into `_history`, so the memory writer keeps the mail and the reply.
- **No gist before sending.** This is a deliberate exception to
  `send_email`'s say-it-first rule, like meeting mode: the spoken announcement
  is the disclosure. The full body of a contact's email (quotes cut, capped at
  `mail.MAX_BODY_CHARS` = 3000) goes to the chat provider. That's the same
  surface as `read_email`, with a bigger excerpt.
- **Replies thread** (#18). `mail.fetch_full` returns the message's
  `thread_id`, `message_id` and `references`. `_mail_turn` holds the message as
  `tools`' **reply context** (`set_reply_context(msg)`, cleared in a `finally`),
  and the `send_email` handler passes it to `mail.send(reply_to=...)` only when
  `to` is exactly that sender (one address, case ignored). That sets the Gmail
  `threadId` (on both the plain and the attachment upload path), `In-Reply-To`,
  `References`, and the subject: Gmail threads only when all of them agree, so a
  reply's subject is always `mail.reply_subject` of the original's (one `Re:`,
  whatever the model wrote). A send to anyone else, to several addresses, or
  outside a mail turn is a fresh email. The context is code-held state, never
  passed through the model; it's the hook for answering on the right thread from
  other code (the "Milo needs you" mail in #7).
- Not built: catching up on mail received while he was off; reply-all/CC; a
  resumed email task (one left unfinished at the end of the mail turn) sends
  a fresh email, because the context ends with the turn.

Smoke: `_smoke_mailwatch.py` (offline; Gmail faked, contacts redirected to a
temp dir).

## His own timers and the "needs you" email

`selfwake.py` (#7). Milo can come back to something later on his own, work with
nobody there, and email his friend when he needs something.

- **`wake_me(when, why, task_number?)`** puts a row on the schedule from #3 with
  `kind = "self"` (same table, same thread, same queue; `list_schedule` shows it as
  "My own timer"). `when` goes through `schedule.parse_when`. It needs a reason or
  a task; with a reason while a task is current, the timer is tied to that task.
- **A self-wake is a quiet session.** `loop._self_wake_turn` runs one turn off
  `SELF_WAKE_NUDGE` with no chime, and `_silent` is on from the wake until he
  sleeps (`_begin_quiet` / `_end_quiet`, the latter in `_on_sleep_or_exit`'s
  `finally`, so a crash can't leave him mute). It is logged as a session with the
  trigger `own_timer`, and the timer's reason leads its summary. An unfinished
  task carries on through the resume path, still quiet. A meeting holds it like
  a reminder (`_held_after_meeting` puts it back on the queue, out of the email);
  while his friend is talking to him it waits (`_held_self`) until he's alone. A
  timer missed while Milo was off isn't said at startup: it stays due and runs.
- **`tell_friend(kind, subject, did, need, next)`**, only in a quiet session:
  one email from his mailbox to his friend's address (never from the model),
  subject "Milo needs you: ..." or "Milo finished: ..." with `[task N]`, body in
  three parts (what I did, what I need, what I'll do next). Then he sleeps. A
  "needs" email blocks the task as "waiting on my friend: ...".
- **The leash, all in code** (`selfwake.py` constants): `SELF_WAKES_PER_DAY` 10,
  `SELF_WAKE_MIN_GAP_MIN` 10 (from now and between his timers), one new timer per
  quiet session, `NEED_EMAILS_PER_DAY` 5 (needs and done together, kept in the
  task store's `meta`). Over a cap the tool refuses and says why. In a quiet
  session `send_email` goes only to his friend unless the task is answering a
  contact's email.
- **No gist before sending.** `tell_friend` is a new exception to the
  say-it-first rule, beside meeting mode and the mail turn: nobody is there to
  hear it, and the email itself is the disclosure.
- **Nobody to say yes:** in a quiet session `_confirm_script` doesn't ask or wait;
  the script is denied as "no answer" and noted. A task blocked by three strikes
  is noted too. If the session ends without an email, `selfwake.end_quiet` sends
  one "needs you" email for those (still under the daily cap). An okay to run a
  script is never taken from an email; it waits for his friend in person.
- **What's waiting:** every email is kept, and the next time his friend wakes him
  (or talks to him during a quiet session), `_friend_back` says it first: "While
  you were away I ..., and I need ...". The tasks waiting on an answer are then
  unblocked and put in front, since his friend is there to answer.
- **An emailed answer:** a mail from his friend's address with `[task N]` in the
  subject goes to `_answer_turn` instead of the contact-mail turn: the task is
  current again and he carries on, quietly unless his friend is already talking
  to him. `mailwatch` lets such a mail through even if the friend isn't a contact.
- **Quiet hours** (`QUIET_FROM` 10 PM to `QUIET_TO` 7 AM): any wake he starts
  himself is quiet (his timers always are; a finished background script then
  too). Anything for his friend goes by email.
- **His friend stays in charge:** "Milo, cancel your timers" (`CANCEL_TIMERS_RE`)
  and `/timers [cancel]`; `cancel_schedule` works on them too. Space interrupts a
  quiet turn like any other.

Smoke: `_smoke_schedule.py` (its #7 sections; fake clock, mail faked).

## Meeting mode

A dedicated state in `loop.py` for recording and summarizing meetings. Entered
from asleep or awake on **"Milo start meeting"** (`is_start_meeting` — wake word
+ start phrase), exited on **"Milo stop meeting"** (`is_stop_meeting`), after
which Milo returns to **asleep**. **Typing `/m` does both** (`MEETING_TOGGLES`).

Typed lines during a meeting go through `_meeting_typed`, which drains them
before each capture:
- `/m` ends the meeting. Lines queued after it wait for the main loop.
- Other `/commands` run, except `/sleep`, which warns.
- Plain text is recorded as `[typed note] ...` in the transcript, so it reaches
  the minute summaries too.

The capture uses `listen`'s **`soft_stop`**, not `stop`. Enter only interrupts
*between* utterances, so a typed line never cuts off someone mid-sentence and
loses it, while `/m` in a quiet room still ends the meeting at once rather than
after the 30 s `MEETING_CAPTURE_ONSET_S`.

Flow (`run_meeting_mode()`):

1. Flushes any prior awake conversation to memory (`_on_sleep_or_exit()`) so chat
   doesn't mix into the meeting, then plays the pre-rendered **"Meeting mode
   started."** announcement.
2. **Silent recorder**: every utterance is transcribed and appended — Milo says
   nothing and never replies until the meeting ends. The raw transcript is
   written live to `data/meetings/meeting-<stamp>.txt` (crash-safe).
3. **Background minute summaries**: `_minute_worker` runs on a daemon thread and
   every `MEETING_MINUTE_S` (60 s) summarizes the pending segment into a
   **Key Ideas / Decisions Made / Q&A** block (`_summarize_minute`, forced-JSON
   via `chat_once_json`). Running off-thread means the mic never goes deaf. It's
   the only LLM caller during a meeting, so nothing contends with it. Note a
   meeting sends its full transcript to the chat endpoint — see [Chat LLM](#chat-llm).
4. On stop (or the `MEETING_MAX_S` safety cap), the worker flushes the last
   partial minute, then `_summarize_meeting` rolls all minutes into a final
   **Topics + Action Items** JSON summary.
5. **Auto-emails** the final summary + appended minutes to his friend
   (`mail.friend_address()`, `FRIEND_EMAIL` in `.env`) via `mail.send`. This is a deliberate exception
   to the `send_email` say-the-gist-first rule — the stop command is the consent.
6. **Writes the desktop copy** — `docs.write_doc(f"meeting-{stamp}.md", ...)`,
   rendered by `_render_doc_body` as markdown: `## Topics` / `## Action Items` /
   `## Minutes` / `## Full Transcript`. Same content as the email **plus** the
   verbatim transcript. The filename reuses the `stamp` from meeting *start*, so
   the desktop doc pairs 1:1 with `data/meetings/meeting-<stamp>.txt`. Runs
   *after* the email so a filesystem problem can never delay the send, and
   skips the `create_doc` confirmed flag for the same reason step 5 does.
   Note `when` can't be a filename — `docs._norm_rel` rejects `:` — so it goes in
   `title=` / the H1 instead.
7. Saves **only the final summary** (not the minutes) to memory via
   `memory_writer.store_summary` (topics→topics, action items→instructions).
8. Plays **"Meeting ended. Milo is asleep."** and returns.

`_summarize_minute` returns a **preformatted plain-text block** (`[9:03 AM]` +
`Key Ideas:` / `Decisions Made:` / `Q&A:` lines), not a dict — so `_minute_md`
re-shapes that same block into markdown by line prefix for the desktop copy,
passing unrecognized lines through verbatim. That's what carries the
`(summary unavailable)` fallback and its raw segment text intact. Making
`_summarize_minute` return structured data instead would be tidier but ripples
into `_summarize_meeting`, `_render_email_body`, the transcript tail, and the
smoke assertions — for a formatting-only gain.

Everything after capture is best-effort/try-wrapped — meeting mode always returns
cleanly to the loop. An empty meeting skips email/doc/memory. Ctrl-C mid-meeting
leaves the raw transcript on disk and exits via the loop's `try/finally`.

| Constant (`loop.py`) | Default | Effect |
|---|---|---|
| `FRIEND_EMAIL` (`.env`, read by `mail.friend_address()`) | the seeded contact's address | Where the summary is sent. |
| `MEETING_MINUTE_S` | 60.0 | Minute-summary cadence (NOT a timeout — how often the worker rolls up a segment). |
| `MEETING_FINAL_SUMMARY_TIMEOUT_S` | 240.0 | Read timeout for the final-summary call. The roll-up concatenates every minute note into one large prompt, so its CPU-only prefill is far slower than a single minute segment — the per-minute call keeps `chat_once_json`'s default 60 s, the final call needs more or it `ReadTimeout`s and falls back to an empty summary. |
| `MEETING_MAX_S` | 10800 | Safety cap (3 h) that auto-stops a runaway meeting. |
| `MEETING_DIR` | `data/meetings/` | Raw transcript files. |

Smoke: `_smoke_meeting.py` (offline — phrase detection + summary/email rendering
with `chat_once_json` monkeypatched; no mic, servers, email, or memory writes).

## Memory system (4 phases, all done)

The plan file lives at
`C:\Users\Milo\.claude\plans\we-re-going-to-create-gentle-tarjan.md`.

**Architecture** — the model is *human* memory: what just happened is
top-of-mind, each day fades it a little, and nothing is ever truly
forgotten (it drains into cold, where `recall` can pull it back).

- **Hot tier** = SQLite at `data/memory.db`, read as
  `ORDER BY date DESC, ROUND(score, 2) DESC, created_at DESC, rowid DESC` —
  **newest first**, score only within a day. The top 10 are injected. Mirrored in Chroma collection
  `hot_memories` so demotions are an embedding move with no re-embedding.
- **Cold tier** = Chroma collection `cold_memories` at `data/chroma/`.
- **Recall searches both tiers** (`memory.query_both`: hot + cold, nearest
  first, each hit tagged with its `tier`). Only 10 hot rows are injected, so
  without this the rest of hot couldn't be reached at all. Only cold hits get
  the `RECALL_BUMP`. `/memory <words>` uses the same search without bumping.
- **Embeddings** = `nomic-embed-text` v1.5 Q4_K_M via llama-server on
  `127.0.0.1:8081` (OpenAI-compatible `/v1/embeddings`, 768-dim). Picked over
  Ollama to avoid a second model-server dependency. **Still fully local** — the
  Groq switch covers chat inference only, not embeddings.
  - **Task prefixes, versioned.** nomic-embed-text v1.5 expects
    `search_document: ` on stored text and `search_query: ` on queries; without
    them a question barely matches the statement that answers it (measured: a
    KittenTTS memory was outside the top 10 for "what does Milo use for
    text-to-speech?", while a statement-shaped query found it at rank 1).
    `memory.embed(text, kind="document"|"query")` adds the prefix itself, but only
    when `meta.embed_version` says 2 (`memory.EMBED_VERSION`). A store whose
    vectors predate the stamp reads as 1 and keeps the raw form on both sides, so
    it never mixes forms. An empty store starts at 2. `_query` makes its own query
    vector (Chroma's `query_texts` would embed it as a document), so `recall` and
    `/memory <words>` both search in the query form.
  - **`_reindex_embeddings.py`** moves a store to the current form: run with Milo
    stopped and the embed server up. Dry run by default (re-embeds in memory,
    prints before/after ranks for sample questions, changes nothing); `--apply`
    backs up `memory.db` and `chroma/` to `data/backup-reindex-<stamp>/`, rewrites
    only the vectors (`update` with embeddings, so text and metadata are never
    copied), checks ids/text/metadata/SQLite rows are identical, then sets the
    stamp last. A future embedding-model change is a bump of `EMBED_VERSION` and a
    re-run. Smoke: `_smoke_memory.py` (offline, temp dir, fake nomic server;
    `MILO_SMOKE_REAL_EMBED=1` runs it against the real one).

**Thresholds and knobs** (in `memory.py`):

| Constant | Default | Effect |
|---|---|---|
| `PROMOTE_THRESHOLD` | 0.75 | Cold → hot when score crosses this (on RAG bump or initial write). |
| `NEW_MEMORY_FLOOR` | 0.75 (= promote) | **Every new memory is floored to this**, so all of them start hot. Applied once, in `memory_writer.store_summary`. |
| `DEMOTE_THRESHOLD` | 0.4 | Hot → cold during startup sweep. |
| `DECAY_PER_DAY` | 0.05 | Subtracted from every hot row once per day Milo runs (`decay_if_new_day`). |
| `RECALL_BUMP` | 0.05 | Score bump per RAG hit via `recall`. |

**Score is lifetime, date is rank.** Every new memory enters at 0.75 (or its
rubric score, if higher: the floor uses `max()`). Score then decides how long it
stays hot, `(0.75 − 0.4) / 0.05 ≈ 7` days Milo runs before it drains to cold,
and a rubric-1.0 memory lasts ~12. It no longer decides what's injected: that's
the 10 newest by `date`.

**Decay is once per day, not per startup.** `memory.decay_if_new_day()` keeps a
`last_decay` stamp (local date) in the `meta` table of `memory.db`. The first
start of a new day decays one step and restamps; later starts that day do
nothing. Check, decay, and stamp share one transaction. There's no catch-up: a
two-week break is one step. Per-startup decay aged memories by restarts (a dev
day of restarts took that day's memories to 0.65 by evening).

**What went wrong before (2026-10-19).** Three bugs stacked:
- Decay only updates SQLite, and the hot Chroma copy keeps the score it was
  stored with. `demote()` copied that **stale** score into cold, so cold filled
  with rows at 0.75–0.95, which a correct cold tier can't hold.
- One `recall` bump then re-promoted such a row at 0.8–0.95, and score-first
  ordering put it above everything formed that day.
- `_smoke.py`'s recall check bumped real rows on every run.

Fixes: `demote()` writes the live SQLite score into cold. Ordering is
date-first. `_smoke.py` stubs `bump_cold`. Existing bad rows are fixed once by
`_repair_memory_scores.py` (dry run by default; `--apply` backs up `memory.db` +
`chroma/` to `data/backup-<stamp>/` and sets every cold row ≥ 0.75 to 0.35, just
under `DEMOTE_THRESHOLD`; legit older cold rows below 0.75 are untouched). Run
it with Milo stopped. **Never read the hot Chroma `score`**: it's a stale copy.

Corollary: `created_at` is **not** an origin timestamp — `promote()` calls
`store_hot()`, which resets it. Only `date` reflects when a memory was formed, so
anything recency-related must sort on `date`.

**Scores are rounded to 2 decimals, deliberately.** `decay_all_hot` does
`ROUND(MAX(0, score - ?), 2)` and `fetch_hot_top` orders by `ROUND(score, 2)`.
Without this, repeated binary-float subtraction drifts: rows that should all read
0.55 become a mix of `0.55` and `0.5499999999999998`, which breaks the system two
ways — the recency keys never fire (the scores aren't *equal*, they differ at the
16th digit, so `score DESC` decides on noise), and a row crosses
`DEMOTE_THRESHOLD` a full session early (`0.45 - 0.05 = 0.39999999999999986 < 0.4`).
This is exactly the bug that had May memories outranking same-day ones.
`bump_cold` rounds for the same reason. If you retune `DECAY_PER_DAY` to
something with more decimals, widen the rounding to match.

**Phase status:**

1. **Phase 1 — ChromaDB setup**: `memory.py`, smoke `_smoke_memory.py`.
   Passes again (2026-10-19). It writes and deletes its own rows in the real DB.
2. **Phase 2 — writer + scoring**: `memory_writer.py`. Triggers: awake → asleep
   transition + Ctrl-C (try/finally in `loop.py`). `user` and `date` are filled
   by Python, not the LLM. `store_summary` is the single funnel for **every** new
   memory (sleep-time writer, `save_memory` tool, meeting final summary), which is
   why `NEW_MEMORY_FLOOR` is applied there and nowhere else. Smoke
   `_smoke_writer.py` (covers the floor arithmetic and the recency tiebreak).
3. **Phase 3 — startup injection + decay**: `_startup_memory_sweep()` runs
   `decay_if_new_day()` and `demote_below(0.4)` on startup, then `_build_memory_block()`
   appends a numbered list to `SYSTEM_PROMPT` via `_system_message()`. Format:
   `N. Oct 18 2026: <fact>` (first-person, no speaker label). The date is the row's
   `date` (when it was formed, never `created_at`) via `memory.fmt_date`, and
   `recall` results carry it the same way. Score numbers are omitted because
   they decay. Inject does NOT count as "recalled". Smoke `_smoke_phase3.py`.
   It runs entirely in a temp dir (`memory.SQLITE_PATH` / `CHROMA_DIR`
   redirected), and covers the demote score and daily decay.
4. **Phase 4 — RAG recall on demand**: now done as the `recall` *tool* rather
   than a regex trigger. Top-3 over hot + cold, +0.05 bump per cold hit,
   auto-promote ≥ 0.75. Always-top-3 (no similarity floor). Smoke `_smoke_phase4.py`:
   drives `tools.dispatch("recall", ...)` in a temp dir with a fake bag-of-words
   embed, so it runs offline (`MILO_SMOKE_REAL_EMBED=1` uses the server on 8081).

**Scoring rubric** (used by `memory_writer.SUMMARY_SYSTEM_PROMPT` and the
`save_memory` tool schema). Since `NEW_MEMORY_FLOOR` landed, score sets **how long
a memory stays hot, not whether it's kept** — everything is kept and starts hot,
and a higher score just means more decay sweeps survived. Both prompts are worded
that way; keep them in sync if you retune:

- 1.0 — critical: names, dates, addresses, hard commitments, strong preferences
- 0.7 — important: ongoing projects, recurring routines, notable opinions
- 0.4 — useful: light preferences, casual context
- 0.1 — small talk, jokes, filler (fades fastest)

**Memory is best-effort.** If `chromadb` import fails or the embed server is
down, `_MEMORY_OK` flips to `False` and every memory call site short-circuits.
The loop runs without recall/writeback rather than refusing to start.

## Web search

`tools.py:_tool_quick_search` tries three places, no API key anywhere:

1. **GitHub's API** first, when the query names a repo (`github`, `repo`, or an
   `owner/repo` shape). Spoken owners are squeezed (`WR-MAX 5.2` → `wr-max52`),
   every owner guess gets the exact `/repos/owner/name` try before any gets a
   fuzzy match against that owner's repo list (whisper mishears names:
   `openspace1word-game` → `openspace-game`), then GitHub's own search. A hit
   carries the raw README link, so the next step is one `read_page`.
2. **DuckDuckGo's HTML page.** Since Dec 2026 it answers scrapes with a bot
   check (HTTP 202, "anomaly"), which raises `_Blocked`.
3. **Bing's HTML page** (`li.b_algo`; links unwrapped from `ck/a?u=a1<base64>`).

A search where an engine was blocked or unreachable says so (`BLOCKED_SEARCH`:
"this says nothing about whether it exists"). The old result, `No results ...
(search may be rate-limited)`, made Milo tell his friend four times that a
public repo didn't exist. Any search, failed or not, turns on the `web` group so
`read_page` is there for a guessed link. Smoke: `_smoke_web.py` `test_search`.

**`read_page` has to be offered before he can use it.** It's in the `web` tool
group (#9), which `tools.pick_groups` opens from what was said. A link given
without `http` used to match nothing, so Milo searched for a URL he'd been
handed. Now a bare domain (`_DOMAIN_RE`: `github.com/owner/repo`,
`news.example.org`, but not `notes.md`) or a word like `github`, `repo`, or
`download` opens it, and `read_page` adds `https://` to a bare domain-shaped
link (`_with_scheme`) before `web.check_url` checks it as usual. Smoke:
`_smoke_web.py` `test_links_open_web`.

**`read_page(url, save_as=...)` saves a page instead of reading it back.** The
whole page text goes to a new desktop file through `docs.write_doc` (never
overwrites, a taken name is numbered, contained to `DOCS_DIR`), and the result
is the saved name plus a `SAVED_PREVIEW_CHARS` (600) preview. The text never
passes through the model, so a README isn't cut at `READ_PAGE_MAX_CHARS` or
retyped into `create_doc`, and the name goes straight into `send_email`'s
`attachments`. Ungated, like the folder tools: it only ever creates a file.
Smoke: `_smoke_web.py` `test_save_as` (temp `DOCS_DIR`, real desktop checked).

**Trying another way before asking.** `SYSTEM_PROMPT`'s "When a step fails" line:
an empty search isn't proof something doesn't exist, so open the likely link
with `read_page` (a GitHub repo is `github.com/owner/repo`); save or email a page
with `read_page` + `save_as`; ask only after two different ways fail. The
"Tasks" line makes `set_task` the first call for any job of two or more tools.
And sending to someone by name goes through `find_contact` first (also in the
`send_email` `to` description): without that, a live test emailed a made-up
`friend@example.com`. Measured 2026-12-15 on `gpt-oss-120b`, "find the GitHub
repo wr-max52/openspace-game, save the readme as Readme2will, and email it to
Will" went `set_task` → `web_search` → `read_page(save_as)` → `find_contact` →
`send_email(attachments)` in one round, ~3.5 s.

The `web-search-main/` directory contains an
**unrelated** MCP server (TypeScript, Google-targeted, `div.g` selectors) that
was the original inspiration — currently **not wired into Milo**. Future wire-in
would make `web_search` go through the MCP server instead of inline scraping;
until then, edits to `web-search-main/` don't affect Milo at runtime.

`read_page` (`web.py`) follows a result. **Only the public web**, because Milo
runs next to his own servers (8080-8082) and a home network, and a link in a
result or a page's redirect must not make him read them:

- http and https only; no `user:pw@`; no spaces, control characters or
  backslashes (where URL parsers disagree). The host is parsed with urllib3's
  parser, the one requests connects with.
- The host is resolved and **every** address must be public: loopback, private,
  link-local, multicast, reserved, CGNAT and unspecified are refused, and so is
  an IPv4 address inside IPv6 (`::ffff:`, 6to4, Teredo, NAT64).
- Redirects are followed by hand, at most `web.MAX_REDIRECTS` (5), each hop
  checked again.
- The same check runs on the **connected socket's peer** (`_PublicOnlyAdapter`),
  so DNS rebinding (public for the check, local a moment later) is refused
  before a byte is sent. That is why the session sets `trust_env = False`: no
  proxy from the environment, since through a proxy the peer is the proxy.
- One 10 s deadline for the whole fetch; the body is streamed and stopped at
  2 MB whatever `Content-Length` says; only `text/html` and `text/plain`.
- Decoded with the declared charset (header, then `<meta>`), else UTF-8 with
  replacement, never requests' ISO-8859-1 default (same trap as the SSE note).
  Scripts, styles, `nav`/`header`/`footer`/`aside` and control and invisible
  format characters are dropped.

**Page text is untrusted.** A page can say anything, including lines that read
like instructions to Milo. The result is labelled as the page's words, but the
label is not the defence: the confirm gates on `send_email`, `create_doc` and
the rest are what stop a page from making him act. Keep them.

Smoke: `_smoke_web.py` (offline: DNS and requests faked; the rebinding check
connects only to a listener it opens on 127.0.0.1).

## TTS backend

`speak._synth` is the one funnel for every synth: live replies, the
pre-rendered announcements, and `warmup_pool`. It tries **ElevenLabs** first and
falls back to the calling worker's **KittenTTS** model.

| Env var | Default | Notes |
|---|---|---|
| `ELEVENLABS_API_KEY` | *(none)* | Without it, everything goes to Kitten silently. Lives in `.env`. |
| `ELEVENLABS_VOICE_ID` | *(retired)* | Superseded by `/voice`; the voice now comes from `speak.VOICES` / `data/voice`. |
| `ELEVENLABS_MODEL` | `eleven_flash_v2_5` | The lowest-latency model. |

- **`output_format=pcm_24000`** returns raw 16-bit mono PCM at exactly
  `SAMPLE_RATE`, so there's no decode and no resample. It becomes float32 and
  joins the same pipeline as Kitten.
- **Fallback is per chunk.** A timeout or 5xx makes Kitten speak that one chunk,
  and the next chunk tries ElevenLabs again, so voices can mix within a reply
  during a blip. A **401/402 or `quota_exceeded`** latches ElevenLabs off for
  the rest of the process (`_eleven_off`), because a bad key or an empty quota
  never fixes itself and every chunk would otherwise wait on a doomed request.
  Failures bump `counters.TTS_ELEVEN_FAIL` and warn once.
- **`warmup_pool` still loads Kitten on every worker** and warms it with
  `_kitten` directly, so the fallback is instant rather than paying a model load
  mid-reply.
- `voice` arguments throughout are **Kitten** voice names. ElevenLabs uses
  the `/voice` pick (`speak.current_voice()`).

## TTS chunking

In `loop.py`:

| Constant | Default | Effect |
|---|---|---|
| `MIN_CHUNK_WORDS` | 5 | Don't emit chunks shorter than this. |
| `MAX_CHUNK_WORDS` | 20 | Force-emit at this many words even with no punctuation. |
| `SENTENCE_PUNCT` | `.!?` | Sentence-end chars. |

Lower `MAX_CHUNK_WORDS` → faster first audio, choppier prosody.

## Parallel TTS synth

`speak_streaming` (`loop.py`) uses a process-wide `ThreadPoolExecutor` defined
in `speak.py` (`get_executor()`, `warmup_pool()`, `_synth`). Each worker
thread holds its own `KittenTTS` instance via `threading.local` — the
underlying ONNX session is not thread-safe and must not be shared.

`audio_q` holds `Future` objects in submission order; the player thread calls
`future.result()` per item, so playback stays ordered while synth runs on
multiple workers underneath. Submission is non-blocking (`executor.submit`
returns immediately), so the main thread can keep pulling LLM tokens and
queueing chunks even while synth is in flight. The `audio_q` bound (8) caps
how far ahead the pipeline gets, and naturally backpressures the LLM stream
consumer when the player falls behind.

| Constant / env | Default | Effect |
|---|---|---|
| `MILO_TTS_PARALLELISM` (env) → `speak.TTS_PARALLELISM` | 2 | Pool worker count. Each worker ≈ one extra `KittenTTS` instance (~50-150MB RAM for `kitten-tts-mini`). |

**Why ~2 instead of more**: KittenTTS's phonemizer runs pure-Python under the
GIL; only the ONNX `session.run` slice is GIL-released. Raw speedup over
serial is small (often within noise). The real win is **queue depth**:
variance in per-chunk synth time is absorbed by the future queue, so the
player doesn't starve when a single chunk happens to be slow. Bump to 3 if
you still hear gaps; expect diminishing returns beyond that.

`warmup_pool()` runs at startup (called from `main()` before
`_prerender_announcements()`). It uses a `threading.Barrier` to force all N
workers to instantiate concurrently — otherwise one fast worker could service
all warmup tasks and leave the others uninitialized. Announcements then
render on the same workers (no third singleton instance in the loop process).

Smoke: `_smoke_tts.py` exercises warmup + parallel/serial submission,
asserts ndarrays come back in submission order, prints a rough speedup.
Loading the real KittenTTS makes it slower than `_smoke.py`, so it's
intentionally a separate file.

## Working in this repo

- Use the venv python: `apps\milo-python\.venv\Scripts\python.exe`.
- After touching `llm.py`, run `_smoke_llm.py` — it hits the real endpoint and
  checks streaming, **no leaked chain-of-thought**, tool-call accumulation, and
  forced-JSON mode. The CoT assertion is the important one: a regression there
  makes Milo speak the model's thinking out loud. Its first check
  (`_check_retry`) is **offline** — it monkeypatches `llm.requests.post` and
  asserts 429 retries / 401 fails fast, so it runs without a key or a network.
- After touching a memory module, run the matching `_smoke_*.py` — they
  exercise the full chroma/sqlite/embed-server path.
- After touching `docs.py` or the document tools, run `_smoke_docs.py` — it's
  offline and redirects `DOCS_DIR` to a temp dir, so it's safe to run anytime.
- After touching `skills.py`, the skill tools, or `_spends_budget`, run
  `_smoke_skills.py` — offline, temp-dir redirected, safe anytime.
- After touching `addons.py` or `skills.py`, run `_smoke_addons.py` — offline,
  temp-dir redirected, stdlib only (no venv needed), safe anytime.
- After touching `_reply`, `_next_batch`, `_batch_messages`, or the resume path
  (`_can_resume` / `_resume_task` / `_friend_turn`), run `_smoke_batches.py` — offline (LLM, TTS, and dispatch faked), safe anytime.
- After touching `tasks.py` or the task tools, run `_smoke_tasks.py` and
  `_smoke_batches.py` — both offline, and both redirect `tasks.DB_PATH` to a temp dir.
- After touching `contacts.py` or the contact tools, run `_smoke_contacts.py` —
  it's offline, redirects `contacts.DB_PATH` to a temp dir, and asserts the real
  `data/contacts.db` is untouched, so it's safe to run anytime.
- After touching `models.py`, `llm.set_model` / `probe` / `REASONING`, or
  `_slash_command`, run `_smoke_model.py` (offline), then `_smoke_llm.py`.
- After touching `keys.py`, the prompt functions in `ui.py`, or `next_input`,
  run `_smoke_keys.py` and `_smoke_ui.py` — both offline. Then type to Milo for
  real: Ctrl-C still exiting is the thing no smoke test can check.
- After touching `web.py` or `read_page`, run `_smoke_web.py` (offline).
- After touching `mailwatch.py`, `mail.py`'s watch helpers, or `next_input`,
  run `_smoke_mailwatch.py` (offline).
- After touching `schedule.py`, the schedule table in `tasks.py`, the schedule
  tools, `_due_turn`, `next_input`, `selfwake.py`, `wake_me` / `tell_friend`, or
  the quiet session (`_begin_quiet` / `_end_quiet` / `_friend_back`), run
  `_smoke_schedule.py` (offline: fake clock, temp `tasks.DB_PATH` and
  `sessions.DB_PATH`, speech/email/LLM recorded).
- After touching `mail.py` or the email tools, run `_smoke_email.py` — it needs
  a valid `token.json` (run `auth_gmail.py` once first) and hits the real
  mailbox (read-only unless `MILO_SMOKE_SEND=1`).
- After touching `health.py`, `counters.py`, or any counter call site, run
  `_smoke_health.py` — it's fully offline (every probe monkeypatched), so it's
  safe anytime. `python health.py` prints a real report plus its wall clock,
  which is the fastest way to eyeball the phrasing.
- After touching `ui.py` **or any print site**, run `_smoke_ui.py` — it's fully
  offline and needs no terminal, so it's safe anytime. Its `== no bare prints ==`
  block fails on a leftover `print(` in any runtime module, which is the thing
  most likely to drift. `python -c "import loop"` is the fastest import-cycle
  check. To eyeball the phrasing, drive the loop — the rendering only really
  reads right at a real terminal width.
- After touching `sessions.py`, `_mark_wake`, `_on_sleep_or_exit`, the
  memory writer's `session_line`, `my_sessions` or `/sessions`, run
  `_smoke_sessions.py` (offline; redirects `sessions.DB_PATH` to a temp dir and
  fakes the memory writer's LLM call and memory store).
- After touching `history.py`, `search_history`, `/history`, or where
  `_on_sleep_or_exit` / `run_meeting_mode` hand words to it, run
  `_smoke_history.py` (offline; temp-dir history and session files, runs every
  check on FTS5 and again on the LIKE fallback).
- **When adding a tool**, three places need the name: `TOOLS_SCHEMA`,
  `_HANDLERS`, and `loop.TOOL_LABEL_TEXTS`. A missing label is silently skipped
  at play time rather than raising. `_smoke.py`'s `== tool wiring ==` block
  checks all three. The prompt doesn't list tools: add a line to
  `SYSTEM_PROMPT` only for behavior the schema can't carry.
- **`SYSTEM_PROMPT` (rewritten 2026-10-19)** is first person and in short
  sections: who I am, how I talk, before I act (one confirm rule for all five
  writers; `save_memory` left the list in #16), tasks, what I can't do, email and contacts, files, skills,
  web_search, check_health. ~3.0k chars, down from 7.2k: the 30-tool list
  repeated the schemas and is gone, and `pbi_mcp`'s id rules moved into its
  schema. The memory block header is "Things I remember:" to match.
- The conversation buffer `_history` only holds user/assistant text pairs; the
  tool-call assistant turns and tool result messages live only within the
  current `reply()` call so the Phase 2 summarizer sees clean pairs.
- The system prompt is composed *fresh each turn* by `_system_message()`
  (base prompt + hot memory block).
- **In-session rolling history**: each `reply()` ships the exchanges since
  `_history_start` word for word, plus the current user message, up to
  `HISTORY_MAX_CHARS` together with a short first-person note at the top, via
  `_recent_history_messages()`. Past that, after he has answered, the oldest
  half is folded into the note in the background (`compress_old`, the same
  helper as the task step log); the fold lands only at the next turn's start,
  so a turn's rounds all see the same history. If the summary fails it falls
  back to the last `HISTORY_TURN_PAIRS` (10) pairs. `_history` itself stays
  unbounded inside an awake session so the memory writer sees the full
  transcript at sleep; the note ends at sleep too. Cross-session continuity
  comes from the hot-memory block, not the buffer — `_history` is drained on
  every sleep. After touching any of this, run `_smoke_history.py` (offline).
- `_speak_goodbye()` is intentionally history-free — the meta-cue prompt
  shouldn't be biased by what his friend just said.
- For UI changes here (none today; this is a CLI/voice app), prefer to drive
  the loop end-to-end (talk to Milo) rather than only running smoke tests.

## Existing READMEs

- `README-MILO-LOOP.md` — **current.** Operator's guide to the loop (run steps,
  wake word, tools, memory, chunker/VAD/TTS knobs, common errors). Refreshed to
  match the tool-calling + memory + email architecture; defers to this file for
  full detail.
- `README-MILO-STT.md`, `README-MILO-TTS.md`, `README-MILO-SERVER.md` — older
  STT, TTS, and llama-server setup notes. Still accurate for their narrow scope
  but predate the tool-calling rewrite.
