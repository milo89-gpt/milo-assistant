# Milo — llama-server (Phase 1)

Local voice-assistant runtime on a Windows mini PC. Phase 1 only covers the LLM
backend: a repeatable, self-checking launcher for `llama-server` bound to
`127.0.0.1:8080`. STT, TTS, and the Python loop come in later phases.

## Folder layout

```
C:\Users\milo\milo\
├── apps\
│   └── llama.cpp\
│       └── build\bin\Release\llama-server.exe
├── models\
│   ├── Qwen3.5-4B-Q4_K_M.gguf                          (current chat model)
│   ├── qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf  (7B fallback)
│   └── qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf  (7B fallback)
├── logs\                         (reserved for future phases; empty for now)
├── start-llama-server.cmd        (this phase)
├── README-MILO-SERVER.md         (this file)
└── scripts.txt                   (older ad-hoc notes; ignore)
```

## How to start the server

Double-click `start-llama-server.cmd`, or from any terminal:

```
C:\Users\milo\milo\start-llama-server.cmd
```

The script:

1. Echoes the host, port, context size, GPU layers, exe path, and model path.
2. Verifies `llama-server.exe` and the gguf exist; prints a friendly error and
   pauses if either is missing.
3. Launches `llama-server` in the foreground with:
   - `-c 8192` context
   - `-ngl 0` (CPU only)
   - `--jinja` (tool calling) `--reasoning off` (suppress Qwen3.5 `<think>` output)
   - `--host 127.0.0.1 --port 8080`
4. Pauses on non-zero exit so the error stays readable.

Closing the window (or Ctrl+C) stops the server.

## How to verify it's working

No separate test script in this phase — verification is manual.

- **Browser**: open <http://127.0.0.1:8080> — the bundled llama.cpp web UI
  should load and you can chat with the model directly.
- **Terminal** (PowerShell, in another window):

  ```powershell
  Invoke-RestMethod http://127.0.0.1:8080/v1/models
  ```

  Should return a JSON object listing the loaded model.

## What success looks like

- The .cmd window shows the path echoes and the pre-flight "checks passed"
  line.
- `llama-server` logs `main: server is listening on 127.0.0.1:8080` (exact
  wording varies by build) and then `all slots are idle`.
- The web UI at <http://127.0.0.1:8080> loads and answers a prompt.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `[ERROR] Model file not found` | gguf missing or renamed | Put `Qwen3.5-4B-Q4_K_M.gguf` into `models\` (single file). Or fall back to the 7B by editing the `MODEL` line in `start-llama-server.cmd`. |
| `missing tensor 'blk.32.ssm_conv1d.weight'` | A public Qwen3.5 GGUF that keeps the MTP/NextN layer (`block_count 33`) | Use the self-converted GGUF (vendored `convert_hf_to_gguf.py` strips MTP → `block_count 32`). Don't drop in bartowski/unsloth GGUFs for this arch. |
| `[ERROR] llama-server executable not found` | llama.cpp not built or build dir moved | Rebuild: `cmake --build C:\Users\milo\milo\apps\llama.cpp\build --config Release` |
| `llama-server exited with code <N>` immediately after launch, mentioning bind/address | Port 8080 already in use | `netstat -ano \| findstr :8080` to find the PID, then `taskkill /PID <pid> /F`. Or edit `PORT` in `start-llama-server.cmd`. |
| Browser can't connect, no `.cmd` window open | Server isn't running | Start it via `start-llama-server.cmd` first. |
| `.cmd` window vanishes instantly | Pre-flight failed but `pause` didn't trigger (rare) | Open `cmd.exe` first, then run the script from there to see the error. |

## Next planned phase

1. **STT** — install `whisper.cpp` (build alongside llama.cpp under `apps\`).
2. **TTS** — install **KittenTTS**.
3. **Python loop** — minimal mic → Whisper → llama-server (this server) →
   KittenTTS → speaker pipeline. Logs land in `logs\`.

Until then: server is local-only, manual start, no auto-launch, no LAN
exposure.
