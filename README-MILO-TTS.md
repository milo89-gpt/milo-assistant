# Milo — KittenTTS (Phase 3)

Phase 3 adds **local text-to-speech** to the Milo runtime using
[KittenTTS](https://github.com/KittenML/KittenTTS) — a ~25 MB ONNX model that
runs on CPU. No microphone, no streaming, no agent loop yet. The Python is
shaped so the eventual loop can `from speak import speak` and call it
directly.

## Folder layout (Phase 3 additions)

```
C:\Users\milo\milo\
├── apps\
│   ├── llama.cpp\                          (Phase 1)
│   ├── whisper.cpp\                        (Phase 2)
│   ├── python312\                          (portable CPython 3.12.13, no installer)
│   └── milo-python\
│       ├── .venv\                          (venv from apps\python312, with kittentts + sounddevice + soundfile + numpy)
│       ├── speak.py                        (module + CLI + interactive REPL)
│       └── requirements.txt
├── models\
│   ├── qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf  (Phase 1)
│   ├── qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf  (Phase 1)
│   ├── stt\ggml-base.en.bin                (Phase 2)
│   └── tts\                                (KittenTTS / HuggingFace cache; auto-populated)
├── audio\
│   ├── input\test.wav                      (Phase 2)
│   └── output\
│       └── milo-hello.wav                  (produced by test-kitten-tts.cmd)
├── start-llama-server.cmd                  (Phase 1)
├── test-whisper-stt.cmd                    (Phase 2)
├── test-kitten-tts.cmd                     (this phase: canned smoke test)
├── speak.cmd                               (this phase: interactive REPL)
└── README-MILO-TTS.md                      (this file)
```

## How to rebuild the venv from scratch

This project uses a **portable Python** (no MSI installer) so it stays
self-contained and doesn't touch system PATH. If `apps\python312\` or the
venv is missing, recreate them:

```powershell
# 1) Re-download portable Python 3.12 (only if apps\python312 is missing)
$url = 'https://github.com/astral-sh/python-build-standalone/releases/download/20260510/cpython-3.12.13%2B20260510-x86_64-pc-windows-msvc-install_only.tar.gz'
$tgz = "$env:TEMP\milo-python-portable.tar.gz"
Invoke-WebRequest -Uri $url -OutFile $tgz -UseBasicParsing
& tar.exe -xzf $tgz -C 'C:\Users\milo\milo\apps'
Rename-Item 'C:\Users\milo\milo\apps\python' 'python312'

# 2) Create the venv from the portable Python
& 'C:\Users\milo\milo\apps\python312\python.exe' -m venv 'C:\Users\milo\milo\apps\milo-python\.venv'

# 3) Install deps into the venv (use the venv's python directly, no activation)
$vpy = 'C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe'
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r 'C:\Users\milo\milo\apps\milo-python\requirements.txt'
```

Verify:
```powershell
& 'C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe' -c "import kittentts, sounddevice, soundfile, numpy; print('ok')"
```

> **Why portable Python instead of the system one?** This box couldn't install
> the python.org MSI cleanly (`C:\Windows\Temp` permissions cause MSI errors
> 2502/2503 → 0x80070643). The portable build sidesteps Windows Installer
> entirely.

## How to run the canned smoke test

Double-click `test-kitten-tts.cmd`, or from a terminal:

```
C:\Users\milo\milo\test-kitten-tts.cmd
```

It speaks **"Hi, I'm Milo. Do you know about jazz?"** through your default
audio output and writes `audio\output\milo-hello.wav` (24 kHz mono PCM16).

First run is slower: KittenTTS downloads the model weights from Hugging Face
(~25 MB) into `models\tts\`. Subsequent runs reuse the cache.

## How to run the interactive prompt

Double-click `speak.cmd`, or from a terminal:

```
C:\Users\milo\milo\speak.cmd
```

You'll see:

```
Milo TTS - voice=Jasper. Type a line and press Enter to speak.
Blank line or Ctrl-C to exit.
speak>
```

Type any line, press Enter, hear it. The model loads on the first utterance
only, so subsequent lines come back quickly. Blank line or Ctrl-C exits.

## Changing the voice

KittenTTS ships with these voices:

| Voice  | Notes                    |
|--------|--------------------------|
| Bella  | Feminine, warm           |
| Jasper | Masculine, warm (default)|
| Luna   | Feminine, soft           |
| Bruno  | Masculine, deep          |
| Rosie  | Feminine, bright         |
| Hugo   | Masculine, neutral       |
| Kiki   | Feminine, expressive     |
| Leo    | Masculine, expressive    |

Two ways to switch:

- **Per-call, ad-hoc:**
  ```
  C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe C:\Users\milo\milo\apps\milo-python\speak.py "Try this voice" --voice Luna
  ```

- **Project default:** edit `DEFAULT_VOICE` at the top of
  `apps\milo-python\speak.py`.

## What success looks like

- `test-kitten-tts.cmd` plays the greeting through speakers and the WAV file
  appears at `audio\output\milo-hello.wav`.
- `speak.cmd` prints the `speak>` prompt, accepts lines, and speaks them.
- The console prints no Python tracebacks.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `[ERROR] Python venv not found` | venv wasn't built, or path is wrong | Rebuild venv (see above). |
| `apps\python312\python.exe` missing | Portable Python folder was deleted or never extracted | Re-run the download+extract block in "How to rebuild the venv". |
| `tar.exe` not found | Older Windows (pre-1803) | All scripts here assume Windows 10/11 with native `tar.exe`. Either upgrade or extract the tarball with 7-Zip manually. |
| `pip` install hangs / TLS error on the wheel URL | Network/firewall | Download the wheel manually and `pip install path\to\kittentts-0.8.1-py3-none-any.whl`. |
| `PortAudioError: Error querying device` | No default audio output device | Check Windows Sound settings — ensure a default output exists; some headless minis need to enable HDMI audio output or plug something in. |
| First utterance hangs ~10 s | One-time KittenTTS / HF model download | Wait it out; subsequent utterances are fast. |
| Audio plays but sounds garbled | Sample-rate mismatch on the playback device | sounddevice should resample automatically; if not, set Windows default output to 24 kHz or 48 kHz. |

## Next planned phase

1. **Manual end-to-end** — feed a wav through STT → llama-server → TTS by
   hand to validate the chain works before automating it.
2. **Python loop** — `apps\milo-python\loop.py`: mic capture → whisper.cpp →
   llama-server (HTTP, port 8080) → `speak()` → speaker. Logs in `logs\`.

Until then: TTS is callable via the CLI or REPL, no automation, no mic.
