# Milo — whisper.cpp STT (Phase 2)

Phase 2 adds **local speech-to-text** to the Milo runtime via
[whisper.cpp](https://github.com/ggml-org/whisper.cpp). No microphone capture,
no streaming, no wake-word, no Python loop yet — just a repeatable, offline
transcription of a WAV file to terminal.

## Folder layout

```
C:\Users\milo\milo\
├── apps\
│   ├── llama.cpp\                        (Phase 1)
│   └── whisper.cpp\
│       ├── build\bin\Release\whisper-cli.exe
│       ├── samples\jfk.wav               (built-in 16k mono sample)
│       └── CMakeLists.txt
├── models\
│   ├── qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf   (Phase 1)
│   ├── qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf   (Phase 1)
│   └── stt\
│       └── ggml-base.en.bin              (~141 MB, English-only base model)
├── audio\
│   ├── input\
│   │   └── test.wav                      (seeded from samples\jfk.wav)
│   └── output\                           (reserved for later phases)
├── logs\
│   ├── whisper-cmake-configure.log
│   └── whisper-cmake-build.log
├── start-llama-server.cmd                (Phase 1)
├── test-whisper-stt.cmd                  (this phase)
├── README-MILO-SERVER.md                 (Phase 1)
├── README-MILO-STT.md                    (this file)
└── scripts.txt                           (older ad-hoc notes)
```

## How to build whisper.cpp

Already done as part of the Phase 2 setup, but to rebuild:

```bat
set CMAKE="C:\Users\Milo\tools\cmake-4.3.2-windows-x86_64\cmake-4.3.2-windows-x86_64\bin\cmake.exe"
cd C:\Users\milo\milo\apps\whisper.cpp
rmdir /s /q build 2>nul
%CMAKE% -B build
%CMAKE% --build build --config Release
```

Resulting executable:

```
C:\Users\milo\milo\apps\whisper.cpp\build\bin\Release\whisper-cli.exe
```

(If your build produces it elsewhere — e.g. `build\bin\whisper-cli.exe` without
the `Release\` segment, depending on the CMake generator — edit `EXE` in
`test-whisper-stt.cmd` to match.)

## Where the STT model lives

```
C:\Users\milo\milo\models\stt\ggml-base.en.bin
```

To re-download manually:

```powershell
$url  = 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin'
$dest = 'C:\Users\milo\milo\models\stt\ggml-base.en.bin'
Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
```

Other model sizes (`tiny.en`, `small.en`, `medium.en`, `large-v3`) come from the
same Hugging Face repo — drop them in the same folder and point `MODEL` in
`test-whisper-stt.cmd` at the new file. Bigger = more accurate, more RAM, slower.

## Where to put test WAV files

```
C:\Users\milo\milo\audio\input\test.wav
```

**Format requirements:** 16 kHz, mono, signed 16-bit PCM (`.wav`).

If your source audio is something else, convert it with ffmpeg:

```bat
ffmpeg -i source.mp3 -ar 16000 -ac 1 -c:a pcm_s16le C:\Users\milo\milo\audio\input\test.wav
```

A default `test.wav` (copied from `apps\whisper.cpp\samples\jfk.wav`) is seeded
so the smoke test works out of the box.

## How to run the smoke test

Double-click `test-whisper-stt.cmd`, or from a terminal:

```
C:\Users\milo\milo\test-whisper-stt.cmd
```

The script:
1. Verifies `whisper-cli.exe`, the model file, and `test.wav` all exist.
2. Runs `whisper-cli -m <model> -f <wav> -l en`.
3. Streams the transcript (with timestamps) to the terminal.
4. Pauses on error so the window stays open.

## What success looks like

For the seeded JFK sample, expect output similar to:

```
[00:00:00.000 --> 00:00:11.000]   And so my fellow Americans, ask not what your country can do for you,
                                  ask what you can do for your country.
```

For your own audio, the transcript should match what you hear, modulo
punctuation/casing quirks from the base model.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `[ERROR] whisper-cli executable not found` | Build didn't produce the binary, or it's at a different sub-path | Rebuild (see above). If the file lives at `build\bin\whisper-cli.exe` instead, update `EXE` in `test-whisper-stt.cmd`. |
| `[ERROR] Model file not found` | gguf/ggml missing or wrong name | Re-download `ggml-base.en.bin` into `models\stt\`. |
| `[ERROR] Test WAV not found` | Nothing at `audio\input\test.wav` | Copy a WAV in, or run `Copy-Item apps\whisper.cpp\samples\jfk.wav audio\input\test.wav`. |
| `whisper-cli exited with code <N>`, mentions "WAV format" or "sample rate" | WAV isn't 16 kHz mono PCM | Convert with the `ffmpeg` line above. |
| Transcript is gibberish or empty | Audio is too quiet, mostly silence, non-English, or speakers far from mic | Try a louder/cleaner clip first; for non-English, switch to the multilingual `ggml-base.bin` (no `.en`) and pass `-l <lang>`. |
| Transcript ok but very slow | base.en on CPU is ~1–3× realtime on a mini PC; that's expected | Use `tiny.en` for faster, less accurate; or upgrade hardware. |

## Next planned phase

1. **TTS** — install **KittenTTS**, get local speech synthesis working.
2. **Manual end-to-end test** — feed a WAV through STT → llama-server → TTS by
   hand to validate the chain before automating it.
3. **Python loop** — minimal `mic → Whisper → llama-server → KittenTTS →
   speaker` pipeline with logs in `logs\`.

Until then: STT is offline-file-only, manually invoked, no microphone capture.
