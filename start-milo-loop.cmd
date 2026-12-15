@echo off
setlocal

REM UTF-8 console, or ui.py's glyphs fall back to ASCII. Not cosmetic: on the
REM default cp1252 codepage ui._detect_ascii() trips and you get *, L, ~, >
REM instead of the real marks. PYTHONIOENCODING covers the redirected case
REM (loop.py > log.txt), where the console codepage doesn't apply.
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
title Milo

REM ============================================================
REM   Milo - agent loop launcher (Phase 4)
REM   mic -> VAD -> whisper -> wake-word -> Groq gpt-oss-120b -> TTS
REM ============================================================

set "PY=C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe"
set "SCRIPT=C:\Users\milo\milo\apps\milo-python\loop.py"
set "WHISPER=C:\Users\milo\milo\apps\whisper.cpp\build\bin\Release\whisper-cli.exe"
set "STT_MODEL=C:\Users\milo\milo\models\stt\ggml-base.en.bin"
set "GROQ_URL=https://api.groq.com/"
set "WHISPER_URL=http://127.0.0.1:8082/"

echo.
echo [Milo] Agent loop launcher
echo [Milo]   python  : %PY%
echo [Milo]   script  : %SCRIPT%
echo [Milo]   whisper : %WHISPER%
echo [Milo]   stt     : %STT_MODEL%
echo [Milo]   chat    : Groq ^(see .env / MILO_LLM_BASE_URL^)
echo.

if not exist "%PY%" (
    echo [ERROR] Python venv not found:
    echo         %PY%
    echo Build the venv first, see README-MILO-TTS.md.
    pause
    exit /b 1
)

if not exist "%SCRIPT%" (
    echo [ERROR] loop.py not found:
    echo         %SCRIPT%
    pause
    exit /b 1
)

if not exist "%WHISPER%" (
    echo [ERROR] whisper-cli.exe not found:
    echo         %WHISPER%
    echo Build whisper.cpp first, see README-MILO-STT.md.
    pause
    exit /b 1
)

if not exist "%STT_MODEL%" (
    echo [ERROR] whisper STT model not found:
    echo         %STT_MODEL%
    echo Download ggml-base.en.bin into models\stt\, see README-MILO-STT.md.
    pause
    exit /b 1
)

REM Chat runs on Groq now, so there is NO local llama-server gate here. The API
REM key / endpoint check lives in llm.configured(), called by loop.py at startup
REM (one source of truth - parsing .env in batch would just drift).
REM Local llama-server is still available as a fallback: set
REM MILO_LLM_BASE_URL=http://127.0.0.1:8080/v1 in .env and start it.
echo [Milo] Pinging Groq (optional)...
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri '%GROQ_URL%' -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [Milo] WARNING: %GROQ_URL% not reachable - offline? Chat will fail until it is.
) else (
    echo [Milo] Groq is reachable.
)

REM whisper-server is OPTIONAL: STT falls back to whisper-cli.exe if it's down.
echo [Milo] Pinging whisper-server (optional)...
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri '%WHISPER_URL%' -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [Milo] whisper-server not up on 8082 - using cold whisper-cli fallback.
    echo [Milo]   ^(start start-whisper-server.cmd for warm, lower-latency STT^)
) else (
    echo [Milo] whisper-server is up.
)

echo [Milo] Pre-flight checks passed. Starting the loop...
echo [Milo] (Ctrl-C in this window to stop.)
echo.

"%PY%" "%SCRIPT%"
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
    echo [ERROR] loop.py exited with code %RC%.
    echo Common causes:
    echo   - PortAudioError: no default audio input device
    echo   - venv missing deps ^(silero-vad, sounddevice, kittentts, requests, soundfile^)
    echo   - GROQ_API_KEY missing from .env ^(exit code 1 before the mic warms up^)
    echo.
    pause
) else (
    echo [Milo] loop stopped cleanly.
    pause
)

endlocal
