@echo off
setlocal

REM ============================================================
REM   Milo - KittenTTS smoke test
REM   Speaks the canned greeting and writes audio\output\milo-hello.wav
REM ============================================================

set "PY=C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe"
set "SCRIPT=C:\Users\milo\milo\apps\milo-python\speak.py"
set "OUTDIR=C:\Users\milo\milo\audio\output"
set "OUT=%OUTDIR%\milo-hello.wav"

echo.
echo [Milo] KittenTTS smoke test
echo [Milo]   python : %PY%
echo [Milo]   script : %SCRIPT%
echo [Milo]   output : %OUT%
echo.

if not exist "%PY%" (
    echo [ERROR] Python venv not found:
    echo         %PY%
    echo Build the venv first, see README-MILO-TTS.md.
    pause
    exit /b 1
)

if not exist "%SCRIPT%" (
    echo [ERROR] speak.py not found:
    echo         %SCRIPT%
    pause
    exit /b 1
)

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

echo [Milo] Synthesizing and playing...
"%PY%" "%SCRIPT%" "Hi, I'm Milo. Do you know about jazz?" --save "%OUT%"
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [ERROR] TTS exited with code %RC%.
    echo Common causes:
    echo   - venv missing dependencies ^(rebuild from requirements.txt^)
    echo   - PortAudio error: no default audio output device
    echo   - First-run model download failed ^(network^)
    echo.
    pause
) else (
    echo.
    echo [Milo] Done. WAV written to %OUT%.
    pause
)

endlocal
