@echo off
setlocal

REM ============================================================
REM   Milo - whisper.cpp STT smoke test
REM   Transcribes audio\input\test.wav and prints to terminal.
REM ============================================================

set "EXE=C:\Users\milo\milo\apps\whisper.cpp\build\bin\Release\whisper-cli.exe"
set "MODEL=C:\Users\milo\milo\models\stt\ggml-base.en.bin"
set "WAV=C:\Users\milo\milo\audio\input\test.wav"

echo.
echo [Milo] whisper.cpp STT smoke test
echo [Milo]   exe   : %EXE%
echo [Milo]   model : %MODEL%
echo [Milo]   wav   : %WAV%
echo.

if not exist "%EXE%" (
    echo [ERROR] whisper-cli executable not found:
    echo         %EXE%
    echo.
    echo Build whisper.cpp first. From C:\Users\milo\milo\apps\whisper.cpp:
    echo   cmake -B build
    echo   cmake --build build --config Release
    echo.
    pause
    exit /b 1
)

if not exist "%MODEL%" (
    echo [ERROR] Model file not found:
    echo         %MODEL%
    echo.
    echo Download the base.en GGML model into models\stt\, see README-MILO-STT.md.
    echo.
    pause
    exit /b 1
)

if not exist "%WAV%" (
    echo [ERROR] Test WAV not found:
    echo         %WAV%
    echo.
    echo Drop a 16 kHz mono WAV file at the path above and re-run.
    echo To convert: ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le "%WAV%"
    echo.
    pause
    exit /b 1
)

echo [Milo] Transcribing...
echo --------------------------------------------------------------
"%EXE%" -m "%MODEL%" -f "%WAV%" -l en
set "RC=%ERRORLEVEL%"
echo --------------------------------------------------------------

if not "%RC%"=="0" (
    echo.
    echo [ERROR] whisper-cli exited with code %RC%.
    echo Common causes:
    echo   - WAV is not 16 kHz mono PCM ^(convert with ffmpeg, see above^)
    echo   - Model file corrupt; re-download ggml-base.en.bin
    echo   - whisper-cli built against a different ggml backend
    echo.
    pause
) else (
    echo.
    echo [Milo] Transcription complete.
    pause
)

endlocal
