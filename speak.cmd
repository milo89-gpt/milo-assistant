@echo off
setlocal

REM ============================================================
REM   Milo - interactive TTS prompt
REM   Type a line and press Enter to hear it. Blank line to exit.
REM ============================================================

set "PY=C:\Users\milo\milo\apps\milo-python\.venv\Scripts\python.exe"
set "SCRIPT=C:\Users\milo\milo\apps\milo-python\speak.py"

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

"%PY%" "%SCRIPT%"
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [ERROR] speak.py exited with code %RC%.
    pause
)

endlocal
