@echo off
setlocal

REM ============================================================
REM   Milo - llama-server (embeddings)
REM   Second instance: nomic-embed-text gguf, 127.0.0.1:8081
REM   Chat server stays on 8080. Run both at once.
REM ============================================================

set "EXE=C:\Users\milo\milo\apps\llama.cpp\build\bin\Release\llama-server.exe"
set "MODEL=C:\Users\milo\milo\models\nomic-embed-text-v1.5.Q4_K_M.gguf"
set "HOSTADDR=127.0.0.1"
set "PORT=8081"
set "CTX=2048"
set "NGL=0"

echo.
echo [Milo-embed] Starting llama-server (embeddings mode)
echo [Milo-embed]   host : %HOSTADDR%
echo [Milo-embed]   port : %PORT%
echo [Milo-embed]   ctx  : %CTX%
echo [Milo-embed]   ngl  : %NGL%
echo [Milo-embed]   exe  : %EXE%
echo [Milo-embed]   model: %MODEL%
echo.

if not exist "%EXE%" (
    echo [ERROR] llama-server executable not found:
    echo         %EXE%
    pause
    exit /b 1
)

if not exist "%MODEL%" (
    echo [ERROR] Embedding model not found:
    echo         %MODEL%
    echo.
    echo Download nomic-embed-text-v1.5.Q4_K_M.gguf from:
    echo   https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF
    echo and place it in C:\Users\milo\milo\models\
    pause
    exit /b 1
)

echo [Milo-embed] Pre-flight checks passed. Launching...
echo.

REM Newer llama.cpp uses --embeddings (plural). If your build errors with
REM "unknown argument", swap for --embedding.
"%EXE%" ^
    -m "%MODEL%" ^
    --embeddings ^
    --pooling mean ^
    -c %CTX% ^
    -ngl %NGL% ^
    --host %HOSTADDR% ^
    --port %PORT%

set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [ERROR] llama-server (embed) exited with code %RC%.
    echo Common causes:
    echo   - Port %PORT% already in use ^(netstat -ano ^| findstr :%PORT%^)
    echo   - Model file corrupt or wrong format
    echo   - Older llama.cpp build: try replacing --embeddings with --embedding
    pause
) else (
    echo [Milo-embed] llama-server (embed) stopped cleanly.
    pause
)

endlocal
