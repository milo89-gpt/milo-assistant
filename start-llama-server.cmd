@echo off
setlocal

REM ============================================================
REM   Milo - llama-server launcher
REM   Phase 1: local-only, 127.0.0.1:8080
REM ============================================================

set "EXE=C:\Users\milo\milo\apps\llama.cpp\build\bin\Release\llama-server.exe"
REM Qwen3.5-4B (current). To fall back to gemma-4-12B or the 7B, comment the
REM Qwen line below and uncomment the desired fallback:
set "MODEL=C:\Users\milo\milo\models\Qwen3.5-4B-Q4_K_M.gguf"
REM set "MODEL=C:\Users\milo\milo\models\gemma4-v2-Q4_K_M.gguf"
REM set "MODEL=C:\Users\milo\milo\models\qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
set "HOSTADDR=127.0.0.1"
set "PORT=8080"
REM -np 1: Milo is one conversation. With the default multi-slot setup the
REM slots share one KV pool, a ~6k-token prompt can't be restored while another
REM slot holds cells, and every turn re-prefills from zero (~110 s, past the
REM 60 s stream timeout). 16k ctx leaves room for tool results on top.
REM -cpent 512 (with -b 512, since checkpoints land on batch edges): Qwen3.5 is
REM hybrid/recurrent, so the cache can only be reused from a saved checkpoint.
REM By default those exist only near the end of each prompt, so the clock line
REM changing would re-prefill the whole history. ~50 MiB each, 32 max.
set "CTX=16384"
set "NGL=0"

echo.
echo [Milo] Starting llama-server
echo [Milo]   host : %HOSTADDR%
echo [Milo]   port : %PORT%
echo [Milo]   ctx  : %CTX%
echo [Milo]   ngl  : %NGL%
echo [Milo]   exe  : %EXE%
echo [Milo]   model: %MODEL%
echo.

if not exist "%EXE%" (
    echo [ERROR] llama-server executable not found:
    echo         %EXE%
    echo.
    echo Build llama.cpp first, e.g.:
    echo         cmake --build C:\Users\milo\milo\apps\llama.cpp\build --config Release
    echo.
    pause
    exit /b 1
)

if not exist "%MODEL%" (
    echo [ERROR] Model file not found:
    echo         %MODEL%
    echo.
    echo Place the gguf into the models folder, exact filename:
    echo         Qwen3.5-4B-Q4_K_M.gguf
    echo.
    pause
    exit /b 1
)

echo [Milo] Pre-flight checks passed. Launching...
echo [Milo] (Close this window or press Ctrl+C to stop the server.)
echo.

"%EXE%" ^
    -m "%MODEL%" ^
    -c %CTX% ^
    -np 1 ^
    -b 512 -ub 512 ^
    -cpent 512 ^
    -ngl %NGL% ^
    --jinja ^
    --reasoning off ^
    --host %HOSTADDR% ^
    --port %PORT%

set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
    echo [ERROR] llama-server exited with code %RC%.
    echo Common causes:
    echo   - Port %PORT% already in use ^(netstat -ano ^| findstr :%PORT%^)
    echo   - Model file corrupt or unreadable
    echo   - Incompatible model format for this llama.cpp build
    echo.
    pause
) else (
    echo [Milo] llama-server stopped cleanly.
    pause
)

endlocal
