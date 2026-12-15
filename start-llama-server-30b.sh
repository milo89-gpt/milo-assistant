#!/usr/bin/env bash
# ============================================================
#   Milo - llama-server for the home 30B (macOS, Apple Silicon)
#   Qwen3 30B-A3B, served to the home network so the Windows
#   box can reach it as /model local-30b, the fallback, or the
#   background model.
#
#   On the Windows box, in the repo-root .env:
#     MILO_LLM_HOME_URL=http://<this-mac>.local:8083/v1
#   and optionally
#     MILO_LLM_FALLBACK_URL=http://<this-mac>.local:8083/v1
#     MILO_LLM_FALLBACK_MODEL=qwen3-30b-a3b
#     MILO_LLM_BACKGROUND_URL=http://<this-mac>.local:8083/v1
#     MILO_LLM_BACKGROUND_MODEL=qwen3-30b-a3b
#
#   Anyone on the home network can use this server (no API key),
#   the same as Milo itself expects. Don't forward the port.
# ============================================================
set -euo pipefail

EXE="${LLAMA_SERVER:-$(command -v llama-server || echo "$HOME/milo/apps/llama.cpp/build/bin/llama-server")}"
MODEL="${MILO_30B_MODEL:-$HOME/milo/models/Qwen3-30B-A3B-Q4_K_M.gguf}"
HOSTADDR="${MILO_30B_HOST:-0.0.0.0}"
PORT="${MILO_30B_PORT:-8083}"
# -np 1 and 16k ctx: same reasons as start-llama-server.cmd (one conversation,
# a cached prompt that can be restored instead of re-prefilled every turn).
CTX="${MILO_30B_CTX:-16384}"
NGL="${MILO_30B_NGL:-99}"   # all layers on the Metal GPU

echo
echo "[Milo] Starting llama-server (home 30B)"
echo "[Milo]   host : $HOSTADDR"
echo "[Milo]   port : $PORT"
echo "[Milo]   ctx  : $CTX"
echo "[Milo]   ngl  : $NGL"
echo "[Milo]   exe  : $EXE"
echo "[Milo]   model: $MODEL"
echo

if [ ! -x "$EXE" ]; then
    echo "[ERROR] llama-server not found: $EXE"
    echo "        brew install llama.cpp, or set LLAMA_SERVER=/path/to/llama-server"
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "[ERROR] Model file not found: $MODEL"
    echo "        Download a Qwen3-30B-A3B gguf (Q4_K_M) or set MILO_30B_MODEL."
    exit 1
fi

echo "[Milo] Pre-flight checks passed. Launching... (Ctrl+C to stop)"
echo

# --reasoning off: Qwen3 thinks by default. Off keeps first-word latency down,
# and Milo only ever speaks `content`, never `reasoning_content`.
exec "$EXE" \
    -m "$MODEL" \
    -c "$CTX" \
    -np 1 \
    -ngl "$NGL" \
    --jinja \
    --reasoning off \
    --host "$HOSTADDR" \
    --port "$PORT"
