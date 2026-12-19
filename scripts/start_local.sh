#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Homebrew Node may be newer than a shell's nvm default on macOS.
if command -v node >/dev/null 2>&1 && ! node -e 'if(Number(process.versions.node.split(".")[0])<22)process.exit(1)' 2>/dev/null; then
  if [ -x /opt/homebrew/bin/node ]; then export PATH="/opt/homebrew/bin:$PATH"; fi
fi
if ! command -v node >/dev/null 2>&1 || ! node -e 'const [a,b]=process.versions.node.split(".").map(Number);if(a<22||(a===22&&b<12))process.exit(1)' 2>/dev/null; then
  echo 'Install Node.js 22.12+ (LTS recommended) from https://nodejs.org, then run this command again.'
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo 'Install Python 3.11+ from https://python.org, then run again.'; exit 1
fi
ollama_bin="$(command -v ollama || true)"
if [ -z "$ollama_bin" ] && [ -x .local/ollama-compat/ollama ]; then ollama_bin="$PWD/.local/ollama-compat/ollama"; fi
if [ -z "$ollama_bin" ] && [ -x .local/ollama/ollama ]; then ollama_bin="$PWD/.local/ollama/ollama"; fi
if [ -z "$ollama_bin" ]; then
  echo 'Install and open Ollama from https://ollama.com/download, then run this script again.'; exit 1
fi
mkdir -p .local
ollama_pid=''
cleanup() { if [ -n "$ollama_pid" ]; then kill "$ollama_pid" 2>/dev/null || true; fi; }
trap cleanup EXIT INT TERM
if ! "$ollama_bin" list >/dev/null 2>&1; then
  OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NO_CLOUD=1 OLLAMA_DEBUG_LOG_REQUESTS=false "$ollama_bin" serve > .local/ollama-server.log 2>&1 &
  ollama_pid=$!
  for attempt in {1..30}; do
    if "$ollama_bin" list >/dev/null 2>&1; then break; fi
    sleep 1
  done
fi
if ! "$ollama_bin" show qwen2.5:3b >/dev/null 2>&1; then
  echo 'Downloading the local model (about 1.9 GB). This is needed only once.'
  "$ollama_bin" pull qwen2.5:3b
fi
# Explicit context size avoids silently truncating the five policy passages.
model_file=configs/Modelfile
if [ "${POLICYQA_CPU:-0}" = 1 ]; then model_file=configs/Modelfile.cpu; fi
"$ollama_bin" create policyqa-local -f "$model_file"
export POLICYQA_MODEL="${POLICYQA_MODEL:-policyqa-local}"
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -q -r requirements-app.txt
npm --prefix web ci --no-audit --no-fund
npm --prefix web run build
printf '\nOpen http://127.0.0.1:8000 — press Ctrl+C to stop.\n'
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
