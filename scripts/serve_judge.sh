#!/usr/bin/env bash
# Serve the correctness judge (Gemma 4 31B, 4-bit QAT weights) with vLLM, as used for the report.
#   scripts/serve_judge.sh <local_model_dir> [port]
#   then: python scripts/llm_judge.py --runs runs/<run> ... --base-url http://127.0.0.1:<port>/v1
# Fits one 48 GB GPU (RTX PRO 5000) at gpu-memory-utilization 0.85.
set -euo pipefail
DIR=$1; PORT=${2:-8100}; VLLM=${VLLM:-vllm}
exec "$VLLM" serve "$DIR" --served-model-name google/gemma-4-31B-it-qat-w4a16-ct \
    --host 127.0.0.1 --port "$PORT" --seed 13 --max-model-len 16384 --gpu-memory-utilization 0.85 \
    --generation-config vllm --limit-mm-per-prompt '{"image": 0}' \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
