#!/usr/bin/env bash
# Serve one open-weight model with vLLM on this machine, then run several systems against it
# in parallel (one process per system; vLLM batches their requests). vLLM is stopped at exit.
#
#   scripts/run_vllm_eval.sh <hf_model_id> <local_model_dir> <gpu_mem_util> <split> [system ...]
#   e.g. scripts/run_vllm_eval.sh Qwen/Qwen3-8B /scratch/me/models/Qwen3-8B 0.6 dev b2_closed_book b3_dense_rag proposed
#
# Env: PY (python with policyqa deps, default python), VLLM (default vllm), PORT (default 8100),
#      EXTRA_SET (extra --set overrides), LIMIT (first N questions only), TAG_SUFFIX (e.g. _smoke),
#      MAXPAR (max systems at once, default all), STRICT=1 (no --allow-unfrozen: test runs must match
#      configs/frozen.json). A system "ab:<name>" runs that entry of configs/ablations.yaml.
#      Thinking is turned off (generation.enable_thinking=false),
#      answers are schema-constrained (generation.structured_output=true),
#      temperature comes from configs/default.yaml (0.0). Runs go to runs/<system>_<split>_<model-tag>.
set -euo pipefail
MODEL=$1; DIR=$2; UTIL=$3; SPLIT=$4; shift 4
SYSTEMS=("$@"); [ ${#SYSTEMS[@]} -eq 0 ] && SYSTEMS=(b2_closed_book b3_dense_rag proposed)
PY=${PY:-python}; VLLM=${VLLM:-vllm}; PORT=${PORT:-8100}
NAME=$(basename "$MODEL"); TAG=_$(echo "$NAME" | tr 'A-Z.' 'a-z-')${TAG_SUFFIX:-}   # Qwen3-1.7B -> _qwen3-1-7b
LOG=logs/$NAME; mkdir -p "$LOG"

echo "$(date -Is) $(hostname) $MODEL util=$UTIL split=$SPLIT systems=${SYSTEMS[*]}" | tee "$LOG/run.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG/run.txt"
"$VLLM" serve "$DIR" --served-model-name "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --gpu-memory-utilization "$UTIL" --max-model-len 8192 --seed 13 \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' > "$LOG/vllm.log" 2>&1 &
# disable_any_whitespace: with schema-constrained JSON, small models can otherwise loop on
# whitespace until max_tokens (seen with Qwen3-1.7B in the dev smoke test).
VPID=$!
trap 'kill $VPID 2>/dev/null || true; wait $VPID 2>/dev/null || true' EXIT
for _ in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM exited; see $LOG/vllm.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "vLLM not ready after 20 min"; exit 1; }
echo "$(date -Is) vLLM ready" | tee -a "$LOG/run.txt"

SET=(generation.provider=openai "generation.base_url=http://127.0.0.1:$PORT/v1" "generation.model=$MODEL"
     generation.enable_thinking=false generation.structured_output=true generation.timeout_seconds=300
     generation.price_input_per_mtok=0 generation.price_output_per_mtok=0 ${EXTRA_SET:-})
echo "overrides: ${SET[*]}" | tee -a "$LOG/run.txt"
UNFROZEN=--allow-unfrozen; [ "${STRICT:-0}" = 1 ] && UNFROZEN=
MAXPAR=${MAXPAR:-${#SYSTEMS[@]}}
rc=0; running=0
for s in "${SYSTEMS[@]}"; do
  if [ "$running" -ge "$MAXPAR" ]; then wait -n || rc=1; running=$((running - 1)); fi
  if [[ $s == ab:* ]]; then JOB=(--ablations configs/ablations.yaml --only "${s#ab:}"); else JOB=(--system "configs/systems/$s.yaml"); fi
  "$PY" scripts/run_eval.py --split "$SPLIT" "${JOB[@]}" --set "${SET[@]}" \
      --tag "$TAG" $UNFROZEN ${LIMIT:+--limit "$LIMIT"} > "$LOG/${s#ab:}$TAG.log" 2>&1 &
  running=$((running + 1))
done
while [ "$running" -gt 0 ]; do wait -n || rc=1; running=$((running - 1)); done
echo "$(date -Is) finished rc=$rc" | tee -a "$LOG/run.txt"
exit $rc
