#!/usr/bin/env bash
set -euo pipefail

: "${STRESS_A_BASE_URL:?set STRESS_A_BASE_URL, e.g. http://a-ingress.example.invalid:8099/brorl}"
: "${STRESS_MOCK_BRO_URL:?set STRESS_MOCK_BRO_URL, e.g. http://mock-bro.example.invalid:18080}"

mkdir -p logs

args=(
  --roll-proxy-url "${STRESS_ROLL_PROXY_URL:-http://127.0.0.1:8080}" \
  --a-base-url "${STRESS_A_BASE_URL}" \
  --mock-bro-url "${STRESS_MOCK_BRO_URL}" \
  --duration-s "${STRESS_DURATION_S:-7200}" \
  --start-concurrency "${STRESS_START_CONCURRENCY:-100}" \
  --peak-concurrency "${STRESS_PEAK_CONCURRENCY:-200}" \
  --ramp-fraction "${STRESS_RAMP_FRACTION:-0.1}" \
  --prompt-tokens "${STRESS_PROMPT_TOKENS:-65536}" \
  --response-tokens "${STRESS_RESPONSE_TOKENS:-8192}" \
  --timeout-s "${STRESS_TIMEOUT_S:-600}" \
  --pause-s "${STRESS_PAUSE_S:-0}" \
  --log-jsonl "${STRESS_LOG_JSONL:-logs/sustained_stress.jsonl}"
)

if [[ -n "${STRESS_RUN_ID:-}" ]]; then
  args+=(--run-id "${STRESS_RUN_ID}")
fi
if [[ -n "${STRESS_RELAY_SESSION_ID:-}" ]]; then
  args+=(--relay-session-id "${STRESS_RELAY_SESSION_ID}")
fi
if [[ -n "${STRESS_SESSION_API_KEY:-}" ]]; then
  args+=(--session-api-key "${STRESS_SESSION_API_KEY}")
fi
if [[ -n "${STRESS_COMPLETE_EACH_WAVE:-}" ]]; then
  args+=(--complete-each-wave)
fi

python3 sustained_stress_chain.py "${args[@]}"
