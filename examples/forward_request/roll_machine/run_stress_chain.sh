#!/usr/bin/env bash
set -euo pipefail

: "${STRESS_A_BASE_URL:?set STRESS_A_BASE_URL, e.g. http://a-ingress.example.invalid:8099/brorl}"
: "${STRESS_MOCK_BRO_URL:?set STRESS_MOCK_BRO_URL, e.g. http://mock-bro.example.invalid:18080}"

python3 stress_chain.py \
  --roll-proxy-url "${STRESS_ROLL_PROXY_URL:-http://127.0.0.1:8080}" \
  --a-base-url "${STRESS_A_BASE_URL}" \
  --mock-bro-url "${STRESS_MOCK_BRO_URL}" \
  --concurrency "${STRESS_CONCURRENCY:-100}" \
  --requests "${STRESS_REQUESTS:-100}" \
  --prompt-tokens "${STRESS_PROMPT_TOKENS:-65536}" \
  --response-tokens "${STRESS_RESPONSE_TOKENS:-8192}" \
  --timeout-s "${STRESS_TIMEOUT_S:-600}" \
  ${STRESS_COMPLETE:+--complete}
