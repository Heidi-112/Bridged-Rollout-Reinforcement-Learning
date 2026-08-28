#!/usr/bin/env bash
set -euo pipefail

export BRORL_A_BIND_HOST="${BRORL_A_BIND_HOST:-0.0.0.0}"
export BRORL_A_BIND_PORT="${BRORL_A_BIND_PORT:-8099}"
export BRORL_B_INGRESS_BASE_URL="${BRORL_B_INGRESS_BASE_URL:?set B ingress base URL}"
export BRORL_B_INGRESS_API_KEY="${BRORL_B_INGRESS_API_KEY:?set gateway admission key for A->B ingress}"
export BRORL_A_REQUEST_TIMEOUT_S="${BRORL_A_REQUEST_TIMEOUT_S:-60}"
export BRORL_A_MAX_ATTEMPTS="${BRORL_A_MAX_ATTEMPTS:-3}"

mkdir -p logs
PID_FILE="${BRORL_A_PID_FILE:-./a_ingress.pid}"
LOG_FILE="${BRORL_A_LOG_FILE:-./logs/a_ingress.log}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "A ingress already running pid=$(cat "${PID_FILE}")"
  exit 0
fi

nohup python3 server.py >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "A ingress started pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
