#!/usr/bin/env bash
set -euo pipefail

export MOCK_BRO_BIND_HOST="${MOCK_BRO_BIND_HOST:-0.0.0.0}"
export MOCK_BRO_BIND_PORT="${MOCK_BRO_BIND_PORT:-18080}"
export MOCK_BRO_RESPONSE_TOKENS="${MOCK_BRO_RESPONSE_TOKENS:-8192}"
export MOCK_BRO_CLIENT_MAX_SIZE="${MOCK_BRO_CLIENT_MAX_SIZE:-536870912}"

mkdir -p logs
PID_FILE="${MOCK_BRO_PID_FILE:-./mock_brorl.pid}"
LOG_FILE="${MOCK_BRO_LOG_FILE:-./logs/mock_brorl.log}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "mock BroRL already running pid=$(cat "${PID_FILE}")"
  exit 0
fi

nohup python3 mock_brorl_server.py >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "mock BroRL started pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
