#!/usr/bin/env bash
set -euo pipefail

export BRORL_B_BIND_HOST="${BRORL_B_BIND_HOST:-0.0.0.0}"
export BRORL_B_BIND_PORT="${BRORL_B_BIND_PORT:-8098}"
export BRORL_B_DB_PATH="${BRORL_B_DB_PATH:-./b_relay.sqlite3}"
export BRORL_B_REQUEST_TIMEOUT_S="${BRORL_B_REQUEST_TIMEOUT_S:-240}"
export BRORL_B_SESSION_TTL_S="${BRORL_B_SESSION_TTL_S:-7200}"
export BRORL_B_COMPLETE_TTL_S="${BRORL_B_COMPLETE_TTL_S:-1800}"
export BRORL_B_TASK_TTL_S="${BRORL_B_TASK_TTL_S:-1800}"

mkdir -p logs
PID_FILE="${BRORL_B_PID_FILE:-./b_relay.pid}"
LOG_FILE="${BRORL_B_LOG_FILE:-./logs/b_relay.log}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "B relay already running pid=$(cat "${PID_FILE}")"
  exit 0
fi

nohup python3 server.py >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "B relay started pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
