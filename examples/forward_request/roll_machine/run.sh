#!/usr/bin/env bash
set -euo pipefail

export ROLL_PROXY_BIND_HOST="${ROLL_PROXY_BIND_HOST:-127.0.0.1}"
export ROLL_PROXY_BIND_PORT="${ROLL_PROXY_BIND_PORT:-8080}"
export ROLL_PROXY_DEFAULT_BACKEND_MODE="${ROLL_PROXY_DEFAULT_BACKEND_MODE:-direct}"
export ROLL_CALLBACK_RELAY_BASE_URL="${ROLL_CALLBACK_RELAY_BASE_URL:-}"
export ROLL_RELAY_SESSION_ID="${ROLL_RELAY_SESSION_ID:-}"
export ROLL_PROXY_OUTBOX_DB="${ROLL_PROXY_OUTBOX_DB:-./complete_outbox.sqlite3}"
export ROLL_PROXY_REQUEST_TIMEOUT_S="${ROLL_PROXY_REQUEST_TIMEOUT_S:-240}"
export ROLL_PROXY_COMPLETE_TIMEOUT_S="${ROLL_PROXY_COMPLETE_TIMEOUT_S:-60}"
export ROLL_PROXY_POLL_INTERVAL_S="${ROLL_PROXY_POLL_INTERVAL_S:-0.2}"
export ROLL_PROXY_OUTBOX_INTERVAL_S="${ROLL_PROXY_OUTBOX_INTERVAL_S:-0.5}"
export ROLL_PROXY_SUBMIT_ATTEMPTS="${ROLL_PROXY_SUBMIT_ATTEMPTS:-5}"
export ROLL_PROXY_QUERY_PARSE_ERROR_LIMIT="${ROLL_PROXY_QUERY_PARSE_ERROR_LIMIT:-30}"

if [[ "${ROLL_PROXY_DEFAULT_BACKEND_MODE}" != "direct" && "${ROLL_PROXY_DEFAULT_BACKEND_MODE}" != "relay" ]]; then
  echo "ROLL_PROXY_DEFAULT_BACKEND_MODE must be direct or relay" >&2
  exit 2
fi
if [[ "${ROLL_PROXY_DEFAULT_BACKEND_MODE}" == "relay" && -z "${ROLL_CALLBACK_RELAY_BASE_URL}" ]]; then
  echo "relay backend requires ROLL_CALLBACK_RELAY_BASE_URL" >&2
  exit 2
fi

mkdir -p logs
PID_FILE="${ROLL_PROXY_PID_FILE:-./roll_proxy.pid}"
LOG_FILE="${ROLL_PROXY_LOG_FILE:-./logs/roll_proxy.log}"

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "ROLL local proxy already running pid=$(cat "${PID_FILE}")"
  exit 0
fi

nohup python3 server.py >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "ROLL local proxy started pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
