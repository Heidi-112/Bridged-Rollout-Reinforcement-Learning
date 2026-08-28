#!/usr/bin/env bash
# v2.4 版 B 端启动脚本。
# 通过 TUNNEL_V24_ENABLED 控制：
#   - 1 (默认): 启动 relay_b_server_v24.py
#   - 0:       启动旧版 relay_b_server.py
#
# 所有 v2.4 相关环境变量在本脚本内可覆盖。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${RELAY_B_ENV_FILE:-$SCRIPT_DIR/relay_b.env}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PID_FILE="${RELAY_B_PID_FILE:-$SCRIPT_DIR/relay_b_server.pid}"
LOG_FILE="${RELAY_B_LOG_FILE:-$SCRIPT_DIR/relay_b_server_$(date '+%Y%m%d_%H%M%S').log}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# ----- 基础 -----
: "${B_HOST:=0.0.0.0}"
: "${B_PORT:=8097}"
: "${LOG_LEVEL:=INFO}"

# ----- v2.4 开关 -----
: "${TUNNEL_V24_ENABLED:=1}"

# ----- v2.4 store / admission 配置（仅 v2.4 启用时生效） -----
: "${B_DB_PATH:=$SCRIPT_DIR/data/relay_b.db}"
: "${B_PENDING_MAX:=4096}"
: "${B_PENDING_MAX_TOTAL_BYTES:=$((4 * 1024 * 1024 * 1024))}"   # 4 GiB
: "${B_COMPLETION_MAX:=10000}"
: "${B_COMPLETION_MAX_TOTAL_BYTES:=$((8 * 1024 * 1024 * 1024))}" # 8 GiB
: "${B_COMPLETION_TTL_BASE_S:=1800}"
: "${B_TTL_AUTO_EXTEND_FACTOR:=2.0}"
: "${B_TTL_AUTO_EXTEND_MAX_S:=28800}"
: "${B_NO_WS_DEADLINE_S:=600}"
: "${B_WAIT_GRACE_S:=30}"
: "${B_SWEEP_INTERVAL_S:=3600}"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "relay_b_server is already running with PID $OLD_PID"
    echo "PID file: $PID_FILE"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

cd "$SCRIPT_DIR"

if [[ "${TUNNEL_V24_ENABLED}" == "1" ]]; then
  SERVER_MODULE="$SCRIPT_DIR/relay_b_server_v24.py"
  SERVER_DESC="relay_b_server_v24.py (v2.4)"
  mkdir -p "$(dirname "$B_DB_PATH")"
else
  SERVER_MODULE="$SCRIPT_DIR/relay_b_server.py"
  SERVER_DESC="relay_b_server.py (v1)"
fi

echo "Starting ${SERVER_DESC} in background..."
echo "  host: ${B_HOST}"
echo "  port: ${B_PORT}"
echo "  log_level: ${LOG_LEVEL}"
echo "  log_file: ${LOG_FILE}"
echo "  TUNNEL_V24_ENABLED: ${TUNNEL_V24_ENABLED}"
if [[ "${TUNNEL_V24_ENABLED}" == "1" ]]; then
  echo "  B_DB_PATH: ${B_DB_PATH}"
  echo "  B_PENDING_MAX: ${B_PENDING_MAX}"
  echo "  B_COMPLETION_MAX_TOTAL_BYTES: ${B_COMPLETION_MAX_TOTAL_BYTES}"
fi

nohup env \
  B_HOST="${B_HOST}" \
  B_PORT="${B_PORT}" \
  LOG_LEVEL="${LOG_LEVEL}" \
  TUNNEL_V24_ENABLED="${TUNNEL_V24_ENABLED}" \
  B_DB_PATH="${B_DB_PATH}" \
  B_PENDING_MAX="${B_PENDING_MAX}" \
  B_PENDING_MAX_TOTAL_BYTES="${B_PENDING_MAX_TOTAL_BYTES}" \
  B_COMPLETION_MAX="${B_COMPLETION_MAX}" \
  B_COMPLETION_MAX_TOTAL_BYTES="${B_COMPLETION_MAX_TOTAL_BYTES}" \
  B_COMPLETION_TTL_BASE_S="${B_COMPLETION_TTL_BASE_S}" \
  B_TTL_AUTO_EXTEND_FACTOR="${B_TTL_AUTO_EXTEND_FACTOR}" \
  B_TTL_AUTO_EXTEND_MAX_S="${B_TTL_AUTO_EXTEND_MAX_S}" \
  B_NO_WS_DEADLINE_S="${B_NO_WS_DEADLINE_S}" \
  B_WAIT_GRACE_S="${B_WAIT_GRACE_S}" \
  B_SWEEP_INTERVAL_S="${B_SWEEP_INTERVAL_S}" \
  "$PYTHON_BIN" "$SERVER_MODULE" >"$LOG_FILE" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" >"$PID_FILE"

sleep 1
if kill -0 "$SERVER_PID" 2>/dev/null; then
  echo "${SERVER_DESC} started successfully."
  echo "  pid: $SERVER_PID"
  echo "  pid_file: $PID_FILE"
  echo "  log_file: $LOG_FILE"
else
  echo "${SERVER_DESC} failed to start. Check log: $LOG_FILE" >&2
  exit 1
fi
