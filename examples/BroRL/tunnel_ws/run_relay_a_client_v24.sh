#!/usr/bin/env bash
# v2.4 版 A 端一键启动脚本（自包含在 tunnel_ws/ 目录）。
#
# 使用方法：
#   cd /path/to/tunnel_ws
#   B_BASE="ws://<B 机网关>/..." API_KEY="<A到B前置网关准入key>" bash run_relay_a_client_v24.sh
#
# Python 解释器：默认用机器上的 python3（可用 PYTHON_BIN 覆盖）。
# BroRL 拓扑中 A->B WebSocket 通常经过前置网关，因此 A 端必须显式提供
# API_KEY。这个 key 只属于 A/ROLL 机 relay client，不应出现在 BroRL 训练侧。
#
# 所有 A 端环境变量在本脚本内可覆盖；也可放到 relay_a.env 里 source。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${RELAY_A_ENV_FILE:-$SCRIPT_DIR/relay_a.env}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PID_FILE="${RELAY_A_PID_FILE:-$SCRIPT_DIR/relay_a_client.pid}"
LOG_FILE="${RELAY_A_LOG_FILE:-$SCRIPT_DIR/relay_a_client_$(date '+%Y%m%d_%H%M%S').log}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
# ┃  代理环境变量透传（关键！）                                              ┃
# ┃                                                                          ┃
# ┃  注意：`bash xxx.sh` 启动的是 non-interactive non-login shell，          ┃
# ┃  ❌ 不会自动加载 ~/.bashrc，所以 .bashrc 里 export 的 http_proxy 等      ┃
# ┃     代理 env **不会传到本脚本**，也不会传给 python 子进程。              ┃
# ┃                                                                          ┃
# ┃  解决：本脚本支持以下 3 种方式给 A 进程提供代理（任选其一即可）：       ┃
# ┃    a) 调脚本前显式 export：                                              ┃
# ┃         export http_proxy=http://127.0.0.1:7890                          ┃
# ┃         bash run_relay_a_client_v24.sh                                   ┃
# ┃    b) 写到 relay_a.env 文件里（脚本会 source）                           ┃
# ┃         echo 'http_proxy=http://127.0.0.1:7890' >> relay_a.env           ┃
# ┃    c) 显式调脚本时一次性传入：                                           ┃
# ┃         http_proxy=http://127.0.0.1:7890 bash run_relay_a_client_v24.sh  ┃
# ┃                                                                          ┃
# ┃  ⚠️  本脚本【不主动 unset 任何代理 env】，也【不硬编码默认代理 IP/端口】┃
# ┃     原因：硬编码错误代理会让 A 端连不上 worker（你最不想要的结果）       ┃
# ┃                                                                          ┃
# ┃  典型场景：                                                              ┃
# ┃    A 端 → worker URL 必须走代理（如 worker 在公网，A 在内网走 clash）    ┃
# ┃    → 必须设 http_proxy / https_proxy                                     ┃
# ┃                                                                          ┃
# ┃    A 端 → worker URL 直连（同机 localhost / 同 VPC 内网）                ┃
# ┃    → 必须设 no_proxy 把 worker IP 加进去，否则 httpx 也会走代理失败      ┃
# ┃    Example: no_proxy=localhost,127.0.0.1,worker.example.invalid          ┃
# ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

# ----- 默认连接参数 -----
: "${B_BASE:?set B_BASE to the B-machine WebSocket URL, for example ws://<B gateway>/...}"
: "${API_KEY:?set API_KEY to the A->B gateway admission key on the A/ROLL machine}"

# ----- A 端默认 -----
: "${TUNNEL_V24_ENABLED:=1}"
: "${LOG_LEVEL:=INFO}"
: "${A_DB_PATH:=$SCRIPT_DIR/data/relay_a.db}"
: "${A_CLIENT_ID_FILE:=$SCRIPT_DIR/data/relay_a_client_id}"
: "${MAX_CONCURRENCY:=512}"
: "${A_RESPONSE_RETENTION_S:=1800}"
: "${A_TTL_AUTO_EXTEND_FACTOR:=2.0}"
: "${A_TTL_AUTO_EXTEND_MAX_S:=28800}"
: "${A_GRACE_SHUTDOWN_S:=600}"
: "${A_CONNECT_TIMEOUT_S:=30}"
: "${A_WRITE_TIMEOUT_S:=60}"
: "${A_READ_TIMEOUT_S:=0}"
: "${A_POOL_TIMEOUT_S:=30}"
: "${A_TCP_KEEPALIVE_IDLE_S:=30}"
: "${A_TCP_KEEPALIVE_INTERVAL_S:=10}"
: "${A_TCP_KEEPALIVE_COUNT:=3}"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "relay_a_client is already running with PID $OLD_PID"
    echo "PID file: $PID_FILE"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

mkdir -p "$(dirname "$A_DB_PATH")" "$(dirname "$A_CLIENT_ID_FILE")"
cd "$SCRIPT_DIR"

SERVER_MODULE="$SCRIPT_DIR/relay_a_client_v24.py"

echo "Starting relay_a_client_v24.py in background..."
echo "  B_BASE:           ${B_BASE}"
echo "  A_DB_PATH:        ${A_DB_PATH}"
echo "  A_CLIENT_ID_FILE: ${A_CLIENT_ID_FILE}"
echo "  MAX_CONCURRENCY:  ${MAX_CONCURRENCY}"
echo "  API_KEY:          SET"
echo "  PYTHON_BIN:       ${PYTHON_BIN}"
echo "  log_file:         ${LOG_FILE}"
echo "  --- proxy env (will be passed to A 子进程) ---"
echo "  http_proxy:       ${http_proxy:-(not set)}"
echo "  https_proxy:      ${https_proxy:-(not set)}"
echo "  no_proxy:         ${no_proxy:-(not set)}"
echo "  HTTP_PROXY:       ${HTTP_PROXY:-(not set)}"
echo "  HTTPS_PROXY:      ${HTTPS_PROXY:-(not set)}"
echo "  NO_PROXY:         ${NO_PROXY:-(not set)}"
echo "  all_proxy:        ${all_proxy:-(not set)}"
echo "  ALL_PROXY:        ${ALL_PROXY:-(not set)}"
if [[ -z "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}${all_proxy:-}${ALL_PROXY:-}" ]]; then
  echo "  ⚠️  WARNING: 当前 shell 没有任何代理 env。如果 A 端需要走代理才能 reach worker URL，"
  echo "      → A 端 httpx 会拿到 ConnectTimeout / worker_unreachable"
  echo "      → 解决：在调本脚本前 export http_proxy=http://<your-clash>:<port>"
fi

# nohup env 不带 -i：自动【继承】当前 shell 全部环境变量到子进程；
# 下面显式列出的 VAR=val 只是【追加 / 覆盖】，不会清掉 http_proxy 等其他 env。
# 所以代理 env 只要在当前 shell 存在，就会原样传给 python 子进程。
#
# 此外为保险，把所有大小写形式的代理 env【显式】写进来——即使将来有人改成 env -i，
# 这些代理 env 仍能传到子进程（防御性编程）。
nohup env \
  ${http_proxy:+http_proxy="$http_proxy"} \
  ${https_proxy:+https_proxy="$https_proxy"} \
  ${no_proxy:+no_proxy="$no_proxy"} \
  ${HTTP_PROXY:+HTTP_PROXY="$HTTP_PROXY"} \
  ${HTTPS_PROXY:+HTTPS_PROXY="$HTTPS_PROXY"} \
  ${NO_PROXY:+NO_PROXY="$NO_PROXY"} \
  ${all_proxy:+all_proxy="$all_proxy"} \
  ${ALL_PROXY:+ALL_PROXY="$ALL_PROXY"} \
  TUNNEL_V24_ENABLED="${TUNNEL_V24_ENABLED}" \
  LOG_LEVEL="${LOG_LEVEL}" \
  B_BASE="${B_BASE}" \
  API_KEY="${API_KEY:-}" \
  A_DB_PATH="${A_DB_PATH}" \
  A_CLIENT_ID_FILE="${A_CLIENT_ID_FILE}" \
  MAX_CONCURRENCY="${MAX_CONCURRENCY}" \
  A_RESPONSE_RETENTION_S="${A_RESPONSE_RETENTION_S}" \
  A_TTL_AUTO_EXTEND_FACTOR="${A_TTL_AUTO_EXTEND_FACTOR}" \
  A_TTL_AUTO_EXTEND_MAX_S="${A_TTL_AUTO_EXTEND_MAX_S}" \
  A_GRACE_SHUTDOWN_S="${A_GRACE_SHUTDOWN_S}" \
  A_CONNECT_TIMEOUT_S="${A_CONNECT_TIMEOUT_S}" \
  A_WRITE_TIMEOUT_S="${A_WRITE_TIMEOUT_S}" \
  A_READ_TIMEOUT_S="${A_READ_TIMEOUT_S}" \
  A_POOL_TIMEOUT_S="${A_POOL_TIMEOUT_S}" \
  A_TCP_KEEPALIVE_IDLE_S="${A_TCP_KEEPALIVE_IDLE_S}" \
  A_TCP_KEEPALIVE_INTERVAL_S="${A_TCP_KEEPALIVE_INTERVAL_S}" \
  A_TCP_KEEPALIVE_COUNT="${A_TCP_KEEPALIVE_COUNT}" \
  "$PYTHON_BIN" "$SERVER_MODULE" >"$LOG_FILE" 2>&1 &

CLIENT_PID=$!
echo "$CLIENT_PID" >"$PID_FILE"

sleep 1
if kill -0 "$CLIENT_PID" 2>/dev/null; then
  echo "relay_a_client_v24.py started successfully."
  echo "  pid:      $CLIENT_PID"
  echo "  pid_file: $PID_FILE"
  echo "  log_file: $LOG_FILE"
else
  echo "relay_a_client_v24.py failed to start. Check log: $LOG_FILE" >&2
  exit 1
fi
