# Relay 中转部署指南

[English](RELAY_DEPLOYMENT.md) | [默认直连部署](DEPLOYMENT_zh.md)

本文公开可复现的启动工作流，不嵌入部署地址、文件路径、凭据或容量参数。所有占位符都必须
替换为当前部署或密钥管理系统提供的值。下列服务应跨 rollout step 常驻运行，不能把这些
启动命令放进训练热路径。

## 启动前准备

分配训练 GPU 前，应完成 Python 环境和全部重型资产准备。任务镜像必须提前构建和验收，
固定 immutable digest，并在所有可调度 ROLL worker 上预拉取同一 digest。正式训练期间
必须关闭在线 pull、build 和安装依赖的 fallback。

Callback 服务依赖 `aiohttp`；控制 relay 还依赖 `fastapi`、`uvicorn`、`httpx` 和
`websockets`。这些依赖应在部署阶段安装到各自的常驻服务环境中。

以下变量由部署环境提供：

```bash
export BRORL_ROOT="/path/to/Bridged-Rollout-Reinforcement-Learning"
export RUNTIME_ROOT="/path/to/runtime-state"

export CONTROL_RELAY_BASE_URL="https://control-relay.example.invalid"
export CONTROL_RELAY_HEALTH_URL="${CONTROL_RELAY_BASE_URL}/health"
export CONTROL_RELAY_WS_URL="wss://control-relay.example.invalid/ws"

export CALLBACK_RELAY_BASE_URL="https://callback-relay.example.invalid"
export A_INGRESS_BASE_URL="https://model-ingress.example.invalid"
export ROLL_SERVER_BASE_URL="https://roll-service.example.invalid"
```

`.example.invalid` 是文档保留域名，不能原样用于部署。

## 1. 启动 rollout 控制 relay

在控制 relay 主机执行：

```bash
cd "${BRORL_ROOT}/examples/BroRL/tunnel_ws"

export B_HOST="${CONTROL_RELAY_BIND_HOST:?请设置控制 relay 监听地址}"
export B_PORT="${CONTROL_RELAY_BIND_PORT:?请设置控制 relay 监听端口}"
export B_DB_PATH="${RUNTIME_ROOT}/control-relay/relay.sqlite3"
export PYTHON_BIN="${CONTROL_RELAY_PYTHON:?请设置控制 relay Python}"

bash run_relay_b_server_v24.sh
curl -fsS "${CONTROL_RELAY_HEALTH_URL}"
```

在 ROLL 主机启动常驻控制客户端。通过静默输入读取网关密钥，避免写入 shell history：

```bash
cd "${BRORL_ROOT}/examples/BroRL/tunnel_ws"

export B_BASE="${CONTROL_RELAY_WS_URL}"
read -rsp "Control-relay admission key: " API_KEY
echo
export API_KEY

bash run_relay_a_client_v24.sh
curl -fsS "${CONTROL_RELAY_HEALTH_URL}"
```

接收 rollout 流量前，health 响应应显示 WebSocket 客户端已经连接。

## 2. 启动持久化 callback relay

在 callback relay 主机执行：

```bash
cd "${BRORL_ROOT}/examples/forward_request/b_machine"

export BRORL_B_BIND_HOST="${CALLBACK_RELAY_BIND_HOST:?请设置 callback relay 监听地址}"
export BRORL_B_BIND_PORT="${CALLBACK_RELAY_BIND_PORT:?请设置 callback relay 监听端口}"
export BRORL_B_DB_PATH="${RUNTIME_ROOT}/callback-relay/relay.sqlite3"

bash run.sh
curl -fsS "${CALLBACK_RELAY_BASE_URL}/healthz"
```

Relay 数据库和日志属于运行状态，可按部署策略备份，但不能提交到 Git。

## 3. 启动无状态模型入口

在外部可达的 ingress 主机执行：

```bash
cd "${BRORL_ROOT}/examples/forward_request/a_machine"

export BRORL_A_BIND_HOST="${A_INGRESS_BIND_HOST:?请设置 ingress 监听地址}"
export BRORL_A_BIND_PORT="${A_INGRESS_BIND_PORT:?请设置 ingress 监听端口}"
export BRORL_B_INGRESS_BASE_URL="${CALLBACK_RELAY_BASE_URL}"
read -rsp "A-to-B gateway admission key: " BRORL_B_INGRESS_API_KEY
echo
export BRORL_B_INGRESS_API_KEY

bash run.sh
curl -fsS "${A_INGRESS_BASE_URL}/healthz"
```

TLS 终止和准入认证应由部署网关实施；除非具备等价网络策略，不要直接暴露 callback relay。

## 4. 启动 ROLL 本地代理

在 ROLL 主机执行：

```bash
cd "${BRORL_ROOT}/examples/forward_request/roll_machine"

export ROLL_PROXY_BIND_HOST="127.0.0.1"
export ROLL_PROXY_BIND_PORT="${ROLL_PROXY_PORT:?请设置本地代理端口}"
export ROLL_PROXY_DEFAULT_BACKEND_MODE="relay"
export ROLL_CALLBACK_RELAY_BASE_URL="${A_INGRESS_BASE_URL}/brorl"
export ROLL_PROXY_OUTBOX_DB="${RUNTIME_ROOT}/roll-proxy/complete-outbox.sqlite3"

bash run.sh
curl -fsS "http://127.0.0.1:${ROLL_PROXY_BIND_PORT}/healthz"
```

本地代理应只监听 loopback。其 SQLite outbox 会持久化重试终态 `/rl/complete`；删除该文件
可能丢失尚未送达的 completion。

## 5. 启动 ROLL/Harbor 服务

该步骤假设 Harbor runtime 已安装，冻结的镜像 manifest 已通过离线 verifier 准入，且每个
可调度 worker 都已预热 immutable image digest。

在 ROLL 主机执行：

```bash
cd "${BRORL_ROOT}/examples/ROLL_harbor_server_docker_enhence"

export ROLL_PYTHON_BIN="${ROLL_HARBOR_PYTHON:?请设置 Harbor Python}"
export ROLL_HOST="${ROLL_BIND_HOST:?请设置 ROLL 监听地址}"
export ROLL_PORT="${ROLL_BIND_PORT:?请设置 ROLL 监听端口}"
export ROLL_PUBLIC_BASE_URL="${ROLL_SERVER_BASE_URL}"
export ROLL_LOCAL_PROXY_URL="http://127.0.0.1:${ROLL_PROXY_BIND_PORT}"
export ROLL_AGENT_MODEL_BASE_URL="${ROLL_LOCAL_PROXY_URL}"
export ROLL_HARBOR_OUTPUT_DIR="${RUNTIME_ROOT}/roll-runs"
export HARBOR_IMAGE_MANIFEST="${FROZEN_IMAGE_MANIFEST:?请设置 immutable image manifest}"
export HARBOR_IMAGE_DELEGATE_RUN_CMD="${HARBOR_DELEGATE_CMD:?请设置已验收的 Harbor runner}"

bash run.sh
curl -fsS "${ROLL_SERVER_BASE_URL}/healthz"
curl -fsS "${ROLL_SERVER_BASE_URL}/metadata"
```

训练前应确认服务可接收请求、容量使用为零、本地代理健康且镜像准入采用 fail-closed。该进程
不能启用 pull-on-miss 或 build-on-miss。

## 6. 验证完整链路

使用真实任务前先执行 mock callback 合约测试：

```bash
cd "${BRORL_ROOT}"
python -m pytest -q examples/forward_request/tests/test_mock_chain.py
```

真实部署按以下顺序验收：

```text
控制 relay 健康且 WebSocket 已连接
  -> callback relay 健康
  -> A ingress 健康
  -> ROLL local proxy 健康
  -> ROLL metadata 正常且初始容量使用为零
  -> 单条已准入 rollout 生命周期通过
  -> 启动分布式训练
```

真实生命周期必须使用已准入 digest 覆盖 `allocate -> reset -> direct exec -> evaluate ->
physical close`。这属于部署门禁，不能成为每个训练 step 的动作。

## 7. 向训练进程注入路由

在训练集群提交 job 时注入路由和凭据：

```bash
export BRO_CONNECTIVITY_MODE="relay"
# 该变量历史名称虽含 FETCH，但这里必须是基础 URL；RollClient 会自行追加 /fetch。
export BRO_TUNNEL_B_FETCH_URL="${CONTROL_RELAY_BASE_URL}"
export BRO_ROLL_ADDRS="${ROLL_SERVER_BASE_URL}"

export BRO_ROLL_AGENT_ACCESS_MODE="relay_proxy"
export BRO_CALLBACK_RELAY_BASE_URL="${CALLBACK_RELAY_BASE_URL}"
export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/register"
export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/close"

export BRO_TUNNEL_RELAY_AUTH="${BRO_TUNNEL_RELAY_AUTH:?运行时注入}"
export BRO_CALLBACK_RELAY_AUTH="${BRO_CALLBACK_RELAY_AUTH:?运行时注入}"
```

Job 提交阶段包含 relay 凭据，不能开启 shell tracing。只有在链路验收通过后才能启动训练，
不得按 step 或 phase 重启这些常驻服务。
