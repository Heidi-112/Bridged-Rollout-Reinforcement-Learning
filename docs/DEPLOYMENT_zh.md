# Direct 直连部署指南

[English](DEPLOYMENT.md) | [Relay 中转部署](RELAY_DEPLOYMENT_zh.md)

Direct 是 BroRL 开源版本的默认连接方式。训练集群通过 HTTP 直接调用 ROLL 控制服务；CPU
主机上的常驻 ROLL local proxy 则直接访问当前 Ray worker 承载的 BroProxyServer。默认
部署不需要启动 tunnel、A ingress 或 callback relay。

```text
BroRL RollClient  -> ROLL server                     控制下行
ROLL Agent        -> ROLL local proxy -> BroProxy   模型请求上行
ROLL server       -> local outbox -> BroProxy       终态结果上行
```

ROLL local proxy 仍然是必要组件。它向 Agent 提供稳定 URL、拒绝 streaming、保持请求标识，
并在短暂网络故障后持久化投递 `/rl/complete`。

## 1. 网络前提

训练前必须验证以下三条路由：

1. 每个 BroRL/Ray worker 都能访问 CPU 侧 ROLL 控制地址。
2. CPU ROLL 主机能访问每个可能执行 custom generate 的 Ray worker 所发布的 BroProxy 地址。
3. Agent 或沙箱能访问 CPU 主机上面向 Agent 的 local proxy 地址。

第二项要求覆盖实际 worker 节点，而不只是 Ray head。若 hostname 自动解析到了错误网卡，
`BRO_PROXY_ADVERTISE_HOST` 必须设置为当前进程所在 worker 的可达地址。服务应位于可信网络，
或通过严格的主机防火墙控制访问范围。

模型、数据集、镜像构建、verifier 准入、immutable digest 固定和各 worker 预拉取必须在训练
前完成，不能成为每条 rollout 的 fallback。

## 2. 启动 ROLL local proxy

在 CPU ROLL 主机执行：

```bash
export BRORL_ROOT="/path/to/Bridged-Rollout-Reinforcement-Learning"
export RUNTIME_ROOT="/path/to/runtime-state"

cd "${BRORL_ROOT}/examples/forward_request/roll_machine"

export ROLL_PROXY_DEFAULT_BACKEND_MODE="direct"
export ROLL_PROXY_BIND_HOST="127.0.0.1"
export ROLL_PROXY_BIND_PORT="${ROLL_PROXY_PORT:?请设置 local proxy 端口}"
export ROLL_PROXY_OUTBOX_DB="${RUNTIME_ROOT}/roll-proxy/complete-outbox.sqlite3"
unset ROLL_CALLBACK_RELAY_BASE_URL
unset ROLL_RELAY_SESSION_ID

bash run.sh
curl -fsS "http://127.0.0.1:${ROLL_PROXY_BIND_PORT}/healthz"
```

预期 health 字段包括：

```json
{
  "status": "ok",
  "default_backend_mode": "direct",
  "relay_configured": false,
  "configured_routes": 0,
  "outbox_pending": 0
}
```

SQLite 文件保存未完成终态投递所需的凭据。代码会以 `0600` 创建该文件；必须放在仓库外，
且存在 pending row 时不能删除。

## 3. 启动 ROLL/Harbor 服务

ROLL server 访问 local proxy 的地址与 Agent 可见地址需要分开配置。Server 通常通过
loopback 配置代理；容器内 Agent 则可能需要宿主机网关或私网地址。

```bash
cd "${BRORL_ROOT}/examples/ROLL_harbor_server_docker_enhence"

export ROLL_PYTHON_BIN="${ROLL_HARBOR_PYTHON:?请设置 Harbor Python}"
export ROLL_HOST="${ROLL_BIND_HOST:?请设置 ROLL 监听地址}"
export ROLL_PORT="${ROLL_BIND_PORT:?请设置 ROLL 监听端口}"
export ROLL_PUBLIC_BASE_URL="${ROLL_PUBLIC_BASE_URL:?请设置 worker 可达的 ROLL URL}"

export ROLL_LOCAL_PROXY_URL="http://127.0.0.1:${ROLL_PROXY_BIND_PORT}"
export ROLL_AGENT_MODEL_BASE_URL="${AGENT_REACHABLE_PROXY_URL:?请设置 Agent 可达的 local proxy URL}"
export ROLL_HARBOR_OUTPUT_DIR="${RUNTIME_ROOT}/roll-runs"
export HARBOR_IMAGE_MANIFEST="${FROZEN_IMAGE_MANIFEST:?请设置 immutable image manifest}"
export HARBOR_IMAGE_DELEGATE_RUN_CMD="${HARBOR_DELEGATE_CMD:?请设置已验收的 Harbor runner}"

# 训练侧 BRO_ROLL_CONTROL_AUTH 必须注入相同值。
read -rsp "ROLL control token: " ROLL_CONTROL_AUTH
echo
export ROLL_CONTROL_AUTH

bash run.sh
curl -fsS "${ROLL_PUBLIC_BASE_URL}/healthz"
curl -fsS -H "Authorization: Bearer ${ROLL_CONTROL_AUTH}" \
  "${ROLL_PUBLIC_BASE_URL}/metadata"
```

ROLL server 与 local proxy 必须跨所有 rollout step 常驻，不能按任务或训练 phase 重启。

## 4. 配置训练进程

提交 Ray job 时设置：

```bash
export BRO_CONNECTIVITY_MODE="direct"
export BRO_ROLL_AGENT_ACCESS_MODE="direct_proxy"
export BRO_ROLL_ADDRS="${ROLL_PUBLIC_BASE_URL}"
export BRO_ROLL_CONTROL_AUTH="${ROLL_CONTROL_AUTH:?运行时注入}"

export BRO_PROXY_HOST="0.0.0.0"
export BRO_PROXY_PORT="0"
# 只有 worker 本机 hostname 解析结果无法被 ROLL 访问时才显式设置。
export BRO_PROXY_ADVERTISE_HOST="${BRO_PROXY_ADVERTISE_HOST:-}"

unset BRO_TUNNEL_B_FETCH_URL
unset BRO_TUNNEL_RELAY_AUTH
unset BRO_CALLBACK_RELAY_BASE_URL
unset BRO_CALLBACK_RELAY_REGISTER_URL
unset BRO_CALLBACK_RELAY_CLOSE_URL
unset BRO_CALLBACK_RELAY_AUTH
```

Job runtime env 中包含控制 token 和每条 rollout 的 session credential，提交阶段不能启用
shell tracing。

`BRO_PROXY_PORT=0` 表示每个 worker 进程首次初始化 BroProxyServer 时由操作系统分配一个
空闲端口。Proxy 随进程常驻，不会按 rollout 扫描端口或重启服务。限制端口范围的部署必须在
训练前完成 worker 端口策略准入。

## 5. 一次性 direct smoke

真实任务前先运行合约测试：

```bash
cd "${BRORL_ROOT}"
python -m pytest -q \
  examples/BroRL/tests/golden/test_roll_client_relay.py \
  examples/forward_request/tests/test_mock_chain.py
```

随后只执行一次已准入 rollout 生命周期，并确认：

```text
direct /rollout/start 使用稳定幂等键成功受理
  -> ROLL 将 local proxy 配置为 backend_mode=direct
  -> Agent 请求到达 worker BroProxyServer
  -> cleanup 完成
  -> /rl/complete 写入本地 SQLite outbox
  -> BroRL 确认终态
  -> local proxy 回收 session route
```

这是部署门禁，不是 per-step 审计。准入后热路径只传稳定 URL、session ID 和内存状态。

## 6. Relay 兼容模式

隔离网络部署仍可显式设置：

```bash
export BRO_CONNECTIVITY_MODE="relay"
export BRO_ROLL_AGENT_ACCESS_MODE="relay_proxy"
```

两条中转链路见 [Relay 中转部署指南](RELAY_DEPLOYMENT_zh.md)。
