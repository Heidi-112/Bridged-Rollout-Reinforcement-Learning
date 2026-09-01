# Direct Deployment Guide

[简体中文](DEPLOYMENT_zh.md) | [Relay deployment](RELAY_DEPLOYMENT.md)

Direct connectivity is the default public BroRL profile. The training cluster
calls the ROLL control service over HTTP, while the long-lived ROLL local proxy
calls the BroProxyServer hosted by the active Ray worker. No tunnel or callback
relay process is required.

```text
BroRL RollClient  -> ROLL server                     control
ROLL Agent        -> ROLL local proxy -> BroProxy   model callback
ROLL server       -> local outbox -> BroProxy       terminal result
```

The local proxy remains mandatory. It supplies one stable agent-facing URL,
rejects streaming, preserves request identity and durably delivers
`/rl/complete` after transient failures.

## 1. Network requirements

Before starting training, verify all three routes:

1. Every BroRL/Ray worker can reach the CPU-side ROLL control URL.
2. The CPU ROLL host can reach the advertised BroProxy address of every Ray
   worker that may execute custom generate.
3. The Agent or sandbox can reach the CPU host's agent-facing local-proxy URL.

The second requirement applies to worker nodes, not only the Ray head node.
`BRO_PROXY_ADVERTISE_HOST` must identify the process-local worker address when
automatic hostname resolution selects the wrong interface. Keep the service on
a trusted network or enforce a narrow host firewall policy.

All model, dataset, image build, verifier admission, immutable digest freezing
and worker pre-pull operations must finish before training. They are not
per-rollout fallback actions.

## 2. Start the ROLL local proxy

On the CPU ROLL host:

```bash
export BRORL_ROOT="/path/to/Bridged-Rollout-Reinforcement-Learning"
export RUNTIME_ROOT="/path/to/runtime-state"

cd "${BRORL_ROOT}/examples/forward_request/roll_machine"

export ROLL_PROXY_DEFAULT_BACKEND_MODE="direct"
export ROLL_PROXY_BIND_HOST="127.0.0.1"
export ROLL_PROXY_BIND_PORT="${ROLL_PROXY_PORT:?set local proxy port}"
export ROLL_PROXY_OUTBOX_DB="${RUNTIME_ROOT}/roll-proxy/complete-outbox.sqlite3"
unset ROLL_CALLBACK_RELAY_BASE_URL
unset ROLL_RELAY_SESSION_ID

bash run.sh
curl -fsS "http://127.0.0.1:${ROLL_PROXY_BIND_PORT}/healthz"
```

Expected health fields include:

```json
{
  "status": "ok",
  "default_backend_mode": "direct",
  "relay_configured": false,
  "configured_routes": 0,
  "outbox_pending": 0
}
```

The SQLite file contains delivery credentials for pending completions. The
implementation creates it with mode `0600`; keep it outside the repository and
do not delete it while pending rows exist.

## 3. Start the ROLL/Harbor service

The server-facing local proxy URL and the Agent-facing URL are deliberately
separate. The server normally configures the proxy over loopback. A container
Agent may need a host-gateway or private-host address instead of loopback.

```bash
cd "${BRORL_ROOT}/examples/ROLL_harbor_server_docker_enhence"

export ROLL_PYTHON_BIN="${ROLL_HARBOR_PYTHON:?set Harbor Python}"
export ROLL_HOST="${ROLL_BIND_HOST:?set ROLL bind host}"
export ROLL_PORT="${ROLL_BIND_PORT:?set ROLL bind port}"
export ROLL_PUBLIC_BASE_URL="${ROLL_PUBLIC_BASE_URL:?set worker-reachable ROLL URL}"

export ROLL_LOCAL_PROXY_URL="http://127.0.0.1:${ROLL_PROXY_BIND_PORT}"
export ROLL_AGENT_MODEL_BASE_URL="${AGENT_REACHABLE_PROXY_URL:?set Agent-reachable local proxy URL}"
export ROLL_HARBOR_OUTPUT_DIR="${RUNTIME_ROOT}/roll-runs"
export HARBOR_IMAGE_MANIFEST="${FROZEN_IMAGE_MANIFEST:?set immutable image manifest}"
export HARBOR_IMAGE_DELEGATE_RUN_CMD="${HARBOR_DELEGATE_CMD:?set admitted Harbor runner}"

# Inject the same value into BRO_ROLL_CONTROL_AUTH on the training side.
read -rsp "ROLL control token: " ROLL_CONTROL_AUTH
echo
export ROLL_CONTROL_AUTH

bash run.sh
curl -fsS "${ROLL_PUBLIC_BASE_URL}/healthz"
curl -fsS -H "Authorization: Bearer ${ROLL_CONTROL_AUTH}" \
  "${ROLL_PUBLIC_BASE_URL}/metadata"
```

Keep the ROLL server and local proxy resident across all rollout steps. Do not
restart either service for each task or training phase.

## 4. Configure the training process

At Ray job submission time:

```bash
export BRO_CONNECTIVITY_MODE="direct"
export BRO_ROLL_AGENT_ACCESS_MODE="direct_proxy"
export BRO_ROLL_ADDRS="${ROLL_PUBLIC_BASE_URL}"
export BRO_ROLL_CONTROL_AUTH="${ROLL_CONTROL_AUTH:?inject at runtime}"

export BRO_PROXY_HOST="0.0.0.0"
export BRO_PROXY_PORT="0"
# Set only when worker-local hostname resolution is not routable from ROLL.
export BRO_PROXY_ADVERTISE_HOST="${BRO_PROXY_ADVERTISE_HOST:-}"

unset BRO_TUNNEL_B_FETCH_URL
unset BRO_TUNNEL_RELAY_AUTH
unset BRO_CALLBACK_RELAY_BASE_URL
unset BRO_CALLBACK_RELAY_REGISTER_URL
unset BRO_CALLBACK_RELAY_CLOSE_URL
unset BRO_CALLBACK_RELAY_AUTH
```

Do not enable shell tracing around runtime submission because the environment
contains the control token and per-rollout session credentials.

`BRO_PROXY_PORT=0` asks the operating system for a free port once when each
worker process initializes its process-local BroProxyServer. The proxy remains
resident; no port scan or service restart occurs per rollout. Deployments with
restricted firewalls must provide an admitted worker port policy before
training.

## 5. One-time direct smoke

Run the repository contract tests before a live task:

```bash
cd "${BRORL_ROOT}"
python -m pytest -q \
  examples/BroRL/tests/golden/test_roll_client_relay.py \
  examples/forward_request/tests/test_mock_chain.py
```

Then execute one admitted rollout lifecycle and verify:

```text
direct /rollout/start accepted with a stable idempotency key
  -> ROLL configures local proxy backend_mode=direct
  -> Agent request reaches the worker BroProxyServer
  -> cleanup completes
  -> /rl/complete enters the local SQLite outbox
  -> BroRL acknowledges the terminal result
  -> local proxy session route is released
```

This is a deployment gate, not a per-step audit. Once admitted, the hot path
only passes stable URLs, session IDs and in-memory state.

## 6. Relay compatibility

Disconnected deployments remain supported by explicitly setting:

```bash
export BRO_CONNECTIVITY_MODE="relay"
export BRO_ROLL_AGENT_ACCESS_MODE="relay_proxy"
```

See [Relay Deployment Guide](RELAY_DEPLOYMENT.md) for the two relay planes.
