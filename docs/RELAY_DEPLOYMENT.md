# Relay Deployment Guide

[简体中文](RELAY_DEPLOYMENT_zh.md) | [Default direct deployment](DEPLOYMENT.md)

This guide publishes the startup workflow without embedding deployment
addresses, filesystem paths, credentials or capacity choices. Replace every
placeholder with values from your deployment or secret manager. Keep all
services resident across rollout steps; none of these commands belongs in the
training hot path.

## Before startup

Provision Python environments and all heavy assets before allocating training
GPUs. In particular, build and admit task images, freeze immutable digests and
pre-pull the same digest on every eligible ROLL worker. Runtime pull, build and
package-install fallbacks must remain disabled during training.

The callback services require `aiohttp`. The control relay additionally
requires `fastapi`, `uvicorn`, `httpx` and `websockets`. Install these in the
corresponding long-lived service environments before startup.

The examples below use these deployment-provided values:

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

The `.example.invalid` names are documentation placeholders and must not be
used unchanged.

## 1. Start the rollout-control relay

On the control-relay host:

```bash
cd "${BRORL_ROOT}/examples/BroRL/tunnel_ws"

export B_HOST="${CONTROL_RELAY_BIND_HOST:?set control-relay bind host}"
export B_PORT="${CONTROL_RELAY_BIND_PORT:?set control-relay bind port}"
export B_DB_PATH="${RUNTIME_ROOT}/control-relay/relay.sqlite3"
export PYTHON_BIN="${CONTROL_RELAY_PYTHON:?set control-relay Python}"

bash run_relay_b_server_v24.sh
curl -fsS "${CONTROL_RELAY_HEALTH_URL}"
```

On the ROLL host, start the long-lived control client. Read the gateway key
without placing it in shell history:

```bash
cd "${BRORL_ROOT}/examples/BroRL/tunnel_ws"

export B_BASE="${CONTROL_RELAY_WS_URL}"
read -rsp "Control-relay admission key: " API_KEY
echo
export API_KEY

bash run_relay_a_client_v24.sh
curl -fsS "${CONTROL_RELAY_HEALTH_URL}"
```

The health response should report an attached WebSocket client before rollout
traffic is admitted.

## 2. Start the durable callback relay

On the callback-relay host:

```bash
cd "${BRORL_ROOT}/examples/forward_request/b_machine"

export BRORL_B_BIND_HOST="${CALLBACK_RELAY_BIND_HOST:?set callback-relay bind host}"
export BRORL_B_BIND_PORT="${CALLBACK_RELAY_BIND_PORT:?set callback-relay bind port}"
export BRORL_B_DB_PATH="${RUNTIME_ROOT}/callback-relay/relay.sqlite3"

bash run.sh
curl -fsS "${CALLBACK_RELAY_BASE_URL}/healthz"
```

The relay database and logs are runtime state. Back them up according to the
deployment policy, but never commit them to Git.

## 3. Start the stateless model ingress

On the externally reachable ingress host:

```bash
cd "${BRORL_ROOT}/examples/forward_request/a_machine"

export BRORL_A_BIND_HOST="${A_INGRESS_BIND_HOST:?set ingress bind host}"
export BRORL_A_BIND_PORT="${A_INGRESS_BIND_PORT:?set ingress bind port}"
export BRORL_B_INGRESS_BASE_URL="${CALLBACK_RELAY_BASE_URL}"
read -rsp "A-to-B gateway admission key: " BRORL_B_INGRESS_API_KEY
echo
export BRORL_B_INGRESS_API_KEY

bash run.sh
curl -fsS "${A_INGRESS_BASE_URL}/healthz"
```

Terminate TLS and enforce admission authentication in the deployment gateway.
Do not expose the callback relay directly unless an equivalent network policy
is in place.

## 4. Start the ROLL local proxy

On the ROLL host:

```bash
cd "${BRORL_ROOT}/examples/forward_request/roll_machine"

export ROLL_PROXY_BIND_HOST="127.0.0.1"
export ROLL_PROXY_BIND_PORT="${ROLL_PROXY_PORT:?set local proxy port}"
export ROLL_PROXY_DEFAULT_BACKEND_MODE="relay"
export ROLL_CALLBACK_RELAY_BASE_URL="${A_INGRESS_BASE_URL}/brorl"
export ROLL_PROXY_OUTBOX_DB="${RUNTIME_ROOT}/roll-proxy/complete-outbox.sqlite3"

bash run.sh
curl -fsS "http://127.0.0.1:${ROLL_PROXY_BIND_PORT}/healthz"
```

Keep the local proxy bound to loopback. Its SQLite outbox durably retries
terminal `/rl/complete` delivery; deleting it can lose pending completions.

## 5. Start the ROLL/Harbor service

This stage assumes the Harbor runtime is already installed, the frozen image
manifest has passed offline verifier admission, and every eligible worker has
the immutable image digest locally preheated.

On the ROLL host:

```bash
cd "${BRORL_ROOT}/examples/ROLL_harbor_server_docker_enhence"

export ROLL_PYTHON_BIN="${ROLL_HARBOR_PYTHON:?set Harbor Python}"
export ROLL_HOST="${ROLL_BIND_HOST:?set ROLL bind host}"
export ROLL_PORT="${ROLL_BIND_PORT:?set ROLL bind port}"
export ROLL_PUBLIC_BASE_URL="${ROLL_SERVER_BASE_URL}"
export ROLL_LOCAL_PROXY_URL="http://127.0.0.1:${ROLL_PROXY_BIND_PORT}"
export ROLL_AGENT_MODEL_BASE_URL="${ROLL_LOCAL_PROXY_URL}"
export ROLL_HARBOR_OUTPUT_DIR="${RUNTIME_ROOT}/roll-runs"
export HARBOR_IMAGE_MANIFEST="${FROZEN_IMAGE_MANIFEST:?set immutable image manifest}"
export HARBOR_IMAGE_DELEGATE_RUN_CMD="${HARBOR_DELEGATE_CMD:?set admitted Harbor runner}"

bash run.sh
curl -fsS "${ROLL_SERVER_BASE_URL}/healthz"
curl -fsS "${ROLL_SERVER_BASE_URL}/metadata"
```

Before training, verify that the service is accepting work, capacity usage is
zero, the local proxy is healthy and image admission is fail-closed. Do not
enable pull-on-miss or build-on-miss in this process.

## 6. Validate the complete chain

Run the mock callback contract before using real tasks:

```bash
cd "${BRORL_ROOT}"
python -m pytest -q examples/forward_request/tests/test_mock_chain.py
```

For a live deployment, validate in this order:

```text
control relay health and WebSocket attachment
  -> callback relay health
  -> A ingress health
  -> ROLL local proxy health
  -> ROLL metadata and zero initial capacity
  -> one admitted rollout lifecycle
  -> distributed training
```

The live lifecycle check must cover `allocate -> reset -> direct exec ->
evaluate -> physical close` using an admitted image digest. It is a deployment
gate, not a per-step training action.

## 7. Export routes to the training process

On the training cluster, inject routes and credentials at job submission time:

```bash
export BRO_CONNECTIVITY_MODE="relay"
# Despite its historical name, this is the base URL. RollClient appends /fetch.
export BRO_TUNNEL_B_FETCH_URL="${CONTROL_RELAY_BASE_URL}"
export BRO_ROLL_ADDRS="${ROLL_SERVER_BASE_URL}"

export BRO_ROLL_AGENT_ACCESS_MODE="relay_proxy"
export BRO_CALLBACK_RELAY_BASE_URL="${CALLBACK_RELAY_BASE_URL}"
export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/register"
export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/close"

export BRO_TUNNEL_RELAY_AUTH="${BRO_TUNNEL_RELAY_AUTH:?inject at runtime}"
export BRO_CALLBACK_RELAY_AUTH="${BRO_CALLBACK_RELAY_AUTH:?inject at runtime}"
```

Do not enable shell tracing around job submission because the runtime
environment contains relay credentials. Start training only after the chain is
healthy; service startup must not be repeated per step or phase.
