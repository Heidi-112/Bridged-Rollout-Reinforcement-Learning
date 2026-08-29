# BroRL

**Bridged Rollout Reinforcement Learning for Remote Agent Environments**

**English** | [简体中文](README_zh.md)

BroRL is a distributed reinforcement-learning system for training language-model
agents against remote, containerized environments. It connects a slime/Ray
training cluster to ROLL execution services while preserving exact token-level
training data, reliable long-running callbacks, bounded rollout concurrency and
explicit sandbox/image lifecycle management.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research%20preview-orange.svg)](#project-status)

> BroRL does not ship model weights, task datasets, task images or a public
> Registry. Users must obtain those assets from their original sources and
> comply with their licenses.

## 中文简介

BroRL 是一个面向远程容器化智能体环境的分布式强化学习系统。它将 GPU 集群中的模型推理、
token 级轨迹采集和参数更新，与远程 ROLL 主机上的 Agent、任务容器和 verifier 解耦，
并通过独立的控制链路与可靠回调链路连接两端。

项目当前聚焦 terminal-agent GRPO，提供精确 token/logprob/loss-mask 采集、有界动态采样、
结构化超时语义、幂等长请求、持久化完成通知、分层并发控制以及任务镜像和 Compose
生命周期管理。

## Contents

- [Why BroRL?](#why-brorl)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [Training Semantics](#training-semantics)
- [Reliability Model](#reliability-model)
- [Image and Sandbox Lifecycle](#image-and-sandbox-lifecycle)
- [Quick Start](#quick-start-mock-callback-chain)
- [Deployment Configuration](#deployment-configuration)
- [Training Example](#training-example)
- [Reference Results](#reference-results)
- [Correctness Invariants](#correctness-invariants)
- [Project Status](#project-status)

## Why BroRL?

Agentic RL is not just model generation followed by a scalar reward. A single
trajectory may involve a remote sandbox, dozens of model turns, tool execution,
long verifier phases, transient network failures and delayed completion
delivery. BroRL makes those boundaries explicit:

- the GPU cluster owns inference, token capture, reward processing and updates;
- the ROLL host owns the agent runtime, task container and verifier;
- the control plane and model callback plane are independent;
- retries are identified by stable business keys;
- infrastructure failures are not silently converted into model failures;
- expensive image construction and validation stay outside the training path.

## Highlights

- **Distributed agentic GRPO** built on slime `train_async.py`, Megatron and
  SGLang.
- **Reliable two-plane transport** with rollout control separated from model
  callbacks and terminal-result delivery.
- **Durable callback relay** using `submit/query/ack`, explicit idempotency and
  a SQLite-backed `/rl/complete` outbox.
- **Bounded dynamic sampling** with finite candidate budgets, informative-group
  selection and deterministic fallback.
- **Structured terminal semantics** that distinguish completed tasks,
  `AgentTimeoutError` and infrastructure aborts.
- **Layered concurrency control** for complete trials, agent setup, Compose
  cleanup, per-digest image preparation and host-wide maintenance.
- **Digest-aware image cache** with singleflight pull/tag, active reference
  protection and asynchronous low-watermark maintenance.
- **Exact Compose cleanup** by rollout project label across completed, failed,
  cancelled and deadline paths.

## Architecture

![BroRL system architecture](docs/brorl/figures/system_architecture.svg)


### Control path

```text
BroRL RollClient
  -> Relay B /fetch
  <-> ROLL-side tunnel client over WebSocket
  -> ROLL server /rollout/start | /status | /cancel
  <- worker response returns through the same tunnel path
```

### Model callback path

```text
Agent
  -> ROLL local proxy
  -> A ingress
  -> durable callback relay (submit/query/ack)
  -> BroProxyServer
  -> SGLang /generate
```

### Terminal-result path

```text
ROLL server
  -> local SQLite complete outbox
  -> A ingress / callback relay
  -> BroProxyServer /rl/complete
  -> BroRL generate
```

The model callback and terminal-result paths share the same relay components,
but they have different delivery semantics. Model calls synchronously wait for
the polled response. `/rl/complete` is first committed to the ROLL-side outbox
and then delivered asynchronously with a stable `<rollout_id>:complete` key.

## Training Semantics

### Trajectory, turn and sample

- A **prompt group** represents one agent task.
- A **trajectory** is one independent rollout for that task.
- A **turn** is one model response within a trajectory.
- A slime **Sample** is a trainable segment exported from one trajectory.

BroRL uses one final reward per trajectory. In the default
`harbor_terminus2` mode, GRPO normalization is performed across trajectories in
the same prompt group:

```text
A_i = (r_i - mean(r_1 ... r_n)) / (std(r_1 ... r_n) + 1e-6)
```

The normalized trajectory advantage is broadcast to its turn-level samples.
`group_mask_sums` ensures that a long trajectory split across multiple
microbatches is still counted as one training unit rather than receiving extra
weight for having more turns.

### Terminal outcomes

| Terminal outcome | Training behavior |
|---|---|
| Completed | Use the environment reward and captured turns |
| `AgentTimeoutError` with trainable turns | Keep real tokens/logprobs/masks and set reward to `0` |
| Agent timeout without a trainable turn | Emit a removed placeholder; do not train |
| Setup, transport or internal error | Mark as infrastructure-aborted and remove from loss |

Error classification is based on the structured `error_kind` contract, not on
fuzzy matching of stdout text.

### Bounded dynamic sampling

For each candidate group, BroRL:

1. permanently rejects groups containing removed samples or non-finite rewards;
2. keeps reward-varying groups as informative GRPO groups;
3. defers finite zero-variance groups as fallback candidates;
4. stops after `DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS`;
5. deterministically fills a shortfall from eligible fallback groups;
6. fails closed with `DynamicSamplingBudgetExceeded` if a complete batch still
   cannot be formed.

This avoids unbounded resampling while keeping infrastructure-aborted groups out
of the training batch.

## Reliability Model

BroRL uses **at-least-once transport plus application-level idempotency**. It
does not claim that the network provides exactly-once delivery.

Stable keys include:

```text
<rollout_id>:start
<rollout_id>:status
<rollout_id>:cancel
<rollout_id>:callback-register
<rollout_id>:callback-close
<rollout_id>:complete
```

Long model requests use `submit/query/ack` rather than holding a single fragile
HTTP request open. Real streaming is intentionally disabled across the ROLL
local proxy, relay and BroProxyServer so token-cache commits remain atomic.

## Image and Sandbox Lifecycle

Image construction is a release-time operation, not a training-time fallback.
Production training should consume an immutable manifest and run with build
fallback disabled.

The expected admission flow is:

```text
build dependencies and task image
  -> run the original verifier offline on the unsolved state
  -> apply the authoritative solution and verify full reward
  -> push to an OCI Registry
  -> resolve and freeze the immutable digest
  -> pull by digest and run a minimal shell smoke
  -> exercise allocate/reset/exec/evaluate/close
  -> pre-pull the same digest on every eligible worker
  -> freeze the training manifest
```

During admitted training, `image_cache_runner.py` may only resolve the frozen
manifest, verify the already-preheated immutable digest, restore the task-local
tag and delegate to Harbor. A missing or mismatched worker image fails closed.
Pull-on-miss is restricted to the release/preheat workflow and must not be
enabled in the training hot path.

After a trial terminates:

1. active image references are released;
2. the exact Compose project is cleaned with bounded concurrency;
3. terminal state is published;
4. `/rl/complete` is queued;
5. image maintenance is requested asynchronously.

Image maintenance is coalesced, single-instance and bounded by candidate count
and wall time. It must never become a synchronous per-rollout Docker inventory
scan.

## Repository Layout

```text
examples/BroRL/
  terminal_bench_generate.py   terminal-agent custom generate entry
  generate.py                  process-local BroRL state and fallback handling
  proxy/                       provider transforms, SGLang client, token cache
  roll/                        ROLL client, endpoint pool, concurrency gate
  tunnel_ws/                   rollout control relay client/server
  reward_post.py               trajectory-level GRPO normalization
  dynamic_sampling_filter.py   informative/fallback group policy
  sample_builder.py            turn-to-sample conversion
  tests/golden/                protocol and reward contract tests

examples/forward_request/
  roll_machine/                ROLL-side local proxy and complete outbox
  a_machine/                   stateless reachable ingress
  b_machine/                   durable callback relay
  brorl_machine/               mock BroRL server for smoke tests
  tests/                       end-to-end mock-chain tests

examples/ROLL_harbor_server_docker_enhence/
  server.py                    rollout control service
  run_harbor_task.py           Harbor task adapter and structured errors
  image_cache_runner.py        immutable image preparation and references
  image_cache_maintenance.py   bounded asynchronous cache maintenance
  project_cleanup.py           exact Compose lifecycle cleanup
  roll_harbor_phase_gate/      file-backed setup concurrency gate
  tools/                       image publishing and operational audits
  tests/                       runner, cleanup, cache and gate tests
```

## Requirements

The full training path assumes:

- Linux and Python 3.11+;
- a supported slime/Megatron/SGLang environment;
- a Ray cluster for actor and rollout workers;
- Docker and Docker Compose on the ROLL host;
- Harbor/TerminalBench and a supported terminal agent;
- an OCI-compatible Registry reachable from the ROLL host;
- user-provided task data and model checkpoints;
- network routes for the control and callback planes.

Model, dataset, Harbor and TMax versions should be pinned in the public release
notes. Do not rely on floating package, image or model revisions.

For a full public checkout based on slime:

```bash
git clone https://github.com/YOUR_ORG/brorl.git
cd brorl
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

Install Megatron-LM, SGLang, Harbor and Docker according to their pinned
versions in the release notes. The lightweight callback-chain smoke below does
not require those GPU or container dependencies.

## Quick Start: Mock Callback Chain

The mock chain validates callback registration, request deduplication,
`submit/query/ack` and the `/rl/complete` outbox without requiring GPUs, Docker,
TMax or model weights.

Install the test dependencies in an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install pytest pytest-asyncio aiohttp
```

Run the callback-chain tests:

```bash
python -m pytest -q examples/forward_request/tests/test_mock_chain.py
```

Run the BroRL protocol and reward contracts after installing the main slime
dependencies:

```bash
python -m pytest -q \
  examples/BroRL/tests/golden/test_roll_client_relay.py \
  examples/BroRL/tests/golden/test_proxy_contracts.py \
  examples/BroRL/tests/golden/test_reward_post.py \
  examples/BroRL/tests/golden/test_terminal_bench_outcome_policy.py \
  examples/BroRL/tests/golden/test_sample_builder.py
```

Run the ROLL tests that do not require a live Docker task:

```bash
python examples/ROLL_harbor_server_docker_enhence/tests/server_completion_order_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/project_cleanup_unit_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/image_cache_maintenance_unit_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/image_cache_runner_mock_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/phase_gate_unit_test.py
```

## Deployment Configuration

All addresses, paths and credentials must be supplied by the deployment. Do not
hard-code them in source files or commit them to Git.

The complete cross-host startup sequence, environment contract and health
checks are documented in the [Chain Startup Guide](docs/DEPLOYMENT.md). The
guide uses placeholders only; service startup and image admission are completed
once before training and are not repeated in the rollout loop.

```bash
# Common roots
export SLIME_DIR=/path/to/slime
export ROLL_ROOT=/path/to/roll-harbor
export DATA_ROOT=/path/to/tasks
export MODEL_ROOT=/path/to/models
export CHECKPOINT_ROOT=/path/to/checkpoints

# Rollout control plane
export BRO_CONNECTIVITY_MODE=relay
# Historical variable name: provide the relay base URL; RollClient appends /fetch.
export BRO_TUNNEL_B_FETCH_URL="https://control-relay.example.invalid"

# Model callback plane
export BRO_ROLL_AGENT_ACCESS_MODE=relay_proxy
export BRO_CALLBACK_RELAY_BASE_URL="http://${CALLBACK_RELAY_HOST}:8098"
export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/register"
export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/close"

# ROLL endpoint
export BRO_ROLL_ADDRS="http://${ROLL_HOST}:8001"

# Secrets are injected by the runtime or secret manager
export BRO_TUNNEL_RELAY_AUTH="${BRO_TUNNEL_RELAY_AUTH:-}"
export BRO_CALLBACK_RELAY_AUTH="${BRO_CALLBACK_RELAY_AUTH:-}"
```

Recommended service startup order:

```text
control relay
  -> durable callback relay
  -> stateless A ingress
  -> ROLL local proxy
  -> ROLL server
  -> mock smoke / rollout debug
  -> distributed training
```

Do not restart these services for every rollout or training step. Keep them
resident and pass stable IDs/routes between phases.

## Training Example

The included TMax/Qwen3-14B launcher is an example of a large distributed
configuration. Adapt paths and cluster sizes to your environment.

```bash
export SLIME_DIR=/path/to/slime
cd "${SLIME_DIR}"

export MODEL_ROOT=/path/to/models
export CHECKPOINT_ROOT=/path/to/checkpoints
export DATA_ROOT=/path/to/data

export HF_CHECKPOINT="${MODEL_ROOT}/Qwen3-14B"
export REF_LOAD="${CHECKPOINT_ROOT}/qwen3-14b-megatron"
export MEGATRON_LM_PATH=/path/to/Megatron-LM
export MODEL_ARGS_SCRIPT="${SLIME_DIR}/scripts/models/qwen3-14B.sh"

export TB21_PROMPT_DATA="${DATA_ROOT}/tmax_train.jsonl"
export TB2_DATASET=tmax-harbor
export TB21_HARBOR_AGENT=terminus-2
export TB21_HARBOR_MODEL=openai/qwen3-14b

export BRO_MAX_CONTEXT_TOKENS=40960
export TB21_MODEL_MAX_INPUT_TOKENS=31744
export TB21_MODEL_MAX_OUTPUT_TOKENS=8192
export BRO_CHAT_TEMPLATE_ENABLE_THINKING=0

export ROLLOUT_BATCH_SIZE=16
export N_SAMPLES_PER_PROMPT=8
export OVER_SAMPLING_BATCH_SIZE=24
export DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS=48
export BRO_MAX_CONCURRENT_ROLLOUTS=32
export BRO_TB_AGENT_TIMEOUT_POLICY=zero_reward
export NUM_ROLLOUT=500

bash \
  examples/BroRL/tb2.1_rl/run_train_async_tmax_1p5k_qwen3_14b_dynsample_4node_8xh100.sh
```

The example assumes that model conversion, task-image admission, digest
freezing and worker pre-pull have already completed. None of those operations
belongs in the training loop.

## Observability

Useful metric families include:

```text
rollout/brorl/dynsample/*
rollout/brorl/terminal/*
rollout/brorl/group_raw_reward_*
rollout/brorl/sample_raw_reward_*
rollout/advantages_*
train/entropy_loss
train/grad_norm
train/train_rollout_logprob_abs_diff
perf/rollout_time
perf/wait_time_ratio
```

Interpret selected-group reward separately from all-candidate reward: dynamic
sampling intentionally changes the training distribution. For model capability,
prefer a fixed evaluation set or unbiased all-candidate metrics.

## Reference Results

The repository includes privacy-screened aggregate metrics from one 95-step
reference run. These results demonstrate reward accounting, dynamic-sampling
diagnostics, timeout handling and optimization stability; they are not a fixed
evaluation benchmark.

### Reward recovery

![All-candidate trajectory reward trend](docs/results/reward_trend_zoomed.png)

All-candidate trajectory reward first declined and then recovered. Its raw mean
increased from `0.146` over steps 10-19 to `0.264` over steps 80-94, an
absolute gain of `0.118` (11.8 percentage points). The lower panel uses an
explicitly labeled nonzero y-axis to make the trend visible; the upper panel
retains the full scale and every raw observation.

### Reward hierarchy

![Reward hierarchy across candidate and selected samples](docs/results/reward_hierarchy.png)

The figure separates all candidate trajectories and groups from selected
training groups and turn-weighted samples. The selected curves are elevated by
dynamic sampling and therefore must not be interpreted as unbiased pass rates.

### GRPO training signal

![Reward transformation and advantage statistics](docs/results/reward_training_signal.png)

Raw environment reward is converted into the group-relative optimization
signal. Advantages remain centered and finite across the observed run.

### Dynamic-sampling diagnostics

![Dynamic sampling, rejection and timeout diagnostics](docs/results/dynamic_sampling_diagnostics.png)

The diagnostic panels show candidate demand, keep ratio, rejection causes and
terminal outcomes. Infrastructure-aborted groups are excluded from the final
batch, while AgentTimeout samples with trainable turns follow the explicit
zero-reward policy.

See the [reference-run notes and aggregate CSV](docs/results/README.md) for the
resume boundary, optimization/efficiency figure, metric definitions and
interpretation limits. Raw logs, TensorBoard event files, trajectories,
checkpoints and task data are not part of the public repository.

## Correctness Invariants

1. Start, model and completion requests use stable business keys.
2. Every turn in a trajectory comes from one policy version.
3. Captured token IDs/logprobs match the actual SGLang generation.
4. Real streaming remains disabled unless token caching is redesigned.
5. Agent timeout enters training as zero reward only when real trainable turns
   exist.
6. Infrastructure-aborted samples do not contribute to normalization or loss.
7. Image references with active rollouts are never pruned.
8. Compose cleanup uses the exact rollout project label.
9. Cleanup completes before terminal publication and capacity release.
10. Image maintenance runs asynchronously after completion.

## Security

- Keep the ROLL local proxy bound to loopback by default.
- Inject relay credentials through a secret manager or environment variables.
- Never commit model API keys, session keys, private URLs or Registry
  credentials.
- Treat callback databases, outboxes, logs and trajectory dumps as sensitive.
- Do not expose the ROLL control service publicly without authentication and
  network policy.
- Do not use broad cleanup commands such as `docker system prune -a` as a
  substitute for exact project/image ownership.

Please report security issues privately according to `SECURITY.md` once that
document is available in the public release.

## Project Status

BroRL is a research preview. The verified implementation currently focuses on
terminal-agent GRPO with remote Harbor/Docker execution. Important boundaries:

- real streaming is not supported;
- rollout-policy lag is measured but not corrected by default;
- reference KL is optional and not enabled by the example configuration;
- dynamic-sampling reward curves are selection-biased;
- server restart reconciliation restores Docker ownership, not all in-memory
  rollout state;
- production deployments must independently review dataset, model, Harbor and
  TMax licenses.

## Contributing

Contributions are welcome in the following areas:

- additional sandbox and agent adapters;
- transport fault-injection and recovery tests;
- fixed evaluation pipelines for agentic RL;
- bounded sampling strategies and policy-lag correction;
- image admission proofs and multi-worker preheat tooling;
- provider-protocol golden tests.

Please keep heavy preparation outside the training hot path. Once a model role
is resident on distributed workers, phases should exchange object references,
actor handles or stable IDs rather than saving and reloading weights.

## License

The project is released under the [Apache License 2.0](LICENSE). Third-party
components, models and datasets remain subject to their respective licenses.

## Acknowledgements

BroRL builds on the open-source ecosystems around slime, Ray, Megatron-LM,
SGLang, Harbor/TerminalBench and TMax. See `THIRD_PARTY_NOTICES.md` in the public
release for exact revisions and attribution.
