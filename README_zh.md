# BroRL

**面向远程智能体环境的桥接式 Rollout 强化学习系统**

[English](README.md) | **简体中文**

BroRL（Bridged Rollout Reinforcement Learning）是一个面向远程容器化智能体环境的
分布式强化学习系统。它将 slime/Ray 训练集群与 ROLL 执行服务连接起来，同时保证
token 级训练数据精确、长请求回调可靠、rollout 并发有界，以及沙箱和任务镜像生命周期
可治理。

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research%20preview-orange.svg)](#项目状态)

> BroRL 不附带模型权重、任务数据集、任务镜像或公共 Registry。用户必须从原始来源
> 自行获得这些资产，并遵守对应许可证。

## 目录

- [为什么需要 BroRL？](#为什么需要-brorl)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [训练语义](#训练语义)
- [可靠性模型](#可靠性模型)
- [镜像与沙箱生命周期](#镜像与沙箱生命周期)
- [快速开始](#快速开始mock-callback-chain)
- [部署配置](#部署配置)
- [训练示例](#训练示例)
- [参考实验结果](#参考实验结果)
- [正确性不变量](#正确性不变量)
- [项目状态](#项目状态)

## 为什么需要 BroRL？

Agentic RL 并不只是“模型生成一次，再得到一个标量奖励”。一条 trajectory 可能包含远程
沙箱、数十轮模型调用、工具执行、长时间 verifier、暂时性网络错误和延迟到达的完成通知。
BroRL 将这些边界显式拆开：

- GPU 集群负责推理、token 采集、reward 处理和参数更新；
- ROLL 主机负责 Agent runtime、任务容器和 verifier；
- rollout 控制面与模型回调面彼此独立；
- 重试使用稳定的业务幂等键识别；
- 基础设施错误不会被静默转换成模型失败；
- 镜像构造和完整验收等重操作不会进入训练热路径。

## 核心特性

- **分布式 Agentic GRPO**：基于 slime `train_async.py`、Megatron 和 SGLang。
- **可靠双平面传输**：rollout 控制与模型回调、最终结果传输相互独立。
- **持久化 callback relay**：使用 `submit/query/ack`、显式幂等键和 SQLite
  `/rl/complete` outbox。
- **有界动态采样**：限制候选预算，优先选择 informative group，并提供确定性 fallback。
- **结构化终态语义**：区分任务完成、`AgentTimeoutError` 和基础设施中止。
- **分层并发控制**：分别限制完整 trial、Agent setup、Compose cleanup、同 digest
  镜像准备和宿主机级维护。
- **digest 感知镜像缓存**：提供 singleflight pull/tag、活跃引用保护和异步低水位维护。
- **精确 Compose 清理**：按 rollout project label 处理 completed、failed、cancelled
  和 deadline 路径。

## 系统架构

![BroRL 系统架构](docs/brorl/figures/system_architecture_zh.svg)


### 控制链路

```text
BroRL RollClient
  -> Relay B /fetch
  <-> ROLL 侧隧道客户端（WebSocket）
  -> ROLL server /rollout/start | /status | /cancel
  <- worker 响应沿同一条 tunnel 链路返回
```

### 模型回调链路

```text
Agent
  -> ROLL local proxy
  -> A ingress
  -> 持久化 callback relay（submit/query/ack）
  -> BroProxyServer
  -> SGLang /generate
```

### 最终结果链路

```text
ROLL server
  -> 本地 SQLite complete outbox
  -> A ingress / callback relay
  -> BroProxyServer /rl/complete
  -> BroRL generate
```

模型回调与最终结果共用同一组 relay 组件，但交付语义不同。模型调用同步等待轮询得到的响应；
`/rl/complete` 则先提交到 ROLL 侧 outbox，再使用稳定的 `<rollout_id>:complete` 键
异步送达。

## 训练语义

### Prompt group、trajectory、turn 和 sample

- **Prompt group** 表示一个 Agent 任务。
- **Trajectory** 表示该任务的一次独立 rollout。
- **Turn** 表示 trajectory 中的一次模型响应。
- slime **Sample** 表示从一条 trajectory 导出的可训练片段。

BroRL 为每条 trajectory 使用一个最终 reward。在默认 `harbor_terminus2` 模式下，
GRPO 在同一个 prompt group 内的 trajectories 之间执行归一化：

```text
A_i = (r_i - mean(r_1 ... r_n)) / (std(r_1 ... r_n) + 1e-6)
```

归一化后的 trajectory advantage 会广播给它的 turn-level samples。`group_mask_sums`
保证一条长 trajectory 即使被拆到多个 microbatch 中，仍然只按一个训练单元计权，
不会因为 turn 更多而获得额外权重。

### 终态处理

| 终态 | 训练行为 |
|---|---|
| Completed | 使用环境返回的 reward 和已经采集的 turns |
| `AgentTimeoutError` 且存在可训练 turns | 保留真实 token/logprob/mask，将 reward 设为 `0` |
| Agent timeout 但没有可训练 turn | 生成被移除的 placeholder，不参与训练 |
| Setup、transport 或 internal error | 标记为 infrastructure-aborted，不参与 loss |

错误分类基于结构化 `error_kind` 合约，不通过模糊匹配 stdout 文本推断。

### 有界动态采样

对于每个候选 group，BroRL 会：

1. 永久拒绝包含 removed sample 或非有限 reward 的 group；
2. 将 reward 有方差的 group 作为 informative group 保留；
3. 暂存有限的零方差 group，作为 fallback 候选；
4. 在达到 `DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS` 后停止继续采样；
5. 从符合条件的 fallback group 中确定性补齐 shortfall；
6. 如果仍然无法形成完整 batch，则 fail closed 并抛出
   `DynamicSamplingBudgetExceeded`。

该策略避免无限重采样，同时确保 infrastructure-aborted group 不进入训练 batch。

## 可靠性模型

BroRL 使用的是 **at-least-once 传输 + 应用层幂等**，并不声称网络天然提供
exactly-once 交付。

稳定业务键包括：

```text
<rollout_id>:start
<rollout_id>:status
<rollout_id>:cancel
<rollout_id>:callback-register
<rollout_id>:callback-close
<rollout_id>:complete
```

长模型请求通过 `submit/query/ack` 完成，不依赖单个脆弱的长 HTTP 连接。ROLL local
proxy、relay 和 BroProxyServer 之间明确禁用真实 streaming，以保证 token cache 提交保持原子性。

## 镜像与沙箱生命周期

镜像构造属于发布阶段，不是训练阶段的 fallback。生产训练必须读取冻结的 immutable manifest，
并禁用运行时 build fallback。

建议的镜像准入流程如下：

```text
构建依赖和任务镜像
  -> 在未解状态下离线运行原始 verifier
  -> 应用权威 gold solution 并验证满分
  -> 推送到 OCI Registry
  -> 解析并冻结 immutable digest
  -> 按 digest 拉取并运行最小 shell smoke
  -> 执行 allocate/reset/exec/evaluate/close 生命周期模拟
  -> 在每个可调度 worker 上预拉取同一 digest
  -> 冻结训练 manifest
```

进入正式训练后，`image_cache_runner.py` 只能读取冻结 manifest、验证已经预热的 immutable
digest、恢复 task-local tag，然后委托给 Harbor。worker 上缺少镜像或 digest 不匹配时必须
fail closed。Pull-on-miss 只能用于发布/预热流程，不得在训练热路径开启。

Trial 结束后依次执行：

1. 释放活跃镜像引用；
2. 以有界并发清理精确的 Compose project；
3. 发布 terminal state；
4. 将 `/rl/complete` 写入队列；
5. 异步请求镜像维护。

镜像维护会合并重复请求，保持宿主机单实例，并受到候选数和 wall time 限制。它不能退化为
每条 rollout 同步执行一次 Docker 全量 inventory 扫描。

## 目录结构

```text
examples/BroRL/
  terminal_bench_generate.py   terminal-agent custom generate 入口
  generate.py                  进程内 BroRL 状态与 fallback
  proxy/                       provider transform、SGLang client、token cache
  roll/                        ROLL client、endpoint pool、并发门控
  tunnel_ws/                   rollout 控制 relay client/server
  reward_post.py               trajectory-level GRPO 归一化
  dynamic_sampling_filter.py   informative/fallback group 策略
  sample_builder.py            turn 到 sample 的转换
  tests/golden/                协议与 reward 合约测试

examples/forward_request/
  roll_machine/                ROLL 侧 local proxy 和 complete outbox
  a_machine/                   无状态可达入口
  b_machine/                   持久化 callback relay
  brorl_machine/               mock BroRL server
  tests/                       端到端 mock-chain 测试

examples/ROLL_harbor_server_docker_enhence/
  server.py                    rollout 控制服务
  run_harbor_task.py           Harbor task adapter 和结构化错误
  image_cache_runner.py        immutable image 准备和引用管理
  image_cache_maintenance.py   有界异步缓存维护
  project_cleanup.py           精确 Compose 生命周期清理
  roll_harbor_phase_gate/      文件系统支持的 setup 并发门控
  tools/                       镜像发布和运维审计工具
  tests/                       runner、cleanup、cache 和 gate 测试
```

## 环境要求

完整训练链路需要：

- Linux 和 Python 3.11+；
- 受支持的 slime/Megatron/SGLang 环境；
- 用于 actor 和 rollout worker 的 Ray 集群；
- ROLL 主机上的 Docker 和 Docker Compose；
- Harbor/TerminalBench 和受支持的终端 Agent；
- ROLL 主机可访问的 OCI-compatible Registry；
- 用户自行准备的任务数据和模型 checkpoint；
- 控制平面和回调平面所需的网络路由。

模型、数据集、Harbor 和 TMax 版本应固定在公开 release notes 中，不要依赖浮动 package、
image 或 model revision。

对于基于 slime 的完整公开仓库：

```bash
git clone https://github.com/YOUR_ORG/brorl.git
cd brorl
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

Megatron-LM、SGLang、Harbor 和 Docker 应按 release notes 中固定的版本安装。下面的轻量
callback-chain smoke 不需要 GPU 或容器依赖。

## 快速开始：Mock Callback Chain

Mock chain 可以在不使用 GPU、Docker、TMax 和模型权重的情况下，验证 callback 注册、
请求去重、`submit/query/ack` 和 `/rl/complete` outbox。

在隔离环境安装测试依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install pytest pytest-asyncio aiohttp
```

运行 callback-chain 测试：

```bash
python -m pytest -q examples/forward_request/tests/test_mock_chain.py
```

安装 slime 主依赖后，运行 BroRL 协议和 reward 合约测试：

```bash
python -m pytest -q \
  examples/BroRL/tests/golden/test_roll_client_relay.py \
  examples/BroRL/tests/golden/test_proxy_contracts.py \
  examples/BroRL/tests/golden/test_reward_post.py \
  examples/BroRL/tests/golden/test_terminal_bench_outcome_policy.py \
  examples/BroRL/tests/golden/test_sample_builder.py
```

运行不依赖真实 Docker task 的 ROLL 测试：

```bash
python examples/ROLL_harbor_server_docker_enhence/tests/server_completion_order_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/project_cleanup_unit_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/image_cache_maintenance_unit_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/image_cache_runner_mock_test.py
python examples/ROLL_harbor_server_docker_enhence/tests/phase_gate_unit_test.py
```

## 部署配置

所有地址、路径和凭据都必须由部署环境提供，不要硬编码在源码中，也不要提交到 Git。

跨主机的完整启动顺序、环境变量契约和健康检查见
[链路启动指南](docs/DEPLOYMENT_zh.md)。指南只使用占位符；服务启动和镜像准入应在训练前
一次完成，不能在 rollout 循环中重复执行。

```bash
# 通用根目录
export SLIME_DIR=/path/to/slime
export ROLL_ROOT=/path/to/roll-harbor
export DATA_ROOT=/path/to/tasks
export MODEL_ROOT=/path/to/models
export CHECKPOINT_ROOT=/path/to/checkpoints

# Rollout 控制平面
export BRO_CONNECTIVITY_MODE=relay
# 该变量历史名称虽含 FETCH，但应填写 relay 基础 URL；RollClient 会自行追加 /fetch。
export BRO_TUNNEL_B_FETCH_URL="https://control-relay.example.invalid"

# 模型回调平面
export BRO_ROLL_AGENT_ACCESS_MODE=relay_proxy
export BRO_CALLBACK_RELAY_BASE_URL="http://${CALLBACK_RELAY_HOST}:8098"
export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/register"
export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/close"

# ROLL endpoint
export BRO_ROLL_ADDRS="http://${ROLL_HOST}:8001"

# 由 runtime 或 secret manager 注入密钥
export BRO_TUNNEL_RELAY_AUTH="${BRO_TUNNEL_RELAY_AUTH:-}"
export BRO_CALLBACK_RELAY_AUTH="${BRO_CALLBACK_RELAY_AUTH:-}"
```

推荐的服务启动顺序：

```text
control relay
  -> 持久化 callback relay
  -> 无状态 A ingress
  -> ROLL local proxy
  -> ROLL server
  -> mock smoke / rollout debug
  -> 分布式训练
```

不要为每条 rollout 或每个训练 step 重启这些服务。服务应保持常驻，各阶段之间只传递稳定的
ID、route 和 actor handle。

## 训练示例

仓库中的 TMax/Qwen3-14B launcher 是一个大规模分布式配置示例。请根据实际环境调整路径
和集群规模。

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

该示例假设模型转换、任务镜像准入、digest 冻结和 worker 预拉取均已完成。这些操作都不应
进入训练循环。

## 可观测性

建议关注以下指标族：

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

Selected-group reward 与 all-candidate reward 必须分开解释：动态采样会主动改变训练分布。
评估模型真实能力时，应优先使用固定评测集或无偏的 all-candidate 指标。

## 参考实验结果

仓库包含一次 95-step 参考训练的脱敏聚合指标，用于展示 reward 口径、动态采样诊断、超时
处理和优化稳定性；它不是固定评测 benchmark。

### Reward 恢复趋势

![全候选 trajectory reward 趋势](docs/results/reward_trend_zoomed.png)

全候选 trajectory reward 先下降后恢复：step 10-19 的原始均值为 `0.146`，step 80-94
上升到 `0.264`，绝对提升 `0.118`，即 11.8 个百分点。下半图使用明确标注的非零
y 轴突出趋势，上半图保留从零开始的完整尺度和全部原始观测。

### Reward 层次

![候选与训练样本的奖励层次](docs/results/reward_hierarchy.png)

该图分别展示全部候选 trajectory、全部候选 group、选中训练 group 和 turn 加权 sample。
动态采样会主动抬高 selected 曲线，因此不能把它们解释为无偏任务通过率。

### GRPO 训练信号

![Reward 变换与 advantage 统计](docs/results/reward_training_signal.png)

环境返回的原始 reward 被转换为组内相对优化信号；在当前观测区间内，advantage 保持
中心化且尺度有限。

### 动态采样诊断

![动态采样、拒绝原因与超时诊断](docs/results/dynamic_sampling_diagnostics.png)

四个面板展示候选 group 消耗、keep ratio、拒绝原因和终态分布。Infrastructure-aborted
group 不进入最终训练 batch；存在可训练 turn 的 AgentTimeout 样本按显式策略保留为
reward `0`。

恢复边界、指标定义、聚合 CSV 和解释限制见
[参考实验说明](docs/results/README_zh.md)，其中还包含优化与效率图。公开仓库不包含原始日志、
TensorBoard event、轨迹、checkpoint 和任务数据。

## 正确性不变量

1. Start、model 和 completion 请求必须使用稳定业务键。
2. 同一 trajectory 的所有 turns 必须来自同一版本策略。
3. 采集的 token IDs/logprobs 必须与 SGLang 实际生成一致。
4. 除非重新设计 token cache，否则真实 streaming 保持禁用。
5. 只有存在真实可训练 turns 时，Agent timeout 才以 reward=0 进入训练。
6. Infrastructure-aborted sample 不参与归一化和 loss。
7. 存在活跃 rollout 引用的镜像不能被 prune。
8. Compose cleanup 只能使用精确的 rollout project label。
9. Cleanup 必须先于 terminal publication 和 capacity release 完成。
10. Image maintenance 必须在完成通知之后异步执行。

## 安全说明

- ROLL local proxy 默认只绑定 loopback。
- Relay 凭据通过 secret manager 或环境变量注入。
- 不要提交模型 API key、session key、私有 URL 或 Registry 凭据。
- Callback 数据库、outbox、日志和 trajectory dump 都应视为敏感数据。
- 未配置认证和网络策略时，不要将 ROLL 控制服务暴露到公网。
- 不要使用 `docker system prune -a` 等宽泛清理命令代替精确的 project/image ownership。

公开版本提供 `SECURITY.md` 后，请按其中流程私下报告安全问题。

## 项目状态

BroRL 当前处于 research preview 阶段，已验证实现主要聚焦远程 Harbor/Docker 执行的
terminal-agent GRPO。当前重要边界包括：

- 不支持真实 streaming；
- 默认只记录 rollout-policy lag，不做校正；
- reference KL 为可选能力，示例配置未启用；
- 动态采样后的 reward 曲线存在选择偏差；
- Server restart reconciliation 可以恢复 Docker ownership，但不能恢复全部内存 rollout 状态；
- 生产部署必须独立审核数据集、模型、Harbor 和 TMax 的许可证。

## 参与贡献

欢迎在以下方向贡献：

- 新的 sandbox 和 Agent adapter；
- 传输故障注入和恢复测试；
- Agentic RL 固定评测流水线；
- 有界采样策略和 policy-lag correction；
- 镜像准入证明和多 worker 预热工具；
- Provider protocol golden tests。

请将重型准备工作放在训练热路径之外。模型角色一旦常驻分布式 worker，阶段之间应传递
object reference、actor handle 或稳定 ID，而不是保存并重新加载权重。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。第三方组件、模型和数据集仍受各自许可证约束。

## 致谢

BroRL 构建于 slime、Ray、Megatron-LM、SGLang、Harbor/TerminalBench 和 TMax 等
开源生态之上。公开版本中的 `THIRD_PARTY_NOTICES.md` 将记录精确版本和归属信息。
