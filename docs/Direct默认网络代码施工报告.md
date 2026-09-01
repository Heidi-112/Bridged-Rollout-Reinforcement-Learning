# BroRL Direct 默认网络代码施工报告

> 施工目标：将开源仓库默认拓扑从双 relay 中转切换为 GPU/Ray worker 与 CPU ROLL
> 主机双向直连，同时保留 relay 兼容能力和 ROLL local proxy 的可靠性职责。

## 1. 最终架构决策

默认 profile：

```bash
BRO_CONNECTIVITY_MODE=direct
BRO_ROLL_AGENT_ACCESS_MODE=direct_proxy
```

默认链路：

```text
控制下行：BroRL RollClient -> ROLL server
模型上行：Agent -> ROLL local proxy -> BroProxyServer -> SGLang
终态上行：ROLL server -> local proxy SQLite outbox -> BroProxyServer
```

`direct_bypass` 仍不是生产默认。即使网络能够直连，也继续保留 local proxy，用于稳定
Agent URL、禁用 streaming、保持 `Idempotency-Key`、持久化 `/rl/complete` 和记录链路指标。

`tunnel_ws`、A ingress 和 durable callback relay 未被删除。网络隔离部署通过显式
`relay + relay_proxy` profile 使用原链路。

## 2. BroRL 侧修改

### 2.1 默认配置

`examples/BroRL/config.py` 的默认值改为 direct/direct_proxy。`BRO_ROLL_ADDRS` 不再静默
回退到 loopback，缺失时 fail closed。

训练 launcher 同步使用 direct 默认值，并将 `BRO_ROLL_CONTROL_AUTH` 传入 Ray runtime env。
如果用户显式设置 `BRO_CONNECTIVITY_MODE=relay` 而未设置 callback mode，launcher 和
`BroConfig.from_env()` 会选择兼容的 `relay_proxy`。

### 2.2 双平面解耦

控制面只由 `BRO_CONNECTIVITY_MODE` 决定：

- `direct`：直接 HTTP 调用 ROLL；
- `relay`：通过 tunnel B `/fetch` 调用 ROLL。

模型回调面只由 `BRO_ROLL_AGENT_ACCESS_MODE` 决定：

- `direct_proxy`：ROLL local proxy 直连 BroProxy；
- `relay_proxy`：local proxy 使用 callback relay；
- `direct_bypass`：仅保留实验兼容。

Callback route 注册和注销不再错误依赖 control mode，因此支持两方向独立组合。

### 2.3 Direct 控制契约

Start、status 和 cancel 统一使用稳定业务键：

```text
<rollout_id>:start
<rollout_id>:status
<rollout_id>:cancel
```

Direct status 获得与 start/cancel 对等的有界网络重试。Direct 和 relay 的 inner worker
请求都可携带 `BRO_ROLL_CONTROL_AUTH`，网络重试始终复用同一 worker 幂等键。

## 3. CPU ROLL 侧修改

### 3.1 Local proxy 默认 direct

`examples/forward_request/roll_machine/run.sh` 默认：

```bash
ROLL_PROXY_DEFAULT_BACKEND_MODE=direct
```

Direct 模式不再要求伪造 `ROLL_CALLBACK_RELAY_BASE_URL`。只有 relay profile 才强制要求
callback relay 地址。

### 3.2 Direct route 与终态 outbox

ROLL server 在每条 rollout 开始前调用 `/session/configure`，向 local proxy 写入：

```json
{
  "backend_mode": "direct",
  "session_api_key": "<runtime secret>",
  "bro_base_url": "<worker BroProxy root>"
}
```

`/rl/complete` 入队时会把 direct backend 快照写入 SQLite。即使内存 route 被关闭，或
local proxy 重启，pending completion 仍可使用原 BroProxy 地址和稳定 key 继续投递。

终态成功入队后，ROLL server 调用 `/session/close` 回收 local proxy 的 session route。
该操作不会删除 outbox backend 快照。

### 3.3 安全收口

- Outbox SQLite 创建权限固定为 `0600`；
- 日志中的 session route 改为 SHA-256 截断哈希；
- health 只公开 backend mode、route 数量和 pending 数量，不返回 session credential；
- ROLL 控制接口支持可选 `ROLL_CONTROL_AUTH`；
- `/healthz` 可用于基础存活检查，`/metadata` 和 `/rollout/*` 在启用 token 后要求 Bearer
  认证。

## 4. 性能边界

本次修改没有引入 checkpoint I/O、模型扫描、权重哈希、权重复制或模型重载。

- `_State` 仍为 worker 进程 singleton；
- tokenizer、BroProxyServer、RollClient 和模型角色仍只首次冷启动一次；
- ROLL server 与 local proxy 全程常驻；
- 每条 rollout 只做 O(1) session route 配置与终态回收；
- SQLite outbox 只处理终态小消息；
- 镜像构建、准入、digest 固定和预拉取仍全部位于训练前。

Direct profile 删除两条 relay 的网络 hop，不在 phase handoff 或训练 step 中增加扫描、容器
准备或同步等待。

## 5. 文档与公开配置

新增：

- `configs/direct.env.example`：默认直连 profile；
- `configs/relay.env.example`：可选中转 profile；
- `docs/DEPLOYMENT.md`、`docs/DEPLOYMENT_zh.md`：默认 direct 部署；
- `docs/RELAY_DEPLOYMENT.md`、`docs/RELAY_DEPLOYMENT_zh.md`：原 relay 部署；
- 本施工报告。

根目录中英文 README 和双语系统架构图均改为 direct 默认拓扑。架构图继续由
`docs/brorl/figures/render_system_architecture.py` 可复现生成。

## 6. 测试覆盖

新增或扩展的测试覆盖：

1. 未设置 mode 时解析为 `direct + direct_proxy`；
2. 控制面与 callback 面可独立组合；
3. Direct start/status/cancel 稳定 key、认证头和 5xx 重试；
4. Relay 控制 key 和 transient tunnel retry 回归；
5. Direct local proxy 模型请求与 completion outbox；
6. Session close 后 outbox 继续投递；
7. Local proxy 重启后恢复 direct pending completion；
8. Outbox 文件权限为 `0600`；
9. ROLL metadata/rollout 控制认证。

最终验收结果：

```text
BroRL golden contracts: 62 passed
Dynamic sampling stdlib suite: 32 passed, 1 skipped (WebAgent 不在开源白名单)
Forward request direct/relay chain: 13 passed, 1 optional stress skipped
ROLL completion/cleanup/auth/cache/gate/mock suites: 9 scripts passed
Direct pure rollout lifecycle smoke: passed
Python AST: 89 files passed
Shell syntax: 17 files passed
Markdown Bash blocks and config examples: passed
Privacy scan: personal paths 0, private IPv4 0, credential signatures 0
```

`gated_terminus2_unit_test.py` 需要经过版本审计的 Harbor 0.20.0 runtime；当前 staging
主机未安装 Harbor，因此未伪造依赖运行。该测试应在 CPU ROLL 发布环境中作为镜像准入项
执行。现有 direct pure rollout smoke 不依赖 Harbor，并已验证 ROLL contract、local proxy、
模型调用、completion 和 session close 顺序。

## 7. 部署迁移

默认直连部署需要确认：

1. 每个 Ray worker 可访问 CPU ROLL control URL；
2. CPU ROLL 主机可访问每个 worker 的 BroProxy advertised URL；
3. Agent/沙箱可访问 CPU host 的 agent-facing local proxy URL；
4. 控制 token 仅通过 runtime secret 注入；
5. 服务与镜像完成一次性验收后才启动训练。

历史 relay 部署必须显式保留：

```bash
BRO_CONNECTIVITY_MODE=relay
BRO_ROLL_AGENT_ACCESS_MODE=relay_proxy
ROLL_PROXY_DEFAULT_BACKEND_MODE=relay
```

该迁移只改变网络 profile，不改变 reward、GRPO、dynamic sampling、timeout、cleanup 或镜像
生命周期语义。
