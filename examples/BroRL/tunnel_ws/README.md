# BroRL tunnel_ws v2.4 副本

This directory is adapted from the Apache-2.0 `tunnel_ws` implementation in
OpenClaw-RL. The public release must record the exact upstream revision and
local modifications in `THIRD_PARTY_NOTICES.md`.
tunnel_ws v2.4 部署副本，用于 BroRL -> ROLL 控制链路。

运行边界：

- B 机长期运行 `bash run_relay_b_server_v24.sh`。
- A/ROLL 机长期运行 `B_BASE=... API_KEY=... bash run_relay_a_client_v24.sh`。
- BroRL 训练进程不启动 B/A relay，只通过 `BRO_TUNNEL_B_FETCH_URL` 调用 B 机 `/fetch`。
- BroRL 训练侧不需要设置 A->B 网关鉴权 key；该 key 只属于 A/ROLL 机 relay client。

BroRL Python 运行时只 import `tunnel_client.py` 里的轻量 C 端 SDK。其余文件用于把
同一版本的 B/A relay 脚本自包含地复制到对应机器部署，避免协议漂移。
