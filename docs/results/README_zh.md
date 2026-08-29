# 参考训练实验

[English](README.md)

本目录保存一次 BroRL 训练的脱敏聚合指标，用作实现证据，并展示如何解释仓库定义的
可观测性指标。

## 实验范围

- 模型系列：Qwen3-14B
- 算法：采用有界动态采样的 terminal-agent GRPO
- 每次更新选择的 prompt group：16
- 每个 prompt group 的 trajectory：8
- 每次更新的最大候选 group：48
- Agent timeout 策略：存在可训练 turn 时保留样本并设置 reward 为 `0`
- 指标范围：rollout step 0-94
- 最后完成的 actor update：step 93

实验中发生过一次断点恢复。公开序列由恢复前的 step 0-19 和恢复后的 step 20-94 拼接。
Step 94 只有 rollout 指标，不能解释为一次已经完成的参数更新。

## 实验结果

![聚焦奖励趋势](reward_trend_zoomed.png)

聚焦图的上半部分从零开始并保留全部原始观测，下半部分使用明确标注的非零坐标轴展示平滑
趋势。全候选 trajectory reward 从 step 10-19 的均值 `0.146` 上升至 step 80-94 的
`0.264`，绝对提升 `0.118`，即 11.8 个百分点。这是“前期下降后恢复”，不是单调上涨。

![奖励层次](reward_hierarchy.png)

不受动态选择直接抬高的全候选 trajectory reward 从前期低位恢复，并在观测区间末段进入
高方差平台。Selected-group reward 和 turn 加权 reward 按构造会更高，不能当作任务通过率。

![奖励与训练信号](reward_training_signal.png)

GRPO advantage 在整个实验中保持中心化，尺度也维持有限。

![动态采样诊断](dynamic_sampling_diagnostics.png)

动态采样提高了训练信号密度。基础设施中止 trajectory 在进入最终训练 batch 前被剔除；
存在真实可训练 turn 的 Agent timeout 则按显式策略以 reward `0` 保留。

![优化与效率](optimization_and_efficiency.png)

Entropy 没有归零，gradient norm 保持有界，actor throughput 相对稳定。该配置只监测
rollout-policy mismatch，没有启用校正机制。

## 聚合数据

[`aggregate_training_metrics.csv`](aggregate_training_metrics.csv) 保存图中使用的 scalar 序列。
每一行对应一个逻辑 rollout step，空单元格表示该 step 没有对应指标。图中同时展示原始观测
和中心化 7-step moving average；step 20 的竖线表示恢复边界，最后的阴影 step 只有 rollout。

该 CSV 只包含聚合 TensorBoard scalar，不包含原始 event、prompt、trajectory、模型输出、
任务标识、checkpoint、日志、主机信息或凭据。

在已安装 NumPy 和 Matplotlib 的文档环境中，可重新生成聚焦图：

```bash
python docs/results/plot_reward_trend.py
```

绘图依赖只属于文档构建阶段，不能安装到训练热路径。

## 解释限制

该实验不是固定评测 benchmark，也没有独立随机种子或 baseline 置信区间。动态采样会改变
训练观测分布，因此 selected-group reward 不能证明通用能力，也不能直接比较 checkpoint。
可复现的模型能力结论仍需要冻结评测集、checkpoint 级 paired evaluation 和多个随机种子。
