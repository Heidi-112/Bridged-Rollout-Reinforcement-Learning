# Reference Training Run

[简体中文](README_zh.md)

This directory contains privacy-screened aggregate metrics from one BroRL
training run. It is published as implementation evidence and as an example of
how to interpret the repository's observability contract.

## Scope

- Model family: Qwen3-14B
- Algorithm: terminal-agent GRPO with bounded dynamic sampling
- Selected prompt groups per update: 16
- Trajectories per prompt group: 8
- Maximum candidate groups per update: 48
- Agent timeout policy: retain trainable turns with reward `0`
- Metric range: rollout steps 0-94
- Last completed actor update: step 93

The run was resumed once. The public series stitches steps 0-19 from the
pre-resume run to steps 20-94 from the resumed run. Step 94 contains rollout
metrics only and must not be interpreted as a completed parameter update.

## Results

![Focused reward trend](reward_trend_zoomed.png)

The focused view keeps every raw observation on a full scale starting at zero,
then uses an explicitly labeled nonzero axis for the smoothed trend. Mean
all-candidate trajectory reward increased from `0.146` over steps 10-19 to
`0.264` over steps 80-94, an absolute increase of `0.118` or 11.8 percentage
points. This is an early-dip-and-recovery pattern, not a monotonic increase.

![Reward hierarchy](reward_hierarchy.png)

The unbiased-with-respect-to-selection candidate-trajectory reward recovered
from an early low region and reached a high-variance plateau near the end of
the observed interval. Selected-group and turn-weighted rewards are higher by
construction and must not be reported as task pass rates.

![Reward and training signal](reward_training_signal.png)

GRPO advantages remained centered, while their scale stayed finite throughout
the run.

![Dynamic sampling diagnostics](dynamic_sampling_diagnostics.png)

Dynamic sampling raised training-signal density. Infrastructure-aborted
trajectories were rejected before the final training batch; agent timeouts with
real trainable turns were retained under the explicit zero-reward policy.

![Optimization and efficiency](optimization_and_efficiency.png)

Entropy remained nonzero, gradient norms stayed bounded and actor throughput
was stable. Rollout-policy mismatch was measured but not corrected in this
configuration.

## Data

[`aggregate_training_metrics.csv`](aggregate_training_metrics.csv) contains
the plotted scalar series. Each row is one logical rollout step; empty cells
represent metrics unavailable for that step. The figures show raw observations
and centered seven-step moving averages. The vertical marker at step 20 denotes
the resume boundary, and the shaded final step is rollout-only.

The dataset contains aggregate TensorBoard scalars only. It excludes raw event
files, prompts, trajectories, model outputs, task identifiers, checkpoints,
logs, host information and credentials.

Regenerate the focused figure in a documentation environment with NumPy and
Matplotlib already installed:

```bash
python docs/results/plot_reward_trend.py
```

Plotting dependencies are documentation-time tools and are not installed in
the training hot path.

## Interpretation limits

This run is not a fixed evaluation benchmark and has no independent seed or
baseline confidence interval. Dynamic sampling changes the observed training
distribution, so selected-group reward cannot establish general capability or
directly compare checkpoints. Reproducible model claims require a frozen
evaluation set, checkpoint-level paired evaluation and multiple seeds.
