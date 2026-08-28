from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)


def _flatten_samples(samples: Any) -> list[Any]:
    out: list[Any] = []
    for sample in samples:
        if isinstance(sample, list):
            out.extend(sample)
        else:
            out.append(sample)
    return out


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _reward_value(reward: Any, preferred_key: str | None = None) -> float | None:
    if isinstance(reward, dict):
        keys = []
        if preferred_key:
            keys.append(preferred_key)
        keys.extend(["score", "accuracy", "reward", "value"])
        for key in keys:
            if key in reward:
                return _as_float(reward[key])
        return None
    return _as_float(reward)


def _reward_field(reward: Any, key: str) -> float | None:
    if isinstance(reward, dict) and key in reward:
        return _as_float(reward[key])
    return None


def _metadata_float(sample: Any, *keys: str) -> float | None:
    metadata = getattr(sample, "metadata", None) or {}
    for key in keys:
        if key in metadata:
            value = _as_float(metadata[key])
            if value is not None:
                return value
    return None


def _group_key(sample: Any, fallback: int) -> Any:
    key = getattr(sample, "group_id", None)
    if key is None:
        key = getattr(sample, "index", None)
    if key is None:
        key = getattr(sample, "group_index", None)
    return fallback if key is None else key


def _status_value(sample: Any) -> str:
    status = getattr(sample, "status", None)
    return str(getattr(status, "value", status))


def _terminal_outcome_metrics(samples: Any) -> dict[str, float]:
    flat = _flatten_samples(samples)
    trajectories: dict[Any, list[Any]] = defaultdict(list)
    for i, sample in enumerate(flat):
        trajectories[_group_key(sample, i)].append(sample)

    agent_timeout_zero_reward = 0
    agent_timeout_no_turns = 0
    infra_aborted = 0
    valid = 0
    for trajectory in trajectories.values():
        removed = any(bool(getattr(sample, "remove_sample", False)) for sample in trajectory)
        outcomes = {
            str((getattr(sample, "metadata", None) or {}).get("brorl_training_outcome") or "")
            for sample in trajectory
        }
        if not removed:
            valid += 1
            if "agent_timeout_zero_reward" in outcomes:
                agent_timeout_zero_reward += 1
            continue
        if "agent_timeout_no_turns_abort" in outcomes:
            agent_timeout_no_turns += 1
        else:
            infra_aborted += 1

    total = len(trajectories)
    denominator = max(1, total)
    prefix = "rollout/brorl/terminal/"
    return {
        f"{prefix}agent_timeout_zero_reward_trajectories": float(agent_timeout_zero_reward),
        f"{prefix}agent_timeout_zero_reward_ratio": agent_timeout_zero_reward / denominator,
        f"{prefix}agent_timeout_no_turns_trajectories": float(agent_timeout_no_turns),
        f"{prefix}infra_aborted_trajectories": float(infra_aborted),
        f"{prefix}infra_aborted_ratio": infra_aborted / denominator,
        f"{prefix}valid_trajectories": float(valid),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _add_stats(log_dict: dict[str, float], prefix: str, values: list[float]) -> None:
    values = [v for v in values if v is not None]
    if not values:
        return
    mean = _mean(values)
    log_dict[f"{prefix}_mean"] = mean
    log_dict[f"{prefix}_min"] = min(values)
    log_dict[f"{prefix}_max"] = max(values)
    log_dict[f"{prefix}_std"] = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


_DYNSAMPLE_PREFIX = "rollout/brorl/dynsample/"
_DROP_METRIC_PREFIX = "rollout/dynamic_filter/drop_"
_BUDGET_METRIC_PREFIX = "rollout/dynamic_sampling/"

# Stash filled by process_all_samples (the --rollout-all-samples-process-path
# hook has no rollout_id) and flushed by log_rollout, which runs moments later
# in the same RolloutManager process.
_ALL_SAMPLES_METRICS: dict[str, float] = {}


def _dynamic_sampling_enabled(args: Any) -> bool:
    return bool(getattr(args, "dynamic_sampling_filter_path", None))


def _dynsample_metrics(
    args: Any,
    rollout_extra_metrics: dict[str, Any] | None,
    all_group_count: float | None = None,
) -> dict[str, float]:
    """Derived dynamic-sampling metrics from the native drop counters.

    Fixed metric names (``_low``/``_high`` instead of the float-suffixed native
    reasons) keep dashboard curve names stable; zero values are emitted on
    drop-free steps so the curves stay continuous.

    ``all_group_count`` (from the all-samples hook) is the authoritative count
    of completed groups: it includes surplus groups that completed, passed the
    filter, but arrived after the batch was already full. Without it the
    ``batch + dropped`` fallback undercounts exactly those groups.
    """
    drops: dict[str, float] = {}
    for key, value in (rollout_extra_metrics or {}).items():
        if key.startswith(_DROP_METRIC_PREFIX):
            numeric = _as_float(value)
            if numeric is not None:
                drops[key[len(_DROP_METRIC_PREFIX):]] = numeric

    dropped = sum(drops.values())
    batch = float(getattr(args, "rollout_batch_size", 0) or 0)
    n_samples = float(getattr(args, "n_samples_per_prompt", 0) or 0)
    generated = max(all_group_count if all_group_count is not None else 0.0, batch + dropped)
    unused = generated - batch - dropped
    budget_metrics: dict[str, float] = {}
    for key, value in (rollout_extra_metrics or {}).items():
        if key.startswith(_BUDGET_METRIC_PREFIX):
            numeric = _as_float(value)
            if numeric is not None:
                budget_metrics[key[len(_BUDGET_METRIC_PREFIX):]] = numeric
    informative = budget_metrics.get("informative_groups_selected", batch)
    return {
        f"{_DYNSAMPLE_PREFIX}dropped_groups": dropped,
        f"{_DYNSAMPLE_PREFIX}generated_groups": generated,
        f"{_DYNSAMPLE_PREFIX}keep_ratio": batch / generated if generated > 0 else 1.0,
        f"{_DYNSAMPLE_PREFIX}informative_keep_ratio": informative / generated if generated > 0 else 1.0,
        f"{_DYNSAMPLE_PREFIX}completed_unused_groups": unused,
        f"{_DYNSAMPLE_PREFIX}drop_zero_std_low": drops.get("zero_std_0.0", 0.0),
        f"{_DYNSAMPLE_PREFIX}drop_zero_std_high": drops.get("zero_std_1.0", 0.0),
        f"{_DYNSAMPLE_PREFIX}drop_has_aborted": drops.get("has_aborted", 0.0),
        f"{_DYNSAMPLE_PREFIX}drop_non_finite": drops.get("non_finite_reward", 0.0),
        f"{_DYNSAMPLE_PREFIX}wasted_trajectories": (generated - batch) * n_samples,
        f"{_DYNSAMPLE_PREFIX}candidate_group_cap": budget_metrics.get("candidate_group_cap", 0.0),
        f"{_DYNSAMPLE_PREFIX}candidate_groups_submitted": budget_metrics.get(
            "candidate_groups_submitted", generated
        ),
        f"{_DYNSAMPLE_PREFIX}candidate_trajectories_submitted": budget_metrics.get(
            "candidate_trajectories_submitted", generated * n_samples
        ),
        f"{_DYNSAMPLE_PREFIX}informative_groups_selected": informative,
        f"{_DYNSAMPLE_PREFIX}fallback_groups_selected": budget_metrics.get("fallback_groups_selected", 0.0),
        f"{_DYNSAMPLE_PREFIX}cap_exhausted": budget_metrics.get("cap_exhausted", 0.0),
        f"{_DYNSAMPLE_PREFIX}shortfall_before_fallback": budget_metrics.get("shortfall_before_fallback", 0.0),
    }


def process_all_samples(args: Any, all_samples: Any, data_source: Any = None) -> None:
    """``--rollout-all-samples-process-path`` hook: capability-oriented reward
    stats over the FULL sampled set (kept + filter-dropped groups), free of the
    dynamic-sampling selection bias that skews the training-batch reward mean.

    Aborted placeholder trajectories (remove_sample=True) carry a fake 0.0 and
    are excluded; the completed siblings in a has_aborted-dropped group keep
    their genuine judge scores.
    """
    del data_source
    reward_key = getattr(args, "reward_key", None)
    group_means: list[float] = []
    trajectory_rewards: list[float] = []
    aborted = 0
    for group in all_samples or []:
        rewards_in_group: list[float] = []
        for trajectory in group:
            first = trajectory[0] if isinstance(trajectory, list) and trajectory else trajectory
            if getattr(first, "remove_sample", False):
                aborted += 1
                continue
            value = _reward_value(getattr(first, "reward", None), reward_key)
            if value is not None:
                rewards_in_group.append(value)
        trajectory_rewards.extend(rewards_in_group)
        if rewards_in_group:
            group_means.append(_mean(rewards_in_group))

    metrics: dict[str, float] = {}
    _add_stats(metrics, f"{_DYNSAMPLE_PREFIX}all_group_raw_reward", group_means)
    _add_stats(metrics, f"{_DYNSAMPLE_PREFIX}all_trajectory_raw_reward", trajectory_rewards)
    metrics[f"{_DYNSAMPLE_PREFIX}all_group_count"] = float(len(all_samples or []))
    metrics[f"{_DYNSAMPLE_PREFIX}all_aborted_trajectories"] = float(aborted)
    _ALL_SAMPLES_METRICS.clear()
    _ALL_SAMPLES_METRICS.update(metrics)


def _rollout_step(args: Any, rollout_id: int) -> int:
    if not getattr(args, "wandb_always_use_train_step", False):
        return rollout_id
    batch = int(getattr(args, "rollout_batch_size", 1)) * int(getattr(args, "n_samples_per_prompt", 1))
    global_batch = max(1, int(getattr(args, "global_batch_size", 1)))
    return rollout_id * batch // global_batch


def _build_log_dict(args: Any, samples: list[Any]) -> dict[str, float]:
    reward_key = getattr(args, "reward_key", None)
    log_dict: dict[str, float] = {}

    raw_rewards = [_reward_value(getattr(sample, "reward", None), reward_key) for sample in samples]
    accuracies = [_reward_field(getattr(sample, "reward", None), "accuracy") for sample in samples]
    response_lengths = [_as_float(getattr(sample, "response_length", None)) for sample in samples]
    effective_response_lengths = [
        _as_float(getattr(sample, "effective_response_length", None)) for sample in samples
    ]
    total_lengths = [_as_float(len(getattr(sample, "tokens", []) or [])) for sample in samples]

    _add_stats(log_dict, "rollout/brorl/sample_raw_reward", raw_rewards)
    _add_stats(log_dict, "rollout/brorl/sample_accuracy", accuracies)
    _add_stats(log_dict, "rollout/brorl/sample_response_len", response_lengths)
    _add_stats(log_dict, "rollout/brorl/sample_effective_response_len", effective_response_lengths)
    _add_stats(log_dict, "rollout/brorl/sample_total_len", total_lengths)

    status_counts: dict[str, int] = defaultdict(int)
    for sample in samples:
        status_counts[_status_value(sample)] += 1
    sample_count = max(1, len(samples))
    for status, count in status_counts.items():
        safe_status = status.replace("/", "_").replace(" ", "_")
        log_dict[f"rollout/brorl/status_{safe_status}_ratio"] = count / sample_count
    log_dict["rollout/brorl/remove_sample_ratio"] = (
        sum(1 for sample in samples if getattr(sample, "remove_sample", False)) / sample_count
    )

    groups: dict[Any, list[Any]] = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[_group_key(sample, i)].append(sample)
    representatives = [group_samples[0] for group_samples in groups.values()]

    group_rewards = [_reward_value(getattr(sample, "reward", None), reward_key) for sample in representatives]
    group_accuracies = [_reward_field(getattr(sample, "reward", None), "accuracy") for sample in representatives]
    group_turns = [_metadata_float(sample, "num_turns", "round_number") for sample in representatives]
    group_segments = [_metadata_float(sample, "num_segments") for sample in representatives]
    samples_per_group = [float(len(group_samples)) for group_samples in groups.values()]

    _add_stats(log_dict, "rollout/brorl/group_raw_reward", group_rewards)
    _add_stats(log_dict, "rollout/brorl/group_accuracy", group_accuracies)
    _add_stats(log_dict, "rollout/brorl/group_num_turns", group_turns)
    _add_stats(log_dict, "rollout/brorl/group_num_segments", group_segments)
    _add_stats(log_dict, "rollout/brorl/samples_per_group", samples_per_group)
    log_dict["rollout/brorl/group_count"] = float(len(groups))
    log_dict["rollout/brorl/sample_count"] = float(len(samples))
    log_dict.update(_terminal_outcome_metrics(samples))

    return log_dict


def log_rollout(
    rollout_id: int,
    args: Any,
    samples: Any,
    rollout_extra_metrics: dict[str, Any] | None = None,
    rollout_time: float | None = None,
) -> bool:
    """BroRL rollout metrics for TensorBoard/W&B.

    Return False so slime continues to emit its built-in rollout and perf metrics.
    """

    # Always drain the all-samples stash so a skipped log never leaks stats
    # into a later step.
    all_samples_metrics = dict(_ALL_SAMPLES_METRICS)
    _ALL_SAMPLES_METRICS.clear()

    if getattr(args, "load_debug_rollout_data", False):
        return False

    flat_samples = _flatten_samples(samples)
    if not flat_samples:
        return False

    log_dict = _build_log_dict(args, flat_samples)
    if _dynamic_sampling_enabled(args):
        all_group_count = all_samples_metrics.get(f"{_DYNSAMPLE_PREFIX}all_group_count")
        log_dict.update(_dynsample_metrics(args, rollout_extra_metrics, all_group_count))
        log_dict.update(all_samples_metrics)
    if rollout_extra_metrics:
        for key, value in rollout_extra_metrics.items():
            numeric = _as_float(value)
            if numeric is not None:
                log_dict[f"rollout/brorl/extra/{key}"] = numeric
    if rollout_time is not None and rollout_time > 0:
        log_dict["rollout/brorl/samples_per_second"] = len(flat_samples) / rollout_time
        log_dict["rollout/brorl/groups_per_second"] = log_dict.get("rollout/brorl/group_count", 0.0) / rollout_time

    step = _rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    logger.info("BroRL rollout metrics %s: %s", rollout_id, log_dict)
    from slime.utils import logging_utils

    logging_utils.log(args, log_dict, step_key="rollout/step")

    return False
