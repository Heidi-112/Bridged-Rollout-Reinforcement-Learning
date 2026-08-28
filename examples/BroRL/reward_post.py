from __future__ import annotations

from collections import defaultdict
import os
from typing import Any


_MODE_ENV = "BRO_REWARD_POST_MODE"
_MODE_HARBOR = "harbor_terminus2"
_MODE_CODING = "coding_agent_rl"


def _flat_samples(samples: Any) -> list[Any]:
    out: list[Any] = []
    for sample in samples:
        if isinstance(sample, list):
            out.extend(sample)
        else:
            out.append(sample)
    return out


def _group_key(sample: Any, fallback: int) -> Any:
    key = getattr(sample, "group_index", None)
    if key is None:
        key = getattr(sample, "group_id", None)
    return fallback if key is None else key


def _trajectory_key(sample: Any, fallback: int) -> Any:
    key = getattr(sample, "group_id", None)
    if key is None:
        key = getattr(sample, "index", None)
    return fallback if key is None else key


def _mode_from_env() -> str:
    raw = os.environ.get(_MODE_ENV, _MODE_HARBOR)
    mode = raw.strip().lower().replace("-", "_")
    if mode in {"harbor", "harbor_terminus2", "harbor_terminus_2", "terminus2", "terminus_2"}:
        return _MODE_HARBOR
    if mode in {"coding", "coding_agent", "coding_agent_rl", "code_agent_rl"}:
        return _MODE_CODING
    raise ValueError(f"{_MODE_ENV} must be one of harbor_terminus2 or coding_agent_rl, got {raw!r}")


def _reward_value(args: Any, sample: Any) -> float:
    reward = getattr(sample, "reward", None)
    reward_key = getattr(args, "reward_key", None)
    if isinstance(reward, dict):
        key = reward_key or "score"
        if key in reward:
            return float(reward[key])
        for fallback in ("score", "reward", "value"):
            if fallback in reward:
                return float(reward[fallback])
        raise KeyError(f"dict reward has no {key!r}, score, reward, or value field")
    # Non-dict reward (e.g. aborted/timed-out samples set reward=0.0). Do NOT
    # delegate to slime ``get_reward_value`` here: with ``args.reward_key`` set it
    # would evaluate ``0.0["score"]`` and raise TypeError, aborting the whole
    # batch's reward post-processing. Scalars are returned as-is regardless of
    # reward_key (only dict rewards are keyed).
    if reward is None:
        return 0.0
    return float(reward)


def _normalize(values: list[float], *, use_std: bool) -> list[float]:
    mean = sum(values) / max(1, len(values))
    centered = [v - mean for v in values]
    var = sum(v**2 for v in centered) / max(1, len(centered))
    std = var**0.5
    if use_std and std > 0:
        return [v / (std + 1e-6) for v in centered]
    return centered


def _trajectory_removed(flat: list[Any], indices: list[int]) -> bool:
    return any(bool(getattr(flat[i], "remove_sample", False)) for i in indices)


def _normalize_harbor_style(flat: list[Any], raw_rewards: list[float], *, use_std: bool) -> list[float]:
    prompt_groups: dict[Any, dict[Any, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, sample in enumerate(flat):
        prompt_groups[_group_key(sample, i)][_trajectory_key(sample, i)].append(i)

    normalized = [0.0] * len(flat)
    for trajectories in prompt_groups.values():
        traj_keys = [key for key, indices in trajectories.items() if not _trajectory_removed(flat, indices)]
        if not traj_keys:
            continue
        # Sync from harbor-terminus-2 dynamic_history+GRPO: each trajectory
        # contributes one reward to group normalization, then the normalized
        # trajectory reward is broadcast to all turn-level samples.
        traj_rewards = [raw_rewards[trajectories[key][0]] for key in traj_keys]
        traj_normalized = _normalize(traj_rewards, use_std=use_std)
        for key, value in zip(traj_keys, traj_normalized, strict=True):
            for i in trajectories[key]:
                normalized[i] = value
    return normalized


def _normalize_coding_style(flat: list[Any], raw_rewards: list[float], *, use_std: bool) -> list[float]:
    trajectory_groups: dict[Any, list[int]] = defaultdict(list)
    for i, sample in enumerate(flat):
        trajectory_groups[(_group_key(sample, i), _trajectory_key(sample, i))].append(i)

    split_rewards = list(raw_rewards)
    for indices in trajectory_groups.values():
        k = max(1, len(indices))
        # Sync from examples/coding_agent_rl: fan_out_sample_segments writes
        # trajectory_reward / K to each segment while siblings share group_id.
        base = raw_rewards[indices[0]] / k
        for i in indices:
            split_rewards[i] = base

    prompt_groups: dict[Any, list[int]] = defaultdict(list)
    for i, sample in enumerate(flat):
        prompt_groups[_group_key(sample, i)].append(i)

    normalized = [0.0] * len(flat)
    for indices in prompt_groups.values():
        vals = [split_rewards[i] for i in indices]
        out = _normalize(vals, use_std=use_std)
        for i, value in zip(indices, out, strict=True):
            normalized[i] = value
    return normalized


def grpo_normalize_by_group_index(args: Any, samples: Any) -> tuple[list[float], list[float]]:
    """Slime custom reward hook: normalize rewards inside each rollout group.

    ``BRO_REWARD_POST_MODE=harbor_terminus2`` (default) syncs from
    harbor-terminus-2 dynamic_history+GRPO: normalize one reward per
    trajectory inside each prompt group, then broadcast the normalized reward
    to that trajectory's turn-level samples.

    ``BRO_REWARD_POST_MODE=coding_agent_rl`` syncs from
    examples/coding_agent_rl: split trajectory reward as reward/K across its
    K turn/segment samples, then normalize those split sample rewards inside
    each prompt group.
    """

    flat = _flat_samples(samples)
    raw_rewards = [_reward_value(args, sample) for sample in flat]
    use_std = bool(getattr(args, "grpo_std_normalization", True))

    if not bool(getattr(args, "rewards_normalization", True)):
        return raw_rewards, raw_rewards

    mode = _mode_from_env()
    if mode == _MODE_CODING:
        normalized = _normalize_coding_style(flat, raw_rewards, use_std=use_std)
    else:
        normalized = _normalize_harbor_style(flat, raw_rewards, use_std=use_std)

    return raw_rewards, normalized
