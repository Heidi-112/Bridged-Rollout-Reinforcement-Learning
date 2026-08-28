"""Dynamic sampling filter for BroRL trajectory-based GRPO training (WebAgent & TB2.1).

Wired via ``--dynamic-sampling-filter-path`` by the dedicated ``*_dynsample.sh``
launch wrappers. Groups arrive as ``n_samples_per_prompt`` trajectories, each a
per-turn ``list[Sample]`` (BroRL export_style=per_turn) or a bare ``Sample``.
"""

from __future__ import annotations

import math
from typing import Any

from slime.rollout.filter_hub.base_types import DynamicFilterOutput


def _trajectory_sample(entry: Any) -> Any:
    return entry[0] if isinstance(entry, list) and entry else entry


def _reward_value(args: Any, sample: Any) -> float:
    """Reward extraction aligned with examples/BroRL/reward_post.py::_reward_value.

    A malformed reward dict raises here, before the group could enter training —
    the same KeyError reward_post would raise one stage later.
    """
    reward = getattr(sample, "reward", None)
    if isinstance(reward, dict):
        key = getattr(args, "reward_key", None) or "score"
        if key in reward:
            return float(reward[key])
        for fallback in ("score", "reward", "value"):
            if fallback in reward:
                return float(reward[fallback])
        raise KeyError(f"dict reward has no {key!r}, score, reward, or value field")
    if reward is None:
        return 0.0
    return float(reward)


def check_trajectory_reward_nonzero_std(args: Any, group: list[Any], **kwargs: Any) -> DynamicFilterOutput:
    if len(group) <= 1:
        # PPO shape (n_samples_per_prompt == 1): the filter would drop every
        # group and starve the rollout loop. Launch-time guards should have
        # caught this; raising here is the last-resort backstop.
        raise ValueError("dynamic sampling requires n_samples_per_prompt > 1 (GRPO only)")

    samples = [_trajectory_sample(entry) for entry in group]
    # Aborted trajectories are infra noise, not learning signal: a mixed group
    # would pass the std check on failure artifacts and distort the sibling
    # trajectories' advantages. Resample the slot instead.
    if any(getattr(s, "remove_sample", False) for s in samples):
        return DynamicFilterOutput(keep=False, reason="has_aborted")

    rewards = [_reward_value(args, s) for s in samples]
    if any(not math.isfinite(r) for r in rewards):
        return DynamicFilterOutput(keep=False, reason="non_finite_reward")

    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if std > 1e-6:
        return DynamicFilterOutput(keep=True)
    return DynamicFilterOutput(
        keep=False,
        reason=f"zero_std_{round(rewards[0], 1)}",
        fallback_eligible=True,
    )
