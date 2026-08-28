from __future__ import annotations

from types import SimpleNamespace

import pytest

from BroRL.reward_post import grpo_normalize_by_group_index


class FakeSample:
    def __init__(self, reward, group_index: int, group_id=None, index=None, remove_sample: bool = False) -> None:
        self.reward = reward
        self.group_index = group_index
        self.group_id = group_id
        self.index = index
        self.remove_sample = remove_sample

    def get_reward_value(self, args):
        return self.reward


def test_reward_post_matches_slime_custom_hook_contract():
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0),
        FakeSample(3.0, 0),
        FakeSample(10.0, 1),
        FakeSample(14.0, 1),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 3.0, 10.0, 14.0]
    assert normalized == [-1.0, 1.0, -2.0, 2.0]


def test_reward_post_handles_nested_samples_and_std_normalization():
    args = SimpleNamespace(grpo_std_normalization=True, rewards_normalization=True)
    samples = [[FakeSample(1.0, 0), FakeSample(3.0, 0)]]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 3.0]
    assert abs(normalized[0] + 0.999999) < 1e-5
    assert abs(normalized[1] - 0.999999) < 1e-5


def test_reward_post_defaults_dict_reward_to_score_without_reward_key():
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True, reward_key=None)
    samples = [
        FakeSample({"score": 2.0, "training_outcome": "pass"}, 0),
        FakeSample({"score": 4.0, "training_outcome": "pass"}, 0),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [2.0, 4.0]
    assert normalized == [-1.0, 1.0]


def test_reward_post_respects_reward_key_for_dict_reward():
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True, reward_key="accuracy")
    samples = [
        FakeSample({"score": 2.0, "accuracy": 0.25}, 0),
        FakeSample({"score": 4.0, "accuracy": 0.75}, 0),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [0.25, 0.75]
    assert normalized == [-0.25, 0.25]


class SlimeFakeSample:
    """Faithful copy of slime ``Sample.get_reward_value`` semantics so this test
    actually reproduces the real ``self.reward[args.reward_key]`` indexing path.
    """

    def __init__(self, reward, group_index: int) -> None:
        self.reward = reward
        self.group_index = group_index

    def get_reward_value(self, args):
        # Mirror slime/utils/types.py: indexes the reward by reward_key when set.
        reward_key = getattr(args, "reward_key", None)
        return self.reward if not reward_key else self.reward[reward_key]


def test_reward_post_float_abort_sample_with_reward_key_does_not_crash():
    # Regression: with --reward-key set, an aborted/timed-out sample carries a
    # plain float reward (0.0). The non-dict branch must NOT index it by
    # reward_key (0.0["score"] -> TypeError) and must not crash the whole batch.
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True, reward_key="score")
    samples = [
        SlimeFakeSample({"score": 1.0}, 0),  # completed -> dict reward
        SlimeFakeSample(0.0, 0),             # aborted -> float reward
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 0.0]
    assert normalized == [0.5, -0.5]


def test_harbor_mode_normalizes_once_per_trajectory_and_broadcasts(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=True, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(0.0, 0, group_id="fail", index=2),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 1.0, 0.0]
    assert abs(normalized[0] - 0.999998) < 1e-5
    assert abs(normalized[1] - 0.999998) < 1e-5
    assert abs(normalized[2] + 0.999998) < 1e-5


def test_coding_agent_mode_splits_reward_by_trajectory_fanout(monkeypatch):
    monkeypatch.setenv("BRO_REWARD_POST_MODE", "coding_agent_rl")
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(0.0, 0, group_id="fail", index=2),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 1.0, 0.0]
    assert normalized == pytest.approx([1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0])


def test_reward_post_can_disable_reward_normalization(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=True, rewards_normalization=False)
    samples = [
        FakeSample(1.0, 0, group_id="a", index=1),
        FakeSample(0.0, 0, group_id="b", index=2),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 0.0]
    assert normalized == [1.0, 0.0]


def test_harbor_mode_valid_agent_timeout_participates_in_grpo(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(0.0, 0, group_id="agent-timeout", index=2),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 0.0]
    assert normalized == [0.5, -0.5]


def test_harbor_mode_broadcasts_timeout_advantage_to_all_turns(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(0.0, 0, group_id="agent-timeout", index=2),
        FakeSample(0.0, 0, group_id="agent-timeout", index=2),
    ]

    _, normalized = grpo_normalize_by_group_index(args, samples)

    assert normalized == [0.5, -0.5, -0.5]


def test_harbor_mode_excludes_removed_trajectory_from_normalization(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=False, rewards_normalization=True)
    samples = [
        FakeSample(1.0, 0, group_id="success", index=1),
        FakeSample(0.0, 0, group_id="infra", index=2, remove_sample=True),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [1.0, 0.0]
    assert normalized == [0.0, 0.0]


def test_harbor_mode_all_removed_trajectories_normalize_to_zero(monkeypatch):
    monkeypatch.delenv("BRO_REWARD_POST_MODE", raising=False)
    args = SimpleNamespace(grpo_std_normalization=True, rewards_normalization=True)
    samples = [
        FakeSample(0.0, 0, group_id="infra-a", index=1, remove_sample=True),
        FakeSample(0.0, 0, group_id="infra-b", index=2, remove_sample=True),
    ]

    raw, normalized = grpo_normalize_by_group_index(args, samples)

    assert raw == [0.0, 0.0]
    assert normalized == [0.0, 0.0]
