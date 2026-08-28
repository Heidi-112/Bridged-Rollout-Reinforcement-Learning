from __future__ import annotations

from slime.agent.trajectory import TurnRecord
from slime.utils.types import Sample

from BroRL.sample_builder import build_samples


class TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def _sample() -> Sample:
    return Sample(index=7, prompt="", metadata={})


def test_sample_builder_preserves_reward_dict_and_lengths():
    turn = TurnRecord(prompt_ids=[1, 2], output_ids=[65, 66], finish_reason="stop", output_log_probs=[-0.1, -0.2])
    reward = {"score": 1.0, "accuracy": 1.0}

    out = build_samples(sample=_sample(), turns=[turn], reward=reward, tokenizer=TinyTokenizer())

    assert len(out) == 1
    sample = out[0]
    assert sample.tokens == [1, 2, 65, 66]
    assert sample.response_length == 2
    assert sample.loss_mask == [1, 1]
    assert sample.rollout_log_probs == [-0.1, -0.2]
    assert sample.reward == reward


def test_sample_builder_no_turns_aborts():
    out = build_samples(sample=_sample(), turns=[], reward=1.0, tokenizer=TinyTokenizer())

    sample = out[0]
    assert sample.remove_sample is True
    assert sample.metadata["brorl_abort_reason"] == "no_token_cache"
    assert sample.tokens == [2, 2]
    assert sample.response_length == 1
    assert sample.loss_mask == [0]
    assert sample.rollout_log_probs == [0.0]
    assert len(sample.tokens) - sample.response_length == 1


def test_sample_builder_zero_reward_turn_is_still_trainable():
    turn = TurnRecord(prompt_ids=[1, 2], output_ids=[65, 66], finish_reason="stop", output_log_probs=[-0.1, -0.2])

    out = build_samples(sample=_sample(), turns=[turn], reward=0.0, tokenizer=TinyTokenizer())

    sample = out[0]
    assert sample.status is Sample.Status.COMPLETED
    assert sample.remove_sample is False
    assert sample.reward == 0.0
    assert sample.tokens == [1, 2, 65, 66]
    assert sample.loss_mask == [1, 1]
    assert sample.rollout_log_probs == [-0.1, -0.2]
