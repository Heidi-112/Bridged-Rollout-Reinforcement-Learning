from __future__ import annotations

import copy
from typing import Any

from slime.agent.trajectory import TokenSegment, TurnRecord, fan_out_sample_segments, merge_turns
from slime.utils.types import Sample


def _reward_value(reward: float | dict[str, Any] | None) -> float:
    if isinstance(reward, dict):
        for key in ("score", "reward", "value"):
            if key in reward:
                return float(reward[key])
        return 0.0
    return float(reward or 0.0)


def _sample_reward(reward: float | dict[str, Any] | None, value: float) -> float | dict[str, Any]:
    if isinstance(reward, dict):
        out = dict(reward)
        out["score"] = float(value)
        out.setdefault("accuracy", _reward_value(reward))
        return out
    return float(value)


def _segment_from_turn(turn: TurnRecord, idx: int, total: int, discount: float) -> TokenSegment | None:
    seg = merge_turns([turn], metadata={"segment_kind": "per_turn", "turn_idx": idx, "num_turns": total})
    if seg is None or not seg.response_ids:
        return None
    if discount != 1.0:
        seg.metadata["reward_discount"] = discount ** max(0, total - 1 - idx)
    return seg


def _placeholder_token_id(tokenizer: Any | None) -> int:
    if tokenizer is None:
        return 0
    for attr in ("eos_token_id", "pad_token_id"):
        value = getattr(tokenizer, attr, None)
        if value is not None:
            return int(value)
    return 0


def build_samples(
    *,
    sample: Sample,
    turns: list[TurnRecord],
    reward: float | dict[str, Any] | None,
    tokenizer: Any,
    export_style: str = "per_turn",
    discount_factor: float = 1.0,
) -> list[Sample]:
    base_reward = _reward_value(reward)
    if not turns:
        return abort_sample(sample, "no_token_cache", tokenizer=tokenizer)

    if export_style == "concat":
        merged = merge_turns(
            turns,
            metadata={
                "segment_kind": "concat",
                "num_turns": len(turns),
                "round_number": len(turns),
            },
        )
        if merged is None or not merged.response_ids:
            return abort_sample(sample, "empty_concat_segment", tokenizer=tokenizer)
        out = fan_out_sample_segments(
            sample,
            [merged],
            base_reward,
            tokenizer,
            metadata={
                "brorl_export_style": "concat",
                "num_segments": 1,
                "num_turns": len(turns),
                "round_number": len(turns),
            },
        )
        for sub in out:
            sub.reward = _sample_reward(reward, base_reward)
        return out

    segments: list[TokenSegment] = []
    rewards: list[float] = []
    for idx, turn in enumerate(turns):
        seg = _segment_from_turn(turn, idx, len(turns), discount_factor)
        if seg is None:
            continue
        segments.append(seg)
        rewards.append(base_reward * (discount_factor ** max(0, len(turns) - 1 - idx)))

    if not segments:
        return abort_sample(sample, "empty_per_turn_segments", tokenizer=tokenizer)

    # Sync from BroRL docs/09 D2: do not use slime's uniform reward split in
    # per_turn mode; each turn gets the discounted rollout outcome explicitly.
    out: list[Sample] = []
    shared_group_id = sample.group_id if sample.group_id is not None else sample.index
    for i, (segment, seg_reward) in enumerate(zip(segments, rewards, strict=True)):
        sub = sample if i == 0 else copy.copy(sample)
        sub.tokens = list(segment.prompt_ids) + list(segment.response_ids)
        sub.response_length = len(segment.response_ids)
        sub.loss_mask = list(segment.loss_mask)
        sub.rollout_log_probs = list(segment.rollout_log_probs)
        sub.response = tokenizer.decode(segment.response_ids, skip_special_tokens=False)
        sub.reward = _sample_reward(reward, seg_reward)
        sub.status = Sample.Status.COMPLETED
        sub.group_id = shared_group_id
        sub.metadata = {
            **(sample.metadata or {}),
            **segment.metadata,
            "brorl_export_style": "per_turn",
            "segment_idx": i,
            "num_segments": len(segments),
            "num_turns": len(turns),
            "round_number": len(turns),
        }
        out.append(sub)
    return out


def abort_sample(sample: Sample, reason: str, *, tokenizer: Any | None = None) -> list[Sample]:
    token_id = _placeholder_token_id(tokenizer)
    sample.status = Sample.Status.ABORTED
    sample.remove_sample = True
    sample.reward = 0.0
    sample.response = ""
    sample.tokens = [token_id, token_id]
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.metadata = {
        **(sample.metadata or {}),
        "brorl_abort_reason": reason,
        "brorl_export_style": "abort",
        "num_segments": 0,
        "num_turns": 0,
        "round_number": 0,
    }
    return [sample]
