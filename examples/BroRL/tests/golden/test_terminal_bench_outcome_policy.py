from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from slime.agent.trajectory import TurnRecord
from slime.utils.types import Sample

from BroRL.rollout_logging import _terminal_outcome_metrics
from BroRL.proxy.routes import SessionResult
import BroRL.terminal_bench_generate as terminal_generate
from BroRL.terminal_bench_generate import _agent_timeout_policy
from BroRL.terminal_bench_generate import _build_agent_timeout_samples
from BroRL.terminal_bench_generate import _terminal_result_action


class TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def _sample(index: int = 1) -> Sample:
    return Sample(index=index, group_index=0, prompt="task", metadata={"task_id": f"task-{index}"})


def _turn(text: str) -> TurnRecord:
    output_ids = [ord(char) for char in text]
    return TurnRecord(
        prompt_ids=[11, 12],
        output_ids=output_ids,
        finish_reason="stop",
        output_log_probs=[-0.1] * len(output_ids),
    )


@pytest.mark.parametrize(
    ("status", "error_kind", "policy", "expected"),
    [
        ("completed", None, "abort", "completed"),
        ("completed", None, "zero_reward", "completed"),
        ("failed", "AgentTimeoutError", "zero_reward", "agent_timeout_zero_reward"),
        ("failed", "AgentTimeoutError", "abort", "abort"),
        ("failed", "VerifierTimeoutError", "zero_reward", "abort"),
        ("failed", "InternalServerError", "zero_reward", "abort"),
        ("failed", None, "zero_reward", "abort"),
        ("cancelled", "AgentTimeoutError", "zero_reward", "abort"),
    ],
)
def test_terminal_result_action_is_strict(status, error_kind, policy, expected):
    result = SimpleNamespace(status=status, error_kind=error_kind)
    assert _terminal_result_action(result, agent_timeout_policy=policy) == expected


def test_agent_timeout_policy_validation(monkeypatch):
    monkeypatch.delenv("BRO_TB_AGENT_TIMEOUT_POLICY", raising=False)
    assert _agent_timeout_policy() == "abort"
    monkeypatch.setenv("BRO_TB_AGENT_TIMEOUT_POLICY", "zero-reward")
    assert _agent_timeout_policy() == "zero_reward"
    monkeypatch.setenv("BRO_TB_AGENT_TIMEOUT_POLICY", "accept_every_timeout")
    with pytest.raises(ValueError, match="must be abort or zero_reward"):
        _agent_timeout_policy()


def test_invalid_policy_fails_before_state_initialization(monkeypatch):
    monkeypatch.setenv("BRO_TB_AGENT_TIMEOUT_POLICY", "invalid")
    monkeypatch.setattr(
        terminal_generate,
        "_State",
        lambda args: pytest.fail("state must not initialize for an invalid policy"),
    )
    with pytest.raises(ValueError, match="must be abort or zero_reward"):
        asyncio.run(terminal_generate.generate(SimpleNamespace(), _sample(), {}))


def test_agent_timeout_with_turns_exports_trainable_zero_reward_segments():
    outputs = _build_agent_timeout_samples(
        sample=_sample(),
        turns=[_turn("OK"), _turn("DONE")],
        tokenizer=TinyTokenizer(),
        export_style="per_turn",
        discount_factor=1.0,
    )

    assert len(outputs) == 2
    assert len({sample.group_id for sample in outputs}) == 1
    for sample in outputs:
        assert sample.status is Sample.Status.COMPLETED
        assert sample.remove_sample is False
        assert sample.reward == 0.0
        assert sample.loss_mask and all(value == 1 for value in sample.loss_mask)
        assert sample.rollout_log_probs and len(sample.rollout_log_probs) == sample.response_length
        assert sample.metadata["brorl_terminal_status"] == "failed"
        assert sample.metadata["brorl_error_kind"] == "AgentTimeoutError"
        assert sample.metadata["brorl_training_outcome"] == "agent_timeout_zero_reward"
        assert sample.metadata["brorl_reward_override"] == 0.0


def test_agent_timeout_without_turns_remains_non_trainable_dummy():
    outputs = _build_agent_timeout_samples(
        sample=_sample(),
        turns=[],
        tokenizer=TinyTokenizer(),
        export_style="per_turn",
        discount_factor=1.0,
    )

    assert len(outputs) == 1
    sample = outputs[0]
    assert sample.status is Sample.Status.ABORTED
    assert sample.remove_sample is True
    assert sample.loss_mask == [0]
    assert sample.metadata["brorl_training_outcome"] == "agent_timeout_no_turns_abort"
    assert sample.metadata["brorl_abort_reason"] == "agent_timeout_no_token_cache"


def test_terminal_metrics_are_counted_once_per_trajectory():
    timeout_segments = _build_agent_timeout_samples(
        sample=_sample(1),
        turns=[_turn("A"), _turn("B")],
        tokenizer=TinyTokenizer(),
        export_style="per_turn",
        discount_factor=1.0,
    )
    timeout_dummy = _build_agent_timeout_samples(
        sample=_sample(2),
        turns=[],
        tokenizer=TinyTokenizer(),
        export_style="per_turn",
        discount_factor=1.0,
    )
    infra = _sample(3)
    infra.remove_sample = True
    infra.metadata["brorl_training_outcome"] = "infra_abort"

    metrics = _terminal_outcome_metrics([*timeout_segments, *timeout_dummy, infra])

    prefix = "rollout/brorl/terminal/"
    assert metrics[f"{prefix}agent_timeout_zero_reward_trajectories"] == 1.0
    assert metrics[f"{prefix}agent_timeout_no_turns_trajectories"] == 1.0
    assert metrics[f"{prefix}infra_aborted_trajectories"] == 1.0
    assert metrics[f"{prefix}valid_trajectories"] == 1.0
    assert metrics[f"{prefix}agent_timeout_zero_reward_ratio"] == pytest.approx(1 / 3)
    assert metrics[f"{prefix}infra_aborted_ratio"] == pytest.approx(1 / 3)


def test_terminal_agent_timeout_does_not_cancel_and_still_runs_cleanup(monkeypatch):
    calls = {"acquire": 0, "release": 0, "finish": 0, "cancel": 0, "deregister": 0}

    class FakeConcurrency:
        async def acquire(self, rollout_id):
            calls["acquire"] += 1
            return "permit"

        async def release(self, permit):
            assert permit == "permit"
            calls["release"] += 1

    class FakeProxy:
        async def register_route(self, *args, **kwargs):
            return None

        async def finish_route(self, sid):
            calls["finish"] += 1
            return [_turn("OK")] if calls["finish"] == 1 else []

    class FakeClient:
        def make_handle(self, endpoint, rollout_id):
            return SimpleNamespace(endpoint=endpoint, rollout_id=rollout_id)

        async def prepare_callback_route(self, *args, **kwargs):
            return SimpleNamespace()

        async def start_rollout(self, *args, **kwargs):
            return None

        async def cancel(self, handle):
            calls["cancel"] += 1

        async def deregister_callback(self, rollout_id):
            calls["deregister"] += 1

    state = SimpleNamespace(
        cfg=SimpleNamespace(
            rollout_timeout_s=30.0,
            active_session_ttl_s=60.0,
            callback_relay_complete_ttl_s=10.0,
            session_ttl_margin_s=5.0,
            callback_relay_ttl_s=60.0,
            callback_relay_ttl_margin_s=5.0,
            relay_margin_s=1.0,
            min_remote_timeout_s=1.0,
            max_context_tokens=2048,
            roll_agent_access_mode="relay_proxy",
            export_style="per_turn",
            discount_factor=1.0,
        ),
        tokenizer=TinyTokenizer(),
        concurrency=FakeConcurrency(),
        proxy=FakeProxy(),
        client=FakeClient(),
        pool=SimpleNamespace(choose=lambda task: "http://roll"),
    )

    async def terminal_result(*args, **kwargs):
        return SessionResult(
            status="failed",
            reward=None,
            error_kind="AgentTimeoutError",
            terminal=True,
        )

    monkeypatch.setenv("BRO_TB_AGENT_TIMEOUT_POLICY", "zero_reward")
    monkeypatch.setattr(terminal_generate, "_State", lambda args: state)
    monkeypatch.setattr(terminal_generate, "_slime_rollout_aborted", lambda args: False)
    monkeypatch.setattr(terminal_generate, "_wait_or_status_fallback", terminal_result)
    monkeypatch.setattr(terminal_generate, "build_contract", lambda **kwargs: {})

    args = SimpleNamespace(rollout_max_turns=40, rollout_max_response_len=128, rollout_temperature=1.0)
    outputs = asyncio.run(terminal_generate.generate(args, _sample(), {}))

    assert outputs[0].remove_sample is False
    assert outputs[0].reward == 0.0
    assert outputs[0].metadata["brorl_training_outcome"] == "agent_timeout_zero_reward"
    assert calls == {"acquire": 1, "release": 1, "finish": 2, "cancel": 0, "deregister": 1}
