"""Unit tests for BroRL dynamic sampling (stdlib only, no network, no GPU deps).

Run from the slime repo root:
    python3 examples/BroRL/tests/dynamic_sampling_unit.py

Covers the dynamic-sampling filter, the derived/all-samples TensorBoard
metrics, the Phase 1b abort-aware 429 wait in roll/client.py, and the Phase 2
sliced wait in generate.py::_wait_or_status_fallback. Cluster-only deps
(aiohttp/httpx/torch/transformers) are stubbed with minimal fakes so the real
BroRL modules import unchanged.
"""

from __future__ import annotations

import asyncio
import math
import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SLIME_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_ROOT = SLIME_ROOT / "examples"
for path in (str(SLIME_ROOT), str(EXAMPLES_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def _stub_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


# --- cluster-only third-party deps -----------------------------------------
class _FakeClientError(Exception):
    pass


class _FakeTimeoutError(Exception):
    pass


_stub_module(
    "aiohttp",
    ClientError=_FakeClientError,
    ClientSession=object,
    ClientTimeout=lambda **kw: SimpleNamespace(**kw),
    web=SimpleNamespace(),
)
_stub_module(
    "httpx",
    NetworkError=_FakeClientError,
    TimeoutException=_FakeTimeoutError,
)

# --- heavy slime/BroRL modules not needed by the code under test ------------
_stub_module("slime.utils.processing_utils", load_tokenizer=lambda *a, **kw: SimpleNamespace())
_stub_module(
    "slime.utils.types",
    Sample=type("Sample", (), {"Status": SimpleNamespace(ABORTED="aborted", COMPLETED="completed")}),
)
_stub_module(
    "slime.agent.trajectory",
    TokenSegment=object,
    TurnRecord=object,
    fan_out_sample_segments=lambda *a, **kw: [],
    merge_turns=lambda *a, **kw: [],
)


class _SingletonMeta(type):
    _instances: dict[type, Any] = {}

    def __call__(cls, *args: Any, **kwargs: Any):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


def _load_function(path: str):
    import importlib

    module_path, _, attr = path.rpartition(".")
    return getattr(importlib.import_module(module_path), attr)


_stub_module("slime.utils.misc", SingletonMeta=_SingletonMeta, load_function=_load_function)
_stub_module(
    "BroRL.tunnel_ws.tunnel_client",
    TunnelError=type("TunnelError", (RuntimeError,), {}),
    WorkerUnreachableError=type("WorkerUnreachableError", (RuntimeError,), {}),
    classify_response=lambda *a, **kw: None,
    post_raw=None,
)
_stub_module("BroRL.proxy.server", BroProxyServer=object)

from slime.rollout.filter_hub.base_types import DynamicFilterOutput  # noqa: E402

import BroRL.dynamic_sampling_filter as ds_filter  # noqa: E402
import BroRL.rollout_logging as rollout_logging  # noqa: E402
import BroRL.roll.client as roll_client  # noqa: E402
from BroRL.roll.client import RolloutAbortedByTrainer, RolloutHandle, WorkerStatusError  # noqa: E402
import BroRL.generate as bro_generate  # noqa: E402


def _traj(reward: Any, *, remove_sample: bool = False, turns: int = 2) -> list[SimpleNamespace]:
    return [SimpleNamespace(reward=reward, remove_sample=remove_sample) for _ in range(turns)]


def _args(**overrides: Any) -> SimpleNamespace:
    base = dict(
        reward_key=None,
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        dynamic_sampling_filter_path="examples.BroRL.dynamic_sampling_filter.check_trajectory_reward_nonzero_std",
        load_debug_rollout_data=False,
        wandb_always_use_train_step=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


class FilterTest(unittest.TestCase):
    def check(self, group: list[Any], **overrides: Any) -> DynamicFilterOutput:
        return ds_filter.check_trajectory_reward_nonzero_std(_args(**overrides), group)

    def test_all_zero_rewards_dropped(self) -> None:
        out = self.check([_traj(0.0) for _ in range(4)])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "zero_std_0.0")
        self.assertTrue(out.fallback_eligible)

    def test_all_one_rewards_dropped(self) -> None:
        out = self.check([_traj(1.0) for _ in range(4)])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "zero_std_1.0")
        self.assertTrue(out.fallback_eligible)

    def test_mixed_rewards_kept(self) -> None:
        out = self.check([_traj(1.0), _traj(0.0), _traj(0.0)])
        self.assertTrue(out.keep)
        self.assertIsNone(out.reason)

    def test_any_aborted_trajectory_drops_group_even_with_nonzero_std(self) -> None:
        out = self.check([_traj(1.0), _traj(0.0, remove_sample=True), _traj(0.0)])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "has_aborted")
        self.assertFalse(out.fallback_eligible)

    def test_non_finite_reward_dropped(self) -> None:
        out = self.check([_traj(float("nan")), _traj(1.0)])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "non_finite_reward")
        self.assertFalse(out.fallback_eligible)

    def test_trainable_agent_timeout_is_an_ordinary_zero_reward(self) -> None:
        timeout = _traj(0.0)
        for sample in timeout:
            sample.metadata = {
                "brorl_error_kind": "AgentTimeoutError",
                "brorl_training_outcome": "agent_timeout_zero_reward",
            }
        out = self.check([_traj(1.0), timeout])
        self.assertTrue(out.keep)

    def test_all_zero_with_trainable_agent_timeout_is_safe_fallback(self) -> None:
        timeout = _traj(0.0)
        for sample in timeout:
            sample.metadata = {
                "brorl_error_kind": "AgentTimeoutError",
                "brorl_training_outcome": "agent_timeout_zero_reward",
            }
        out = self.check([_traj(0.0), timeout])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "zero_std_0.0")
        self.assertTrue(out.fallback_eligible)

    def test_no_turn_agent_timeout_is_not_safe_fallback(self) -> None:
        timeout = _traj(0.0, remove_sample=True)
        for sample in timeout:
            sample.metadata = {
                "brorl_error_kind": "AgentTimeoutError",
                "brorl_training_outcome": "agent_timeout_no_turns_abort",
            }
        out = self.check([_traj(1.0), timeout])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "has_aborted")
        self.assertFalse(out.fallback_eligible)

    def test_dict_reward_uses_reward_key(self) -> None:
        group = [_traj({"accuracy": 1.0, "score": 0.5}), _traj({"accuracy": 0.0, "score": 0.5})]
        self.assertTrue(self.check(group, reward_key="accuracy").keep)
        # Without reward_key both trajectories read score=0.5 -> zero std.
        out = self.check(group)
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "zero_std_0.5")

    def test_dict_reward_without_known_key_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.check([_traj({"foo": 1.0}), _traj({"foo": 0.0})])

    def test_single_trajectory_group_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.check([_traj(1.0)])

    def test_flat_sample_entries_supported(self) -> None:
        group = [SimpleNamespace(reward=1.0, remove_sample=False), SimpleNamespace(reward=0.0, remove_sample=False)]
        self.assertTrue(self.check(group).keep)


class DynsampleMetricsTest(unittest.TestCase):
    def test_derived_metrics_from_drop_counters(self) -> None:
        extra = {
            "rollout/dynamic_filter/drop_zero_std_0.0": 2,
            "rollout/dynamic_filter/drop_zero_std_1.0": 1,
            "rollout/dynamic_filter/drop_zero_std_0.7": 1,
            "rollout/dynamic_filter/drop_has_aborted": 1,
            "unrelated/metric": 3,
        }
        out = rollout_logging._dynsample_metrics(_args(), extra)
        p = "rollout/brorl/dynsample/"
        self.assertEqual(out[f"{p}dropped_groups"], 5.0)
        self.assertEqual(out[f"{p}generated_groups"], 13.0)
        self.assertAlmostEqual(out[f"{p}keep_ratio"], 8.0 / 13.0)
        self.assertEqual(out[f"{p}drop_zero_std_low"], 2.0)
        self.assertEqual(out[f"{p}drop_zero_std_high"], 1.0)
        self.assertEqual(out[f"{p}drop_has_aborted"], 1.0)
        self.assertEqual(out[f"{p}drop_non_finite"], 0.0)
        self.assertEqual(out[f"{p}wasted_trajectories"], 40.0)

    def test_zero_drop_step_emits_continuous_zeros(self) -> None:
        out = rollout_logging._dynsample_metrics(_args(), {})
        p = "rollout/brorl/dynsample/"
        self.assertEqual(out[f"{p}dropped_groups"], 0.0)
        self.assertEqual(out[f"{p}keep_ratio"], 1.0)
        self.assertEqual(out[f"{p}drop_has_aborted"], 0.0)

    def test_candidate_budget_metrics_are_mapped(self) -> None:
        extra = {
            "rollout/dynamic_sampling/candidate_group_cap": 24,
            "rollout/dynamic_sampling/candidate_groups_submitted": 24,
            "rollout/dynamic_sampling/candidate_trajectories_submitted": 192,
            "rollout/dynamic_sampling/informative_groups_selected": 5,
            "rollout/dynamic_sampling/fallback_groups_selected": 3,
            "rollout/dynamic_sampling/cap_exhausted": 1,
            "rollout/dynamic_sampling/shortfall_before_fallback": 3,
            "rollout/dynamic_filter/drop_zero_std_1.0": 16,
        }
        out = rollout_logging._dynsample_metrics(_args(), extra, all_group_count=24)
        p = "rollout/brorl/dynsample/"
        self.assertEqual(out[f"{p}candidate_group_cap"], 24.0)
        self.assertEqual(out[f"{p}candidate_groups_submitted"], 24.0)
        self.assertEqual(out[f"{p}candidate_trajectories_submitted"], 192.0)
        self.assertEqual(out[f"{p}informative_groups_selected"], 5.0)
        self.assertEqual(out[f"{p}fallback_groups_selected"], 3.0)
        self.assertEqual(out[f"{p}cap_exhausted"], 1.0)
        self.assertEqual(out[f"{p}shortfall_before_fallback"], 3.0)
        self.assertAlmostEqual(out[f"{p}informative_keep_ratio"], 5.0 / 24.0)
        self.assertEqual(out[f"{p}completed_unused_groups"], 0.0)


class AllSamplesMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        rollout_logging._ALL_SAMPLES_METRICS.clear()
        self.logged: list[dict[str, float]] = []
        fake_logging_utils = types.ModuleType("slime.utils.logging_utils")
        fake_logging_utils.log = lambda args, log_dict, step_key=None: self.logged.append(dict(log_dict))
        sys.modules["slime.utils.logging_utils"] = fake_logging_utils
        import slime.utils as slime_utils

        setattr(slime_utils, "logging_utils", fake_logging_utils)

    def _train_sample(self, reward: float, index: int) -> SimpleNamespace:
        return SimpleNamespace(
            reward=reward,
            response_length=4,
            effective_response_length=4,
            tokens=[1, 2, 3, 4],
            status="completed",
            remove_sample=False,
            metadata={},
            group_id=None,
            index=index,
            group_index=index,
        )

    def test_process_all_samples_excludes_aborted_and_merges_into_log(self) -> None:
        all_samples = [
            [_traj(1.0), _traj(0.0)],
            [_traj(0.0, remove_sample=True), _traj(1.0)],
        ]
        rollout_logging.process_all_samples(_args(), all_samples, data_source=None)

        samples = [[self._train_sample(1.0, 0)], [self._train_sample(0.0, 1)]]
        result = rollout_logging.log_rollout(3, _args(), samples, rollout_extra_metrics={}, rollout_time=1.0)
        self.assertFalse(result)
        self.assertEqual(len(self.logged), 1)
        log_dict = self.logged[0]
        p = "rollout/brorl/dynsample/"
        self.assertAlmostEqual(log_dict[f"{p}all_group_raw_reward_mean"], 0.75)
        self.assertAlmostEqual(log_dict[f"{p}all_trajectory_raw_reward_mean"], 2.0 / 3.0)
        self.assertEqual(log_dict[f"{p}all_group_count"], 2.0)
        self.assertEqual(log_dict[f"{p}all_aborted_trajectories"], 1.0)
        self.assertIn(f"{p}keep_ratio", log_dict)

        # Stash drained: the next step must not repeat stale all-samples stats.
        rollout_logging.log_rollout(4, _args(), samples, rollout_extra_metrics={}, rollout_time=1.0)
        self.assertNotIn(f"{p}all_group_count", self.logged[1])

    def test_dynsample_metrics_absent_without_filter(self) -> None:
        rollout_logging.process_all_samples(_args(), [[_traj(1.0), _traj(0.0)]], data_source=None)
        samples = [[self._train_sample(1.0, 0)]]
        rollout_logging.log_rollout(3, _args(dynamic_sampling_filter_path=None), samples, {}, 1.0)
        self.assertEqual(len(self.logged), 1)
        self.assertFalse(any(k.startswith("rollout/brorl/dynsample/") for k in self.logged[0]))
        # Stash is still drained even when unused.
        self.assertEqual(rollout_logging._ALL_SAMPLES_METRICS, {})


class InterruptibleSleepTest(unittest.TestCase):
    def test_plain_sleep_without_abort_check(self) -> None:
        start = time.monotonic()
        _run(roll_client._interruptible_sleep(0.05, "r1", None))
        self.assertLess(time.monotonic() - start, 1.0)

    def test_abort_interrupts_long_sleep(self) -> None:
        flag = {"aborted": False}

        async def scenario() -> float:
            async def flip() -> None:
                await asyncio.sleep(0.1)
                flag["aborted"] = True

            asyncio.get_running_loop().create_task(flip())
            start = time.monotonic()
            with self.assertRaises(RolloutAbortedByTrainer):
                await roll_client._interruptible_sleep(30.0, "r1", lambda: flag["aborted"])
            return time.monotonic() - start

        elapsed = _run(scenario())
        self.assertLess(elapsed, 5.0)


class StartRolloutAbortTest(unittest.TestCase):
    def _client(self) -> roll_client.RollClient:
        cfg = SimpleNamespace(connectivity_mode="direct", fetch_transport_timeout_s=5, tunnel_fetch_max_retries=1)
        return roll_client.RollClient(cfg, proxy_root_url="http://proxy")

    def _handle(self) -> RolloutHandle:
        return RolloutHandle(rollout_id="r1", addr="http://roll", status_url="s", cancel_url="c")

    def test_abort_before_first_post_skips_dispatch(self) -> None:
        client = self._client()
        posts: list[str] = []

        async def fake_post(url: str, payload: Any, *, idem: str, relay_request_id: str | None = None) -> dict:
            posts.append(idem)
            return {}

        client._post_control = fake_post  # type: ignore[method-assign]
        with self.assertRaises(RolloutAbortedByTrainer):
            _run(client.start_rollout(self._handle(), {}, wait_deadline_mono=time.monotonic() + 100, abort_check=lambda: True))
        self.assertEqual(posts, [])

    def test_abort_during_capacity_wait_exits_promptly(self) -> None:
        client = self._client()
        flag = {"aborted": False}

        async def always_429(url: str, payload: Any, *, idem: str, relay_request_id: str | None = None) -> dict:
            flag["aborted"] = True  # abort arrives while queued on 429
            raise WorkerStatusError(429, {"error": "capacity_full", "retry_after": 30})

        client._post_control = always_429  # type: ignore[method-assign]
        start = time.monotonic()
        with self.assertRaises(RolloutAbortedByTrainer):
            _run(
                client.start_rollout(
                    self._handle(),
                    {},
                    wait_deadline_mono=time.monotonic() + 1000,
                    abort_check=lambda: flag["aborted"],
                )
            )
        self.assertLess(time.monotonic() - start, 5.0)

    def test_capacity_retry_without_abort_check_still_succeeds(self) -> None:
        client = self._client()
        calls = {"n": 0}

        async def flaky(url: str, payload: Any, *, idem: str, relay_request_id: str | None = None) -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                raise WorkerStatusError(429, {"error": "capacity_full", "retry_after": 0.01})
            return {"ok": True, "relay_request_id": relay_request_id}

        client._post_control = flaky  # type: ignore[method-assign]
        original_min = roll_client._CAPACITY_RETRY_MIN_S
        roll_client._CAPACITY_RETRY_MIN_S = 0.01
        try:
            out = _run(client.start_rollout(self._handle(), {}, wait_deadline_mono=time.monotonic() + 100))
        finally:
            roll_client._CAPACITY_RETRY_MIN_S = original_min
        self.assertEqual(out["ok"], True)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(out["relay_request_id"], "r1:start:cap1")


class FakeProxy:
    def __init__(self, behaviors: list[Any], *, instant_timeout: bool = False) -> None:
        self.behaviors = list(behaviors)
        self.wait_timeouts: list[float] = []
        self.mark_complete_calls: list[dict[str, Any]] = []
        self.instant_timeout = instant_timeout

    async def wait_for_finish(self, sid: str, *, timeout_s: float | None) -> Any:
        self.wait_timeouts.append(timeout_s)
        behavior = self.behaviors.pop(0) if self.behaviors else asyncio.TimeoutError
        if behavior is asyncio.TimeoutError:
            if not self.instant_timeout:
                await asyncio.sleep(min(timeout_s or 0.0, 0.01))
            raise asyncio.TimeoutError
        return behavior

    async def mark_complete_from_status(self, sid: str, **kwargs: Any) -> Any:
        self.mark_complete_calls.append(kwargs)
        return SimpleNamespace(source="status_fallback", **kwargs)


class FakeRollClient:
    def __init__(self, status: dict[str, Any] | None = None, cancel_hang: bool = False) -> None:
        self.status_result = status or {"status": "running"}
        self.cancel_calls = 0
        self.status_calls = 0
        self.cancel_hang = cancel_hang

    async def status(self, handle: Any) -> dict[str, Any]:
        self.status_calls += 1
        return self.status_result

    async def cancel(self, handle: Any) -> None:
        self.cancel_calls += 1
        if self.cancel_hang:
            await asyncio.sleep(3600)


class WaitOrStatusFallbackTest(unittest.TestCase):
    def _wait(self, proxy: FakeProxy, client: FakeRollClient, *, timeout_s: float, abort_check: Any = None) -> Any:
        state = SimpleNamespace(proxy=proxy, client=client)
        handle = RolloutHandle(rollout_id="r1", addr="a", status_url="s", cancel_url="c")
        return _run(
            bro_generate._wait_or_status_fallback(state, "sid", "r1", handle, timeout_s=timeout_s, abort_check=abort_check)
        )

    def test_no_abort_check_single_full_wait(self) -> None:
        proxy = FakeProxy([SimpleNamespace(terminal=True, status="completed")])
        client = FakeRollClient()
        result = self._wait(proxy, client, timeout_s=120.0)
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(proxy.wait_timeouts), 1)
        self.assertAlmostEqual(proxy.wait_timeouts[0], 120.0, delta=1.0)
        self.assertEqual(client.cancel_calls, 0)

    def test_timeout_falls_back_to_status_once(self) -> None:
        proxy = FakeProxy([])
        client = FakeRollClient(status={"status": "completed", "reward": 1.0})
        result = self._wait(proxy, client, timeout_s=0.02)
        self.assertEqual(result.source, "status_fallback")
        self.assertEqual(client.status_calls, 1)
        self.assertEqual(len(proxy.mark_complete_calls), 1)

    def test_sliced_wait_without_abort_reaches_status_fallback(self) -> None:
        original = bro_generate._ABORT_POLL_S
        bro_generate._ABORT_POLL_S = 0.01
        try:
            proxy = FakeProxy([])
            client = FakeRollClient(status={"status": "running"})
            with self.assertRaises(asyncio.TimeoutError):
                self._wait(proxy, client, timeout_s=0.05, abort_check=lambda: False)
        finally:
            bro_generate._ABORT_POLL_S = original
        self.assertGreaterEqual(len(proxy.wait_timeouts), 2)
        self.assertEqual(client.status_calls, 1)
        self.assertEqual(client.cancel_calls, 0)

    def test_abort_mid_wait_cancels_once_and_raises(self) -> None:
        original = bro_generate._ABORT_POLL_S
        bro_generate._ABORT_POLL_S = 0.01
        try:
            proxy = FakeProxy([])
            client = FakeRollClient()
            state = SimpleNamespace(proxy=proxy, client=client)
            handle = RolloutHandle(rollout_id="r1", addr="a", status_url="s", cancel_url="c")
            with self.assertRaises(RolloutAbortedByTrainer):
                _run(
                    bro_generate._wait_or_status_fallback(
                        state, "sid", "r1", handle, timeout_s=60.0, abort_check=lambda: True
                    )
                )
        finally:
            bro_generate._ABORT_POLL_S = original
        self.assertEqual(client.cancel_calls, 1)
        self.assertEqual(client.status_calls, 0)

    def test_abort_cancel_is_time_bounded(self) -> None:
        original_poll = bro_generate._ABORT_POLL_S
        original_cancel = bro_generate._ABORT_CANCEL_TIMEOUT_S
        bro_generate._ABORT_POLL_S = 0.01
        bro_generate._ABORT_CANCEL_TIMEOUT_S = 0.05
        try:
            proxy = FakeProxy([])
            client = FakeRollClient(cancel_hang=True)
            start = time.monotonic()
            with self.assertRaises(RolloutAbortedByTrainer):
                self._wait(proxy, client, timeout_s=60.0, abort_check=lambda: True)
            self.assertLess(time.monotonic() - start, 5.0)
        finally:
            bro_generate._ABORT_POLL_S = original_poll
            bro_generate._ABORT_CANCEL_TIMEOUT_S = original_cancel
        self.assertEqual(client.cancel_calls, 1)


class WaitFallbackRegressionTest(unittest.TestCase):
    """Regressions for the codex review P1s."""

    def test_no_abort_check_immediate_timeout_goes_straight_to_status(self) -> None:
        # Legacy semantics: a TimeoutError from the wait — even one raised
        # before its own deadline — must trigger exactly one status fallback,
        # not a retry loop until the monotonic deadline.
        proxy = FakeProxy([], instant_timeout=True)
        client = FakeRollClient(status={"status": "completed", "reward": 1.0})
        state = SimpleNamespace(proxy=proxy, client=client)
        handle = RolloutHandle(rollout_id="r1", addr="a", status_url="s", cancel_url="c")

        async def bounded() -> Any:
            # Regressing to loop-until-deadline would spin for the whole
            # 3600s budget; bound the test so it fails fast instead.
            return await asyncio.wait_for(
                bro_generate._wait_or_status_fallback(state, "sid", "r1", handle, timeout_s=3600.0),
                timeout=10.0,
            )

        result = _run(bounded())
        self.assertEqual(result.source, "status_fallback")
        self.assertEqual(len(proxy.wait_timeouts), 1)
        self.assertEqual(client.status_calls, 1)

    def test_sliced_wait_early_timeout_does_not_spin(self) -> None:
        # With an abort_check, an early TimeoutError sleeps out the slice
        # instead of hot-looping: call count stays ~ timeout / poll interval.
        original = bro_generate._ABORT_POLL_S
        bro_generate._ABORT_POLL_S = 0.02
        try:
            proxy = FakeProxy([], instant_timeout=True)
            client = FakeRollClient(status={"status": "running"})
            state = SimpleNamespace(proxy=proxy, client=client)
            handle = RolloutHandle(rollout_id="r1", addr="a", status_url="s", cancel_url="c")
            with self.assertRaises(asyncio.TimeoutError):
                _run(
                    bro_generate._wait_or_status_fallback(
                        state, "sid", "r1", handle, timeout_s=0.1, abort_check=lambda: False
                    )
                )
        finally:
            bro_generate._ABORT_POLL_S = original
        self.assertLessEqual(len(proxy.wait_timeouts), 10)

    def test_generated_groups_uses_all_group_count(self) -> None:
        # Surplus groups that completed and passed the filter but arrived after
        # the batch was full must count as generated (and wasted) work.
        extra = {
            "rollout/dynamic_filter/drop_zero_std_0.0": 1,
            "rollout/dynamic_filter/drop_has_aborted": 1,
        }
        out = rollout_logging._dynsample_metrics(_args(), extra, all_group_count=12.0)
        p = "rollout/brorl/dynsample/"
        self.assertEqual(out[f"{p}dropped_groups"], 2.0)
        self.assertEqual(out[f"{p}generated_groups"], 12.0)
        self.assertEqual(out[f"{p}completed_unused_groups"], 2.0)
        self.assertAlmostEqual(out[f"{p}keep_ratio"], 8.0 / 12.0)
        self.assertEqual(out[f"{p}wasted_trajectories"], 32.0)
        # Fallback without the all-samples hook keeps the batch+dropped floor.
        fallback = rollout_logging._dynsample_metrics(_args(), extra, all_group_count=None)
        self.assertEqual(fallback[f"{p}generated_groups"], 10.0)
        self.assertEqual(fallback[f"{p}completed_unused_groups"], 0.0)

    def test_log_rollout_wires_all_group_count_into_derived_metrics(self) -> None:
        rollout_logging._ALL_SAMPLES_METRICS.clear()
        logged: list[dict[str, float]] = []
        fake_logging_utils = types.ModuleType("slime.utils.logging_utils")
        fake_logging_utils.log = lambda args, log_dict, step_key=None: logged.append(dict(log_dict))
        sys.modules["slime.utils.logging_utils"] = fake_logging_utils
        import slime.utils as slime_utils

        setattr(slime_utils, "logging_utils", fake_logging_utils)

        all_samples = [[_traj(1.0), _traj(0.0)] for _ in range(12)]
        rollout_logging.process_all_samples(_args(), all_samples, data_source=None)
        train_sample = SimpleNamespace(
            reward=1.0, response_length=4, effective_response_length=4, tokens=[1, 2],
            status="completed", remove_sample=False, metadata={}, group_id=None, index=0, group_index=0,
        )
        extra = {"rollout/dynamic_filter/drop_zero_std_0.0": 2}
        rollout_logging.log_rollout(1, _args(), [[train_sample]], rollout_extra_metrics=extra, rollout_time=1.0)
        p = "rollout/brorl/dynsample/"
        self.assertEqual(logged[0][f"{p}generated_groups"], 12.0)
        self.assertEqual(logged[0][f"{p}completed_unused_groups"], 2.0)
        self.assertEqual(logged[0][f"{p}wasted_trajectories"], 32.0)


class WebagentPhase1IntegrationTest(unittest.TestCase):
    """Drives the real webagent generate through the pre-dispatch abort path."""

    def test_predispatch_abort_returns_abort_sample_without_cancel(self) -> None:
        try:
            import BroRL.webagent.generate as webagent_generate
        except ModuleNotFoundError:
            self.skipTest("WebAgent is not included in this open-source staging profile")

        calls = {"acquire": 0, "release": 0, "cancel": 0, "finish_route": 0, "deregister": 0}

        class FakeConcurrency:
            async def acquire(self, rollout_id: str) -> str:
                calls["acquire"] += 1
                return "PERMIT"

            async def release(self, permit: Any) -> None:
                calls["release"] += 1

        class FakeStateProxy:
            async def finish_route(self, sid: str) -> list[Any]:
                calls["finish_route"] += 1
                return []

        class FakeStateClient:
            async def cancel(self, handle: Any) -> None:
                calls["cancel"] += 1

            async def deregister_callback(self, rollout_id: str) -> None:
                calls["deregister"] += 1

        fake_state = SimpleNamespace(
            cfg=SimpleNamespace(connectivity_mode="direct", roll_agent_access_mode="direct_proxy"),
            tokenizer=SimpleNamespace(eos_token_id=7),
            concurrency=FakeConcurrency(),
            proxy=FakeStateProxy(),
            client=FakeStateClient(),
            pool=SimpleNamespace(),
        )
        _stub_module("slime.rollout.sglang_rollout", GenerateState=lambda args: SimpleNamespace(aborted=True))
        _SingletonMeta._instances[bro_generate._State] = fake_state
        try:
            sample = SimpleNamespace(prompt="q", label={}, metadata={"task_id": "t1"}, index=0, session_id=None)
            out = _run(webagent_generate.generate(_args(), sample, {}))
        finally:
            _SingletonMeta._instances.pop(bro_generate._State, None)
            sys.modules.pop("slime.rollout.sglang_rollout", None)

        self.assertEqual(out, [sample])
        self.assertEqual(sample.metadata["brorl_abort_reason"], "slime_dynamic_sampling_abort")
        self.assertTrue(sample.remove_sample)
        self.assertEqual(sample.tokens, [7, 7])
        self.assertEqual(calls, {"acquire": 1, "release": 1, "cancel": 0, "finish_route": 1, "deregister": 1})


class SlimeAbortProbeTest(unittest.TestCase):
    def test_reads_generate_state_aborted_flag(self) -> None:
        fake_state = SimpleNamespace(aborted=False)
        _stub_module("slime.rollout.sglang_rollout", GenerateState=lambda args: fake_state)
        try:
            self.assertFalse(bro_generate._slime_rollout_aborted(_args()))
            fake_state.aborted = True
            self.assertTrue(bro_generate._slime_rollout_aborted(_args()))
        finally:
            sys.modules.pop("slime.rollout.sglang_rollout", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
