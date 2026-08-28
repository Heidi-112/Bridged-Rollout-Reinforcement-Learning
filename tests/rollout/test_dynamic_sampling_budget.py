"""Dynamic-sampling candidate-budget tests (stdlib only).

Run from the repository root:
    python3 tests/rollout/test_dynamic_sampling_budget.py

Only import-time cluster dependencies are stubbed. The tests execute the real
``slime.rollout.sglang_rollout.generate_rollout_async`` implementation.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

SLIME_ROOT = Path(__file__).resolve().parents[2]
if str(SLIME_ROOT) not in sys.path:
    sys.path.insert(0, str(SLIME_ROOT))


def _stub_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _FakeProgress:
    def __init__(self, *args, **kwargs):
        self.value = 0
        self.closed = False

    def update(self, value):
        self.value += value

    def close(self):
        self.closed = True


class _SingletonMeta(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


def _trace_function(*args, **kwargs):
    def decorator(fn):
        return fn

    return decorator


_stub_module(
    "numpy",
    random=SimpleNamespace(choice=lambda values: values[0]),
    frombuffer=lambda *args, **kwargs: SimpleNamespace(reshape=lambda *shape: []),
    int32=int,
)
_stub_module("pybase64", b64decode=lambda value: value)
_stub_module("sglang_router", __version__="0.3.0")
_stub_module("tqdm", tqdm=_FakeProgress)
_stub_module("packaging")
_stub_module("packaging.version", parse=lambda value: tuple(int(part) for part in value.split(".")))
_stub_module(
    "slime.utils.types",
    Sample=type(
        "Sample",
        (),
        {"Status": SimpleNamespace(COMPLETED="completed", TRUNCATED="truncated", ABORTED="aborted")},
    ),
)
_stub_module("slime.utils.data", Dataset=object)
_stub_module("slime.utils.http_utils", get=None, post=None)
_stub_module("slime.utils.misc", SingletonMeta=_SingletonMeta, load_function=lambda path: None)
_stub_module(
    "slime.utils.processing_utils",
    build_processor_kwargs=lambda value: value,
    encode_image_for_rollout_engine=lambda value: value,
    load_processor=lambda *args, **kwargs: None,
    load_tokenizer=lambda *args, **kwargs: None,
)
_stub_module(
    "slime.utils.trace_utils",
    build_sglang_meta_trace_attrs=lambda *args, **kwargs: {},
    trace_function=_trace_function,
    trace_span=lambda *args, **kwargs: nullcontext(SimpleNamespace(set_attribute=lambda *a, **kw: None)),
)
_stub_module("slime.rollout.rm_hub", async_rm=None, batched_async_rm=None)

from slime.rollout.filter_hub.base_types import DynamicFilterOutput  # noqa: E402
import slime.rollout.sglang_rollout as rollout  # noqa: E402


def _sample(index: int, reward: float, *, remove_sample: bool = False):
    return SimpleNamespace(
        index=index,
        prompt=f"prompt-{index}",
        response="response",
        label="",
        reward=reward,
        remove_sample=remove_sample,
    )


def _group(index: int, rewards: tuple[float, ...], *, remove_sample: bool = False):
    return [_sample(index, reward, remove_sample=remove_sample) for reward in rewards]


def _filter(_args, group):
    if any(sample.remove_sample for sample in group):
        return DynamicFilterOutput(keep=False, reason="has_aborted")
    rewards = [sample.reward for sample in group]
    if len(set(rewards)) > 1:
        return DynamicFilterOutput(keep=True)
    return DynamicFilterOutput(
        keep=False,
        reason=f"zero_std_{round(rewards[0], 1)}",
        fallback_eligible=True,
    )


class FakeGenerateState:
    def __init__(self):
        self.reset_count = 0
        self.reset()

    def submit_generate_tasks(self, groups):
        async def finish(group):
            return group

        for group in groups:
            self.pendings.add(asyncio.create_task(finish(group)))
        self.remaining_batch_size += len(groups)

    def reset(self):
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False
        self.reset_count += 1


def _args(*, target: int, n: int, cap: int | None, chunk: int):
    return SimpleNamespace(
        rollout_global_dataset=True,
        dynamic_sampling_filter_path="fake.filter",
        dynamic_sampling_max_candidate_groups=cap,
        rollout_batch_size=target,
        n_samples_per_prompt=n,
        over_sampling_batch_size=chunk,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        partial_rollout=False,
    )


def _patch_runtime(state):
    async def fake_abort(_args, _rollout_id):
        state.aborted = True
        return []

    return (
        patch.object(rollout, "GenerateState", lambda _args: state),
        patch.object(rollout, "load_function", lambda _path: _filter),
        patch.object(rollout, "abort", fake_abort),
    )


class DynamicSamplingBudgetTest(unittest.TestCase):
    def test_unset_cap_preserves_unbounded_dynamic_sampling(self):
        state = FakeGenerateState()
        groups = [
            _group(20, (0.0, 0.0)),
            _group(10, (1.0, 0.0)),
            _group(30, (1.0, 0.0)),
        ]
        requests = []

        def data_source(size):
            requests.append(size)
            return [groups.pop(0) for _ in range(size)]

        patches = _patch_runtime(state)
        with patches[0], patches[1], patches[2]:
            output, _ = asyncio.run(
                rollout.generate_rollout_async(_args(target=2, n=2, cap=None, chunk=1), 0, data_source)
            )

        self.assertEqual(requests, [1, 1, 1])
        self.assertEqual([group[0].index for group in output.samples], [10, 30])
        self.assertEqual(output.metrics["rollout/dynamic_sampling/candidate_group_cap"], 0.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/fallback_groups_selected"], 0.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/cap_exhausted"], 0.0)

    def test_cap_clips_last_fetch_and_backfills_by_original_index(self):
        state = FakeGenerateState()
        groups = [
            _group(30, (0.0, 0.0)),
            _group(10, (1.0, 0.0)),
            _group(20, (1.0, 1.0)),
        ]
        requests = []

        def data_source(size):
            requests.append(size)
            return [groups.pop(0) for _ in range(size)]

        patches = _patch_runtime(state)
        with patches[0], patches[1], patches[2]:
            output, aborted = asyncio.run(
                rollout.generate_rollout_async(_args(target=2, n=2, cap=3, chunk=2), 0, data_source)
            )

        self.assertEqual(requests, [2, 1])
        self.assertEqual(aborted, [])
        self.assertEqual([group[0].index for group in output.samples], [10, 20])
        self.assertEqual(output.metrics["rollout/dynamic_sampling/candidate_groups_submitted"], 3.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/candidate_trajectories_submitted"], 6.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/informative_groups_selected"], 1.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/fallback_groups_selected"], 1.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/cap_exhausted"], 1.0)
        self.assertEqual(output.metrics["rollout/dynamic_filter/drop_zero_std_0.0"], 1)

    def test_cap_failure_never_uses_aborted_groups(self):
        state = FakeGenerateState()
        groups = [
            _group(10, (0.0, 0.0), remove_sample=True),
            _group(20, (0.0, 0.0), remove_sample=True),
        ]
        requests = []

        def data_source(size):
            requests.append(size)
            return [groups.pop(0) for _ in range(size)]

        patches = _patch_runtime(state)
        with patches[0], patches[1], patches[2]:
            with self.assertRaisesRegex(rollout.DynamicSamplingBudgetExceeded, "has_aborted"):
                asyncio.run(
                    rollout.generate_rollout_async(_args(target=2, n=2, cap=2, chunk=2), 0, data_source)
                )

        self.assertEqual(requests, [2])
        self.assertEqual(state.pendings, set())
        self.assertEqual(state.remaining_batch_size, 0)
        self.assertEqual(state.reset_count, 2)

    def test_target_reached_before_cap_keeps_existing_abort_path(self):
        state = FakeGenerateState()
        groups = [
            _group(30, (1.0, 0.0)),
            _group(10, (1.0, 0.0)),
            _group(20, (1.0, 0.0)),
        ]

        def data_source(size):
            return [groups.pop(0) for _ in range(size)]

        patches = _patch_runtime(state)
        with patches[0], patches[1], patches[2]:
            output, _ = asyncio.run(
                rollout.generate_rollout_async(_args(target=2, n=2, cap=4, chunk=3), 0, data_source)
            )

        self.assertEqual(len(output.samples), 2)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/candidate_groups_submitted"], 3.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/informative_groups_selected"], 2.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/fallback_groups_selected"], 0.0)
        self.assertEqual(output.metrics["rollout/dynamic_sampling/cap_exhausted"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
