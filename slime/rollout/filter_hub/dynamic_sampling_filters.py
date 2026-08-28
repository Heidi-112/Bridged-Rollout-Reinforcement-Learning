import torch

from slime.rollout.filter_hub.base_types import DynamicFilterOutput
from slime.utils.types import Sample

__all__ = ["check_reward_nonzero_std"]


def check_reward_nonzero_std(args, samples: list[Sample], **kwargs):
    if any(getattr(sample, "remove_sample", False) for sample in samples):
        return DynamicFilterOutput(keep=False, reason="has_aborted")

    rewards = [sample.get_reward_value(args) for sample in samples]
    reward_tensor = torch.tensor(rewards, dtype=torch.float64)
    if not bool(torch.isfinite(reward_tensor).all().item()):
        return DynamicFilterOutput(keep=False, reason="non_finite_reward")

    keep = bool((reward_tensor.std() > 1e-6).item())
    return DynamicFilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(rewards[0], 1)}",
        fallback_eligible=not keep,
    )
