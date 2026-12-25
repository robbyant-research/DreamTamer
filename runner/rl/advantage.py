"""Fixed-scale downside credit in raw reward units."""
from dataclasses import dataclass

import torch


@dataclass
class Advantage:
    values: torch.Tensor
    mean_term: torch.Tensor
    downside_term: torch.Tensor
    reward_std: torch.Tensor
    active: torch.Tensor


def downside_advantages(
    rewards,
    *,
    downside_scale: float,
    variance_lambda: float = 50.0,
    advantage_clip: float | None = 5.0,
) -> Advantage:
    """Apply one fixed scale to the centered reward and its downside penalty."""
    r = torch.as_tensor(rewards, dtype=torch.float64).detach()
    if r.ndim < 1 or r.shape[-1] < 3 or not torch.isfinite(r).all():
        raise ValueError("Expected finite rewards [..., G] with G >= 3")
    if not downside_scale > 0 or not variance_lambda >= 0:
        raise ValueError("Expected positive scale and nonnegative penalty")
    if advantage_clip is not None and not advantage_clip > 0:
        raise ValueError("Expected positive advantage_clip when set")
    d = r - r.mean(dim=-1, keepdim=True)
    mean = downside_scale * d
    penalty = downside_scale * variance_lambda * d.clamp(max=0).square()
    values = mean - penalty
    if advantage_clip is not None:
        values = values.clamp(-advantage_clip, advantage_clip)
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    return Advantage(values, mean, penalty, std, std > 0)
