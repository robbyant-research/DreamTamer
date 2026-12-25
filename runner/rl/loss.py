"""The same PPO surrogate and reference KL for all backbones."""
from dataclasses import dataclass
import math

import torch


def gaussian_log_prob(action, mean, std):
    """One scalar per branch, averaged over every scored action element."""
    if action.shape != mean.shape or torch.any(std <= 0):
        raise ValueError("Gaussian actions/means must match and std must be positive")
    residual = (action.detach().float() - mean.float()) / std
    return (-0.5 * residual.square() - torch.log(std) - 0.5 * math.log(2 * math.pi)).mean()


@dataclass
class Loss:
    total: torch.Tensor
    policy: torch.Tensor
    kl: torch.Tensor
    ratio: torch.Tensor


def policy_loss(*, log_prob, old_log_prob, advantage, weight,
                mean, reference_mean, std, clip_range=0.2, kl_beta=0.01):
    ratio = (log_prob - old_log_prob.detach()).exp()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    policy = -weight * torch.minimum(ratio * advantage, clipped * advantage)
    kl = ((mean.float() - reference_mean.detach().float()).square() / (2 * std.square())).mean()
    total = policy + kl_beta * kl
    if not torch.isfinite(total).all():
        raise FloatingPointError("Non-finite policy loss")
    return Loss(total, policy, kl, ratio)
