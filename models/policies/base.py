"""Minimal contract used by the shared training loop."""
from typing import Protocol, Any

import torch


class Backend(Protocol):
    model: torch.nn.Module

    def prefix(self, condition: Any, seed: int, timestep: int) -> Any: ...
    def mean(self, state: Any, *, reference: bool = False) -> tuple[torch.Tensor, torch.Tensor]: ...
    def suffix(self, state: Any, action: torch.Tensor) -> Any: ...
    def scored(self, value: torch.Tensor) -> torch.Tensor: ...
    def sample_action(self, state: Any, mean: torch.Tensor, std: torch.Tensor, seed: int) -> torch.Tensor: ...
    def infer(self, condition: Any, seed: int) -> Any: ...


class GaussianActions:
    """Ordinary full-latent Gaussian action; conditional masks override this."""
    def scored(self, value):
        return value

    def sample_action(self, state, mean, std, seed):
        generator = torch.Generator(device=mean.device).manual_seed(seed)
        return mean + std * torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
