"""Fixed variance-guided allocation; sampling and loss weights are separate."""
from dataclasses import dataclass

import torch

from .transitions import noise_aware_weights


def calibration_masses(rewards):
    """Average within-condition branch dispersion for each timestep."""
    values = torch.as_tensor(rewards, dtype=torch.float64)
    if values.ndim != 3 or values.shape[-1] < 2:
        raise ValueError("Expected rewards [conditions, timesteps, branches]")
    return values.std(dim=-1, unbiased=False).mean(dim=0)


@dataclass
class TimestepSampler:
    indices: tuple[int, ...]
    probabilities: torch.Tensor

    def __post_init__(self):
        self.indices = tuple(int(i) for i in self.indices)
        p = torch.as_tensor(self.probabilities, dtype=torch.float64, device="cpu")
        if len(set(self.indices)) != len(self.indices) or not self.indices or min(self.indices) < 0:
            raise ValueError("Timestep indices must be unique nonnegative integers")
        if p.shape != (len(self.indices),) or not torch.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
            raise ValueError("Expected nonnegative timestep masses with positive total")
        self.probabilities = p / p.sum()

    @classmethod
    def from_calibration(cls, indices, rewards):
        """rewards[N,K,G]: population branch std, then average across conditions."""
        return cls(tuple(indices), calibration_masses(rewards))

    def sample(self, generator):
        pos = int(torch.multinomial(self.probabilities, 1, generator=generator))
        return self.indices[pos]


def transition_weights(flow_times, candidates, *, eta, scale_correction=True, noise_weighting=True):
    """Normalize inverse delta-t over a fixed candidate set, not each draw."""
    times = torch.as_tensor(flow_times, dtype=torch.float64, device="cpu")
    dt = times[:-1] - times[1:]
    selected = torch.as_tensor(candidates, dtype=torch.long)
    if selected.numel() == 0 or (selected < 0).any() or (selected >= len(dt)).any() or (dt[selected] <= 0).any():
        raise ValueError("Candidates must select positive-length transitions")
    noise = noise_aware_weights(times.tolist(), eta=eta, enabled=noise_weighting)
    inverse = dt[selected].max() / dt[selected] if scale_correction else torch.ones_like(dt[selected])
    return {int(i): float(w) for i, w in zip(selected, noise[selected] * inverse)}
