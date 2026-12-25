"""A single collect/replay/update loop used by all three model adapters."""
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.distributed as dist

from runner.rewards.fdce_alignment import InvalidFDCE
from .advantage import downside_advantages
from .loss import gaussian_log_prob, policy_loss


@dataclass
class TrainingConfig:
    downside_scale: float
    group_size: int = 16
    variance_lambda: float = 50.0
    advantage_clip: float | None = 5.0
    ranks_per_group: int = 8
    clip_range: float = 0.2
    kl_beta: float = 0.01
    learning_rate: float = 4e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 0
    optimizer: str = "adam"
    muon_momentum: float = 0.95
    verify_replay: bool = False


def validation_key(validation, reward):
    ignored = {"fdce_gt_cache_dir", "batch_size", "device"}
    return dict(
        cases=validation["cases"],
        seeds=list(validation["seeds"]),
        manifest=validation["manifest"],
        reward={k: v for k, v in reward.items() if k not in ignored},
    )


class Trainer:
    """Each rank group shares a condition and shards its branches.

    reward(condition, prediction) returns an unnormalized scalar. Ground truth
    may live in the condition but each adapter must only consume observed inputs.
    """
    def __init__(self, backend, reward, sampler, loss_weights, config):
        self.backend, self.reward, self.sampler = backend, reward, sampler
        self.loss_weights, self.config = loss_weights, config
        self.backend.model.eval()
        self.parameters = [p for p in backend.model.parameters() if p.requires_grad]
        if not self.parameters:
            raise ValueError("The backend has no trainable parameters")
        if config.optimizer == "muon":
            from .muon import MuonWithAuxAdam
            self.optimizer = MuonWithAuxAdam(
                self.parameters,
                lr=config.learning_rate,
                momentum=config.muon_momentum,
                weight_decay=config.weight_decay,
            )
        elif config.optimizer in ("adam", "adamw"):
            optimizer_cls = torch.optim.Adam if config.optimizer == "adam" else torch.optim.AdamW
            self.optimizer = optimizer_cls(
                self.parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer {config.optimizer!r}; expected 'adam', 'adamw', or 'muon'")
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.width = min(self.world, config.ranks_per_group, config.group_size)
        if self.world % self.width:
            raise ValueError("Use a world size divisible by ranks_per_group")
        self.replicas = self.world // self.width
        self.replica, self.branch_rank = divmod(self.rank, self.width)
        self.group = None
        if self.replicas > 1:
            for start in range(0, self.world, self.width):
                ranks = list(range(start, start + self.width))
                group = dist.new_group(ranks)
                if self.rank in ranks:
                    self.group = group
            if hasattr(reward, "score_group"):
                reward.group = self.group
        if set(sampler.indices) - loss_weights.keys():
            raise ValueError("Missing transition loss weights for sampling candidates")
        self.generator = torch.Generator().manual_seed(config.seed)
        self.step = 0
        self.best_reward = -float("inf")
        self.best_step = None
        self.validation_context = None

    def _gather(self, rows):
        if self.width == 1:
            return sorted(rows)
        shards = [None] * self.width
        dist.all_gather_object(shards, rows, group=self.group)
        return sorted(row for shard in shards for row in shard)

    def _collect(self, condition):
        backend, cfg = self.backend, self.config
        timestep = self.sampler.sample(self.generator)
        seed, branch_seed = torch.randint(0, 2**30, (2,), generator=self.generator).tolist()
        with torch.no_grad():
            state = backend.prefix(condition, seed, timestep)
            mean, std = backend.mean(state)
            reference, reference_std = backend.mean(state, reference=True)
            if not torch.allclose(std, reference_std):
                raise ValueError("Policy/reference transitions must have equal variance")
            reference = backend.scored(reference).detach()
            branches, rewards, predictions = [], [], []
            for index in range(self.branch_rank, cfg.group_size, self.width):
                action = backend.sample_action(state, mean, std, branch_seed + index).detach()
                old = gaussian_log_prob(backend.scored(action), backend.scored(mean), std).detach()
                prediction = backend.suffix(state, action)
                branches.append((index, action, old))
                if hasattr(self.reward, "score_group"):
                    predictions.append((index, prediction))
                else:
                    rewards.append((index, float(self.reward(condition, prediction))))
        if hasattr(self.reward, "score_group"):
            scores = self.reward.score_group(condition, predictions)
            if len(scores) != cfg.group_size:
                raise ValueError("Group reward must return one score per branch")
            ordered = list(enumerate(map(float, scores)))
        else:
            ordered = self._gather(rewards)
        raw = torch.tensor([r for _, r in ordered], dtype=torch.float64)
        credit = downside_advantages(
            raw,
            downside_scale=cfg.downside_scale,
            variance_lambda=cfg.variance_lambda,
            advantage_clip=cfg.advantage_clip,
        )
        return state, reference, branches, raw, credit, timestep

    def update(self, conditions, *, refill=None):
        """Accumulate full groups before one optimizer step, keeping policy fixed."""
        if not conditions:
            raise ValueError("An update requires at least one condition")
        cfg, backend = self.config, self.backend
        self.optimizer.zero_grad(set_to_none=True)
        rows = []
        for condition in conditions:
            rejected = []
            while True:
                try:
                    state, reference, branches, raw, credit, timestep = self._collect(condition)
                    break
                except InvalidFDCE as exc:
                    if refill is None or len(rejected) >= 16:
                        raise
                    rejected.append(dict(condition=condition["condition_id"], reason=str(exc)))
                condition = refill()
            advantages = credit.values
            weight = self.loss_weights[timestep]
            losses = []
            for index, action, old in branches:
                mean, std = backend.mean(state)
                mean = backend.scored(mean)
                log_prob = gaussian_log_prob(backend.scored(action), mean, std)
                if cfg.verify_replay and not torch.allclose(log_prob.detach(), old, atol=1e-5, rtol=0):
                    raise RuntimeError("Frozen-policy replay mismatch before the update")
                loss = policy_loss(log_prob=log_prob, old_log_prob=old,
                    advantage=advantages[index].to(mean.device),
                    weight=weight, mean=mean,
                    reference_mean=reference, std=std,
                    clip_range=cfg.clip_range, kl_beta=cfg.kl_beta)
                (loss.total / (cfg.group_size * len(conditions) * self.replicas)).backward()
                losses.append((index, float(loss.total.detach())))
            all_losses = self._gather(losses)
            rows.append(dict(timestep=timestep, condition=condition.get("condition_id") if isinstance(condition, dict) else None,
                invalid_fdce=rejected, reward_mean=float(raw.mean()),
                reward_std=float(raw.std(unbiased=False)),
                mean_term_std=float(credit.mean_term.std(unbiased=False)),
                downside_mean=float(credit.downside_term.mean()),
                loss=sum(v for _, v in all_losses)/cfg.group_size))
            if hasattr(self.reward, "cache_info"):
                rows[-1]["fdce_gt_cache"] = dict(self.reward.cache_info)
        # SUM: each rank's branch loss already contains the global G denominator.
        if self.world > 1:
            for p in self.parameters:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, cfg.max_grad_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite policy gradients")
        self.optimizer.step()
        torch.clear_autocast_cache()
        self.step += 1
        if self.replicas > 1:
            shards = [None] * self.world
            dist.all_gather_object(shards, rows if self.branch_rank == 0 else [])
            rows = [row for shard in shards for row in shard]
        return dict(step=self.step, grad_norm=float(grad_norm), groups=rows,
                    invalid_fdce=sum(len(row["invalid_fdce"]) for row in rows))

    def select_best(self, reward, output):
        if reward > self.best_reward:
            self.best_reward, self.best_step = reward, self.step
            self.save(Path(output) / "best.pt")
            return True
        return False

    def save(self, path):
        if self.rank:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save learned parameters only; no base-model weight redistribution.
        parameters = {name: p.detach().cpu() for name, p in self.backend.model.named_parameters() if p.requires_grad}
        temporary = path.with_suffix(".pt.tmp")
        with temporary.open("wb") as stream:
            torch.save(dict(step=self.step, parameters=parameters,
                optimizer=self.optimizer.state_dict(), rng=self.generator.get_state(),
                config=asdict(self.config), backend=type(self.backend).__name__,
                timesteps=self.sampler.indices, probabilities=self.sampler.probabilities,
                loss_weights=self.loss_weights, validation_context=self.validation_context,
                best_step=self.best_step, best_reward=self.best_reward), stream)
        temporary.replace(path)

    def load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["backend"] != type(self.backend).__name__:
            raise ValueError("Checkpoint backend differs")
        saved_optimizer = saved.get("config", {}).get("optimizer")
        if saved_optimizer is not None and saved_optimizer != self.config.optimizer:
            raise ValueError("Checkpoint optimizer differs")
        parameters = {n: p for n, p in self.backend.model.named_parameters() if p.requires_grad}
        if list(parameters) != list(saved["parameters"]):
            raise ValueError("Checkpoint trainable parameter names differ")
        for name, p in parameters.items():
            if p.shape != saved["parameters"][name].shape:
                raise ValueError(f"Checkpoint tensor shape differs for {name}")
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(saved["parameters"][name])
        self.optimizer.load_state_dict(saved["optimizer"])
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.learning_rate
        self.generator.set_state(saved["rng"])
        self.step = saved["step"]
        saved_validation = saved.get("validation_context")
        if saved_validation == self.validation_context:
            self.best_step = saved["best_step"]
            self.best_reward = saved["best_reward"]
        else:
            self.best_step = None
            self.best_reward = -float("inf")
        torch.clear_autocast_cache()
