"""Train with fixed timestep probabilities and select by held-out reward."""
from dataclasses import fields
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
import yaml

from runner.rl.trainer import Trainer, TrainingConfig
from runner.rl.timesteps import TimestepSampler, transition_weights
from runner.rewards.visual import VisualReward
from models.registry import build_backend
from data.conditions import build_dataset, validation_context
from runner.rng import isolated_rng


@torch.no_grad()
def validate(trainer, dataset, options):
    """Score the same cases and seeds at every validation step."""
    count = min(options["cases"], len(dataset))
    indices = [(i * len(dataset)) // count for i in range(count)] if count < len(dataset) else list(range(count))
    seeds = options["seeds"]
    backend, reward = trainer.backend, trainer.reward
    scores = []
    invalid = 0
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with isolated_rng(devices=devices):
        for index in indices[trainer.rank::trainer.world]:
            condition = dataset[index]
            for seed in seeds:
                prediction = backend.infer(condition, seed)
                if hasattr(reward, "validation_score"):
                    score, unsupported = reward.validation_score(condition, prediction)
                    invalid += unsupported
                else:
                    score = reward(condition, prediction)
                scores.append(float(score))
    totals = torch.tensor([sum(scores), len(scores), invalid], dtype=torch.float64,
                          device=trainer.parameters[0].device)
    if trainer.world > 1:
        dist.all_reduce(totals)
    total, samples, invalid = totals.tolist()
    return dict(step=trainer.step, reward=total/samples, cases=count, seeds=seeds,
                samples=int(samples), unsupported_fdce=int(invalid))


def log_row(path, row):
    line = json.dumps(row, allow_nan=False)
    with path.open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def save_run_config(output, step, config_payload):
    config_path = output / f"config_from_step_{step}.yaml"
    with config_path.open("w") as stream:
        yaml.safe_dump(config_payload, stream)


def train(args):
    text = os.path.expandvars(args.config.read_text())
    if "${" in text:
        raise ValueError("Set every environment variable referenced by the config")
    config = yaml.safe_load(text)
    if not torch.cuda.is_available():
        raise RuntimeError("Native video-model training requires CUDA")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    world = int(os.environ.get("WORLD_SIZE", 1))
    # DreamDojo's native inference initializer expects a process group at world=1.
    if world > 1 or config["backend"] == "dreamdojo":
        if world == 1:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl", rank=int(os.environ.get("RANK", 0)), world_size=world)
    rank = dist.get_rank() if dist.is_initialized() else 0
    seed = int(config["training"].get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output.mkdir(parents=True, exist_ok=True)
    backend = build_backend(config, args.output)
    if dist.is_initialized():
        # Native loaders may consume different RNG streams; LoRA starts equal.
        for p in backend.model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)
    conditions = build_dataset(config["dataset"], backend, config["backend"])
    validation = config["validation"]
    val_dataset = build_dataset(dict(config["dataset"], manifest=validation["manifest"]),
                                backend, config["backend"], split="eval")
    if config["backend"] == "ctrlworld":
        val_dataset.decode_gt = True
    reward = VisualReward(config["reward"])
    if config["reward"].get("dynamics_weight", 0) > 0:
        from runner.rewards.joint import JointReward
        reward = JointReward(reward, config["reward"])
    sampling = config["sampling"]
    sampler = TimestepSampler(tuple(sampling["indices"]), sampling["probabilities"])
    if config["backend"] == "dreamdojo":
        scheduler = backend.runtime.prepare(conditions[0]["native"], seed)[2]
        times = scheduler.sigmas.detach().double().cpu().tolist()
    else:
        times = backend.flow_times()
    weights = transition_weights(
        times,
        sampling.get("weight_reference_indices", sampler.indices),
        eta=sampling["eta"],
        scale_correction=sampling.get("scale_correction", True),
        noise_weighting=sampling.get("noise_weighting", True),
    )
    allowed = {field.name for field in fields(TrainingConfig)}
    options = {k: v for k, v in config["training"].items() if k in allowed}
    downside_scale = args.downside_scale if args.downside_scale is not None else options.get("downside_scale")
    if downside_scale is None:
        raise ValueError("Specify --downside-scale or set training.downside_scale in the config file")
    options["downside_scale"] = downside_scale
    trainer = Trainer(backend, reward, sampler, weights, TrainingConfig(**options))
    trainer.validation_context = validation_context(config)
    if args.resume:
        trainer.load(args.resume)
    batch_size = config["training"].get("conditions_per_step", 1)
    max_steps = config["training"]["max_steps"]
    if rank == 0:
        save_run_config(args.output, trainer.step,
                        dict(config, downside_scale=downside_scale))
    if batch_size % trainer.replicas:
        raise ValueError("conditions_per_step must be a multiple of concurrent rollout groups")

    def draw(index=None):
        def randint(n):
            return int(torch.randint(n, (1,), generator=trainer.generator))
        if index is None:
            index = randint(len(conditions))
        if config["backend"] == "dreamdojo":
            lo, hi = config["training"]["chunks"]
            conditions.chunks = lo + randint(hi - lo + 1)
        elif config["backend"] == "ctrlworld":
            conditions.window_seed = randint(2**30)
            conditions.prefix_count = randint(10)
        return conditions[index]

    epoch_order = {}

    def shuffled_index(position):
        total = len(conditions)
        epoch, offset = divmod(position, total)
        if epoch not in epoch_order:
            epoch_order.clear()
            gen = torch.Generator().manual_seed(seed + epoch)
            epoch_order[epoch] = torch.randperm(total, generator=gen).tolist()
        return epoch_order[epoch][offset]

    while trainer.step < max_steps:
        # Identical draws within a group, independent of other groups' refills.
        trainer.generator.manual_seed(seed + trainer.step * trainer.replicas + trainer.replica)
        slots = range(trainer.replica, batch_size, trainer.replicas)
        batch = [draw(shuffled_index(trainer.step * batch_size + i)) for i in slots]
        row = trainer.update(batch, refill=draw)
        if rank == 0:
            log_row(args.output / "training.jsonl", row)
        if trainer.step % validation["every"] == 0:
            result = validate(trainer, val_dataset, validation)
            result["improved"] = trainer.select_best(result["reward"], args.output)
            if rank == 0:
                log_row(args.output / "validation.jsonl", dict(result, best_step=trainer.best_step,
                                                              best_reward=trainer.best_reward))
        if trainer.step % config["training"]["save_every"] == 0 or trainer.step == max_steps:
            trainer.save(args.output / f"step_{trainer.step:06d}.pt")
    if dist.is_initialized():
        dist.destroy_process_group()
