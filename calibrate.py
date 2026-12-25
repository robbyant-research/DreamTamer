"""Estimate variance-initialized timestep distributions from N-sample base rollouts."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import copy
from datetime import timedelta
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, pstdev


_AGIBOT_ID = re.compile(r"^task_(\d+)_episode_\d+_start_\d+$")


def select_cases(ids, seed=20260921, count=64):
    """Deterministically select up to ``count`` diverse training condition IDs.

    For AgiBot IDs (``task_<id>_episode_<id>_start_<frame>``), picks at most one
    window per physical episode and interleaves evenly across all tasks (matching
    the published 64-case DreamDojo calibration panel). For generic/custom IDs,
    returns a deterministic hash-ordered subset of size ``count``.
    """
    items = list(ids)
    if not items:
        raise ValueError("Calibration requires at least one training episode")

    def order(cid):
        return hashlib.sha1(f"{seed}:{cid}".encode()).hexdigest()

    if all(_AGIBOT_ID.match(str(cid)) for cid in items):
        episodes = {}
        for cid in sorted(items, key=order):
            episode = cid.rsplit("_start_", 1)[0]
            # Exclude episode task_360_episode_672797 (corrupted gripper calibration in AgiBot).
            if episode != "task_360_episode_672797":
                episodes.setdefault(episode, cid)
        if not episodes:
            raise ValueError("Calibration requires at least one training episode")
        tasks = defaultdict(list)
        for cid in episodes.values():
            tasks[int(cid.split("_")[1])].append(cid)
        panel = [cid for group in zip_longest(*(tasks[t] for t in sorted(tasks)))
                 for cid in group if cid is not None][:count]
        return sorted(panel, key=lambda cid: hashlib.sha1(f"horizon:{seed}:{cid}".encode()).hexdigest())

    return sorted(items, key=order)[:count]


def select_panel(rows, backend, *, seed=20260921, count=64):
    """Select ``(dataset_row_index, condition_id)`` pairs from a dataset's rows."""
    if not rows:
        raise ValueError("Calibration requires at least one training row")
    if backend == "ctrlworld":
        def order(item):
            row = item[1]
            return hashlib.sha1(f"{seed}:{row['dataset_index']}:{row['episode_id']}".encode()).hexdigest()

        episodes = {}
        for row_idx, row in sorted(enumerate(rows), key=order):
            ep = str(row["episode_id"]).split("_frames")[0]
            episodes.setdefault(ep, (row_idx, str(row["dataset_index"])))
            if len(episodes) >= count:
                break
        return list(episodes.values())

    by_id = {row["condition_id"]: i for i, row in enumerate(rows)}
    panel = select_cases(by_id, seed=seed, count=count)
    return [(by_id[cid], cid) for cid in panel]


def variance_prior(rows, *, cutoff=0.1):
    """Reduce per-case, per-step multi-branch rewards into a normalized prior.

    Computes the within-condition population std across branches at each
    denoising step, averages across all calibrated cases, retains the contiguous
    prefix through the last step reaching ``cutoff * peak``, and normalizes.
    """
    groups = defaultdict(dict)
    group_size = None
    for row in rows:
        step, cid, rewards = int(row["branch_step"]), str(row["condition_id"]), row["reward"]
        if cid in groups[step] or len(rewards) < 2 or not all(map(math.isfinite, rewards)):
            raise ValueError("Expected one finite multi-branch group per case and step")
        if group_size is None:
            group_size = len(rewards)
        elif len(rewards) != group_size:
            raise ValueError("All calibration rows must share the same branch count")
        groups[step][cid] = pstdev(rewards)
    if not groups:
        raise ValueError("No calibration rows provided")
    steps = sorted(groups)
    first_cases = groups[steps[0]].keys()
    if any(groups[s].keys() != first_cases for s in steps):
        raise ValueError("All calibrated steps must cover the same set of cases")
    dispersion = [fmean(groups[s].values()) for s in steps]
    peak = max(dispersion)
    if peak == 0:
        raise ValueError("No branch reward dispersion")
    threshold = max(0.0, float(cutoff)) * peak
    last = max(i for i, value in enumerate(dispersion) if value >= threshold)
    selected = steps[:last + 1]
    masses = dispersion[:last + 1]
    total = sum(masses)
    return dict(cases=len(first_cases), group_size=group_size, cutoff=float(cutoff),
                mean_branch_std=dispersion, indices=selected,
                probabilities=[v / total for v in masses])


# Backward-compatible alias for the original DreamDojo reducer name.
dreamdojo_prior = variance_prior


def genie_prior():
    # Normalized measured anchor masses on the historical 35-step pilot grid.
    from numpy import array_split, interp
    steps = [0, 1, 2, 4, 8, 14, 22, 33]
    masses = [0.06937238515811082, 0.10960661027040122, 0.08722844338576889,
              0.06574468602842176, 0.06343279396292384, 0.015295865864126458,
              0.006805306911314222, 0.0006764724810966972]
    full = interp(range(34), steps, masses)
    ten = [sum(bucket) for bucket in array_split(full / full.sum(), 10)]
    seven = ten[:4] + [sum(ten[i:i+2]) for i in (4, 6, 8)]
    return dict(indices=list(range(7)), probabilities=seven)


def update_sampling_config(config_path, prior):
    """Write calibrated ``sampling.indices`` and ``sampling.probabilities`` into a YAML config."""
    import yaml

    path = Path(config_path)
    cfg = yaml.safe_load(path.read_text())
    cfg.setdefault("sampling", {})
    cfg["sampling"]["mode"] = "fixed"
    cfg["sampling"]["indices"] = [int(i) for i in prior["indices"]]
    cfg["sampling"]["probabilities"] = [float(p) for p in prior["probabilities"]]
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def _assert_resolved(value, path=""):
    """Raise a clear error if any required config field still has an unexpanded ${VAR}."""
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_resolved(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_resolved(item, f"{path}[{idx}]")
    elif isinstance(value, str) and "${" in value:
        raise ValueError(f"Unresolved environment variable in {path}: {value}")


def _base_context(backend):
    model = getattr(backend, "model", None)
    if model is not None and hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    unet = getattr(model, "unet", None)
    if unet is not None and hasattr(unet, "disable_adapter"):
        return unet.disable_adapter()
    return nullcontext()


def _score_prediction(metric, condition, prediction):
    if hasattr(metric, "validation_score"):
        score, _ = metric.validation_score(condition, prediction)
        return float(score)
    return float(metric(condition, prediction))


def collect_condition_rewards(backend, condition, metric, *, kind, case_index, branches=3, steps=None):
    """Collect multi-branch rewards across denoising steps for one condition.

    Shares the deterministic base prefix across all denoising steps of the
    condition so each step only runs branch suffixes.
    """
    import torch

    cid = str(condition["condition_id"])
    seed = 310000 + case_index
    rows = []

    if kind == "dreamdojo":
        from models.policies.dreamdojo_runtime import restart_unipc_after_jump, transition_mean

        runtime = backend.runtime
        total_steps = int(runtime.config["denoise_steps"])
        valid_steps = set(range(total_steps))
        target_steps = valid_steps if steps is None else {t for t in steps if t in valid_steps}
        if not target_steps:
            raise ValueError("No valid denoising steps selected for calibration")
        max_step = max(target_steps)
        native = runtime.rollout_context(condition["native"], seed)
        noise, ctx, scheduler = runtime.prepare(native, native["final_chunk_seed"])
        latent = noise.clone()
        for t in range(max_step + 1):
            velocity = runtime.velocity(noise, latent, scheduler.timesteps[t], ctx)
            if t in target_steps:
                sigma = float(scheduler.sigmas[t])
                clean = latent - sigma * velocity
                rewards = []
                for branch in range(branches):
                    branch_seed = 910000 + case_index * 100000 + t * 1000 + branch
                    rng = torch.Generator(device=noise.device).manual_seed(branch_seed)
                    fresh = torch.randn(noise.shape, dtype=noise.dtype, device=noise.device, generator=rng)
                    current = (1 - sigma) * clean + sigma * fresh
                    suffix = copy.deepcopy(scheduler)
                    restart_unipc_after_jump(suffix)
                    for j in range(t, total_steps):
                        v = runtime.velocity(fresh, current, suffix.timesteps[j], ctx)
                        current, _ = transition_mean(suffix, v, current, j, 0.0)
                    rewards.append(_score_prediction(metric, condition, {"head": runtime.decode(current)}))
                rows.append(dict(condition_id=cid, branch_step=t, reward=rewards))
            if t < max_step:
                latent, _ = transition_mean(scheduler, velocity, latent, t, 0.0)
        return rows

    if kind == "genie":
        times = backend.flow_times()
        valid_steps = [t for t in range(len(times) - 1) if times[t] > times[t + 1]]
        target_steps = valid_steps if steps is None else [t for t in steps if t in set(valid_steps)]
        if not target_steps:
            raise ValueError("No valid denoising steps selected for calibration")
        base = backend._base(condition["native"], seed)
        device = backend.runtime.device
        for t in target_steps:
            state = dict(latent=base.trajectory[t].to(device), condition=base.condition_template,
                         prepared=condition["native"], step=t, times=times)
            mean, std = backend.mean(state)
            rewards = []
            for branch in range(branches):
                branch_seed = 910000 + case_index * 100000 + t * 1000 + branch
                action = backend.sample_action(state, mean, std, branch_seed)
                prediction = backend.suffix(state, action)
                rewards.append(_score_prediction(metric, condition, prediction))
            rows.append(dict(condition_id=cid, branch_step=t, reward=rewards))
        return rows

    if kind == "ctrlworld":
        from runner.rl.transitions import deterministic_edm_step, edm_transition_mean

        times = backend.flow_times()
        valid_steps = [t for t in range(len(times) - 1) if times[t] > times[t + 1]]
        target_steps = set(valid_steps if steps is None else [t for t in steps if t in set(valid_steps)])
        if not target_steps:
            raise ValueError("No valid denoising steps selected for calibration")
        max_step = max(target_steps)
        native = condition.get("native", condition)
        device = next(backend.model.unet.parameters()).device
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        generator = torch.Generator(device=device).manual_seed(seed)
        latent = torch.randn(tuple(native["future_shape"]), device=device, dtype=torch.float32, generator=generator)
        latent *= backend.scheduler.init_noise_sigma
        for t in range(max_step + 1):
            with amp:
                velocity = backend._velocity(latent, native, t)
            if t in target_steps:
                state = dict(latent=latent, condition=native, step=t, times=times)
                mean, std, _ = edm_transition_mean(
                    latent, velocity, flow_time=times[t], next_flow_time=times[t + 1], eta=backend.eta)
                rewards = []
                for branch in range(branches):
                    branch_seed = 910000 + case_index * 100000 + t * 1000 + branch
                    action = backend.sample_action(state, mean, std, branch_seed)
                    with amp:
                        prediction = backend.suffix(state, action)
                    rewards.append(_score_prediction(metric, condition, prediction))
                rows.append(dict(condition_id=cid, branch_step=t, reward=rewards))
            if t < max_step:
                latent = deterministic_edm_step(latent, velocity, flow_time=times[t], next_flow_time=times[t + 1])
        return rows

    raise ValueError(f"Unsupported calibration backend: {kind}")


def collect(
    manifest,
    output,
    worker=0,
    workers=1,
    *,
    config_file=None,
    cases=64,
    branches=3,
    steps=None,
    seed=20260921,
    cutoff=0.1,
    use_joint_reward=False,
    update_config=None,
):
    import torch
    import torch.distributed as dist
    import yaml
    from data.conditions import build_dataset
    from models.registry import build_backend
    from runner.rewards.visual import VisualReward

    distributed_env = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if distributed_env:
        worker = int(os.environ["RANK"])
        workers = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if not 0 <= worker < workers:
        raise ValueError("worker must be in [0, workers)")

    cfg_path = Path(config_file) if config_file is not None else Path(__file__).parent / "configs/rl/dreamdojo.yaml"
    cfg = yaml.safe_load(os.path.expandvars(cfg_path.read_text()))
    if manifest is not None:
        cfg["dataset"]["manifest"] = str(manifest)
    _assert_resolved(cfg["model"], "model")
    _assert_resolved(cfg["dataset"], "dataset")
    if use_joint_reward and cfg["reward"].get("dynamics_weight", 0) > 0:
        _assert_resolved(cfg["reward"], "reward")
    kind = cfg["backend"]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"worker_{worker:02d}.jsonl"

    init_pg = distributed_env or kind == "dreamdojo"
    if init_pg:
        if not distributed_env:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", str(29600 + worker))
            dist.init_process_group("nccl", rank=0, world_size=1, timeout=timedelta(hours=4))
        else:
            dist.init_process_group("nccl", rank=worker, world_size=workers, timeout=timedelta(hours=4))

    try:
        backend = build_backend(cfg, output / f"cal_rank{worker:02d}")
        backend.model.eval()
        dataset = build_dataset(cfg["dataset"], backend, kind)
        panel = select_panel(dataset.rows, kind, seed=seed, count=cases)
        metric = VisualReward(cfg["reward"])
        if use_joint_reward and cfg["reward"].get("dynamics_weight", 0) > 0:
            from runner.rewards.joint import JointReward
            metric = JointReward(metric, cfg["reward"])

        with path.open("w") as stream, torch.no_grad(), _base_context(backend):
            for i in range(worker, len(panel), workers):
                row_idx, _ = panel[i]
                if kind == "dreamdojo":
                    dataset.chunks = 1 + i % 4
                elif kind == "ctrlworld":
                    dataset.window_seed = 310000 + i
                    dataset.prefix_count = i % 10
                condition = dataset[row_idx]
                for row in collect_condition_rewards(
                    backend, condition, metric, kind=kind, case_index=i,
                    branches=branches, steps=steps,
                ):
                    print(json.dumps(row), file=stream, flush=True)
                print(
                    f"[rank {worker:02d}/{workers}] calibrated case {i + 1}/{len(panel)} ({condition['condition_id']})",
                    flush=True,
                )

        if distributed_env:
            dist.barrier()
        if (distributed_env and worker == 0) or (not distributed_env and workers == 1):
            files = [output / f"worker_{r:02d}.jsonl" for r in range(workers)]
            rows = (json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip())
            prior = variance_prior(rows, cutoff=cutoff)
            prior["backend"] = kind
            (output / "prior.json").write_text(json.dumps(prior, indent=2) + "\n")
            if update_config is not None:
                update_sampling_config(update_config, prior)
            print(json.dumps(prior, indent=2), flush=True)
    finally:
        if init_pg and dist.is_initialized():
            dist.destroy_process_group()


def _parse_steps(spec):
    if spec is None:
        return None
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = map(int, part.split("-", 1))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="Collect N-sample base-model branch variance across denoising steps")
    c.add_argument("--config_file", type=Path, help="Backbone RL config YAML (genie/dreamdojo/ctrlworld; defaults to dreamdojo.yaml)")
    c.add_argument("--manifest", type=Path, help="Training manifest JSON (overrides dataset.manifest in config)")
    c.add_argument("--output", type=Path, required=True, help="Directory for worker_*.jsonl and prior.json")
    c.add_argument("--cases", type=int, default=64, help="Number of training samples to calibrate on (default: 64)")
    c.add_argument("--branches", type=int, default=3, help="Branches sampled per (case, step) (default: 3)")
    c.add_argument("--steps", type=str, help="Optional comma/range step subset, e.g. '0-24' or '0,2,4'")
    c.add_argument("--seed", type=int, default=20260921, help="Panel selection seed")
    c.add_argument("--cutoff", type=float, default=0.1, help="Keep prefix through last step >= cutoff * peak (default: 0.1)")
    c.add_argument("--use-joint-reward", action="store_true", help="Include FDCE dynamics reward alongside visual reward when configured")
    c.add_argument("--update-config", type=Path, help="Optional RL YAML to update in-place with calibrated indices/probabilities")
    c.add_argument("--worker", type=int, default=0, help="Standalone worker rank (ignored under torchrun)")
    c.add_argument("--workers", type=int, default=1, help="Standalone worker count (ignored under torchrun)")

    for name, help_text in (
        ("reduce", "Reduce raw worker_*.jsonl branch rewards into a variance-initialized distribution"),
        ("dreamdojo", "Alias for reduce (reduces raw DreamDojo calibration worker files)"),
    ):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("files", nargs="+", type=Path)
        s.add_argument("--cutoff", type=float, default=0.1, help="Keep prefix through last step >= cutoff * peak (default: 0.1)")
        s.add_argument("--output", type=Path, help="Optional output JSON path")
        s.add_argument("--update-config", type=Path, help="Optional RL YAML to update in-place with calibrated indices/probabilities")

    sub.add_parser("genie", help="Reconstruct the published Genie seven-bin prior from measured pilot anchors")

    args = p.parse_args()
    if args.command == "collect":
        collect(
            args.manifest,
            args.output,
            args.worker,
            args.workers,
            config_file=args.config_file,
            cases=args.cases,
            branches=args.branches,
            steps=_parse_steps(args.steps),
            seed=args.seed,
            cutoff=args.cutoff,
            use_joint_reward=args.use_joint_reward,
            update_config=args.update_config,
        )
    elif args.command == "genie":
        print(json.dumps(genie_prior(), indent=2))
    else:
        rows = (json.loads(line) for path in args.files for line in path.read_text().splitlines() if line.strip())
        prior = variance_prior(rows, cutoff=args.cutoff)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(prior, indent=2) + "\n")
        if args.update_config is not None:
            update_sampling_config(args.update_config, prior)
        print(json.dumps(prior, indent=2))


if __name__ == "__main__":
    main()
