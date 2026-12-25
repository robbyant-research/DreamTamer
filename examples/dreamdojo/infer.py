"""Run native DreamDojo or DreamTamer on a bundled paper example."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXAMPLES = Path(__file__).resolve().parent
SEEDS = {"task_375_episode_667783_start_001200": 630697565,
         "task_354_episode_659254_start_000350": 12345678}
ROLLOUTS = 4


def load_example(case):
    import numpy as np
    from PIL import Image
    import torch

    folder = EXAMPLES / case
    first = np.asarray(Image.open(folder / "head.png").convert("RGB"))
    video = torch.zeros((3, 49, *first.shape[:2]), dtype=torch.uint8)
    video[:, 0] = torch.from_numpy(first.copy()).permute(2, 0, 1)
    return dict(video=video, action=torch.from_numpy(np.load(folder / "actions.npy", allow_pickle=False)))


def rollout_example(backend, condition, seed):
    """Twelve actions per chunk; feed back only the generated final RGB frame."""
    import numpy as np
    import torch

    clips = []
    for index in range(ROLLOUTS):
        video = torch.zeros_like(condition["video"][:, :13])
        video[:, 0] = (condition["video"][:, 0] if index == 0 else
                       torch.from_numpy(clips[-1][-1].copy()).permute(2, 0, 1))
        chunk = dict(video=video, action=condition["action"][12*index:12*(index+1)])
        clips.append(backend.runtime.infer(chunk, (seed + 12*index) % 2**31))
        print(f"Rollout {index + 1}/{ROLLOUTS}", flush=True)
    return np.concatenate([clips[0], *[clip[1:] for clip in clips[1:]]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SEEDS, default=next(iter(SEEDS)))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional DreamTamer DreamDojo checkpoint")
    parser.add_argument("--seed", type=int, help="Optional random seed overriding the case default")
    args = parser.parse_args()

    import torch
    import yaml
    from data.conditions import file_hash
    from models.policies.dreamdojo import build
    from runner.weights import load_weights
    from examples.video import save_video

    config = yaml.safe_load(os.path.expandvars((ROOT / "configs/rl/dreamdojo.yaml").read_text()))
    if "${" in config["model"]["checkpoint"]:
        raise ValueError("Set DREAMDOJO_CHECKPOINT to the native AgiBot model_ema_bf16.pt")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    try:
        backend = build(config["model"], config["sampling"]["eta"], args.output)
        if args.checkpoint:
            load_weights(backend, "dreamdojo", args.checkpoint)
        context = backend.model.disable_adapter() if args.checkpoint is None else nullcontext()
        condition = load_example(args.case)
        seed = SEEDS[args.case] if args.seed is None else args.seed
        with torch.no_grad(), context:
            video = rollout_example(backend, condition, seed)
        source = json.loads((EXAMPLES / args.case / "source.json").read_text())
        save_video(args.output / "head.mp4", video, source["fps"])
        (args.output / "inference.json").write_text(json.dumps(dict(
            condition_id=args.case, model="DreamTamer" if args.checkpoint else "DreamDojo",
            checkpoint=args.checkpoint.name if args.checkpoint else "native_dreamdojo",
            checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,
            inputs_sha256=source["sha256"], seed=seed,
            rollouts=ROLLOUTS, frames_per_rollout=12, total_frames=len(video), fps=source["fps"],
            camera_order=["head"], rng_protocol="native_chunk_seed_plus_12",
            history_mode="generated_uint8_endpoint", denoise_steps=35), indent=2) + "\n")
        print(f"Saved {len(video)} frames to {args.output}", flush=True)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
