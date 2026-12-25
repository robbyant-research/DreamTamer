"""Generate a three-view video from a bundled first-frame/action example."""
import argparse
from dataclasses import replace
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

CASES = ("task_352_episode_659732_start_000665", "task_362_episode_726892_start_000355")
EXAMPLES = Path(__file__).resolve().parent
SEED = 630697565
ROLLOUTS = 8
HISTORY_FRAMES = 4
CHUNK_FRAMES = 25


def prepare_example(case, output):
    """Fill Genie's four observed-image slots with the published first frame."""
    from data.genie_condition import PrepConditionDataset, validate_sample

    source = EXAMPLES / case
    target = output / "condition" / case
    target.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.npy"):
        shutil.copyfile(path, target / path.name)
    for camera in ("head", "hand_left", "hand_right"):
        folder = target / f"{camera}_color"
        folder.mkdir(exist_ok=True)
        for frame in range(4):
            shutil.copyfile(source / f"{camera}_color/0.png", folder / f"{frame}.png")
    validate_sample(target, expected_actions_shape=(HISTORY_FRAMES + ROLLOUTS * CHUNK_FRAMES, 16))
    dataset = PrepConditionDataset({
        "prep_root": str(target.parent),
        "camera_order": ["head", "hand_left", "hand_right"],
        "history_indices": [0, 1, 2, 3],
        "samples": [{"index": 0, "condition_id": case, "relative_path": case}],
    }, load_images=False)
    return dataset[0]


def rollout_example(backend, raw, seed):
    """Follow native Genie memory selection across eight autoregressive chunks."""
    import numpy as np
    import torch

    prepared = backend.runtime.prepare_condition(raw)
    video = prepared.observation.cpu().clone()
    prompt = None
    memory_rows = []
    generator = torch.Generator(device=backend.runtime.device).manual_seed(seed)
    for chunk in range(ROLLOUTS):
        memory = np.linspace(0, video.shape[2] - 1, HISTORY_FRAMES).astype(int).tolist()
        start = HISTORY_FRAMES + chunk * CHUNK_FRAMES
        future = list(range(start, start + CHUNK_FRAMES))
        current = replace(prepared, observation=video[:, :, memory].clone(),
                          cond_to_concat=prepared.cond_to_concat[:, :, memory + future],
                          prompt_embeds=prompt)
        artifact = backend.runtime.rollout(current, seed, None, backend.prompt, generator=generator)
        video = torch.cat((video, artifact.future_video), dim=2).clamp(-1, 1)
        prompt = current.prompt_embeds
        memory_rows.append(memory)
        print(f"Rollout {chunk + 1}/{ROLLOUTS}: {video.shape[2]} frames", flush=True)
    return video, memory_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default=CASES[0])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Optional DreamTamer Genie checkpoint")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for rollout generation")
    args = parser.parse_args()

    import torch
    import yaml
    from models.policies.genie import build
    from runner.native import ROOT
    from runner.weights import load_weights

    if not torch.cuda.is_available():
        raise RuntimeError("Genie inference requires a CUDA GPU")
    config = yaml.safe_load((ROOT / "configs/rl/genie.yaml").read_text())
    model = {key: os.path.expandvars(value) if isinstance(value, str) else value
             for key, value in config["model"].items()}
    if "${" in model["checkpoint_root"]:
        raise ValueError("Set GENIE_CHECKPOINT_ROOT to your native Genie weights directory")
    args.output.mkdir(parents=True, exist_ok=True)
    raw = prepare_example(args.case, args.output)
    backend = build(model, config["sampling"]["eta"], args.output)
    if args.checkpoint:
        load_weights(backend, "genie", args.checkpoint)
    from utils import save_video
    from data.conditions import file_hash
    backend.model.eval()
    context = backend.model.disable_adapter() if args.checkpoint is None else nullcontext()
    with context, torch.no_grad():
        video, memory_rows = rollout_example(backend, raw, args.seed)
    for index, camera in enumerate(("head", "hand_left", "hand_right")):
        save_video(video[index], str(args.output / f"{camera}.mp4"), fps=30)
    (args.output / "inference.json").write_text(json.dumps({
        "condition_id": args.case, "seed": args.seed,
        "model": "DreamTamer" if args.checkpoint else "Genie Envisioner",
        "checkpoint": args.checkpoint.name if args.checkpoint else "native_genie",
        "checkpoint_sha256": file_hash(args.checkpoint) if args.checkpoint else None,
        "inputs_sha256": json.loads((EXAMPLES / args.case / "source.json").read_text())["sha256"],
        "history_mode": "first_frame_repeated_4", "observed_slots": 4,
        "rollouts": ROLLOUTS, "frames_per_rollout": CHUNK_FRAMES,
        "generated_frames": ROLLOUTS * CHUNK_FRAMES,
        "total_frames": HISTORY_FRAMES + ROLLOUTS * CHUNK_FRAMES,
        "fps": 30, "camera_order": ["head", "hand_left", "hand_right"],
        "memory_frame_indices": memory_rows,
        "rng_protocol": "continuous_generator",
    }, indent=2) + "\n")
    print(f"Saved head.mp4, hand_left.mp4 and hand_right.mp4 in {args.output}")


if __name__ == "__main__":
    main()
