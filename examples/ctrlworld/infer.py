"""Run official Ctrl-World or DreamTamer on a bundled paper example."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXAMPLES = Path(__file__).resolve().parent
SEEDS = {"droid_b89bf1b3_anchor_3": 123, "roboarena_81a85b7c_F": 42}
CAMERAS = ("external_1", "external_2", "wrist")


def load_example(case):
    import numpy as np
    from PIL import Image

    folder = EXAMPLES / case
    source = json.loads((folder / "source.json").read_text())
    actions = np.load(folder / "actions.npy", allow_pickle=False)
    initial = np.stack([np.asarray(Image.open(folder / f"{c}.png").convert("RGB")) for c in CAMERAS])
    return source, initial, actions


def rollout_example(backend, source, initial, actions, *, trained, seed=None):
    """Use generated latent endpoints and their matching poses for every later block."""
    import numpy as np
    import torch
    from models.ctrl_world.pipeline_ctrl_world import CtrlWorldDiffusionPipeline

    model, args = backend.model, backend.args
    device = next(model.unet.parameters()).device
    seed = SEEDS[source["condition_id"]] if seed is None else int(seed)
    torch.manual_seed(seed)
    stats = json.loads((EXAMPLES / "normalization.json").read_text())["dreamtamer" if trained else "ctrlworld"]
    lo, hi = np.asarray(stats["state_01"]), np.asarray(stats["state_99"])
    actions = np.clip(2*(actions-lo)/(hi-lo+1e-8)-1, -1, 1)
    latents = []
    for rgb in initial:
        image = torch.from_numpy(rgb.copy()).to(device, torch.float16).permute(2, 0, 1)[None]/127.5-1
        latents.append(model.vae.encode(image).latent_dist.sample()*model.vae.config.scaling_factor)
    latent = torch.cat([z[0] for z in latents], dim=1)[None]
    videos = {camera: [initial[index][None]] for index, camera in enumerate(CAMERAS)}
    generator = torch.Generator(device=device).manual_seed(seed)
    commands = torch.as_tensor(actions, device=device, dtype=torch.float16)
    history, history_ids = [latent] * 24, [0] * 24
    memory_rows = []
    starts = list(range(0, len(commands)-1, 4))
    for block, start in enumerate(starts):
        ids = np.minimum(start + np.arange(5), len(commands)-1)
        memory = [history_ids[i] for i in args.history_idx]
        token = model.action_encoder(torch.cat((commands[memory], commands[ids]))[None])
        _, pred = CtrlWorldDiffusionPipeline.__call__(
            model.pipeline, image=history[-1], text=token,
            history=torch.stack([history[i] for i in args.history_idx], dim=1),
            height=3*args.height, width=args.width, num_frames=5,
            num_inference_steps=50, fps=args.fps, motion_bucket_id=args.motion_bucket_id,
            min_guidance_scale=1., max_guidance_scale=1., decode_chunk_size=args.decode_chunk_size,
            frame_level_cond=args.frame_level_cond, his_cond_zero=args.his_cond_zero,
            output_type="latent", return_dict=False, generator=generator)
        keep = np.flatnonzero(np.diff(ids) > 0) + 1
        decoded = backend._decode(pred, uint8=True, chunk_size=args.decode_chunk_size)
        for camera in CAMERAS:
            videos[camera].append(decoded[camera][keep])
        history.append(pred[:, -1])
        history_ids.append(int(ids[-1]))
        memory_rows.append(memory)
        print(f"Rollout {block + 1}/{len(starts)}", flush=True)
    return {c: np.concatenate(videos[c]) for c in CAMERAS}, memory_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SEEDS, default=next(iter(SEEDS)))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional DreamTamer Ctrl-World checkpoint")
    parser.add_argument("--seed", type=int, help="Optional random seed overriding the case default")
    args = parser.parse_args()

    import torch
    import yaml
    from data.conditions import file_hash
    from models.policies.ctrlworld import build
    from runner.weights import load_weights
    from examples.video import save_video

    config = yaml.safe_load(os.path.expandvars((ROOT / "configs/rl/ctrlworld.yaml").read_text()))
    if any("${" in str(config["model"][k]) for k in ("pretrained_model_path", "clip_model_path", "ckpt_path")):
        raise ValueError("Set SVD_MODEL_PATH, CLIP_MODEL_PATH and CTRLWORLD_CHECKPOINT")
    args.output.mkdir(parents=True, exist_ok=True)
    backend = build(config["model"], config["sampling"]["eta"], args.output)
    if args.checkpoint:
        load_weights(backend, "ctrlworld", args.checkpoint)
    # Merge in float32 before casting, as in the original figure evaluator.
    if hasattr(backend.model.unet, "merge_and_unload"):
        backend.model.unet = backend.model.unet.merge_and_unload()
        backend.model.pipeline.unet = backend.model.unet
    backend.model.to(dtype=torch.float16).eval()
    backend.model.pipeline.set_progress_bar_config(disable=True)
    source, initial, actions = load_example(args.case)
    seed = SEEDS[args.case] if args.seed is None else args.seed
    with torch.no_grad():
        videos, memories = rollout_example(backend, source, initial, actions, trained=bool(args.checkpoint), seed=seed)
    for camera, video in videos.items():
        save_video(args.output / f"{camera}.mp4", video, source["fps"])
    (args.output / "inference.json").write_text(json.dumps(dict(
        condition_id=args.case, model="DreamTamer" if args.checkpoint else "Ctrl-World",
        checkpoint=args.checkpoint.name if args.checkpoint else "native_ctrlworld",
        checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,
        inputs_sha256=source["sha256"], seed=seed, total_frames=len(videos["wrist"]),
        fps=source["fps"], camera_order=list(CAMERAS), denoise_steps=50,
        rollouts=len(memories), memory_frame_indices=memories,
        conditioning=source["conditioning"], history_mode="generated_latent_endpoint",
        rng_protocol="continuous_generator",
        action_normalization="checkpoint_training_bounds"), indent=2)+"\n")
    print(f"Saved {len(videos['wrist'])} frames per view to {args.output}", flush=True)


if __name__ == "__main__":
    main()
