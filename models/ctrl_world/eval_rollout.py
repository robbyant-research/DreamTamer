"""Evaluate DreamTamer windows with the official Ctrl-World trajectory replay pipeline."""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .pipeline_ctrl_world import CtrlWorldDiffusionPipeline


@torch.no_grad()
def replay_metrics(backend, sample, seed, interactions, lpips):
    model, args = backend.model, backend.args
    device = next(model.unet.parameters()).device
    actions = sample["action"].to(device, torch.float16)
    truth = sample["latent"].to(device, torch.float16)
    generator = torch.Generator(device=device).manual_seed(seed)
    images = [truth[0]] * (args.num_history * 4)
    poses = [actions[0]] * len(images)
    predictions = []
    horizon = args.pred_step
    for step in range(interactions):
        start = step * (horizon - 1)
        command = actions[start:start + horizon]
        if len(command) != horizon:
            raise ValueError("DROID window does not cover all rollout actions")
        history = torch.stack([images[i] for i in args.history_idx])
        pose_history = torch.stack([poses[i] for i in args.history_idx])
        token = model.action_encoder(torch.cat((pose_history, command))[None])
        _, latent = CtrlWorldDiffusionPipeline.__call__(
            model.pipeline, image=images[-1][None], text=token, history=history[None],
            height=3 * args.height, width=args.width, num_frames=horizon,
            num_inference_steps=len(backend.scheduler.timesteps), fps=args.fps,
            motion_bucket_id=args.motion_bucket_id, min_guidance_scale=1., max_guidance_scale=1.,
            frame_level_cond=args.frame_level_cond, his_cond_zero=args.his_cond_zero,
            output_type="latent", return_dict=False, generator=generator)
        predictions.append(latent if step == 0 else latent[:, 1:])
        images.append(latent[0, -1])
        poses.append(command[-1])
    prediction = torch.cat(predictions, dim=1)
    options = dict(uint8=True, chunk_size=args.decode_chunk_size)
    predicted = backend._decode(prediction, **options)
    observed = backend._decode(truth[None, :prediction.shape[1]], **options)

    def lpips_input(frames):
        return torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float() / 127.5 - 1.

    metrics = {}
    for view, frames in predicted.items():
        target = observed[view]
        metrics[f"{view}/lpips"] = lpips(lpips_input(frames), lpips_input(target)).mean().item()
        metrics[f"{view}/psnr"] = float(np.mean([
            peak_signal_noise_ratio(y, x, data_range=255) for y, x in zip(target, frames)]))
        metrics[f"{view}/ssim"] = float(np.mean([
            structural_similarity(y, x, data_range=255, channel_axis=-1) for y, x in zip(target, frames)]))
    for name in ("lpips", "psnr", "ssim"):
        metrics[name] = float(np.mean([metrics[f"{view}/{name}"] for view in predicted]))
    return metrics
