from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from einops import rearrange

from data.genie_condition import RawConditionSample
from models.genie.gesim_adapter import GeSimConditionBatch
from models.genie.lora_utils import install_lora
from models.genie.infer_gesim import load_cam_infos, load_config, load_images, prepare_model
from utils import save_video
from utils.get_ray_maps import get_ray_maps
from utils.get_traj_maps import get_traj_maps, simple_radius_gen_func


DEFAULT_PROMPT = "best quality, consistent and smooth motion, realistic, clear and distinct."


@dataclass
class PreparedGeSimCondition:
    condition_id: str
    sample_dir: str
    observation: torch.Tensor
    cond_to_concat: torch.Tensor
    original_trajectory: torch.Tensor
    memory_latents: torch.Tensor | None = None
    prompt_embeds: torch.Tensor | None = None
    condition_template: GeSimConditionBatch | None = None


@dataclass
class RolloutArtifact:
    seed_dir: Path | None
    trajectory: list[torch.Tensor]
    condition_template: GeSimConditionBatch
    future_video: torch.Tensor


class PersistentGeSimRuntime:
    """GE-Sim process runtime whose transformer and LoRA survive optimizer steps."""

    def __init__(self, config: dict[str, Any], *, device: str = "cuda") -> None:
        self.config = config
        self.device = torch.device(device)
        model_config = config["model"]
        self.args = load_config(model_config["gesim_config"])
        repo_root = Path(__file__).resolve().parents[2]

        def repo_path(value: str) -> str:
            expanded = Path(os.path.expandvars(value)).expanduser()
            return str(expanded.resolve() if expanded.is_absolute() else (repo_root / expanded).resolve())

        checkpoint_root = repo_path(model_config.get("checkpoint_root", "checkpoints"))

        def checkpoint_path(value: str) -> str:
            expanded = Path(os.path.expandvars(value)).expanduser()
            if expanded.is_absolute():
                return str(expanded.resolve())
            parts = expanded.parts
            relative = Path(*parts[1:]) if parts and parts[0] == "checkpoints" else expanded
            return str((Path(checkpoint_root) / relative).resolve())

        for name in ("pretrained_model_name_or_path", "tokenizer_pretrained_model_name_or_path", "vae_path"):
            if getattr(self.args, name, None):
                setattr(self.args, name, checkpoint_path(getattr(self.args, name)))
        for name in ("vae_class_path", "diffusion_model_class_path", "diffusion_scheduler_class_path", "pipeline_class_path"):
            value = getattr(self.args, name, None)
            if value and str(value).endswith(".py"):
                setattr(self.args, name, repo_path(value))
        self.args.diffusion_model["model_path"] = checkpoint_path(self.args.diffusion_model["model_path"])
        dtype = torch.bfloat16 if model_config.get("dtype", "bf16") == "bf16" else torch.float32
        _, self.text_encoder, self.vae, transformer, self.scheduler, self.pipe = prepare_model(
            self.args, dtype=dtype, device=device
        )
        self.transformer, self.lora_targets = install_lora(
            transformer,
            rank=int(model_config["lora_rank"]), alpha=int(model_config["lora_alpha"]),
            dropout=float(model_config.get("lora_dropout", 0.0)), init=model_config.get("lora_init", "gaussian"),
            target_modules=model_config.get("lora_targets"),
        )
        if bool(model_config.get("gradient_checkpointing", True)):
            base_transformer = (
                self.transformer.get_base_model()
                if hasattr(self.transformer, "get_base_model")
                else self.transformer
            )
            base_transformer.enable_gradient_checkpointing()
        self.pipe.transformer = self.transformer
        self.transformer.train()
        rollout = config["rollout"]
        if int(rollout["chunks"]) != 1 or int(rollout["history_frames"]) != 4 or int(rollout["future_frames"]) != 25:
            raise ValueError("PersistentGeSimRuntime V2 requires exactly 4 history + 25 future frames")
        if int(self.args.data["train"]["chunk"]) != 25 or int(self.args.num_inference_step) != int(rollout["reverse_denoise_steps"]):
            raise ValueError("GE-Sim config disagrees with rollout chunk/denoise settings")

    def prepare_condition(self, raw: RawConditionSample) -> PreparedGeSimCondition:
        valid_cams = [f"{name}_color" for name in self.args.data["train"]["valid_cam"]]
        sample_size = self.args.data["train"]["sample_size"]
        observation, original_sizes = load_images(
            self.args, raw.sample_dir, valid_cams, size=(sample_size[1], sample_size[0])
        )
        extrinsics, intrinsics = load_cam_infos(
            raw.sample_dir, raw.sample_dir, self.args.data["train"]["valid_cam"],
            orisize=original_sizes, size=sample_size,
        )
        extrinsics = torch.as_tensor(extrinsics, dtype=torch.float32)
        intrinsics = torch.as_tensor(intrinsics, dtype=torch.float32)
        actions = raw.actions.float()
        trajectory = get_traj_maps(
            actions, torch.linalg.inv(extrinsics), extrinsics, intrinsics, sample_size,
            radius_gen_func=simple_radius_gen_func,
        ) * 2 - 1
        rays_o, rays_d = get_ray_maps(
            intrinsics.unsqueeze(1).repeat(1, extrinsics.shape[1], 1, 1).reshape(-1, 3, 3),
            extrinsics.reshape(-1, 4, 4), sample_size[0], sample_size[1],
        )
        rays = torch.cat((rays_o, rays_d), dim=-1).reshape(
            trajectory.shape[1], trajectory.shape[2], rays_o.shape[1], rays_o.shape[2], -1
        ).permute(4, 0, 1, 2, 3)
        full_condition = torch.cat((trajectory, rays), dim=0)
        # Keep the complete pose/camera timeline so autoregressive callers can
        # select matching memory and future coordinates for each native chunk.
        return PreparedGeSimCondition(raw.condition_id, raw.sample_dir, observation, full_condition, trajectory)

    @torch.inference_mode()
    def rollout(self, prepared: PreparedGeSimCondition, seed: int, output_dir: Path | None,
                prompt: str, *, generator: torch.Generator | None = None) -> RolloutArtifact:
        """Run one native trajectory. Encode video only for the published eval protocol."""
        observation = prepared.observation
        views, _, _, height, width = observation.shape
        n_steps = int(self.config["rollout"]["reverse_denoise_steps"])
        video = observation.permute(0, 2, 1, 3, 4)
        cond_to_concat = rearrange(prepared.cond_to_concat, "c v t h w -> v c t h w")
        prompt_embeds = prepared.prompt_embeds
        if prompt_embeds is not None:
            prompt_embeds = prompt_embeds.to(self.device)
        memory = prepared.memory_latents
        if memory is not None:
            memory = memory.to(self.device)
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        trajectory = []
        captured_condition: dict[str, torch.Tensor] = {}

        def on_start(_pipe: Any, index: int, timestep: torch.Tensor, values: dict[str, torch.Tensor]) -> None:
            latents = values["latents"]
            if index == 0:
                trajectory.append(latents.detach().cpu())
                for key in ("conditioning_latents", "cond_indicator", "cond_mask", "padding_mask", "cond_to_concat"):
                    captured_condition[key] = values[key][:views].detach().cpu()
                # prompt_embeds has batch dim B (not B*v); keep the (1, seq, dim) shape.
                captured_condition["prompt_embeds"] = values["prompt_embeds"][:1].detach().cpu()

        def on_end(_pipe: Any, index: int, timestep: torch.Tensor, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            latents = values["latents"]
            trajectory.append(latents.detach().cpu())
            return values

        result = self.pipe.infer(
            video=video.to(self.device),
            cond_to_concat=cond_to_concat.to(self.device),
            prompt=None if prompt_embeds is not None else [prompt],
            prompt_embeds=prompt_embeds,
            negative_prompt=None, height=height, width=width, n_view=views,
            num_frames=int(self.config["rollout"]["future_frames"]),
            num_inference_steps=n_steps,
            n_prev=int(self.config["rollout"]["history_frames"]), guidance_scale=1.0,
            generator=generator,
            conditioning_latents=memory,
            callback_on_step_start=on_start, callback_on_step_end=on_end,
            callback_on_step_end_tensor_inputs=["latents"],
            output_type="pt", postprocess_video=False,
        )["frames"]
        if len(trajectory) != n_steps + 1:
            raise RuntimeError("pipeline did not expose the complete reverse trajectory")
        if prepared.memory_latents is None:
            prepared.memory_latents = captured_condition["conditioning_latents"].clone()
            prepared.prompt_embeds = captured_condition["prompt_embeds"].clone()
            prepared.condition_template = GeSimConditionBatch(
                memory_latents=prepared.memory_latents,
                prompt_embeds=prepared.prompt_embeds,
                cond_to_concat=captured_condition["cond_to_concat"],
                condition_indicator=captured_condition["cond_indicator"],
                condition_mask=captured_condition["cond_mask"],
                padding_mask=captured_condition["padding_mask"],
                fps=16, n_view=views, n_previous=int(self.config["rollout"]["history_frames"]),
                num_future_latent_frames=trajectory[-1].shape[2],
            )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            videos = torch.cat((observation, result.detach().cpu()), dim=2).clamp(-1, 1)
            for view, camera in enumerate(self.args.data["train"]["valid_cam"]):
                save_video(videos[view], str(output_dir / f"{camera}_color.mp4"), fps=16)
        return RolloutArtifact(output_dir, trajectory, prepared.condition_template, result.detach().cpu())
