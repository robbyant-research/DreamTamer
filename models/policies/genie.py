"""Genie EDM adapter around the pinned GE-Sim model/condition runtime."""
from pathlib import Path

import torch

from .base import GaussianActions
from runner.rl.transitions import edm_transition_mean
from runner.rng import isolated_rng


def frames(video):
    return ((video.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 3, 0).numpy()


class GenieAdapter(GaussianActions):
    def __init__(self, runtime, *, output_dir, prompt, eta=0.7):
        # Importing the shared package never imports the Genie model dependencies.
        from .genie_policy import VideoPolicyAdapter
        self.runtime = runtime
        self.policy = VideoPolicyAdapter(runtime)
        self.model = runtime.transformer
        self.output_dir = Path(output_dir)
        self.prompt = prompt
        self.eta = eta
        self.counter = 0

    def flow_times(self):
        sigmas = torch.as_tensor(self.runtime.scheduler.sigmas, dtype=torch.float64)
        return (sigmas / (sigmas + 1)).tolist()

    @torch.no_grad()
    def _base(self, prepared, seed, *, save_video=False):
        # Keep native initial-noise generation and condition construction.
        directory = self.output_dir / f"native_{self.counter:08d}"
        self.counter += 1
        device = self.runtime.device
        devices = [torch.cuda.current_device() if device.index is None else device.index] if device.type == "cuda" else []
        with isolated_rng(seed, devices=devices):
            was_training = self.model.training
            self.model.eval()
            try:
                return self.runtime.rollout(prepared, seed, directory if save_video else None, self.prompt)
            finally:
                self.model.train(was_training)

    @torch.no_grad()
    def prefix(self, condition, seed, timestep):
        if isinstance(condition, dict):
            condition = condition["native"]
        base = self._base(condition, seed)
        times = self.flow_times()
        if len(base.trajectory) != len(times):
            raise ValueError("Genie native trajectory does not match the denoising grid")
        return dict(latent=base.trajectory[timestep].to(self.runtime.device),
                    condition=base.condition_template, prepared=condition, step=timestep, times=times)

    def mean(self, state, *, reference=False):
        i, times = state["step"], state["times"]
        velocity = self.policy.predict_velocity_or_noise(
            state["latent"], times[i], state["condition"], reference=reference)
        mean, std, _ = edm_transition_mean(state["latent"], velocity,
            flow_time=times[i], next_flow_time=times[i+1], eta=self.eta)
        return mean, std

    @torch.no_grad()
    def _decode(self, latent, prepared):
        future = self.policy.decode_video(latent).cpu()
        video = torch.cat((prepared.observation.cpu(), future), dim=2)
        cameras = self.runtime.args.data["train"]["valid_cam"]
        return {camera: frames(video[i]) for i, camera in enumerate(cameras)}

    @torch.no_grad()
    def suffix(self, state, action):
        latent, times = action, state["times"]
        for i in range(state["step"] + 1, len(times) - 1):
            if times[i] == times[i+1]:
                continue
            latent = self.policy.sample_one_step(latent, state["condition"],
                flow_time=times[i], next_flow_time=times[i+1], stochastic=False, eta=self.eta)
        return self._decode(latent, state["prepared"])

    @torch.no_grad()
    def infer(self, condition, seed):
        if isinstance(condition, dict):
            condition = condition["native"]
        base = self._base(condition, seed, save_video=True)
        # The recorded evaluation measures decoded MP4s (training uses in-memory RGB).
        import numpy as np
        from runner.rewards.video_metrics import read_rgb_video
        return {c: np.stack(read_rgb_video(base.seed_dir/f"{c}_color.mp4", max_frames=29))
                for c in self.runtime.args.data["train"]["valid_cam"]}


def build(model_config, eta, output):
    import os
    import numpy as np
    from runner.native import ROOT
    from models.genie.gesim_runtime import PersistentGeSimRuntime, DEFAULT_PROMPT
    # Existing effective runtime config, with inheritance already resolved.
    native = dict(model=dict(model_config, gesim_config=str(ROOT / "configs/cosmos_model/genie_cosmos.yaml")),
                  rollout=dict(history_frames=4, future_frames=25, chunks=1,
                               reverse_denoise_steps=model_config.get("denoise_steps", 15)))
    runtime = PersistentGeSimRuntime(native, device=torch.device("cuda", torch.cuda.current_device()))
    steps = model_config.get("denoise_steps", 15)
    runtime.scheduler.set_timesteps(sigmas=np.linspace(0, 1, steps), device=runtime.device)
    if getattr(runtime.scheduler.config, "final_sigmas_type", None) == "sigma_min":
        runtime.scheduler.sigmas[-1] = runtime.scheduler.sigmas[-2]
    runtime.vae.requires_grad_(False).eval()
    for parameter in runtime.transformer.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return GenieAdapter(runtime, output_dir=output / f"native_rank{os.environ.get('RANK', '0')}",
                        prompt=model_config.get("prompt", DEFAULT_PROMPT), eta=eta)
