"""Native RF/UniPC integration, retaining history reset after the SDE jump."""
import copy
from contextlib import nullcontext

import torch

from .base import GaussianActions


class DreamDojoAdapter(GaussianActions):
    def __init__(self, runtime, *, eta=0.1):
        self.runtime = runtime
        self.model = runtime.model.net
        self.eta = eta
        self.mode = runtime.config.get("branch_transition", "sde")

    @torch.no_grad()
    def prefix(self, condition, seed, timestep):
        condition = condition.get("native", condition)
        if int(condition.get("chunks", 1)) > 1:
            condition = self.runtime.rollout_context(condition, seed)
            seed = condition["final_chunk_seed"]
        return self.runtime.prefix(condition, seed, timestep)

    def mean(self, state, *, reference=False):
        context = self.model.disable_adapter() if reference else nullcontext()
        with context:
            mean, std, _ = self.runtime.mean(state, self.eta, self.mode)
        return mean, std

    def scored(self, value):
        # Frame zero is overwritten by the observed condition; do not score it.
        return value[:, :, 1:]

    def sample_action(self, state, mean, std, seed):
        action = super().sample_action(state, mean, std, seed)
        if self.mode == "sde":
            action[:, :, :1] = mean[:, :, :1]
        return action

    @torch.no_grad()
    def suffix(self, state, action):
        from .dreamdojo_runtime import restart_unipc_after_jump, transition_mean
        # Advance the copied scheduler exactly once before resetting its history.
        mean, std, scheduler = self.runtime.mean(state, self.eta, self.mode)
        scheduler = copy.deepcopy(scheduler)
        restart_unipc_after_jump(scheduler)
        latent = action.clone()
        noise = ((action - mean) / std) if self.mode == "full_resample" else state.get("noise")
        start = state["step"] + int(self.mode != "full_resample")
        for i in range(start, self.runtime.config["denoise_steps"]):
            velocity = self.runtime.velocity(noise, latent, scheduler.timesteps[i], state["condition"])
            latent, _ = transition_mean(scheduler, velocity, latent, i, 0.0)
        return {"head": self.runtime.decode(latent)}

    @torch.no_grad()
    def infer(self, condition, seed):
        condition = condition.get("native", condition)
        if int(condition.get("chunks", 1)) != 1:
            from data.agibot_dreamdojo import chunk_view
            import numpy as np
            clips = []
            for i in range(condition["chunks"]):
                chunk = chunk_view(condition, i)
                if clips:
                    chunk["video"][:, 0] = torch.from_numpy(clips[-1][-1].copy()).permute(2, 0, 1)
                clips.append(self.runtime.infer(chunk, (seed + 12*i) % 2**31))
            return {"head": np.concatenate([clips[0], *[clip[1:] for clip in clips[1:]]])}
        return {"head": self.runtime.infer(condition, seed)}


def build(model_config, eta, output):
    import os
    from runner.native import load_cosmos_packages
    load_cosmos_packages()
    from models.policies.dreamdojo_runtime import DreamDojoRuntime
    if model_config.get("lam_checkpoint"):
        os.environ["DREAMDOJO_LAM_CHECKPOINT"] = model_config["lam_checkpoint"]
    if model_config.get("hf_home"):
        os.environ["HF_HOME"] = model_config["hf_home"]
    from cosmos_oss.init import init_environment
    init_environment()
    if os.environ.get("DREAMDOJO_TEXT_CACHE"):
        model_config = dict(model_config, text_embedding_cache=os.environ["DREAMDOJO_TEXT_CACHE"])
    return DreamDojoAdapter(DreamDojoRuntime(model_config), eta=eta)
