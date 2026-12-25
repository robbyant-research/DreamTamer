"""Ctrl-World SVD/EDM integration using prepared history and action tensors."""
# Native conditioning follows the official Ctrl-World pipeline (LICENSES/CtrlWorld-LICENSE.txt).
import copy
from contextlib import nullcontext

import torch

from .base import GaussianActions
from runner.rl.transitions import deterministic_edm_step, edm_transition_mean


class CtrlWorldAdapter(GaussianActions):
    """model is the native CrtlWorld with a PEFT UNet already attached.

    Conditions contain history_latents [B,H,C,3*h,w], current_latent
    [B,C,3*h,w], action [B,H+F,7], text, and future_shape [B,F,C,3*h,w].
    B must be one: the leading dimension of a shared training group is branches.
    History preprocessing and action indexing remain the native data loader's job.
    """
    def __init__(self, model, args, *, eta=0.7, num_steps=50, decode_chunk_size=8):
        self.model, self.args, self.eta = model, args, eta
        self.decode_chunk_size = decode_chunk_size
        self.reference_action_encoder = copy.deepcopy(model.action_encoder).eval().requires_grad_(False)
        self.scheduler = copy.deepcopy(model.pipeline.scheduler)
        self.scheduler.set_timesteps(num_steps, device=next(model.unet.parameters()).device)
        if type(self.scheduler).__name__ != "EulerDiscreteScheduler":
            raise ValueError("The minimal Ctrl-World adapter preserves the Euler sampling protocol")

    def flow_times(self):
        s = self.scheduler.sigmas.detach().double().cpu()
        return (s / (s + 1)).tolist()

    def _velocity(self, latent, condition, step, reference=False):
        model = self.model
        history = condition["history_latents"].to(latent)
        encoder = self.reference_action_encoder if reference else model.action_encoder
        actions = condition["action"].to(next(encoder.parameters()))
        text = condition["text"] if getattr(self.args, "use_text_cond", False) else None
        token = encoder(actions, text, model.tokenizer, model.text_encoder,
                        frame_level_cond=self.args.frame_level_cond)
        sigma = self.scheduler.sigmas[step].to(latent)
        # The official pipeline scales only the future before prepending its pose history.
        sequence = torch.cat((history, latent / (1 + sigma.square()).sqrt()), dim=1)
        current = condition["current_latent"].to(latent) / model.vae.config.scaling_factor
        image = current.unsqueeze(1).repeat(1, sequence.shape[1], 1, 1, 1)
        if self.args.his_cond_zero:
            image[:, :history.shape[1]] = 0
        inputs = torch.cat((sequence, image), dim=2).to(next(model.unet.parameters()))
        time_ids = model.pipeline._get_add_time_ids(
            self.args.fps, self.args.motion_bucket_id, 0.02, token.dtype, len(latent), 1, False)
        with model.unet.disable_adapter() if reference else nullcontext():
            prediction = model.unet(inputs, self.scheduler.timesteps[step],
                                    encoder_hidden_states=token.to(inputs),
                                    added_time_ids=time_ids.to(inputs.device),
                                    frame_level_cond=self.args.frame_level_cond)
        output = prediction.sample[:, history.shape[1]:].float()
        kind = self.scheduler.config.prediction_type
        if kind == "v_prediction":
            clean = -sigma / (sigma.square() + 1).sqrt() * output + latent / (sigma.square() + 1)
        elif kind == "epsilon":
            clean = latent - sigma * output
        elif kind == "sample":
            clean = output
        else:
            raise ValueError(f"Unsupported SVD prediction type: {kind}")
        return (latent - clean) / sigma - clean

    @torch.no_grad()
    def prefix(self, condition, seed, timestep):
        condition = condition.get("native", condition)
        shape = tuple(condition["future_shape"])
        if shape[0] != 1:
            raise ValueError("Prepare one condition per branch group")
        device = next(self.model.unet.parameters()).device
        generator = torch.Generator(device=device).manual_seed(seed)
        latent = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        latent *= self.scheduler.init_noise_sigma
        times = self.flow_times()
        for i in range(timestep):
            velocity = self._velocity(latent, condition, i)
            latent = deterministic_edm_step(latent, velocity, flow_time=times[i], next_flow_time=times[i+1])
        return dict(latent=latent, condition=condition, step=timestep, times=times)

    def mean(self, state, *, reference=False):
        i, times = state["step"], state["times"]
        velocity = self._velocity(state["latent"], state["condition"], i, reference)
        mean, std, _ = edm_transition_mean(state["latent"], velocity,
            flow_time=times[i], next_flow_time=times[i+1], eta=self.eta)
        return mean, std

    @torch.no_grad()
    def _decode(self, latent, *, uint8=False, chunk_size=None):
        b, f, c, stacked_h, w = latent.shape
        if b != 1 or stacked_h % 3:
            raise ValueError("Expected one condition with three vertically stacked latent views")
        views = latent.reshape(b, f, c, 3, stacked_h//3, w).permute(0, 3, 1, 2, 4, 5)
        # Original temporal VAE chunks the flattened view/frame sequence.
        # Changing the chunk boundary can change a pixel even before quantization.
        flat = views.reshape(3*f, c, stacked_h//3, w)
        decoded = []
        for part in flat.split(chunk_size or self.decode_chunk_size):
            part = (part / self.model.vae.config.scaling_factor).to(self.model.vae.dtype)
            decoded.append(self.model.vae.decode(part, num_frames=len(part)).sample)
        video = (torch.cat(decoded)/2 + .5).clamp(0, 1)
        if uint8:
            video = (video * 255).to(torch.uint8)
        else:
            video = video.float()
        video = video.reshape(3, f, *video.shape[1:]).permute(0,1,3,4,2).cpu().numpy()
        return dict(zip(("external_1", "external_2", "wrist"), video))

    @torch.no_grad()
    def suffix(self, state, action):
        latent, times = action, state["times"]
        for i in range(state["step"] + 1, len(times)-1):
            velocity = self._velocity(latent, state["condition"], i)
            latent = deterministic_edm_step(latent, velocity, flow_time=times[i], next_flow_time=times[i+1])
        return self._decode(latent)

    @torch.no_grad()
    def infer(self, condition, seed):
        state = self.prefix(condition, seed, len(self.flow_times())-1)
        return self._decode(state["latent"])


def build(model_config, eta, output):
    from types import SimpleNamespace
    from models.ctrl_world.config import wm_args
    from models.ctrl_world.ctrl_world import CrtlWorld
    from peft import LoraConfig, get_peft_model
    defaults = {key: getattr(wm_args, key) for key in dir(wm_args)
                if not key.startswith("_") and not callable(getattr(wm_args, key))}
    defaults.update(model_config)
    for name in ("pretrained_model_path", "clip_model_path", "ckpt_path"):
        if not model_config.get(name):
            raise ValueError(f"Set model.{name} explicitly; do not inherit native machine paths")
    args = SimpleNamespace(**defaults)
    args.svd_model_path = args.pretrained_model_path
    model = CrtlWorld(args)
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cpu", weights_only=True), strict=True)
    model.requires_grad_(False)
    model.unet = get_peft_model(model.unet, LoraConfig(
        r=model_config.get("lora_rank", 64), lora_alpha=model_config.get("lora_alpha", 64),
        init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    model.pipeline.unet = model.unet
    model.action_encoder.requires_grad_(model_config.get("train_action_encoder", True))
    model.to(torch.device("cuda", torch.cuda.current_device())).eval()
    return CtrlWorldAdapter(model, args, eta=eta, num_steps=model_config.get("denoise_steps", 50))
